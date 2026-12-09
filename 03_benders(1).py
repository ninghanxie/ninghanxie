"""Benders decomposition for the CFLP: master MILP over y + LP transportation subproblem.

The master chooses which facilities to open (y) plus an under-estimator theta of the
transport cost. For a fixed y, the transport (assignment) cost is an LP whose dual gives
Benders optimality cuts. When y opens too little capacity the primal subproblem is
infeasible, and a feasibility cut is added from the dual extreme ray.

We solve the subproblem with scipy.optimize.linprog (HiGHS) because it returns reliable
dual marginals, which CBC does not expose cleanly for this use case.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import pulp
from scipy.optimize import linprog

from utils import Instance, load_instance, plot_convergence

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "outputs"


def _subproblem_arrays(instance: Instance, y: np.ndarray) -> Tuple:
    """Build the transportation LP data (cost, A_ub, b_ub, A_eq, b_eq) for a fixed y vector.

    Variables: x_ij (customer i served fraction by facility j), i=0..m-1, j=0..n-1.
    Minimize sum_ij c_ij d_i x_ij
      s.t.  sum_j x_ij = 1                (demand, equality)   -> dual mu_i (free)
            sum_i d_i x_ij <= s_j y_j     (capacity, <=)       -> dual nu_j (<=0)
            x_ij >= 0
    The x_ij <= y_j linking is implied: if y_j = 0 then s_j y_j = 0 forces x_.j = 0.
    """
    n_fac, n_cus = instance.n_facilities, instance.n_customers
    d, s, c = instance.demand, instance.capacity, instance.transport_cost

    n_var = n_cus * n_fac

    def idx(i: int, j: int) -> int:
        return i * n_fac + j

    cost = np.empty(n_var)
    for i in range(n_cus):
        for j in range(n_fac):
            cost[idx(i, j)] = c[i, j] * d[i]

    # Demand equalities: one row per customer.
    A_eq = np.zeros((n_cus, n_var))
    b_eq = np.ones(n_cus)
    for i in range(n_cus):
        for j in range(n_fac):
            A_eq[i, idx(i, j)] = 1.0

    # Capacity inequalities: one row per facility, RHS = s_j y_j.
    A_ub = np.zeros((n_fac, n_var))
    b_ub = s * y
    for j in range(n_fac):
        for i in range(n_cus):
            A_ub[j, idx(i, j)] = d[i]

    return cost, A_ub, b_ub, A_eq, b_eq


def solve_subproblem(instance: Instance, y: np.ndarray) -> Dict:
    """Solve the transportation LP for fixed y; return cost and duals or a feasibility certificate."""
    cost, A_ub, b_ub, A_eq, b_eq = _subproblem_arrays(instance, y)
    res = linprog(
        c=cost,
        A_ub=A_ub,
        b_ub=b_ub,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0.0, None),
        method="highs",
    )

    if res.success:
        # mu_i: marginals of equality (demand) rows; nu_j: marginals of <= (capacity) rows.
        mu = np.asarray(res.eqlin.marginals, dtype=float)
        nu = np.asarray(res.ineqlin.marginals, dtype=float)
        return {"feasible": True, "obj": float(res.fun), "mu": mu, "nu": nu}

    # Infeasible: derive a feasibility cut by maximizing constraint violation.
    # Solve the Phase-I style dual ray problem implicitly via an artificial LP.
    return {"feasible": False, "obj": float("inf")}


def _feasibility_cut_dual(instance: Instance, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a dual extreme ray (mu, nu) certifying primal infeasibility for fixed y.

    We solve the bounded dual-ray LP:  max sum_i mu_i + sum_j (s_j y_j) nu_j
      s.t. mu_i + d_i nu_j <= 0  for all i,j ;  nu_j <= 0 ; -1 <= mu_i,nu_j <= 1 (bounding box).
    A positive objective yields a valid feasibility cut: sum_i mu_i + sum_j s_j nu_j y_j <= 0.
    """
    n_fac, n_cus = instance.n_facilities, instance.n_customers
    d, s = instance.demand, instance.capacity

    n_var = n_cus + n_fac  # [mu_0..mu_{m-1}, nu_0..nu_{n-1}]

    def mu_idx(i: int) -> int:
        return i

    def nu_idx(j: int) -> int:
        return n_cus + j

    # linprog minimizes, so negate the maximize objective.
    obj = np.zeros(n_var)
    for i in range(n_cus):
        obj[mu_idx(i)] = -1.0
    for j in range(n_fac):
        obj[nu_idx(j)] = -(s[j] * y[j])

    # Constraints mu_i + d_i nu_j <= 0.
    A_ub = np.zeros((n_cus * n_fac, n_var))
    b_ub = np.zeros(n_cus * n_fac)
    row = 0
    for i in range(n_cus):
        for j in range(n_fac):
            A_ub[row, mu_idx(i)] = 1.0
            A_ub[row, nu_idx(j)] = d[i]
            row += 1

    bounds = [(-1.0, 1.0)] * n_cus + [(-1.0, 0.0)] * n_fac  # nu <= 0
    res = linprog(c=obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if res.success:
        sol = res.x
        mu = sol[:n_cus]
        nu = sol[n_cus:]
        return mu, nu
    # Fallback (should not happen): zero ray.
    return np.zeros(n_cus), np.zeros(n_fac)


def benders(
    instance: Instance,
    max_iters: int = 60,
    tol: float = 1e-4,
    msg: bool = False,
) -> Dict:
    """Run Benders decomposition; return result dict and per-iteration (LB, UB) trajectory."""
    n_fac, n_cus = instance.n_facilities, instance.n_customers
    f, s, d = instance.fixed_cost, instance.capacity, instance.demand
    total_demand = float(d.sum())

    # Master problem: min sum_j f_j y_j + theta.
    master = pulp.LpProblem(f"Benders_master_{instance.name}", pulp.LpMinimize)
    y = {j: pulp.LpVariable(f"y_{j}", cat="Binary") for j in range(n_fac)}
    theta = pulp.LpVariable("theta", lowBound=0.0, cat="Continuous")
    master += pulp.lpSum(f[j] * y[j] for j in range(n_fac)) + theta

    # Total capacity of open facilities must cover total demand (valid global cut, speeds things up).
    master += pulp.lpSum(s[j] * y[j] for j in range(n_fac)) >= total_demand, "global_capacity"

    solver = pulp.PULP_CBC_CMD(msg=msg)

    lb_hist: List[float] = []
    ub_hist: List[float] = []
    iter_hist: List[int] = []

    best_ub = float("inf")
    best_y: np.ndarray | None = None
    lower_bound = -float("inf")

    start = time.perf_counter()

    for it in range(1, max_iters + 1):
        master.solve(solver)
        y_val = np.array([y[j].value() or 0.0 for j in range(n_fac)])
        y_bin = (y_val > 0.5).astype(float)
        fixed_open_cost = float((f * y_bin).sum())
        lower_bound = float(pulp.value(master.objective))

        sub = solve_subproblem(instance, y_bin)

        if sub["feasible"]:
            transport_cost = sub["obj"]
            ub_candidate = fixed_open_cost + transport_cost
            if ub_candidate < best_ub:
                best_ub = ub_candidate
                best_y = y_bin.copy()

            # Optimality cut: theta >= sum_i mu_i + sum_j s_j nu_j y_j.
            mu, nu = sub["mu"], sub["nu"]
            const = float(mu.sum())
            master += (
                theta >= const + pulp.lpSum(s[j] * nu[j] * y[j] for j in range(n_fac)),
                f"opt_cut_{it}",
            )
        else:
            # Feasibility cut: sum_i mu_i + sum_j s_j nu_j y_j <= 0.
            mu, nu = _feasibility_cut_dual(instance, y_bin)
            master += (
                float(mu.sum()) + pulp.lpSum(s[j] * nu[j] * y[j] for j in range(n_fac)) <= 0,
                f"feas_cut_{it}",
            )

        iter_hist.append(it)
        lb_hist.append(lower_bound)
        ub_hist.append(best_ub)

        gap = (best_ub - lower_bound) / max(abs(best_ub), 1e-9) if best_ub < float("inf") else float("inf")
        if gap <= tol:
            break

    runtime = time.perf_counter() - start
    open_facilities = [j for j in range(n_fac) if best_y is not None and best_y[j] > 0.5]

    return {
        "method": "Benders",
        "instance": instance.name,
        "objective": best_ub,
        "lower_bound": lower_bound,
        "gap": (best_ub - lower_bound) / max(abs(best_ub), 1e-9),
        "iterations": iter_hist[-1] if iter_hist else 0,
        "open_facilities": open_facilities,
        "n_open": len(open_facilities),
        "runtime_s": runtime,
        "trajectory": {"iter": iter_hist, "LB": lb_hist, "UB": ub_hist},
    }


def main(instance_name: str = "small") -> Dict:
    """Run Benders on one instance, save the convergence CSV/figure, and print a report."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    instance = load_instance(DATA_DIR / f"{instance_name}.json")
    result = benders(instance)

    traj = result["trajectory"]
    df = pd.DataFrame(traj)
    csv_path = OUT_DIR / f"benders_convergence_{instance_name}.csv"
    df.to_csv(csv_path, index=False)

    fig_path = OUT_DIR / f"benders_convergence_{instance_name}.png"
    plot_convergence(
        traj["iter"],
        traj["LB"],
        traj["UB"],
        title=f"Benders convergence — instance '{instance_name}'",
        out_path=fig_path,
    )

    print(f"=== Benders decomposition on instance '{instance_name}' ===")
    print(f"objective (UB)  : {result['objective']:.2f}")
    print(f"lower bound (LB): {result['lower_bound']:.2f}")
    print(f"final gap       : {result['gap'] * 100:.4f}%")
    print(f"iterations      : {result['iterations']}")
    print(f"open facilities : {result['open_facilities']} ({result['n_open']} of {instance.n_facilities})")
    print(f"runtime         : {result['runtime_s']:.3f} s")
    print(f"saved           : {csv_path.name}, {fig_path.name}")
    return result


if __name__ == "__main__":
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "small"
    main(name)
