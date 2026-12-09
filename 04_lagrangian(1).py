"""Lagrangian relaxation + subgradient method for the CFLP.

We relax the demand-satisfaction constraints  sum_j x_ij = 1  into the objective with
multipliers lambda_i (free sign). The relaxed problem then decomposes per facility:

    L(lambda) = sum_i lambda_i
              + min_{y,x>=0, x_ij<=y_j, sum_i d_i x_ij <= s_j y_j}
                   sum_j [ f_j y_j + sum_i (c_ij d_i - lambda_i) x_ij ]

For each facility j independently we decide whether to open it. If open, we fill its
capacity greedily with the customers whose reduced cost (c_ij d_i - lambda_i) is most
negative (a small continuous knapsack), as long as that lowers the cost below 0 vs. f_j.
The minimum over (closed, open) gives the facility's contribution. Summing gives a valid
lower bound L(lambda). We also build a feasible solution each iteration (open the chosen
facilities, then solve the assignment LP) to get an upper bound, and update lambda by a
subgradient step.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from utils import Instance, load_instance, plot_convergence

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "outputs"


def _facility_subproblem(
    j: int, instance: Instance, lam: np.ndarray
) -> Tuple[float, np.ndarray, float]:
    """Solve the per-facility relaxed subproblem; return (cost, x_column, open_flag)."""
    n_cus = instance.n_customers
    d = instance.demand
    s_j = instance.capacity[j]
    f_j = instance.fixed_cost[j]
    reduced = instance.transport_cost[:, j] * d - lam  # reduced cost coefficient per customer

    # Closed facility: x_.j = 0, cost contribution 0.
    closed_cost = 0.0

    # Open facility: pick customers with negative reduced cost, greedily by best ratio
    # of (negative reduced cost per unit demand), respecting the capacity s_j.
    negative = np.where(reduced < 0)[0]
    x_col = np.zeros(n_cus)
    open_cost = f_j
    if negative.size > 0:
        # Sort by reduced-cost density (most negative per unit demand first).
        density = reduced[negative] / d[negative]
        order = negative[np.argsort(density)]
        remaining = s_j
        for i in order:
            if remaining <= 0:
                break
            # Fraction of customer i we can take (x_ij <= 1, demand d_i, capacity remaining).
            take_demand = min(d[i], remaining)
            frac = take_demand / d[i]
            open_cost += reduced[i] * frac
            x_col[i] = frac
            remaining -= take_demand

    if open_cost <= closed_cost:
        return open_cost, x_col, 1.0
    return closed_cost, np.zeros(n_cus), 0.0


def lagrangian_lower_bound(instance: Instance, lam: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate L(lambda): solve all facility subproblems, return (bound, y_relaxed, x_relaxed)."""
    n_fac, n_cus = instance.n_facilities, instance.n_customers
    bound = float(lam.sum())
    y_relaxed = np.zeros(n_fac)
    x_relaxed = np.zeros((n_cus, n_fac))
    for j in range(n_fac):
        cost_j, x_col, open_flag = _facility_subproblem(j, instance, lam)
        bound += cost_j
        y_relaxed[j] = open_flag
        x_relaxed[:, j] = x_col
    return bound, y_relaxed, x_relaxed


def _assignment_lp_cost(instance: Instance, open_mask: np.ndarray) -> float:
    """Given a set of open facilities, solve the transportation LP; return total cost or inf."""
    n_fac, n_cus = instance.n_facilities, instance.n_customers
    d, s, c = instance.demand, instance.capacity, instance.transport_cost
    open_idx = np.where(open_mask > 0.5)[0]
    if open_idx.size == 0:
        return float("inf")

    n_var = n_cus * open_idx.size

    def idx(i: int, k: int) -> int:
        return i * open_idx.size + k

    cost = np.empty(n_var)
    for i in range(n_cus):
        for k, j in enumerate(open_idx):
            cost[idx(i, k)] = c[i, j] * d[i]

    A_eq = np.zeros((n_cus, n_var))
    b_eq = np.ones(n_cus)
    for i in range(n_cus):
        for k in range(open_idx.size):
            A_eq[i, idx(i, k)] = 1.0

    A_ub = np.zeros((open_idx.size, n_var))
    b_ub = s[open_idx]
    for k in range(open_idx.size):
        for i in range(n_cus):
            A_ub[k, idx(i, k)] = d[i]

    res = linprog(c=cost, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not res.success:
        return float("inf")
    fixed = float(instance.fixed_cost[open_idx].sum())
    return fixed + float(res.fun)


def _feasible_heuristic(instance: Instance, y_relaxed: np.ndarray) -> float:
    """Build a feasible upper bound: open relaxed facilities, add capacity until feasible."""
    s, d = instance.capacity, instance.demand
    total_demand = float(d.sum())
    open_mask = y_relaxed.copy()

    # Ensure enough capacity: greedily open the largest-capacity closed facilities.
    while float((s * open_mask).sum()) < total_demand:
        closed = np.where(open_mask < 0.5)[0]
        if closed.size == 0:
            break
        pick = closed[np.argmax(s[closed])]
        open_mask[pick] = 1.0

    if open_mask.sum() == 0:  # degenerate: open the single largest facility
        open_mask[np.argmax(s)] = 1.0

    return _assignment_lp_cost(instance, open_mask)


def lagrangian(
    instance: Instance,
    max_iters: int = 120,
    step0: float = 2.0,
    tol: float = 1e-4,
) -> Dict:
    """Run Lagrangian relaxation with subgradient updates; return result + bound trajectory."""
    n_cus = instance.n_customers
    lam = np.zeros(n_cus)  # multipliers on demand equalities

    best_lb = -float("inf")
    best_ub = float("inf")
    best_open: List[int] = []

    iter_hist: List[int] = []
    lb_hist: List[float] = []
    ub_hist: List[float] = []

    step = step0
    no_improve = 0
    start = time.perf_counter()

    for it in range(1, max_iters + 1):
        lb, y_relaxed, x_relaxed = lagrangian_lower_bound(instance, lam)
        best_lb = max(best_lb, lb)

        ub = _feasible_heuristic(instance, y_relaxed)
        if ub < best_ub:
            best_ub = ub
            best_open = [int(j) for j in np.where(y_relaxed > 0.5)[0]]
            no_improve = 0
        else:
            no_improve += 1

        iter_hist.append(it)
        lb_hist.append(best_lb)
        ub_hist.append(best_ub)

        # Subgradient of relaxed demand constraints: g_i = 1 - sum_j x_ij.
        g = 1.0 - x_relaxed.sum(axis=1)
        gnorm2 = float((g ** 2).sum())
        if gnorm2 < 1e-12:
            break  # subgradient is zero -> relaxed solution satisfies demand exactly

        gap = (best_ub - best_lb) / max(abs(best_ub), 1e-9) if best_ub < float("inf") else float("inf")
        if gap <= tol:
            break

        # Polyak-style step using the current UB-LB gap as target.
        target = best_ub if best_ub < float("inf") else lb + abs(lb) * 0.1 + 1.0
        t = step * (target - lb) / gnorm2
        lam = lam + t * g

        # Halve the step size after a streak of non-improving iterations.
        if no_improve >= 8:
            step *= 0.5
            no_improve = 0
            if step < 1e-3:
                break

    runtime = time.perf_counter() - start

    return {
        "method": "Lagrangian",
        "instance": instance.name,
        "objective": best_ub,
        "lower_bound": best_lb,
        "gap": (best_ub - best_lb) / max(abs(best_ub), 1e-9),
        "iterations": iter_hist[-1] if iter_hist else 0,
        "open_facilities": best_open,
        "n_open": len(best_open),
        "runtime_s": runtime,
        "trajectory": {"iter": iter_hist, "LB": lb_hist, "UB": ub_hist},
    }


def main(instance_name: str = "small") -> Dict:
    """Run Lagrangian relaxation on one instance, save trajectory CSV/figure, print report."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    instance = load_instance(DATA_DIR / f"{instance_name}.json")
    result = lagrangian(instance)

    traj = result["trajectory"]
    df = pd.DataFrame(traj)
    csv_path = OUT_DIR / f"lagrangian_convergence_{instance_name}.csv"
    df.to_csv(csv_path, index=False)

    fig_path = OUT_DIR / f"lagrangian_convergence_{instance_name}.png"
    plot_convergence(
        traj["iter"],
        traj["LB"],
        traj["UB"],
        title=f"Lagrangian relaxation convergence — instance '{instance_name}'",
        out_path=fig_path,
        lb_label="Lagrangian lower bound (best)",
        ub_label="Feasible upper bound (best)",
    )

    print(f"=== Lagrangian relaxation on instance '{instance_name}' ===")
    print(f"upper bound (UB): {result['objective']:.2f}")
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
