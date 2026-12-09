"""Solve the CFLP directly as a MILP using PuLP with the bundled CBC solver."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pulp

from utils import Instance, load_instance

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"


def build_milp(instance: Instance) -> tuple:
    """Build the CFLP MILP (transportation formulation) and return (problem, y_vars, x_vars)."""
    n_fac, n_cus = instance.n_facilities, instance.n_customers
    f, s, d, c = (
        instance.fixed_cost,
        instance.capacity,
        instance.demand,
        instance.transport_cost,
    )

    prob = pulp.LpProblem(f"CFLP_{instance.name}", pulp.LpMinimize)

    # y_j = 1 if facility j is open.
    y = {j: pulp.LpVariable(f"y_{j}", cat="Binary") for j in range(n_fac)}
    # x_ij = fraction of customer i's demand served by facility j (continuous in [0, 1]).
    x = {
        (i, j): pulp.LpVariable(f"x_{i}_{j}", lowBound=0.0, upBound=1.0, cat="Continuous")
        for i in range(n_cus)
        for j in range(n_fac)
    }

    # Objective: opening cost + transport cost (c_ij * d_i * x_ij).
    prob += (
        pulp.lpSum(f[j] * y[j] for j in range(n_fac))
        + pulp.lpSum(c[i, j] * d[i] * x[(i, j)] for i in range(n_cus) for j in range(n_fac))
    )

    # Each customer's demand must be fully served.
    for i in range(n_cus):
        prob += pulp.lpSum(x[(i, j)] for j in range(n_fac)) == 1.0, f"demand_{i}"

    # Capacity: total demand routed to j cannot exceed its capacity (only if open).
    for j in range(n_fac):
        prob += (
            pulp.lpSum(d[i] * x[(i, j)] for i in range(n_cus)) <= s[j] * y[j],
            f"capacity_{j}",
        )

    # Linking: a customer can only be served by an open facility.
    for i in range(n_cus):
        for j in range(n_fac):
            prob += x[(i, j)] <= y[j], f"link_{i}_{j}"

    return prob, y, x


def solve_milp(instance: Instance, msg: bool = False, time_limit: float | None = None) -> Dict:
    """Solve the CFLP MILP with CBC and return a result dict (objective, open facilities, runtime)."""
    prob, y, _ = build_milp(instance)
    solver = pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit)

    start = time.perf_counter()
    prob.solve(solver)
    runtime = time.perf_counter() - start

    status = pulp.LpStatus[prob.status]
    objective = pulp.value(prob.objective)
    open_facilities: List[int] = [j for j in range(instance.n_facilities) if (y[j].value() or 0) > 0.5]

    return {
        "method": "MILP",
        "instance": instance.name,
        "status": status,
        "objective": float(objective) if objective is not None else float("nan"),
        "open_facilities": open_facilities,
        "n_open": len(open_facilities),
        "runtime_s": runtime,
    }


def main(instance_name: str = "small") -> Dict:
    """Solve one instance by name and print a report."""
    path = DATA_DIR / f"{instance_name}.json"
    instance = load_instance(path)
    result = solve_milp(instance)

    print(f"=== Direct MILP (PuLP + CBC) on instance '{instance_name}' ===")
    print(f"status          : {result['status']}")
    print(f"objective       : {result['objective']:.2f}")
    print(f"open facilities : {result['open_facilities']} ({result['n_open']} of {instance.n_facilities})")
    print(f"runtime         : {result['runtime_s']:.3f} s")
    return result


if __name__ == "__main__":
    import sys

    name = sys.argv[1] if len(sys.argv) > 1 else "small"
    main(name)
