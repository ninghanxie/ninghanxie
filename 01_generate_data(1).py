"""Generate synthetic Capacitated Facility Location (CFLP) instances of varying size."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from utils import Instance, save_instance

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"

SEED = 42

# Instance sizes: name -> (n_facilities, n_customers). Edit / extend freely.
SIZES: Dict[str, Tuple[int, int]] = {
    "small": (10, 30),
    "medium": (20, 80),
    "large": (40, 200),
}

# Economic / geometric parameters.
GRID = 100.0  # coordinates drawn from [0, GRID]^2
UNIT_TRANSPORT_COST = 1.0  # transport cost = unit_cost * euclidean distance
FIXED_COST_RANGE = (1000.0, 3000.0)  # facility opening cost f_j
DEMAND_RANGE = (10.0, 50.0)  # customer demand d_i
# Capacity is sized so that total capacity comfortably exceeds total demand
# (so the problem is feasible) but no single facility can serve everyone.
CAPACITY_SLACK = 1.6  # total_capacity ~= CAPACITY_SLACK * total_demand


def generate_instance(name: str, n_facilities: int, n_customers: int, rng: np.random.Generator) -> Instance:
    """Build one synthetic CFLP instance with random coordinates, costs, demand, capacity."""
    facility_xy = rng.uniform(0.0, GRID, size=(n_facilities, 2))
    customer_xy = rng.uniform(0.0, GRID, size=(n_customers, 2))

    # Euclidean transport cost matrix c_ij (customers x facilities).
    diff = customer_xy[:, None, :] - facility_xy[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    transport_cost = UNIT_TRANSPORT_COST * dist

    fixed_cost = rng.uniform(*FIXED_COST_RANGE, size=n_facilities)
    demand = rng.uniform(*DEMAND_RANGE, size=n_customers)

    total_demand = float(demand.sum())
    # Distribute total capacity across facilities with random shares.
    shares = rng.uniform(0.5, 1.5, size=n_facilities)
    shares = shares / shares.sum()
    capacity = CAPACITY_SLACK * total_demand * shares

    return Instance(
        name=name,
        n_facilities=n_facilities,
        n_customers=n_customers,
        fixed_cost=fixed_cost,
        capacity=capacity,
        demand=demand,
        transport_cost=transport_cost,
        facility_xy=facility_xy,
        customer_xy=customer_xy,
    )


def main() -> None:
    """Generate all configured instances, save them to data/, and print a summary."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    # One seeded generator, advanced sequentially -> deterministic across sizes.
    rng = np.random.default_rng(SEED)

    print(f"Generating CFLP instances (seed={SEED}) into {DATA_DIR}\n")
    header = f"{'name':<10}{'facilities':>12}{'customers':>11}{'tot_demand':>13}{'tot_capacity':>14}{'cap/dem':>9}"
    print(header)
    print("-" * len(header))

    for name, (n_fac, n_cus) in SIZES.items():
        inst = generate_instance(name, n_fac, n_cus, rng)
        save_instance(inst, DATA_DIR)
        td, tc = inst.total_demand(), inst.total_capacity()
        print(f"{name:<10}{n_fac:>12}{n_cus:>11}{td:>13.1f}{tc:>14.1f}{tc / td:>9.2f}")

    print(f"\nSaved {len(SIZES)} instances as JSON in {DATA_DIR}")


if __name__ == "__main__":
    main()
