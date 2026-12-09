"""Shared utilities for the CFLP project: Instance dataclass, data IO, plotting helpers."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")  # non-interactive backend for headless runs
import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Instance:
    """A Capacitated Facility Location Problem (CFLP) instance."""

    name: str
    n_facilities: int
    n_customers: int
    fixed_cost: np.ndarray  # shape (n_facilities,) opening cost f_j
    capacity: np.ndarray  # shape (n_facilities,) capacity s_j
    demand: np.ndarray  # shape (n_customers,) demand d_i
    transport_cost: np.ndarray  # shape (n_customers, n_facilities) c_ij
    facility_xy: np.ndarray  # shape (n_facilities, 2) coordinates
    customer_xy: np.ndarray  # shape (n_customers, 2) coordinates

    def total_demand(self) -> float:
        """Return the total customer demand."""
        return float(self.demand.sum())

    def total_capacity(self) -> float:
        """Return the total facility capacity."""
        return float(self.capacity.sum())


def to_serializable(instance: Instance) -> Dict:
    """Convert an Instance into a JSON-serializable dict (numpy arrays to lists)."""
    raw = asdict(instance)
    for key, value in raw.items():
        if isinstance(value, np.ndarray):
            raw[key] = value.tolist()
    return raw


def save_instance(instance: Instance, data_dir: Path) -> Path:
    """Save an Instance to data/<name>.json and return the path."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"{instance.name}.json"
    with path.open("w", encoding="utf-8") as fh:
        json.dump(to_serializable(instance), fh, indent=2)
    return path


def load_instance(path: Path) -> Instance:
    """Load an Instance from a JSON file written by save_instance."""
    with Path(path).open("r", encoding="utf-8") as fh:
        raw = json.load(fh)
    array_keys = [
        "fixed_cost",
        "capacity",
        "demand",
        "transport_cost",
        "facility_xy",
        "customer_xy",
    ]
    for key in array_keys:
        raw[key] = np.asarray(raw[key], dtype=float)
    return Instance(**raw)


def list_instances(data_dir: Path) -> List[Path]:
    """Return sorted JSON instance paths in data_dir."""
    return sorted(Path(data_dir).glob("*.json"))


def plot_convergence(
    iters: List[int],
    lower: List[float],
    upper: List[float],
    title: str,
    out_path: Path,
    lb_label: str = "Lower bound (LB)",
    ub_label: str = "Upper bound (UB)",
) -> Path:
    """Plot LB/UB trajectories against iteration and save the figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(iters, lower, marker="o", markersize=3, label=lb_label, color="#1f77b4")
    ax.plot(iters, upper, marker="s", markersize=3, label=ub_label, color="#d62728")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective value (total cost)")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
