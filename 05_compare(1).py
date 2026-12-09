"""Run MILP, Benders, and Lagrangian across instance sizes and produce comparison artifacts.

Outputs (in outputs/):
  - comparison.csv               : objective, gap-to-optimal, runtime per method/size
  - benders_convergence_*.png    : Benders UB/LB convergence curves
  - lagrangian_convergence_*.png : Lagrangian bound convergence curves
  - runtime_scaling.png          : runtime vs instance size (per method)
  - optimality_gap.png           : optimality-gap bar chart (per method/size)
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import Instance, load_instance, plot_convergence

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
OUT_DIR = HERE / "outputs"


def _load_module(filename: str, alias: str):
    """Import a numbered sibling script (e.g. '02_solve_milp.py') as a module."""
    spec = importlib.util.spec_from_file_location(alias, HERE / filename)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


milp_mod = _load_module("02_solve_milp.py", "milp_mod")
benders_mod = _load_module("03_benders.py", "benders_mod")
lagr_mod = _load_module("04_lagrangian.py", "lagr_mod")


def run_all(instance_names: List[str]) -> pd.DataFrame:
    """Run all three methods on each named instance; return a tidy results DataFrame."""
    rows: List[Dict] = []
    convergence: Dict[str, Dict] = {}

    for name in instance_names:
        instance = load_instance(DATA_DIR / f"{name}.json")
        print(f"\n----- Instance '{name}' ({instance.n_facilities} fac x {instance.n_customers} cust) -----")

        milp_res = milp_mod.solve_milp(instance)
        print(f"  MILP       obj={milp_res['objective']:.2f}  t={milp_res['runtime_s']:.2f}s")
        optimal = milp_res["objective"]

        bend_res = benders_mod.benders(instance)
        print(f"  Benders    obj={bend_res['objective']:.2f}  t={bend_res['runtime_s']:.2f}s  iters={bend_res['iterations']}")

        lagr_res = lagr_mod.lagrangian(instance)
        print(f"  Lagrangian ub={lagr_res['objective']:.2f}  lb={lagr_res['lower_bound']:.2f}  t={lagr_res['runtime_s']:.2f}s")

        convergence[name] = {"benders": bend_res["trajectory"], "lagrangian": lagr_res["trajectory"]}

        for res in (milp_res, bend_res, lagr_res):
            obj = res["objective"]
            gap = abs(obj - optimal) / max(abs(optimal), 1e-9) if np.isfinite(obj) else float("nan")
            rows.append(
                {
                    "instance": name,
                    "n_facilities": instance.n_facilities,
                    "n_customers": instance.n_customers,
                    "method": res["method"],
                    "objective": obj,
                    "gap_to_optimal_%": 100.0 * gap,
                    "runtime_s": res["runtime_s"],
                    "n_open": res["n_open"],
                }
            )

    df = pd.DataFrame(rows)
    _save_convergence_figures(convergence)
    return df


def _save_convergence_figures(convergence: Dict[str, Dict]) -> None:
    """Save Benders and Lagrangian convergence figures + CSVs for each instance."""
    for name, traj in convergence.items():
        b = traj["benders"]
        pd.DataFrame(b).to_csv(OUT_DIR / f"benders_convergence_{name}.csv", index=False)
        plot_convergence(
            b["iter"], b["LB"], b["UB"],
            title=f"Benders convergence — '{name}'",
            out_path=OUT_DIR / f"benders_convergence_{name}.png",
        )
        l = traj["lagrangian"]
        pd.DataFrame(l).to_csv(OUT_DIR / f"lagrangian_convergence_{name}.csv", index=False)
        plot_convergence(
            l["iter"], l["LB"], l["UB"],
            title=f"Lagrangian convergence — '{name}'",
            out_path=OUT_DIR / f"lagrangian_convergence_{name}.png",
            lb_label="Lagrangian lower bound (best)",
            ub_label="Feasible upper bound (best)",
        )


def plot_runtime_scaling(df: pd.DataFrame, out_path: Path) -> None:
    """Plot runtime versus instance size (n_facilities x n_customers) per method."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    df = df.copy()
    df["size"] = df["n_facilities"] * df["n_customers"]
    for method, sub in df.groupby("method"):
        sub = sub.sort_values("size")
        ax.plot(sub["size"], sub["runtime_s"], marker="o", label=method)
    ax.set_xlabel("Instance size  (n_facilities x n_customers)")
    ax.set_ylabel("Runtime (s)")
    ax.set_title("Runtime scaling vs. instance size")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_optimality_gap(df: pd.DataFrame, out_path: Path) -> None:
    """Plot a grouped bar chart of optimality gap (%) per method and instance."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    instances = sorted(df["instance"].unique(), key=lambda n: df[df["instance"] == n]["n_customers"].iloc[0])
    methods = ["MILP", "Benders", "Lagrangian"]
    x = np.arange(len(instances))
    width = 0.25

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, method in enumerate(methods):
        gaps = []
        for inst in instances:
            sel = df[(df["instance"] == inst) & (df["method"] == method)]
            gaps.append(sel["gap_to_optimal_%"].iloc[0] if not sel.empty else 0.0)
        ax.bar(x + (k - 1) * width, gaps, width, label=method)

    ax.set_xlabel("Instance")
    ax.set_ylabel("Gap to MILP optimum (%)")
    ax.set_title("Optimality gap by method and instance")
    ax.set_xticks(x)
    ax.set_xticklabels(instances)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(instance_names: List[str] | None = None) -> pd.DataFrame:
    """Run the full comparison, save the table and figures, and print the results table."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if instance_names is None:
        instance_names = ["small", "medium"]  # default kept modest for a few-minute run

    df = run_all(instance_names)

    csv_path = OUT_DIR / "comparison.csv"
    df.to_csv(csv_path, index=False)

    plot_runtime_scaling(df, OUT_DIR / "runtime_scaling.png")
    plot_optimality_gap(df, OUT_DIR / "optimality_gap.png")

    print("\n================ Comparison table ================")
    with pd.option_context("display.float_format", lambda v: f"{v:.3f}", "display.width", 120):
        print(df.to_string(index=False))
    print(f"\nSaved: {csv_path.name}, runtime_scaling.png, optimality_gap.png, "
          f"and per-instance convergence figures in {OUT_DIR}")
    return df


if __name__ == "__main__":
    import sys

    names = sys.argv[1:] if len(sys.argv) > 1 else None
    main(names)
