# Large-Scale Capacitated Facility Location: MILP vs. Benders vs. Lagrangian

A self-contained, runnable Python project that solves the **Capacitated Facility Location
Problem (CFLP)** three different ways and compares them on synthetic instances of growing
size. It is a compact showcase of large-scale optimization practice: MILP modeling, two
classical decomposition algorithms (Benders and Lagrangian relaxation), convergence/bound
analysis, and scaling behavior — using **only open-source solvers** (CBC via PuLP, HiGHS
via SciPy). No commercial license (Gurobi/CPLEX) is required.

---

## 1. Motivation

Facility location underpins supply-chain network design, warehouse/data-center placement,
emergency-service siting, and telecom infrastructure planning. The capacitated version is
NP-hard, and real instances are large (thousands of customers and candidate sites). A
monolithic MILP becomes intractable, so practitioners turn to **decomposition**: split the
hard combinatorial "which facilities to open" decision from the easy "how to serve demand"
LP, and iterate. This project implements and contrasts the two canonical approaches —
**Benders decomposition** (cutting-plane, dual-based) and **Lagrangian relaxation**
(price-based, subgradient) — against a direct MILP ground truth.

---

## 2. Problem formulation

Sets and data:

- Facilities `j = 1..n` with opening cost `f_j` and capacity `s_j`.
- Customers `i = 1..m` with demand `d_i`.
- Transport cost `c_ij` = (unit cost) x Euclidean distance between customer `i` and facility `j`.

Decision variables:

- `y_j in {0,1}` : 1 if facility `j` is opened.
- `x_ij in [0,1]`: fraction of customer `i`'s demand served by facility `j`
  (transportation / splittable formulation, so the assignment block is an LP).

**MILP:**

```
minimize    sum_j f_j y_j  +  sum_i sum_j c_ij d_i x_ij

subject to  sum_j x_ij = 1                  for all customers i      (demand fully served)
            sum_i d_i x_ij <= s_j y_j       for all facilities j     (capacity, link to open)
            x_ij <= y_j                     for all i, j             (linking)
            y_j in {0,1},  0 <= x_ij <= 1
```

The objective is opening cost plus transport cost. Demand equalities force every customer
to be fully served; capacity constraints both limit a facility's load and (via `y_j`) shut
off closed facilities; the linking constraints tighten the LP relaxation.

---

## 3. The three methods

### 3.1 Direct MILP (`02_solve_milp.py`)
Builds the full model in **PuLP** and solves it with the bundled **CBC** branch-and-bound
solver. This is the ground-truth optimum on instances where it is tractable.

### 3.2 Benders decomposition (`03_benders.py`)
Splits the problem into:

- **Master MILP** over `y` plus an auxiliary variable `theta` under-estimating transport cost:
  `min sum_j f_j y_j + theta`, augmented by a valid global capacity cut
  `sum_j s_j y_j >= sum_i d_i`.
- **LP subproblem**: for fixed `y`, the transportation LP gives the true transport cost and,
  through its **dual** `(mu_i, nu_j)`, an **optimality cut**
  `theta >= sum_i mu_i + sum_j s_j nu_j y_j`. If the open capacity cannot serve demand the
  primal is infeasible and a **feasibility cut** `sum_i mu_i + sum_j s_j nu_j y_j <= 0` is
  added from a dual extreme ray.

The master's objective is a global **lower bound (LB)**; each feasible `y` with its LP cost
gives an **upper bound (UB)**. We iterate until `UB - LB` closes. The subproblem is solved
with **SciPy `linprog` (HiGHS)** for reliable dual marginals. Trajectory saved to
`outputs/benders_convergence_*.csv`.

### 3.3 Lagrangian relaxation (`04_lagrangian.py`)
Relaxes the demand equalities `sum_j x_ij = 1` into the objective with multipliers
`lambda_i`. The relaxed problem **decomposes per facility** into an independent
open/close + small continuous-knapsack decision, which is cheap to evaluate. For any
`lambda`, `L(lambda)` is a valid **lower bound**. Multipliers are updated by the
**subgradient method** with a Polyak step using the current UB-LB gap. Each iteration also
constructs a **feasible upper bound** (open the relaxed facilities, repair capacity if
needed, solve the assignment LP). Trajectory saved to
`outputs/lagrangian_convergence_*.csv`.

---

## 4. How decomposition helps at scale

The monolithic MILP has `n + m*n` variables and `O(m*n)` linking constraints; branch-and-
bound on it explodes as `m, n` grow. Decomposition exploits structure:

- **Benders** keeps only the `n` hard binary variables in the master and pushes the
  `m*n` continuous variables into an LP that is solved very fast; cuts gradually
  communicate the transport cost back. The master stays small.
- **Lagrangian** breaks the coupled problem into `n` tiny per-facility subproblems solved
  in closed form, trading exactness for speed and a bound. It is the workhorse inside many
  large-scale heuristics and column-generation schemes.

Both turn one huge problem into many small ones plus a coordinating loop — the central idea
of large-scale optimization.

---

## 5. Results

Running `05_compare.py` produces, in `outputs/`:

- `comparison.csv` — objective, gap-to-MILP-optimum (%), and runtime for each method/size.
- `benders_convergence_<size>.png` — Benders UB/LB curves closing to the optimum.
- `lagrangian_convergence_<size>.png` — Lagrangian lower bound rising toward a feasible UB.
- `runtime_scaling.png` — runtime vs. instance size for all three methods.
- `optimality_gap.png` — grouped bar chart of each method's gap to the MILP optimum.

Typical observations: Benders converges to the exact optimum (gap -> 0); the direct MILP
matches it on small/medium sizes but scales worse; Lagrangian returns a tight bound and a
near-optimal feasible solution quickly, illustrating the accuracy/speed trade-off.

---

## 6. Quickstart

```bash
# 1. Install dependencies (open-source only; CBC ships with PuLP, HiGHS with SciPy)
pip install -r requirements.txt

# 2. Run the pipeline in order
python 01_generate_data.py        # creates data/{small,medium,large}.json
python 02_solve_milp.py small     # direct MILP on the small instance
python 03_benders.py small        # Benders decomposition + convergence CSV/figure
python 04_lagrangian.py small     # Lagrangian relaxation + bound trajectory
python 05_compare.py              # runs all methods on small+medium; tables + figures
```

Each numbered script accepts an instance name (`small`, `medium`, `large`) as an argument,
e.g. `python 03_benders.py medium`. `05_compare.py` accepts a space-separated list, e.g.
`python 05_compare.py small medium large`.

### Configuration
- Instance sizes live in `SIZES` at the top of `01_generate_data.py` — edit or add sizes.
- The random seed is fixed (`SEED = 42`) for full reproducibility.
- Decomposition tolerances and iteration caps are arguments to `benders(...)` and
  `lagrangian(...)`.

---

## 7. File layout

```
project-2-large-scale-opt/
├── 01_generate_data.py   # synthetic CFLP instance generator
├── 02_solve_milp.py      # direct MILP via PuLP + CBC
├── 03_benders.py         # Benders decomposition (master MILP + LP subproblem duals)
├── 04_lagrangian.py      # Lagrangian relaxation + subgradient method
├── 05_compare.py         # run all methods, comparison table + figures
├── utils.py              # Instance dataclass, data IO, plotting helpers
├── data/                 # generated instances (created by 01)
├── outputs/              # figures + CSV results (created by 03/04/05)
├── requirements.txt
└── README.md
```
