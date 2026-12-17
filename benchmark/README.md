# HHCRSP benchmark: QMEA-SK vs competitors

Code for the manuscript in `../manuscript`. Everything runs from this folder with Python 3.13
(numpy, pandas, openpyxl, scipy, matplotlib).

| File | Purpose |
|---|---|
| `hhcbench/instances.py` | Instance loading (thesis Excel + CPLEX workbooks), generator for G100–G200 and tuning instances, independent MIP validator |
| `hhcbench/core.py` | Shared encoding, exact evaluation with FE counter and non-dominated recorder, repair, H1/H2, crossover, mutations M1–M7, Ma et al.'s KLS1–4, proposed SK-LS |
| `hhcbench/algorithms.py` | NSGA-II, MOEA/D, SPEA2, MO-ALNS, QMEA-K, QMEA-SK and its ablations |
| `hhcbench/instances_md.py`, `hhcbench/mdcore.py`, `hhcbench/glasgow.py` | Multi-day instances, evaluation and operators; real-data instances GLA-20/GLA-40 |
| `exact_front.py` | Exact Pareto fronts of S10/S15/S20 (route DP + meet-in-the-middle; enumeration and set partitioning as cross-checks) |
| `exact_front_md.py` | Exact Pareto fronts of D-S8/D-S10 (epsilon-constraint set partitioning, HiGHS) |
| `compact_mip.py` | The compact single-day and multi-day models solved directly with HiGHS (fronts of the small instances, extreme points of M40–L80) |
| `run_experiments.py` | Parallel, resumable experiment runner (one JSON per run in `results/raw`) |
| `analyze.py` | HV ratio, IGD+, statistics, LaTeX tables and figures for the manuscript |
| `control_experiments.py`, `analyze_control.py`, `sequential_value.py` | Control experiments: fair baselines, ablations, 300·|I| budget, equal CPU time, day-by-day planning (`results/control`) |
| `e1_experiments.py` | The benchmark repeated with the binding skill bound E = 1 (`results/e1`) |
| `tune_report.py` | Summary of the tuning runs (`results/tuning`) |

## Reproduce

```bash
python exact_front.py S10 S15 S20
python exact_front_md.py D-S8 D-S10
python run_experiments.py --set all --runs 20
python analyze.py
python control_experiments.py
python e1_experiments.py
python compact_mip.py S10 S10-E1 S15 S15-E1 S20 S20-E1
python compact_mip.py D-S8 D-S8-E1 D-S10 D-S10-E1
python compact_mip.py M40 M60 L80 --extremes --time-limit 1800
python compact_mip.py --table
```

Tuning (separate instances T60, T120, never used in the reported comparison):

```bash
HHC_RAW_DIR=results/tuning python run_experiments.py --instances T60 T120 --runs 6 --algos QMEA-SK "QMEA-SK(sigma)" QMEA-K NSGA-II
python tune_report.py
```

## Fairness rules

* Same encoding, evaluation, initial heuristics (H1, H2, random) and FE budget (1200·|I|) for every algorithm;
  every complete evaluation of a solution counts, including the local searches of QMOEA and QMEA-K and every
  solution produced by SK-LS (one FE per applied move). Candidate SK-LS moves are assessed without a counted
  evaluation (closed-form deltas in the single-day model, uncounted re-evaluation in the multi-day model); the
  control experiments therefore also compare the algorithms at equal CPU time.
* Population-based baselines use the same route-preserving crossover and Ma et al.'s mutations M1–M4.
* The reported front of a run is every feasible non-dominated solution evaluated during the run.
* Every reported solution is re-checked by `instances.validate`, which re-implements the MIP constraints independently.

## Data notes

* `S10`, `S15`, `S20` use exactly the data read by the CPLEX models (`../data/data_cplex.xlsx`). The Python
  workbooks `../data/data_python1_*.xlsx` have different skill requirements for several patients.
* Two thesis CPLEX points for S10 (587.68 at satisfaction 6.0 and 742.38 at 7.0) are not reproducible: exhaustive
  enumeration gives 609.92 and 764.61, and all other 21 CPLEX points (data 1 and data 2) are reproduced exactly.
* In the original `L80` data two ordinary patients (65, 66) have time windows that close before they open; the loader
  sets L_i = e_i + 87 (the median window width of the other patients, rounded up).
* Instances with the suffix `-E1` (e.g. `S20-E1`, `D-M40-E1`) are the same instances with E = 1.
