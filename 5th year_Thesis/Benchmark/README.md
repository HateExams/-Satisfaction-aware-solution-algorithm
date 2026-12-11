# HHCRSP benchmark: QMEA-SK vs competitors

Code for the manuscript in `../Manuscript`. Everything runs from this folder with Python 3.13
(numpy, pandas, openpyxl, scipy, matplotlib).

| File | Purpose |
|---|---|
| `hhcbench/instances.py` | Instance loading (thesis Excel + CPLEX workbooks), generator for G100–G200 and tuning instances, independent MIP validator |
| `hhcbench/core.py` | Shared encoding, exact evaluation with FE counter and non-dominated recorder, repair, H1/H2, crossover, mutations M1–M7, Ma et al.'s KLS1–4, proposed SK-LS |
| `hhcbench/algorithms.py` | NSGA-II, MOEA/D, SPEA2, MO-ALNS, QMEA-K, QMEA-SK and its ablations |
| `exact_front.py` | Exact Pareto fronts of S10/S15 by exhaustive enumeration (cross-checks CPLEX) |
| `run_experiments.py` | Parallel, resumable experiment runner (one JSON per run in `results/raw`) |
| `analyze.py` | HV ratio, IGD+, statistics, LaTeX tables and figures for the manuscript |
| `tune_report.py` | Summary of the tuning runs (`results/tuning`) |

## Reproduce

```bash
python exact_front.py S10 S15
python run_experiments.py --set all --runs 20
python analyze.py
```

Tuning (separate instances T60, T120, never used in the reported comparison):

```bash
HHC_RAW_DIR=results/tuning python run_experiments.py --instances T60 T120 --runs 6 --algos QMEA-SK "QMEA-SK(sigma)" QMEA-K NSGA-II
python tune_report.py
```

## Fairness rules

* Same encoding, evaluation, initial heuristics (H1, H2, random) and FE budget (1200·|I|) for every algorithm;
  every call of the evaluation counts, including local-search moves (one FE per applied move).
* Population-based baselines use the same route-preserving crossover and Ma et al.'s mutations M1–M4.
* The reported front of a run is every feasible non-dominated solution evaluated during the run.
* Every reported solution is re-checked by `instances.validate`, which re-implements the MIP constraints independently.

## Data notes

* `S10`, `S15`, `S20` use exactly the data read by the CPLEX models (`Data/data_cplex.xlsx`). The Python
  workbooks `Data/data_python1_*.xlsx` have different skill requirements for several patients.
* Two thesis CPLEX points for S10 (587.68 at satisfaction 6.0 and 742.38 at 7.0) are not reproducible: exhaustive
  enumeration gives 609.92 and 764.61, and all other 21 CPLEX points (data 1 and data 2) are reproduced exactly.
* `L80` contains two ordinary patients (65, 66) whose time windows close before they open; they are always outsourced.
