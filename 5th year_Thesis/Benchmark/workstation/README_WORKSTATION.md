# Running the full experiment on the school workstation

## 1. Copy to the workstation
Copy these two folders (keep their relative layout):
- `5th year_Thesis/Benchmark/`  (you can skip `results/round1_untuned`, `results_quick`, `*.log`)
- `5th year_Thesis/Data/`       (needs `data_cplex.xlsx`, `data_python1_40patients.xlsx`, `..._60...`, `..._80...`)

## 2. Set up Python (3.11+; tested with 3.13)
Linux / macOS:
```bash
cd "5th year_Thesis/Benchmark"
python3 -m venv .venv
source .venv/bin/activate
pip install -r workstation/requirements.txt
```
Windows (PowerShell):
```powershell
cd "5th year_Thesis\Benchmark"
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r workstation\requirements.txt
```

## 3. Benchmark the machine and check the pipeline (about 5-10 minutes)
```bash
python workstation/bench_machine.py
python workstation/run_all.py --quick
```
`bench_machine.py` prints CPU, cores, RAM, speed and an estimate of the total wall time; it is saved in
`results/machine_<host>.json` (this is the hardware line for the paper). `--quick` uses scratch folders only.
Delete `results_quick/` afterwards.

## 4. Full run (all cores but one; resumable)
Linux (keeps running after logout):
```bash
nohup python workstation/run_all.py > run_all.log 2>&1 &
```
Windows: run in a terminal that stays open:
```powershell
python workstation\run_all.py
```
Use `--workers N` to set the number of parallel processes. If anything stops, run the same command again:
finished runs are skipped. Single steps: `--steps tune`, `--steps sd md`, `--steps analysis pack`.

## 4b. Real-data runs (Glasgow) after the first full run
Copy `workstation_update_glasgow.zip` (in the MSChi_4 folder of the laptop) to the workstation and extract it
**into the folder that contains `5th year_Thesis`**, overwriting files (it holds only code and `Data/glasgow/`, no
results). Then, from `5th year_Thesis/Benchmark`:
```bash
python workstation/run_all.py --steps real pack
```
This runs the 11 algorithm variants x 20 runs on GLA-20 and GLA-40 with the tuned parameters already in
`results/tuned_params.json`, plus the robustness, endogenous-familiarity and insights analyses on GLA-40, and
writes a new results zip (about an hour with 95 workers).

## 5. Bring the results back
The last step writes `Benchmark/hhc_results_<host>_<date>.zip`. Copy it to the laptop, extract it into
`5th year_Thesis/Benchmark/results/`, then run `python analyze.py` there to regenerate the manuscript tables/figures.

## 6. Control experiments (internal review, December 2026)
Copy `workstation_update_control.zip` (MSChi_4 folder of the laptop) to the workstation and extract it **into the
folder that contains `5th year_Thesis`**, overwriting files. It holds code only plus the frozen CPU-time ratios in
`results/control/equal_time_factors.json`; the main runs in `results/raw` must still be there (they are read, never
written). From `5th year_Thesis/Benchmark`:
```bash
python control_experiments.py --quick --workers 8      # 2-5 minute pipeline check (results_quick_control/)
python control_experiments.py --workers 95             # everything, resumable
```
Delete `results_quick_control/` after the check. Steps (run single ones with `--steps ...`):

| Step | Remark | Runs | Estimate (CPU-hours) |
|---|---|---|---|
| `fair` | 3: NSGA-II+PR, NSGA-II+PR+OPS, MOEA/D+PR, QMEA-K+PR | 1360 | 130 |
| `ablation` | 4: QMEA-SK/-LS, /-FW, /-QL | 1020 | 86 |
| `budget300` | 5: MO-ALNS at 300\|I\| + truncation check | 460 | 8 |
| `equaltime` | 5: competitors faster than QMEA-SK at its CPU time | 1240 | 113 |
| `sequential` | 1: day-by-day planning (Xiang et al. 2021, Sect. 5.2.5) | 165 paths | 46 |
| `analyze`, `pack` | report and zip | | |

About 380 CPU-hours: roughly 4-5 hours with 95 workers. The last step writes
`Benchmark/hhc_control_<host>_<date>.zip`; extract it on the laptop into `5th year_Thesis/Benchmark/results/control/`
and run `python analyze_control.py` (report: `results/control/control_report.md`, tables: `results/control/tables/`).
The equal-time step needs the CPU times of the main runs to have been measured on this workstation under the same
load (95 workers); keep `--workers 95`.

## 7. Binding skill bound E = 1 (internal review, remark 7; December 2026)
The single-day and the smaller multi-day E = 1 runs were done on the laptop; only D-L80-E1 and D-G100-E1 run here.
Copy `workstation_update_e1.zip` (MSChi_4 folder of the laptop) to the workstation and extract it **into the folder
that contains `5th year_Thesis`**, overwriting files. It holds code, the 15 E = 1 instance files
(`instances/*-E1.json`) and their exact fronts (`results/e1/exact_fronts_e1.json`); no runs. From
`5th year_Thesis/Benchmark`:
```bash
python e1_experiments.py --steps runs --suites md --instances D-S8 --runs 1 --workers 8          # 1-minute check
python e1_experiments.py --steps runs --suites md --instances D-L80 D-G100 --workers 95          # resumable
python e1_experiments.py --steps pack
```
The second command is 320 runs (8 algorithms x 20 runs x 2 instances), about 65 CPU-hours: roughly one hour with
95 workers. The last command writes `Benchmark/hhc_e1_<host>_<date>.zip`; bring it back to the laptop (do not
extract it over `results/e1`, the laptop merges it).
