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
