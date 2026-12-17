# -*- coding: utf-8 -*-
"""
Run the fixed QMEA-K on the thesis instances (replaces main_run_10patients.py ... run_80patients.py).

usage:
    python run_fixed.py 40                  # 20 runs on data_python1_40patients.xlsx
    python run_fixed.py 10 --runs 10 --cplex  # use exactly the CPLEX data (data_cplex.xlsx)
    python run_fixed.py 15 --data2          # use the *_data2.xlsx file
Output: fixed_<n>patients[_tag].xlsx with sheets All_Feasible / MinCost_MaxSat / Summary
"""
import argparse
import os
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hhc_instances as H  # noqa: E402
import qmea_k_fixed as Q   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int, choices=sorted(H.INSTANCES))
ap.add_argument("--runs", type=int, default=20)
ap.add_argument("--fe", type=float, default=1200, help="FE = fe * n (thesis: 1200)")
ap.add_argument("--E", type=float, default=2.0, help="max skill deviation (sensitivity analysis)")
ap.add_argument("--data2", action="store_true")
ap.add_argument("--cplex", action="store_true", help="read data_cplex.xlsx exactly like CPLEX")
args = ap.parse_args()

raw = H.load_cplex_raw(args.n) if args.cplex else H.load_raw(args.n, args.data2)
raw["E"] = args.E
data = H.build_problem(Q, args.n, raw=raw, E=args.E)
tag = "_cplexdata" if args.cplex else ("_data2" if args.data2 else "")
print(f"instance n={args.n} from {raw['path']}  |K|={len(data.caregivers)} q={data.q_workload} "
      f"g={data.g_center} E={args.E} runs={args.runs}")

all_rows, summary = [], []
for run in range(args.runs):
    arc, rt, hv = Q.run_qmea_k(data, FE_factor=args.fe, seed=1000 + run, print_every=0, export=False)
    for s in arc:
        chk = H.validate(raw, {r.caregiver.id: r.patients for r in s.routes}, E=args.E)
        assert chk["feasible"], chk["violations"]
        all_rows.append(dict(run=run, runtime_sec=rt, total_cost=s.objectives[0],
                             total_satisfaction=s.total_satisfaction, outsourced_count=len(s.outsourced_patients),
                             caregivers_used=sum(1 for r in s.routes if r.patients),
                             routes_text=Q.routes_text(s),
                             outsourced_patients=",".join(map(str, sorted(s.outsourced_patients)))))
    lo = min(arc, key=lambda s: (s.objectives[0], s.objectives[1]))
    hi = max(arc, key=lambda s: (s.total_satisfaction, -s.objectives[0]))
    for label, s in (("min_cost", lo), ("max_satisfaction", hi)):
        summary.append(dict(run=run, type=label, runtime_sec=rt, total_cost=s.objectives[0],
                            total_satisfaction=s.total_satisfaction, outsourced_count=len(s.outsourced_patients),
                            routes_text=Q.routes_text(s),
                            outsourced_patients=",".join(map(str, sorted(s.outsourced_patients)))))
    print(f"run {run:2d}: {rt:6.1f}s | front {len(arc):2d} | min cost {lo.objectives[0]:.2f} "
          f"(sat {lo.total_satisfaction}) | max sat {hi.total_satisfaction} (cost {hi.objectives[0]:.2f})", flush=True)

df = pd.DataFrame(all_rows)
stats = pd.DataFrame([dict(
    min_cost=df.total_cost.min(), max_cost=df.total_cost.max(), avg_cost=df.total_cost.mean(),
    min_sat=df.total_satisfaction.min(), max_sat=df.total_satisfaction.max(), avg_sat=df.total_satisfaction.mean(),
    avg_runtime=df.groupby("run").runtime_sec.first().mean())])
out = os.path.join(os.getcwd(), f"fixed_{args.n}patients{tag}.xlsx")
with pd.ExcelWriter(out, engine="openpyxl") as w:
    df.to_excel(w, sheet_name="All_Feasible", index=False)
    pd.DataFrame(summary).to_excel(w, sheet_name="MinCost_MaxSat", index=False)
    stats.to_excel(w, sheet_name="Summary", index=False)
print(stats.round(3).to_string(index=False))
print("Saved", out)
