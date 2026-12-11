# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 21:34:41 2025
@author: LINH
"""
import random
import numpy as np
import pandas as pd
import traceback
import time


from draft import Patient, Caregiver, ProblemData, run_qmea_k

# ========== parameters ==========
q = 4
g = 10
E = 2.0

excel_path = r"C:\Users\LINH\.spyder-py3\data_python1_test_data2.xlsx"

# ========== read patients ==========
df = pd.read_excel(excel_path, sheet_name="Sheet_patient")
print("CÁC CỘT PANDAS ĐỌC ĐƯỢC:", df.columns.tolist())

df_filtered = df.dropna(subset=["Patients", "Skill grade requirements", "l_i", "e_i", "a_i", "VIP/Ordinary"]).copy()

patients = []
for _, row in df_filtered.iterrows():
    pid = int(float(row["Patients"]))  # FIX: robust int
    skill_required = int(float(row["Skill grade requirements"]))
    early_time = float(row["e_i"])
    due_time = float(row["l_i"])
    is_vip = str(row["VIP/Ordinary"]).strip().upper() == "VIP"

    patients.append(Patient(pid, skill_required, early_time, due_time, is_vip))

ids = sorted([p.id for p in patients])
print("Patient IDs:", ids)

# ========== caregivers ==========
caregivers = [
    Caregiver(id=1, skill_grade=2, fixed_cost=4),
    Caregiver(id=2, skill_grade=3, fixed_cost=6),
    Caregiver(id=3, skill_grade=1, fixed_cost=2),
]

# ========== travel time ==========
df_time = pd.read_excel(excel_path, sheet_name="Sheet_travel_time", header=0, index_col=0)

# FIX: align matrix to nodes [0] + ids (avoid label/order mismatch)
nodes = [0] + ids
df_time.index = df_time.index.map(lambda x: int(float(x)))
df_time.columns = df_time.columns.map(lambda x: int(float(x)))
df_time = df_time.reindex(index=nodes, columns=nodes)

if df_time.isna().any().any():
    nan_count = int(df_time.isna().sum().sum())
    raise ValueError(f"Travel time matrix has NaN after reindex = {nan_count}. Check your Sheet_travel_time labels.")

travel_time = df_time.to_numpy().tolist()
print("KÍCH THƯỚC MA TRẬN TRAVEL_TIME:", len(travel_time), "x", len(travel_time[0]))

# ========== familiarity ==========
familiarity = {}
for _, row in df_filtered.iterrows():
    pid = int(float(row["Patients"]))  # FIX
    for cg in caregivers:
        col_name = f"Caregiver {cg.id}"
        pik = float(row[col_name]) if col_name in df_filtered.columns else 0.0
        familiarity[(pid, cg.id)] = pik

# ========== service time ==========
# FIX: ensure int keys
service_time_dict = {int(float(k)): float(v) for k, v in df_filtered.set_index("Patients")["a_i"].to_dict().items()}

# ========== I1/I2 & outsource ==========
I1 = {p.id for p in patients if p.is_vip}
I2 = {p.id for p in patients if not p.is_vip}

outsourcing_cost = {}
for p in patients:
    outsourcing_cost[p.id] = 0.0 if p.id in I1 else 50.0 * p.skill_required

print("I1 (must serve):", sorted(I1))
print("I2 (can outsource):", sorted(I2))

problem = ProblemData(
    patients=patients,
    caregivers=caregivers,
    travel_time=travel_time,
    service_time=service_time_dict,
    service_cost_unit=0.5,
    travel_cost_unit=1.0,
    outsourcing_cost=outsourcing_cost,
    q_workload=q,
    g_center=g,
    I1=I1,
    I2=I2,
    familiarity=familiarity,
    max_skill_dev=E
)

# ========== run multiple times ==========
print("n_patients =", len(patients))
print(">>> START QMEA-K (multi runs)")

all_rows = []
summary_rows = []

def caregivers_used(sol):
    return len({r.caregiver.id for r in sol.routes if r.patients})

def make_routes_text(sol):
    parts = []
    for r in sol.routes:
        cid = r.caregiver.id
        plist = [int(x) for x in r.patients]
        if plist:
            parts.append(f"CG{cid}: 0-" + "-".join(map(str, plist)) + "-0")
    return " | ".join(parts)

def make_outsourced_text(sol):
    outs = sorted([int(x) for x in sol.outsourced_patients])
    return ",".join(map(str, outs))

try:
    for run in range(150):
        random.seed(1000 + run)
        np.random.seed(1000 + run)

        archive, runtime_sec = run_qmea_k(
            problem,
            pop_size=50,
            T=20,
            alpha_A=0.6,
            beta_A=10,
            FE_factor=1200,
            print_every=10,
            run_tag=f"qmea_k_run{run}"
        )

        feasible = [s for s in archive if abs(s.penalty_cost) < 1e-9]
        print(f"Run {run}: feasible {len(feasible)}/{len(archive)} | runtime={runtime_sec:.6f}s")

        for s in feasible:
            all_rows.append({
                "run": run,
                "runtime_sec": runtime_sec,
                "operating_cost": s.operating_cost,
                "penalty_cost": s.penalty_cost,
                "total_cost": s.operating_cost + s.penalty_cost,
                "total_satisfaction": s.total_satisfaction,
                "outsourced_count": len(s.outsourced_patients),
                "caregivers_used": caregivers_used(s),  # nice to have
            })

        if feasible:
            s_min_cost = min(feasible, key=lambda s: (s.operating_cost + s.penalty_cost))
            s_max_sat  = max(feasible, key=lambda s: s.total_satisfaction)

            for label, sol in [("min_cost", s_min_cost), ("max_satisfaction", s_max_sat)]:
                rt = make_routes_text(sol)
                outs = make_outsourced_text(sol)
                schedule_summary = (rt + " || Outsourced: " + outs) if outs else (rt + " || Outsourced: -")

                summary_rows.append({
                    "run": run,
                    "type": label,
                    "runtime_sec": runtime_sec,
                    "caregivers_used": caregivers_used(sol),

                    "total_cost": sol.operating_cost + sol.penalty_cost,
                    "operating_cost": sol.operating_cost,
                    "penalty_cost": sol.penalty_cost,
                    "total_satisfaction": sol.total_satisfaction,
                    "outsourced_count": len(sol.outsourced_patients),

                    "routes_text": rt,
                    "outsourced_patients": outs,
                    "schedule_summary": schedule_summary,
                })
        else:
            summary_rows.append({
                "run": run,
                "type": "no_feasible",
                "runtime_sec": runtime_sec,
                "caregivers_used": None,
                "total_cost": None,
                "operating_cost": None,
                "penalty_cost": None,
                "total_satisfaction": None,
                "outsourced_count": None,
                "routes_text": "",
                "outsourced_patients": "",
                "schedule_summary": "",
            })

    out_file = "qmea_k_20runs_points.xlsx"
    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        pd.DataFrame(all_rows).to_excel(writer, sheet_name="All_Feasible", index=False)
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="MinCost_MaxSat", index=False)

    print(f"Saved: {out_file}")

except Exception as e:
    print("!!! ERROR:", repr(e))
    traceback.print_exc()

print(">>> DONE QMEA-K")
