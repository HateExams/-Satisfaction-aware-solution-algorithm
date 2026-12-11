# -*- coding: utf-8 -*-
"""
Created on Thu Jan  1 10:03:01 2026

@author: LINH
"""
import random
import numpy as np
import pandas as pd
import traceback
import time


from run_large_scale import Patient, Caregiver, ProblemData, run_qmea_k

# ========== parameters ==========
q = 8
g = 75
E = 2.0

excel_path = r"C:\Users\LINH\.spyder-py3\data_python1_80patients.xlsx"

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
    Caregiver(id=4, skill_grade=3, fixed_cost=6),
    Caregiver(id=5, skill_grade=1, fixed_cost=2),
    Caregiver(id=6, skill_grade=2, fixed_cost=4),
    Caregiver(id=7, skill_grade=1, fixed_cost=2),
    Caregiver(id=8, skill_grade=2, fixed_cost=4),
    Caregiver(id=9, skill_grade=3, fixed_cost=6),
    Caregiver(id=10, skill_grade=1, fixed_cost=2),
    Caregiver(id=11, skill_grade=3, fixed_cost=6),
    Caregiver(id=12, skill_grade=2, fixed_cost=4),
    Caregiver(id=13, skill_grade=1, fixed_cost=2),
    Caregiver(id=14, skill_grade=3, fixed_cost=6),
    Caregiver(id=15, skill_grade=1, fixed_cost=2),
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

NUM_RUNS = 20  # bạn muốn 20 thì đổi 20

best_run_by_hv = None
best_run_hv_value = -1e18
best_run_hv_history = None

final_hv_list = [None] * NUM_RUNS
best_cost_list = [None] * NUM_RUNS
best_sat_list  = [None] * NUM_RUNS

try:
    for run in range(NUM_RUNS):
        random.seed(1000 + run)
        np.random.seed(1000 + run)

        archive, runtime_sec, hv_history = run_qmea_k(
            problem,
            pop_size=50,
            T=20,
            alpha_A=0.6,
            beta_A=10,
            FE_factor=1200,
            print_every=10,
            run_tag=f"qmea_k_run{run}",
            seed=1000 + run,              # OPTIONAL (đồng bộ seed)
            hv_margin_ratio=0.50,         # HV ổn định hơn cho large scale
            hv_margin_abs=1e4
        )

        # ===== Final HV of this run (lấy hv_best_so_far cuối) =====
        if hv_history and len(hv_history) > 0:
            hv_final = float(hv_history[-1]["hv_best_so_far"])
        else:
            hv_final = None
        final_hv_list[run] = hv_final

        # keep best run HV history for plotting (1 run điển hình)
        if hv_final is not None and hv_final > best_run_hv_value:
            best_run_hv_value = hv_final
            best_run_by_hv = run
            best_run_hv_history = hv_history

        feasible = [s for s in archive if abs(s.penalty_cost) < 1e-9]
        print(f"Run {run}: feasible {len(feasible)}/{len(archive)} | runtime={runtime_sec:.6f}s | finalHV={hv_final}")

        # ===== store all feasible points (giữ code bạn) =====
        for s in feasible:
            all_rows.append({
                "run": run + 1,   # cho đẹp bảng: Run1..RunN
                "runtime_sec": runtime_sec,
                "operating_cost": s.operating_cost,
                "penalty_cost": s.penalty_cost,
                "total_cost": s.operating_cost + s.penalty_cost,
                "total_satisfaction": s.total_satisfaction,
                "outsourced_count": len(s.outsourced_patients),
                "caregivers_used": caregivers_used(s),
            })

        # ===== get best cost / best sat (giữ logic bạn) =====
        if feasible:
            s_min_cost = min(feasible, key=lambda s: (s.operating_cost + s.penalty_cost))
            s_max_sat  = max(feasible, key=lambda s: s.total_satisfaction)

            best_cost_list[run] = float(s_min_cost.operating_cost + s_min_cost.penalty_cost)
            best_sat_list[run]  = float(s_max_sat.total_satisfaction)

            for label, sol in [("min_cost", s_min_cost), ("max_satisfaction", s_max_sat)]:
                rt = make_routes_text(sol)
                outs = make_outsourced_text(sol)
                schedule_summary = (rt + " || Outsourced: " + outs) if outs else (rt + " || Outsourced: -")

                summary_rows.append({
                    "run": run + 1,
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
                "run": run + 1,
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
            best_cost_list[run] = None
            best_sat_list[run] = None

    # ========== Build Stats table like your screenshot ==========
    def make_stats_row(metric_name, values):
        s = pd.Series(values, dtype="float64")
        mean = float(s.mean(skipna=True))
        std  = float(s.std(skipna=True, ddof=1))
        cv   = (std / mean * 100.0) if (mean is not None and mean != 0 and not np.isnan(mean)) else np.nan

        row = {"Metric": metric_name}
        for i, v in enumerate(values, start=1):
            row[f"Run {i}"] = v
        row["Mean"] = mean
        row["Std"] = std
        row["CV (%)"] = cv
        return row

    stats_rows = []
    stats_rows.append(make_stats_row("Final HV", final_hv_list))
    stats_rows.append(make_stats_row("Best Cost (min)", best_cost_list))
    stats_rows.append(make_stats_row("Best Satisfaction (max)", best_sat_list))

    df_stats = pd.DataFrame(stats_rows)

    # ========== Save Excel (global) ==========
    out_file = f"qmea_k_{NUM_RUNS}runs_points.xlsx"
    with pd.ExcelWriter(out_file, engine="openpyxl") as writer:
        pd.DataFrame(all_rows).to_excel(writer, sheet_name="All_Feasible", index=False)
        pd.DataFrame(summary_rows).to_excel(writer, sheet_name="MinCost_MaxSat", index=False)

        # NEW: stats sheet giống ảnh
        df_stats.to_excel(writer, sheet_name="Stats", index=False)

        # NEW: HV convergence of best run only (1 run điển hình)
        if best_run_hv_history is not None:
            pd.DataFrame(best_run_hv_history).to_excel(writer, sheet_name="HV_BestRun", index=False)

    print(f"Saved: {out_file}")
    print(f"Best run by Final HV: Run {best_run_by_hv + 1} | HV={best_run_hv_value}")

except Exception as e:
    print("!!! ERROR:", repr(e))
    traceback.print_exc()


print(">>> DONE QMEA-K")

