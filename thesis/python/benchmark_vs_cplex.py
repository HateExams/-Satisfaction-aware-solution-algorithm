# -*- coding: utf-8 -*-
"""
Original QMEA-K (draft_code main.py, the version used for 10/15/20 patients) vs qmea_k_fixed.py
on EXACTLY the data CPLEX used (data_cplex.xlsx), compared with the CPLEX epsilon-constraint front
(Result coding_data1_CPLEX.xlsx). Every reported solution is re-checked with hhc_instances.validate.

usage:  python benchmark_vs_cplex.py [n_runs] [sizes...]      e.g.  python benchmark_vs_cplex.py 5 10 15 20
"""
import importlib.util
import os
import sys
import time
import random
import warnings
import contextlib
import io

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hhc_instances as H          # noqa: E402
import qmea_k_fixed as FIX         # noqa: E402

spec = importlib.util.spec_from_file_location("orig", os.path.join(HERE, "draft_code main.py"))
ORIG = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ORIG)

CPLEX_FRONT = {  # (total cost, satisfaction) from Result coding_data1_CPLEX.xlsx, sheet "Cplex"
    10: [(952.09, 8.0), (826.18, 7.5), (742.38, 7.0), (665.94, 6.5), (587.68, 6.0), (519.31, 5.5),
         (501.8, 5.0), (501.05, 4.5), (465.73, 4.0), (457.12, 3.5), (452.65, 3.0)],
    15: [(1237.31, 11.5), (1129.73, 11.0), (1061.63, 10.5), (971.03, 10.0), (953.52, 9.5), (950.67, 9.0),
         (876.15, 8.5), (800.12, 8.0), (794.6, 7.5), (785.18, 7.0), (760.45, 6.5)],
    20: [(1552.43, 17.5), (1456.16, 17.0), (1378.78, 16.5), (1342.8, 16.0), (1316.24, 15.5), (1260.03, 15.0),
         (1181.27, 14.5), (1175.59, 14.0), (1155.0, 13.5), (1130.89, 13.0), (1111.16, 12.5), (1091.47, 12.0),
         (1082.11, 11.5), (1039.08, 11.0), (1025.66, 9.5), (1025.36, 8.5)],
}


def nd(points):
    pts = sorted(set(points), key=lambda p: (p[0], -p[1]))
    out, best = [], -1e18
    for c, s in pts:
        if s > best + 1e-9:
            out.append((c, s))
            best = s
    return out


def hv(points, c_lo, c_hi, s_hi):
    """normalised HV, cost minimised in [c_lo,c_hi], sat maximised in [0,s_hi], ref (1.1,1.1)"""
    pts = sorted(((c - c_lo) / (c_hi - c_lo), (s_hi - s) / s_hi) for c, s in points)
    v, by = 0.0, 1.1
    for x, y in pts:
        if x < 1.1 and y < by:
            v += (1.1 - x) * (by - y)
            by = y
    return v


def covered(front, ref, tol=0.01):
    """share of CPLEX points that the heuristic front reaches (cost within tol, sat >= )"""
    return np.mean([any(c <= rc + tol and s >= rs - 1e-9 for c, s in front) for rc, rs in ref])


def run_one(module, data, raw, seed, fe):
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        kw = dict(pop_size=50, T=20, alpha_A=0.6, beta_A=10, FE_factor=fe, print_every=10 ** 9,
                  run_tag="bench")
        if module is FIX:
            kw.update(seed=seed, export=False)
        out = module.run_qmea_k(data, **kw)
    rt = time.perf_counter() - t0
    arc = out[0]
    pts, n_bad = [], 0
    for s in arc:
        if module is ORIG and abs(s.penalty_cost) > 1e-9:
            continue  # the original scripts drop these too
        v = H.validate(raw, {r.caregiver.id: list(r.patients) for r in s.routes})
        if not v["feasible"]:
            n_bad += 1
            continue
        pts.append((round(v["total_cost"], 2), v["satisfaction"]))
    return nd(pts), rt, n_bad


def main():
    n_runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    sizes = [int(x) for x in sys.argv[2:]] or [10, 15, 20]
    os.chdir(os.environ.get("BENCH_OUT", os.getcwd()))  # original code writes an xlsx per run
    rows = []
    for n in sizes:
        raw = H.load_cplex_raw(n)
        ref = nd(CPLEX_FRONT[n])
        c_lo = min(c for c, _ in ref) * 0.95
        c_hi = max(c for c, _ in ref) * 1.10
        s_hi = max(s for _, s in ref) * 1.10
        hv_ref = hv(ref, c_lo, c_hi, s_hi)
        for name, mod in (("original", ORIG), ("fixed", FIX)):
            data = H.build_problem(mod, n, raw=raw)
            for k in range(n_runs):
                front, rt, bad = run_one(mod, data, raw, 1000 + k, 1200)
                r = dict(n=n, algo=name, run=k, runtime_s=rt, n_front=len(front), infeasible_reported=bad,
                         min_cost=min((c for c, _ in front), default=np.nan),
                         max_sat=max((s for _, s in front), default=np.nan),
                         hv_ratio=hv(front, c_lo, c_hi, s_hi) / hv_ref if front else 0.0,
                         cplex_points_reached=covered(front, ref),
                         cplex_min_cost=min(c for c, _ in ref), cplex_max_sat=max(s for _, s in ref),
                         front=" ; ".join(f"{c:.2f}/{s:g}" for c, s in front))
                rows.append(r)
                print(f"n={n:2d} {name:8s} run {k}: {rt:6.1f}s  front={len(front):2d}  min cost={r['min_cost']:.2f} "
                      f"(CPLEX {r['cplex_min_cost']})  max sat={r['max_sat']} (CPLEX {r['cplex_max_sat']})  "
                      f"HV/HV_cplex={r['hv_ratio']:.3f}  CPLEX pts reached={r['cplex_points_reached']:.0%}",
                      flush=True)
    df = pd.DataFrame(rows)
    summ = df.groupby(["n", "algo"]).agg(runtime_s=("runtime_s", "mean"), min_cost_best=("min_cost", "min"),
                                         min_cost_avg=("min_cost", "mean"), max_sat_best=("max_sat", "max"),
                                         max_sat_avg=("max_sat", "mean"), hv_ratio_avg=("hv_ratio", "mean"),
                                         cplex_pts_reached_avg=("cplex_points_reached", "mean"))
    print(summ.round(3).to_string())
    out = os.path.join(HERE, "benchmark_vs_cplex_results.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        summ.reset_index().to_excel(w, sheet_name="Summary", index=False)
        df.to_excel(w, sheet_name="Runs", index=False)
    print("Saved", out)


if __name__ == "__main__":
    main()
