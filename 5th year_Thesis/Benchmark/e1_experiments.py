# -*- coding: utf-8 -*-
"""
Binding skill bound (internal review, remark 7): the benchmark repeated with E = 1.

With skill grades in {1, 2, 3} and E = 2 the bound s_k - r_i <= E never excludes an assignment.  With E = 1 a
grade-3 caregiver may no longer serve a grade-1 patient, which removes 17-19 % of the otherwise skill-feasible
(patient, caregiver) pairs, and the skill term (s_k - r_i) / E of the satisfaction becomes 0 or 1.
The instances are the nine single-day and six synthetic multi-day instances with E = 1 (suffix -E1, everything
else unchanged); all eight algorithms with their tuned parameters, 20 runs, 1200|I| (1200|V|) evaluations.

steps
  exact     exact fronts of S10/S15/S20-E1 (exact_front.py, meet-in-the-middle) and D-S8/D-S10-E1
            (exact_front_md.py)                              -> results/e1/exact_fronts_e1.json
  runs      algorithm runs                                   -> results/e1/raw
  analyze   report and tables                                -> results/e1/e1_report.md, results/e1/tables/*.tex
  pack      zip of results/e1

usage
  python e1_experiments.py --workers 15
  python e1_experiments.py --steps runs --suites sd --workers 15
  python e1_experiments.py --steps runs --suites md --instances D-L80 D-G100 --workers 15
"""
import argparse
import glob
import json
import os
import shutil
import socket
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances as I  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402
from hhcbench.algorithms import MAIN  # noqa: E402
import run_experiments as R  # noqa: E402

E1 = os.environ.get("HHC_E1", P.results("e1"))
RAW_DIR = os.path.join(E1, "raw")
TABLES = os.path.join(E1, "tables")
EXACT = os.path.join(E1, "exact_fronts_e1.json")
SUITE = {"sd": [f"{n}-E1" for n in I.ALL_INSTANCES], "md": [f"{n}-E1" for n in IM.MD_INSTANCES]}
EXACT_SD = ["S10-E1", "S15-E1", "S20-E1"]
EXACT_MD = ["D-S8-E1", "D-S10-E1"]
STEPS = ["exact", "runs", "analyze", "pack"]


def size(inst):
    raw = R.load_raw(inst)
    return len(raw["visits"]) if IM.is_md(inst) else len(raw["patients"])


def step_exact():
    import exact_front as EF
    import exact_front_md as EFM
    data = json.load(open(EXACT)) if os.path.exists(EXACT) else {}
    meta = data.pop("_meta", {})
    for name in EXACT_SD:
        if name not in data:
            pts, info = EF.exact_front(name, "mitm")
            data[name], meta[name] = pts, info
    for name in EXACT_MD:
        if name not in data:
            t0 = time.time()
            data[name] = EFM.exact_front_md(name)
            meta[name] = dict(method="sp", front_time_s=time.time() - t0)
    data["_meta"] = meta
    os.makedirs(E1, exist_ok=True)
    json.dump(data, open(EXACT, "w"), indent=1)
    for name in EXACT_SD + EXACT_MD:
        print(name, len(data[name]), "points:", [(round(p["cost"], 2), p["sat"]) for p in data[name]], flush=True)


def step_runs(suites, runs, workers, only=None):
    params = json.load(open(P.results("tuned_params.json")))
    insts = [i for s in suites for i in SUITE[s] if not only or base(i) in only]
    for name in insts:  # materialise instance files once
        R.load_raw(name)
    order = sorted(insts, key=lambda x: -size(x))
    jobs = [(i, a, r, 1200.0, params.get(a, {}), RAW_DIR, None) for i in order for r in range(runs) for a in MAIN]
    os.makedirs(os.path.join(E1, "logs"), exist_ok=True)
    fh = open(os.path.join(E1, "logs", "runs.log"), "a", encoding="utf8")

    def log(msg):
        print(msg, flush=True)
        fh.write(msg + "\n")
        fh.flush()
    t0 = time.time()
    err = R.run_jobs(jobs, workers, log)
    log(f"finished in {(time.time() - t0) / 60:.1f} min, {err} errors")
    if err:
        sys.exit(1)


# ---------------------------------------------------------------------------- analysis
def base(name):
    return name[:-3] if name.endswith("-E1") else name


def step_analyze():
    import analyze as A
    import analyze_control as AC
    os.makedirs(TABLES, exist_ok=True)
    runs = AC.load_light(RAW_DIR)
    exact = json.load(open(EXACT))
    exact.pop("_meta", None)
    pool = {}
    for d in runs:
        pool.setdefault(d["instance"], []).extend(tuple(p) for p in d["front"])
    refs, kind = {}, {}
    for inst, pts in pool.items():
        if inst in exact:
            refs[inst], kind[inst] = A.nd([(p["cost"], p["sat"]) for p in exact[inst]]), "exact"
        else:
            refs[inst], kind[inst] = A.nd(pts), "best known"
    df = A.run_metrics(runs, refs)
    df["instance"] = df["instance"].map(base)
    out = ["# Binding skill bound E = 1 (review remark 7)", "",
           f"{len(runs)} runs; reference front: exact for {', '.join(base(i) for i in sorted(kind) if kind[i] == 'exact')}, "
           "otherwise the non-dominated union of all E = 1 runs.", ""]

    # how strongly the bound binds
    out += ["## Instances", "", "| Instance | pairs with 0 <= s-r <= 2 | excluded by E = 1 | share |", "|---|---|---|---|"]
    for inst in SUITE["sd"] + SUITE["md"]:
        raw = R.load_raw(inst)
        pr = [(p["r"], c["s"]) for p in raw["patients"] for c in raw["caregivers"]]
        ok2 = sum(1 for r, s in pr if 0 <= s - r <= 2)
        exc = sum(1 for r, s in pr if s - r == 2)
        out.append(f"| {base(inst)} | {ok2} | {exc} | {exc / ok2:.1%} |")
    out.append("")

    # exact fronts: E = 1 against E = 2
    ex2 = A.exact_fronts()
    out += ["## Exact fronts", "", "| Instance | points E=2 | points E=1 | min cost E=2 | min cost E=1 | "
            "cost of max-sat point E=2 | E=1 |", "|---|---|---|---|---|---|---|"]
    for inst in EXACT_SD + EXACT_MD:
        b = base(inst)
        f1, f2 = exact[inst], ex2.get(b, [])
        if not f2:
            continue
        out.append(f"| {b} | {len(f2)} | {len(f1)} | {min(p['cost'] for p in f2):.2f} | "
                   f"{min(p['cost'] for p in f1):.2f} | {max(f2, key=lambda p: p['sat'])['cost']:.2f} | "
                   f"{max(f1, key=lambda p: p['sat'])['cost']:.2f} |")
    out.append("")

    # small instances against the exact fronts
    out += ["## Small instances (exact fronts): share of exact points found, HV ratio", ""]
    small = [base(i) for i in EXACT_SD + EXACT_MD]
    algos = [a for a in MAIN if a in set(df.algorithm)]
    out += ["| Instance | " + " | ".join(algos) + " |", "|" + "---|" * (len(algos) + 1)]
    for b in small:
        cells = []
        for a in algos:
            v = df[(df.instance == b) & (df.algorithm == a)]
            cells.append(f"{100 * v.found.mean():.1f} / {v.hv.mean():.3f}" if len(v) else "--")
        out.append(f"| {b} | " + " | ".join(cells) + " |")
    out.append("")

    # HV ratio and IGD+ per suite (same layout as the main tables), Friedman ranks, Holm-corrected Wilcoxon
    AC.TABLES = TABLES
    AC.SUITES = {"single-day": [base(i) for i in SUITE["sd"]], "multi-day": [base(i) for i in SUITE["md"]]}
    note = ("Instances of Section~\\ref{sec:instances} with the binding skill bound $E=1$, parameters tuned for "
            "$E=2$, 20 runs, budget $1200|I|$ ($1200|V|$). HV ratio against the exact front for S10, S15, S20, D-S8 "
            "and D-S10 and against the union of all $E=1$ runs otherwise; mean with the standard deviation below. "
            "Superscripts $+$, $-$, $\\approx$: significantly better than, worse than or not significantly different "
            "from QMEA-SK (two-sided Mann--Whitney $U$ test, 5\\%).")
    AC.section("HV ratio with E = 1", df, algos, "hv", "e1-hv", "HV ratio with the binding skill bound $E=1$",
               note, out)
    df["neg_igd"] = -df["igd"]
    AC.section("IGD+ with E = 1 (sign reversed: higher is better)", df, algos, "neg_igd", "e1-igd",
               "IGD$^+$ with the binding skill bound $E=1$", note, out)
    for f in glob.glob(os.path.join(TABLES, "e1-igd*.tex")):  # IGD+ only in the report (its tables show -IGD+)
        os.remove(f)
    df.to_csv(os.path.join(E1, "e1_metrics.csv"), index=False)
    with open(os.path.join(E1, "e1_report.md"), "w", encoding="utf8") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--suites", nargs="*", default=["sd", "md"], choices=["sd", "md"])
    ap.add_argument("--instances", nargs="*", help="restrict the runs to these base instances, e.g. D-L80 D-G100")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    for step in args.steps:
        if step == "exact":
            step_exact()
        elif step == "runs":
            step_runs(args.suites, args.runs, args.workers, args.instances)
        elif step == "analyze":
            step_analyze()
        elif step == "pack":
            name = f"hhc_e1_{socket.gethostname()}_{time.strftime('%Y%m%d_%H%M')}"
            shutil.make_archive(os.path.join(HERE, name), "zip", root_dir=E1)
            print(f"packed {name}.zip", flush=True)


if __name__ == "__main__":
    main()
