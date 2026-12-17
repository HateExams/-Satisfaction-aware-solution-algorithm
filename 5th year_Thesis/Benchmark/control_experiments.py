# -*- coding: utf-8 -*-
"""
Control experiments requested in the internal review (remarks 1, 3, 4 and 5).  Every step is resumable.

  fair       remark 3  baselines with the same preference-guided repair C1:
                       NSGA-II+PR, NSGA-II+PR+OPS, MOEA/D+PR, QMEA-K+PR (tuned parameters of the base algorithm)
  ablation   remark 4  real ablations: QMEA-SK/-LS (no archive local search), /-FW (random framework choice),
                       /-QL (both Q-learning levels replaced by uniform choice)
  budget300  remark 5  the 300|I| budget of Ma et al.: MO-ALNS is re-run (its cooling schedule depends on the budget,
                       so the 25 % checkpoint of the 1200|I| run is not a 300|I| run); QMEA-SK and NSGA-II are
                       re-run on three instances to check that the 25 % checkpoint equals a 300|I| run for the others
  equaltime  remark 5  equal CPU time: every competitor that was faster than QMEA-SK on an instance (mean CPU of the
                       main runs on the workstation) is re-run with its budget scaled by cpu(QMEA-SK) / cpu(X);
                       slower competitors are read at the matching checkpoint of their main runs (analysis step)
  sequential remark 1  day-by-day planning with familiarity updated after each day (Xiang et al. 2021, Sect. 5.2.5);
                       see sequential_value.py
  analyze              tables and report -> results/control/
  pack                 zip of results/control (+ raw runs)

The main runs in results/raw are read, never written.  New runs go to results/control/raw.

usage
  python control_experiments.py --quick                      # 2-5 minute pipeline check (results_quick_control/)
  python control_experiments.py --workers 95                 # everything
  python control_experiments.py --steps fair ablation --workers 95
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances as I  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402
from hhcbench.algorithms import MAIN, FAIRNESS, ABLATION2, base_of  # noqa: E402
import run_experiments as R  # noqa: E402

STEPS = ["fair", "ablation", "budget300", "equaltime", "sequential", "analyze", "pack"]
ALL_INST = I.ALL_INSTANCES + IM.MD_INSTANCES + IM.REAL_INSTANCES
CHECK_INST = ["S20", "L80", "D-L80"]  # truncation check for the 300|I| budget
SEQ_INST = ["D-M40", "D-L80", "GLA-40"]  # same instances as the value-of-endogenous-familiarity analysis


def control_dir():
    return os.environ.get("HHC_CONTROL", P.results("control"))


def size(inst):
    raw = R.load_raw(inst)
    return len(raw["visits"]) if IM.is_md(inst) else len(raw["patients"])


def equal_time_factors(path, main_raw=None, ref="QMEA-SK"):
    """{instance: {algorithm: cpu(QMEA-SK) / cpu(algorithm)}} from the main runs; computed once and frozen in a
    JSON file so that every later analysis uses the same factors."""
    if os.path.exists(path):
        return json.load(open(path))
    import glob
    cpu = defaultdict(list)
    for f in glob.glob(os.path.join(main_raw or P.RAW, "*.json")):
        with open(f, encoding="utf8") as fh:
            d = json.load(fh)
        if d["algorithm"] in MAIN:
            cpu[(d["instance"], d["algorithm"])].append(d["cpu_s"])
    out = {}
    for inst in sorted({i for i, _ in cpu}):
        if (inst, ref) not in cpu:
            continue
        t_ref = sum(cpu[(inst, ref)]) / len(cpu[(inst, ref)])
        out[inst] = {a: t_ref / (sum(cpu[(inst, a)]) / len(cpu[(inst, a)]))
                     for a in MAIN if a != ref and (inst, a) in cpu}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(dict(_meta=dict(reference=ref, source="mean CPU seconds of the main runs (results/raw)",
                              created=time.strftime("%Y-%m-%d %H:%M")), **out), open(path, "w"), indent=1)
    return json.load(open(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--seq-runs", type=int, default=5, help="seeds per preference path in the sequential baseline")
    ap.add_argument("--quick", action="store_true", help="tiny budget, 1 run, 2 instances, scratch folder")
    args = ap.parse_args()

    runs, fe = args.runs, 1200.0
    insts, check_insts, seq_insts = ALL_INST, CHECK_INST, SEQ_INST
    if args.quick:
        os.environ["HHC_CONTROL"] = os.path.join(HERE, "results_quick_control")
        runs, fe = 1, 20.0
        insts, check_insts, seq_insts = ["S10", "D-S8"], ["S10"], ["D-S8"]
    ctrl = control_dir()
    raw_dir = os.path.join(ctrl, "raw")
    logs = os.path.join(ctrl, "logs")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(logs, exist_ok=True)
    params = json.load(open(P.results("tuned_params.json")))
    for name in insts:  # materialise instance files once
        R.load_raw(name)
    order = sorted(insts, key=lambda x: -size(x))

    def prm(algo):
        return params.get(base_of(algo), {})

    def log_to(name):
        fh = open(os.path.join(logs, f"{name}.log"), "a", encoding="utf8")

        def log(msg):
            print(msg, flush=True)
            fh.write(msg + "\n")
            fh.flush()
        return log

    def run(name, jobs):
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {len(jobs)} jobs", flush=True)
        t0 = time.time()
        err = R.run_jobs(jobs, args.workers, log_to(name))
        print(f"    -> {name} finished in {(time.time() - t0) / 60:.1f} min, {err} errors", flush=True)
        if err:
            sys.exit(1)

    for step in args.steps:
        if step == "fair":
            run("fair", [(i, a, r, fe, prm(a), raw_dir, None) for i in order for r in range(runs) for a in FAIRNESS])
        elif step == "ablation":
            run("ablation", [(i, a, r, fe, prm(a), raw_dir, None) for i in order for r in range(runs)
                             for a in ABLATION2])
        elif step == "budget300":
            f300 = fe / 4.0
            jobs = [(i, "MO-ALNS", r, f300, prm("MO-ALNS"), raw_dir, "MO-ALNS@300") for i in order
                    for r in range(runs)]
            jobs += [(i, a, r, f300, prm(a), raw_dir, f"{a}@300") for i in check_insts for r in range(runs)
                     for a in ("QMEA-SK", "NSGA-II")]
            run("budget300", jobs)
        elif step == "equaltime":
            fac = equal_time_factors(os.path.join(ctrl, "equal_time_factors.json"))
            jobs = []
            for i in order:
                for a, ratio in fac.get(i, {}).items():
                    if ratio > 1.0:  # faster than QMEA-SK: give it the CPU time QMEA-SK used
                        jobs += [(i, a, r, fe * ratio, prm(a), raw_dir, f"{a}@time") for r in range(runs)]
            run("equaltime", jobs)
        elif step == "sequential":
            cmd = [sys.executable, os.path.join(HERE, "sequential_value.py")] + seq_insts + [
                "--runs", "1" if args.quick else str(args.seq_runs), "--workers", str(args.workers)]
            if args.quick:
                cmd += ["--fe-factor", str(fe), "--lams", "0", "1"]
            print(f"[{time.strftime('%H:%M:%S')}] sequential: {' '.join(cmd)}", flush=True)
            r = subprocess.run(cmd, cwd=HERE, env=os.environ)
            if r.returncode:
                sys.exit(r.returncode)
        elif step == "analyze":
            cmd = [sys.executable, os.path.join(HERE, "analyze_control.py")]
            r = subprocess.run(cmd, cwd=HERE, env=os.environ)
            if r.returncode:
                sys.exit(r.returncode)
        elif step == "pack":
            name = f"hhc_control_{socket.gethostname()}_{time.strftime('%Y%m%d_%H%M')}"
            dest = os.path.join(HERE, name)
            shutil.make_archive(dest, "zip", root_dir=ctrl)
            print(f"packed {dest}.zip  ({os.path.getsize(dest + '.zip') / 2 ** 20:.1f} MB)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
