# -*- coding: utf-8 -*-
"""
Run the complete experimental plan on the workstation and pack the results.

Steps (each one is resumable: finished runs are skipped when the script is started again)
  machine    fingerprint + speed test of the machine          -> results/machine_<host>.json
  exact      exact Pareto fronts S10, S15, S20, D-S8, D-S10     -> results/exact_fronts*.json
  tune       Taguchi L16 tuning of all algorithms (T60, T120, D-T60) -> results/tuned_params.json
  sd         single-day comparison + ablation, 20 runs          -> results/raw
  md         multi-day comparison + ablation, 20 runs           -> results/raw
  analysis   robustness (stochastic travel times), value of endogenous familiarity, insights, sensitivity
  pack       zip of results/ (and logs)                          -> hhc_results_<host>_<date>.zip

usage
  python workstation/run_all.py --quick                 # 5-10 minute check of the whole pipeline (scratch dirs)
  python workstation/run_all.py                         # everything, all cores but one
  python workstation/run_all.py --steps tune sd --workers 60
"""
import argparse
import datetime
import os
import shutil
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
STEPS = ["machine", "exact", "tune", "sd", "md", "real", "analysis", "pack"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", default=STEPS, choices=STEPS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--tune-runs", type=int, default=5)
    ap.add_argument("--quick", action="store_true", help="tiny budget, 1 run, scratch folders (pipeline check)")
    args = ap.parse_args()
    env = dict(os.environ)
    fe, runs, tune_runs = "1200", str(args.runs), str(args.tune_runs)
    sd_inst = md_inst = None
    if args.quick:
        scratch = os.path.join(BENCH, "results_quick")
        env.update(HHC_RESULTS=scratch, HHC_MANUSCRIPT=os.path.join(scratch, "manuscript"))
        os.makedirs(os.path.join(scratch, "manuscript", "tables"), exist_ok=True)
        os.makedirs(os.path.join(scratch, "manuscript", "figures"), exist_ok=True)
        fe, runs, tune_runs = "20", "1", "1"
        sd_inst, md_inst = ["S10", "M40"], ["D-S8", "D-M40"]
    results = env.get("HHC_RESULTS", os.path.join(BENCH, "results"))
    logs = os.path.join(results, "logs")
    os.makedirs(logs, exist_ok=True)
    py = sys.executable
    w = str(args.workers)
    params = os.path.join(results, "tuned_params.json")

    def sh(name, cmd):
        log = os.path.join(logs, f"{name}.log")
        print(f"[{time.strftime('%H:%M:%S')}] {name}: {' '.join(cmd)}  (log: {log})", flush=True)
        t0 = time.time()
        with open(log, "a", encoding="utf8") as fh:
            fh.write(f"\n===== {datetime.datetime.now()} {' '.join(cmd)}\n")
            fh.flush()
            r = subprocess.run(cmd, cwd=BENCH, env=env, stdout=fh, stderr=subprocess.STDOUT)
        print(f"    -> exit {r.returncode} after {(time.time() - t0) / 60:.1f} min", flush=True)
        if r.returncode != 0:
            print(f"    !! step failed, see {log}; fix and re-run (finished runs are kept)", flush=True)
            sys.exit(r.returncode)

    for step in args.steps:
        if step == "machine":
            sh("machine", [py, "workstation/bench_machine.py", "--workers", w])
        elif step == "exact":
            sh("exact_sd", [py, "exact_front.py", "S10", "S15", "S20"])
            sh("exact_md", [py, "exact_front_md.py", "D-S8", "D-S10"])
        elif step == "tune":
            cmd = [py, "tune.py", "run", "--runs", tune_runs, "--workers", w, "--fe-factor", fe]
            if args.quick:
                cmd += ["--algos", "NSGA-II", "QMEA-SK"]
            sh("tune_run", cmd)
            sh("tune_analyze", [py, "tune.py", "analyze", "--runs-hint", tune_runs])
        elif step in ("sd", "md"):
            cmd = [py, "run_experiments.py", "--suite", step, "--set", "all", "--runs", runs, "--workers", w,
                   "--fe-factor", fe]
            if os.path.exists(params):
                cmd += ["--params", params]
            inst = sd_inst if step == "sd" else md_inst
            if inst:
                cmd += ["--instances"] + inst
            sh(f"run_{step}", cmd)
        elif step == "real":  # Glasgow real-data instances (needs Data/glasgow/*.csv)
            cmd = [py, "run_experiments.py", "--suite", "real", "--set", "all", "--runs", runs, "--workers", w,
                   "--fe-factor", fe]
            if os.path.exists(params):
                cmd += ["--params", params]
            if args.quick:
                cmd += ["--instances", "GLA-20"]
            sh("run_real", cmd)
            inst = "GLA-20" if args.quick else "GLA-40"
            sh("robustness_real", [py, "robustness.py", inst, "--scenarios", "200" if args.quick else "2000"])
            cv = [py, "continuity_value.py", inst, "--runs", "1" if args.quick else "10", "--workers", w]
            if os.path.exists(params):
                cv += ["--params", params]
            sh("continuity_real", cv)
            sh("insights_real", [py, "insights.py", inst])
        elif step == "analysis":
            big_sd, big_md = (["M40"], ["D-M40"]) if args.quick else (["L80", "G100"], ["D-L80", "D-G100"])
            sh("robustness", [py, "robustness.py"] + big_sd + big_md + ["--scenarios", "200" if args.quick else "2000"])
            cv = [py, "continuity_value.py"] + (["D-S10"] if args.quick else ["D-M40", "D-L80"]) + [
                "--runs", "1" if args.quick else "10", "--workers", w]
            if os.path.exists(params):
                cv += ["--params", params]
            sh("continuity_value", cv)
            sh("insights_sd", [py, "insights.py", "M40" if args.quick else "L80"])
            sh("insights_md", [py, "insights.py", "D-M40" if args.quick else "D-L80"])
            if not args.quick:
                sh("sensitivity", [py, "sensitivity.py", "L80", "--workers", w])
            sh("analyze", [py, "analyze.py"])
        elif step == "pack":
            name = f"hhc_results_{socket.gethostname()}_{time.strftime('%Y%m%d_%H%M')}"
            dest = os.path.join(BENCH, name)
            shutil.make_archive(dest, "zip", root_dir=results)
            print(f"packed {dest}.zip  ({os.path.getsize(dest + '.zip') / 2 ** 20:.1f} MB)", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
