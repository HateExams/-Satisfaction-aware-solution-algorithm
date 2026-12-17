# -*- coding: utf-8 -*-
"""
Fingerprint and benchmark the machine that runs the experiments.

Writes results/machine_<host>.json with: OS, CPU model, cores, RAM, Python and package versions, single-run speed
(fitness evaluations per second for the single-day and the multi-day model), parallel efficiency with W workers,
and an estimate of the wall-clock time of the full experiment plan of run_all.py.

usage: python workstation/bench_machine.py [--workers W]
"""
import argparse
import json
import os
import platform
import random
import socket
import subprocess
import sys
import time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.normpath(os.path.join(HERE, ".."))
sys.path.insert(0, BENCH)
from hhcbench import paths as P  # noqa: E402


def cpu_model():
    try:
        if sys.platform.startswith("win"):
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor).Name"], capture_output=True, text=True).stdout
            return out.strip().splitlines()[0]
        if sys.platform == "darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def physical_cores():
    try:
        if sys.platform.startswith("win"):
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                                 capture_output=True, text=True).stdout
            return int(out.strip())
        out = subprocess.run(["lscpu", "-p=Core,Socket"], capture_output=True, text=True).stdout
        cores = {tuple(l.split(",")) for l in out.splitlines() if l and not l.startswith("#")}
        return len(cores) or None
    except Exception:
        return None


def ram_gb():
    try:
        if sys.platform.startswith("win"):
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"], capture_output=True,
                                 text=True).stdout
            return round(int(out.strip()) / 2 ** 30, 1)
        with open("/proc/meminfo") as fh:
            return round(int(fh.readline().split()[1]) / 2 ** 20, 1)
    except Exception:
        return None


def speed_test(args):
    """fitness evaluations per CPU second of QMEA-SK on a fixed budget"""
    model, inst, fe = args
    import run_experiments as R
    from hhcbench.algorithms import ALGORITHMS
    raw = R.load_raw(inst)
    random.seed(1)
    pb = R.make_problem(inst, raw, 1200)
    pb.fe_max = fe
    t0 = time.perf_counter()
    ALGORITHMS["QMEA-SK"](pb)
    return model, inst, pb.fe / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    import numpy, pandas, scipy, matplotlib
    info = dict(host=socket.gethostname(), os=platform.platform(), cpu=cpu_model(), logical_cpus=os.cpu_count(),
                physical_cores=physical_cores(), ram_gb=ram_gb(), python=sys.version.split()[0],
                packages={m.__name__: m.__version__ for m in (numpy, pandas, scipy, matplotlib)},
                workers=args.workers, date=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps(info, indent=1), flush=True)
    tests = [("single-day", "L80", 20000), ("multi-day", "D-M40", 20000)]
    single = {}
    for t in tests:
        speed_test((t[0], t[1], 2000))  # warm-up (instance loading, caches)
        model, inst, eps = speed_test(t)
        single[model] = eps
        print(f"single process: {model:10s} {inst:6s} {eps:9.0f} FE/s", flush=True)
    with Pool(args.workers) as pool:  # all workers busy at once
        t0 = time.perf_counter()
        res = pool.map(speed_test, [tests[k % 2] for k in range(args.workers)])
        wall = time.perf_counter() - t0
    par = {m: sum(e for mm, _, e in res if mm == m) / max(1, sum(1 for mm, _, _ in res if mm == m)) for m in single}
    eff = {m: par[m] / single[m] for m in single}
    print(f"parallel ({args.workers} workers): per-process speed {par}, efficiency {eff}", flush=True)
    # rough estimate of the full plan (run_all.py defaults): FE budget per run and per-FE cost scaling with size
    import run_experiments as R
    from hhcbench import instances as I, instances_md as IM
    import tune
    from hhcbench.algorithms import MAIN, ABLATION
    n_algos = len(set(MAIN + ABLATION))
    cpu_s = 0.0
    ref = {"single-day": len(I.get("L80")["patients"]), "multi-day": len(IM.get("D-M40")["visits"])}
    for inst in I.ALL_INSTANCES + IM.MD_INSTANCES + tune.TUNE_INSTANCES:
        raw = R.load_raw(inst)
        model = "multi-day" if IM.is_md(inst) else "single-day"
        n = len(raw["visits"]) if model == "multi-day" else len(raw["patients"])
        per_fe = (1.0 / par[model]) * (n / ref[model])  # evaluation cost grows ~linearly with size
        runs = 20 * n_algos if inst not in tune.TUNE_INSTANCES else 16 * len(tune.DESIGNS) * 5
        cpu_s += runs * 1200 * n * per_fe
    info.update(single_process_fe_per_s=single, parallel_fe_per_s=par, parallel_efficiency=eff,
                estimated_total_cpu_hours=round(cpu_s / 3600, 1),
                estimated_wall_hours=round(cpu_s / 3600 / args.workers, 1))
    print(f"estimated full plan: {info['estimated_total_cpu_hours']} CPU-hours, "
          f"about {info['estimated_wall_hours']} hours wall time with {args.workers} workers", flush=True)
    out = P.results(f"machine_{info['host']}.json")
    json.dump(info, open(out, "w"), indent=1)
    print("saved", out)


if __name__ == "__main__":
    main()
