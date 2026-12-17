# -*- coding: utf-8 -*-
"""
Run the benchmark (parallel, resumable).  One JSON file per (instance, algorithm, run) in results/raw
(or $HHC_RAW_DIR).

examples
  python run_experiments.py --suite sd --set main --runs 20                 # single-day comparison
  python run_experiments.py --suite md --set main --runs 20                 # multi-day comparison
  python run_experiments.py --suite all --set all --runs 20 --params results/tuned_params.json
  python run_experiments.py --algos QMEA-SK NSGA-II --instances S10 D-S8 --runs 2 --workers 2
"""
import argparse
import json
import os
import random
import sys
import time
import traceback
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances as I  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402
from hhcbench import core as C  # noqa: E402
from hhcbench import mdcore as M  # noqa: E402
from hhcbench.algorithms import ALGORITHMS, MAIN, ABLATION  # noqa: E402

RAW_DIR = P.RAW
SUITES = {"sd": I.ALL_INSTANCES, "md": IM.MD_INSTANCES, "real": IM.REAL_INSTANCES}


def load_raw(inst):
    return IM.get(inst) if IM.is_md(inst) else I.get(inst)


def make_problem(inst, raw, fe_factor):
    if IM.is_md(inst):
        return M.MDProblem(raw, fe_max=int(fe_factor * len(raw["visits"])))
    return C.Problem(raw, fe_max=int(fe_factor * len(raw["patients"])))


def check(inst, raw, pb, s):
    v = IM.validate(raw, s.route_dict(pb)) if IM.is_md(inst) else I.validate(raw, s.route_dict(pb))
    assert v["feasible"], (inst, v["violations"][:3])
    assert abs(v["cost"] - s.cost) < 1e-6 and abs(v["sat"] - s.sat) < 1e-6, (v["cost"], s.cost, v["sat"], s.sat)


def job_path(inst, algo, run, raw_dir=None):
    return os.path.join(raw_dir or RAW_DIR, f"{inst}__{algo.replace('/', '_')}__{run:02d}.json")


def run_job(args):
    inst, algo, run, fe_factor, params, raw_dir, tag = args
    path = job_path(inst, tag or algo, run, raw_dir)
    if os.path.exists(path):
        return path, "skip", 0.0
    try:
        raw = load_raw(inst)
        seed = 1000 + run
        random.seed(seed)
        pb = make_problem(inst, raw, fe_factor)
        t0 = time.process_time()
        info = ALGORITHMS[algo](pb, **(params or {}))
        cpu = time.process_time() - t0
        sols = pb.archive.sols
        for s in sols:  # independent feasibility / objective check of everything we report
            check(inst, raw, pb, s)
        out = dict(instance=inst, algorithm=tag or algo, base_algorithm=algo, params=params or {}, run=run,
                   seed=seed, fe_max=pb.fe_max, fe_used=pb.fe, cpu_s=cpu, front=pb.archive.points(),
                   checkpoints=pb.ck_pts, info=info,
                   plans=[dict(cost=s.cost, sat=s.sat, routes=s.route_dict(pb), out=sorted(s.out)) for s in sols])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf8") as fh:
            json.dump(out, fh)
        os.replace(tmp, path)
        return path, "ok", cpu
    except Exception:
        return path, "ERROR\n" + traceback.format_exc(), 0.0


def run_jobs(jobs, workers, log=print):
    todo = [j for j in jobs if not os.path.exists(job_path(j[0], j[6] or j[1], j[2], j[5]))]
    log(f"{len(jobs)} jobs, {len(todo)} to run, {workers} workers")
    t0 = time.time()
    done = errors = 0
    with Pool(workers) as pool:
        for path, status, cpu in pool.imap_unordered(run_job, todo):
            done += 1
            name = os.path.basename(path)
            if status.startswith("ERROR"):
                errors += 1
                log(f"[{done}/{len(todo)}] {name}: {status}")
            else:
                log(f"[{done}/{len(todo)}] {name}: {status} {cpu:.1f}s  (elapsed {time.time() - t0:.0f}s)")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["sd", "md", "real", "all"], default="sd")
    ap.add_argument("--set", choices=["main", "ablation", "all"], default="main")
    ap.add_argument("--algos", nargs="*")
    ap.add_argument("--instances", nargs="*")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--fe-factor", type=float, default=1200)
    ap.add_argument("--params", help="JSON file {algorithm: {param: value}} (e.g. results/tuned_params.json)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()
    algos = args.algos or {"main": MAIN, "ablation": ABLATION, "all": list(dict.fromkeys(MAIN + ABLATION))}[args.set]
    if args.instances:
        insts = args.instances
    else:
        insts = SUITES["sd"] + SUITES["md"] + SUITES["real"] if args.suite == "all" else SUITES[args.suite]
    params = json.load(open(args.params)) if args.params else {}
    os.makedirs(RAW_DIR, exist_ok=True)
    for name in insts:  # materialise instance files once (avoids races between workers)
        load_raw(name)

    def size(x):
        r = load_raw(x)
        return len(r["visits"]) if IM.is_md(x) else len(r["patients"])

    def prm(a):  # ablations inherit the tuned parameters of QMEA-SK
        return params.get(a) or (params.get("QMEA-SK") if a.startswith("QMEA-SK") else None) or {}

    jobs = [(i, a, r, args.fe_factor, prm(a), RAW_DIR, None) for i in sorted(insts, key=lambda x: -size(x))
            for r in range(args.runs) for a in algos]
    errors = run_jobs(jobs, args.workers, lambda m: print(m, flush=True))
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
