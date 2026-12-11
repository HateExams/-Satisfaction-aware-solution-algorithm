# -*- coding: utf-8 -*-
"""
Value of modelling endogenous familiarity (multi-day model).

For each instance, QMEA-SK is run (i) on the true model, where familiarity is learned through visits, and (ii) on
a static model, where familiarity comes only from the history p0 (what a planner would assume without the
extension).  Plans of (ii) are re-evaluated under the true model.  Reported: HV ratio of both fronts against their
union, satisfaction gap at equal cost, and continuity statistics (distinct caregivers per patient, share of
familiar visits) of the extreme plans.

usage: python continuity_value.py D-M40 D-L80 [--runs 5] [--workers W]
       -> results/continuity_value.json, ../Manuscript/figures/continuity-value.png
"""
import argparse
import json
import os
import random
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402
from hhcbench import mdcore as M  # noqa: E402
from hhcbench.algorithms import qmeask  # noqa: E402


def continuity_stats(pb, sol):
    cg = {i: set() for i in pb.pids}
    fam = tot = 0
    seen = {i: set(pb.fam0[i]) for i in pb.pids}
    for d in range(pb.D):
        today = []
        for c, r in enumerate(sol.routes[d]):
            for j in r:
                i = pb.pat[j]
                cg[i].add(c)
                fam += c in seen[i]
                tot += 1
                today.append((i, c))
        for i, c in today:
            seen[i].add(c)
    kept = [i for i in pb.pids if cg[i]]
    return dict(caregivers_per_patient=sum(len(cg[i]) for i in kept) / max(1, len(kept)),
                familiar_share=fam / max(1, tot))


def _run(args):
    inst, static, seed, params = args
    raw = IM.get(inst)
    random.seed(seed)
    pb = M.MDProblem(raw, static_fam=static)
    qmeask(pb, **params)
    true = M.MDProblem(raw)  # re-evaluate under the true (endogenous) model
    pts, stats = [], []
    for s in pb.archive.sols:
        t = s.copy()
        M.evaluate(true, t)
        pts.append((t.cost, t.sat))
        stats.append(continuity_stats(true, t))
    return inst, static, pts, stats


def nd(points):
    pts = sorted(points, key=lambda p: (p[0], -p[1]))
    out, best = [], -1e18
    for c, s in pts:
        if s > best + 1e-9:
            out.append((c, s))
            best = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--params", default=None)
    args = ap.parse_args()
    params = {}
    if args.params and os.path.exists(args.params):
        params = json.load(open(args.params)).get("QMEA-SK", {})
    import analyze as A
    jobs = [(i, st, 1000 + r, params) for i in args.instances for st in (False, True) for r in range(args.runs)]
    with Pool(args.workers) as pool:
        res = pool.map(_run, jobs)
    out = {}
    for inst in args.instances:
        dyn = nd([p for i, st, pts, _ in res if i == inst and not st for p in pts])
        sta = nd([p for i, st, pts, _ in res if i == inst and st for p in pts])
        ref = nd(dyn + sta)
        N = A.Norm(ref)
        hv_ref = A.hv(N(ref))
        stats = {lab: [s for i, st, _, ss in res if i == inst and st == flag for s in ss]
                 for lab, flag in (("endogenous", False), ("static", True))}
        out[inst] = dict(front_endogenous=dyn, front_static=sta, hv_endogenous=A.hv(N(dyn)) / hv_ref,
                         hv_static=A.hv(N(sta)) / hv_ref,
                         max_sat_endogenous=max(s for _, s in dyn), max_sat_static=max(s for _, s in sta),
                         mean_caregivers_per_patient={k: sum(x["caregivers_per_patient"] for x in v) / len(v)
                                                      for k, v in stats.items()},
                         mean_familiar_share={k: sum(x["familiar_share"] for x in v) / len(v)
                                              for k, v in stats.items()})
        print(inst, {k: v for k, v in out[inst].items() if not k.startswith("front")}, flush=True)
    path = P.results("continuity_value.json")
    merged = json.load(open(path)) if os.path.exists(path) else {}
    merged.update(out)  # keep results of other instances
    out = merged
    json.dump(out, open(path, "w"), indent=1)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(out), figsize=(5 * len(out), 3.6), squeeze=False)
    for ax, (inst, d) in zip(axes[0], out.items()):
        for key, lab, col in (("front_endogenous", "planned with endogenous familiarity", "#C44E52"),
                              ("front_static", "planned with static familiarity", "#4C72B0")):
            pts = d[key]
            ax.plot([s for _, s in pts], [c for c, _ in pts], "o-", ms=3, color=col, label=lab)
        ax.set_title(inst)
        ax.set_xlabel("Total satisfaction (true model)")
        ax.set_ylabel("Total operating cost")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(P.FIGURES, "continuity-value.png"), dpi=200)
    print("saved")


if __name__ == "__main__":
    main()
