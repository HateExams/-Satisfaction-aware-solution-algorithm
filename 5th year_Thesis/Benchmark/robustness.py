# -*- coding: utf-8 -*-
"""
Robustness of Pareto plans under stochastic travel times (traffic uncertainty, e.g. Ho Chi Minh City).

Every plan on the final front of an algorithm (non-dominated union over its runs) is replayed under S travel-time
scenarios: each arc's travel time is multiplied by an independent log-normal factor with mean 1 and coefficient
of variation CV.  Caregivers wait when early; a visit is late if its service starts after L_v (the plan itself is
not re-optimised).  Reported per plan: probability that every visit is on time, expected number of late visits,
expected total lateness.

usage: python robustness.py L80 D-L80 [--algo QMEA-SK] [--cv 0.1 0.2 0.3] [--scenarios 1000]
       -> results/robustness_<instance>.csv, ../Manuscript/figures/robustness.png
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
import run_experiments as R  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402

RAW = P.RAW


def front_plans(inst, algo):
    plans = []
    for f in glob.glob(os.path.join(RAW, f"{inst}__{algo.replace('/', '_')}__*.json")):
        d = json.load(open(f, encoding="utf8"))
        plans += d.get("plans", [])
    plans.sort(key=lambda p: (p["cost"], -p["sat"]))
    nd, best = [], -1e18
    for p in plans:
        if p["sat"] > best + 1e-9:
            nd.append(p)
            best = p["sat"]
    return nd


def daily_routes(inst, pb, plan):
    """[(caregiver index, day, [visit ids])] for both models"""
    out = []
    if IM.is_md(inst):
        for d, day in plan["routes"].items():
            for k, seq in day.items():
                out.append((pb.cid.index(int(k)), int(d), seq))
    else:
        for k, seq in plan["routes"].items():
            out.append((pb.cid.index(int(k)), 0, seq))
    return out


def simulate(inst, pb, plan, cv, S, rng):
    sigma = np.sqrt(np.log(1 + cv ** 2))
    mu = -0.5 * sigma ** 2
    md = IM.is_md(inst)
    late_visits = np.zeros(S)
    lateness = np.zeros(S)
    for c, d, seq in daily_routes(inst, pb, plan):
        t = np.full(S, pb.start(c, d) if md else 0.0)
        last = 0
        for j in seq:
            loc = pb.pat[j] if md else j
            mult = rng.lognormal(mu, sigma, S)
            t = t + pb.T[last][loc] * mult
            t = np.maximum(t, pb.e[j])
            lt = t - pb.L[j]
            late_visits += lt > 1e-9
            lateness += np.maximum(lt, 0.0)
            t = t + pb.dur[j][c]
            last = loc
    return float(np.mean(late_visits == 0)), float(late_visits.mean()), float(lateness.mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--algo", default="QMEA-SK")
    ap.add_argument("--cv", nargs="+", type=float, default=[0.1, 0.2, 0.3])
    ap.add_argument("--scenarios", type=int, default=1000)
    args = ap.parse_args()
    import pandas as pd
    rng = np.random.default_rng(2026)
    frames = {}
    for inst in args.instances:
        raw = R.load_raw(inst)
        pb = R.make_problem(inst, raw, 1200)
        rows = []
        for p in front_plans(inst, args.algo):
            for cv in args.cv:
                on_time, n_late, late = simulate(inst, pb, p, cv, args.scenarios, rng)
                rows.append(dict(instance=inst, cost=p["cost"], satisfaction=p["sat"], cv=cv, p_on_time=on_time,
                                 exp_late_visits=n_late, exp_lateness_min=late))
        df = pd.DataFrame(rows)
        df.to_csv(P.results(f"robustness_{inst}.csv"), index=False)
        frames[inst] = df
        print(inst, "plans", df.groupby("cv").size().iloc[0] if len(df) else 0)
        print(df.groupby("cv")[["p_on_time", "exp_late_visits"]].describe().round(3).to_string())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(frames), figsize=(5 * len(frames), 3.6), squeeze=False)
    for ax, (inst, df) in zip(axes[0], frames.items()):
        for cv, col in zip(args.cv, ("#4C72B0", "#DD8452", "#C44E52", "#55A868")):
            s = df[df.cv == cv].sort_values("satisfaction")
            ax.plot(s.satisfaction, s.exp_late_visits, "o-", ms=3, color=col, label=f"CV = {cv:g}")
        ax.set_title(inst)
        ax.set_xlabel("Total satisfaction of the plan")
        ax.set_ylabel("Expected number of late visits")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(P.FIGURES, "robustness.png")
    fig.savefig(path, dpi=200)
    print("saved", path)


if __name__ == "__main__":
    main()
