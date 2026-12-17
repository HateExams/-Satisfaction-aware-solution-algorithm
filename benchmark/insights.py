# -*- coding: utf-8 -*-
"""
Managerial insights: structure of the Pareto front found by QMEA-SK on one instance (single- or multi-day).
For every non-dominated solution: cost components, outsourcing, caregivers used, familiarity, skill gap and,
for multi-day instances, the number of distinct caregivers per patient (continuity of care).

usage: python insights.py L80 | D-L80   -> results/insights_<name>.csv, <manuscript>/figures/insights-<name>.png
"""
import json
import os
import random
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402
import run_experiments as R  # noqa: E402
from hhcbench.algorithms import qmeask  # noqa: E402


def breakdown_sd(pb, s):
    from hhcbench import core as C
    fixed = travel = service = fam = gap = 0.0
    served = 0
    for c, r in enumerate(s.routes):
        if not r:
            continue
        fixed += pb.f[c]
        travel += pb.w * C.route_travel(pb, r)
        for i in r:
            service += pb.scost[i][c]
            fam += pb.sat[i][c] - (pb.s[c] - pb.r[i]) / pb.E
            gap += pb.s[c] - pb.r[i]
            served += 1
    return dict(cost=s.cost, satisfaction=s.sat, fixed=fixed, travel=travel, service=service,
                outsourcing=sum(pb.l[i] for i in s.out), n_outsourced=len(s.out),
                caregivers_used=sum(1 for r in s.routes if r), familiar_share=fam / max(1, served),
                mean_skill_gap=gap / max(1, served), caregivers_per_patient=1.0)


def breakdown_md(pb, s):
    from hhcbench import mdcore as M
    fixed = travel = service = gap = 0.0
    fam = served = 0
    seen = {i: set(pb.fam0[i]) for i in pb.pids}
    cg = {i: set() for i in pb.pids}
    for d in range(pb.D):
        today = []
        for c, r in enumerate(s.routes[d]):
            if not r:
                continue
            fixed += pb.f[c]
            travel += pb.w * M.route_travel(pb, r)
            for j in r:
                i = pb.pat[j]
                service += pb.scost[j][c]
                gap += pb.s[c] - pb.r[i]
                fam += c in seen[i]
                cg[i].add(c)
                served += 1
                today.append((i, c))
        for i, c in today:
            seen[i].add(c)
    kept = [i for i in pb.pids if cg[i]]
    return dict(cost=s.cost, satisfaction=s.sat, fixed=fixed, travel=travel, service=service,
                outsourcing=sum(pb.l[i] for i in s.out), n_outsourced=len(s.out),
                caregivers_used=sum(1 for c in range(pb.K) if any(s.routes[d][c] for d in range(pb.D))),
                familiar_share=fam / max(1, served), mean_skill_gap=gap / max(1, served),
                caregivers_per_patient=sum(len(cg[i]) for i in kept) / max(1, len(kept)))


def main(name="L80", seed=1000):
    raw = R.load_raw(name)
    md = IM.is_md(name)
    random.seed(seed)
    pb = R.make_problem(name, raw, 1200)
    params = {}
    pfile = P.results("tuned_params.json")
    if os.path.exists(pfile):
        params = json.load(open(pfile)).get("QMEA-SK", {})
    qmeask(pb, **params)
    bd = breakdown_md if md else breakdown_sd
    df = pd.DataFrame([bd(pb, s) for s in pb.archive.sols]).sort_values("satisfaction")
    df.to_csv(P.results(f"insights_{name}.csv"), index=False)
    cols = ["cost", "satisfaction", "fixed", "travel", "service", "outsourcing", "n_outsourced", "caregivers_used",
            "familiar_share", "mean_skill_gap", "caregivers_per_patient"]
    print(df[cols].round(2).iloc[::max(1, len(df) // 12)].to_string())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    x = df.satisfaction.values
    ax = axes[0]
    ax.stackplot(x, df.fixed, df.travel, df.service, df.outsourcing,
                 labels=["Fixed", "Travel", "Service", "Outsourcing"], alpha=0.8,
                 colors=["#8C8C8C", "#4C72B0", "#55A868", "#C44E52"])
    ax.set_xlabel("Total satisfaction")
    ax.set_ylabel("Cost component")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8, frameon=False)
    ax = axes[1]
    ax.plot(x, df.n_outsourced, "o-", ms=3, color="#C44E52", label="Outsourced patients")
    ax.plot(x, df.caregivers_used, "s-", ms=3, color="#4C72B0", label="Caregivers used")
    ax.set_xlabel("Total satisfaction")
    ax.set_ylabel("Count")
    ax2 = ax.twinx()
    ax2.plot(x, df.mean_skill_gap, "^-", ms=3, color="#55A868", label="Mean skill gap $s_k-r_i$")
    ax2.plot(x, df.familiar_share, "d-", ms=3, color="#8172B3", label="Share of familiar visits")
    if md:
        ax2.plot(x, df.caregivers_per_patient, "x-", ms=3, color="#DD8452", label="Caregivers per patient")
    ax2.set_ylabel("Gap / share / caregivers per patient" if md else "Mean skill gap / share")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(P.FIGURES, exist_ok=True)
    fig_path = os.path.join(P.FIGURES, f"insights-{name}.png")
    fig.savefig(fig_path, dpi=200)
    print("saved", fig_path)


if __name__ == "__main__":
    main(*(sys.argv[1:2] or ["L80"]))
