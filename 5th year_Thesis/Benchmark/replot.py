# -*- coding: utf-8 -*-
"""
Redraw the analysis figures from saved result files (no optimisation is re-run).  Useful when results come back
from the workstation without its manuscript folder.

  insights_<inst>.csv        -> figures/insights-<inst>.png
  sensitivity_<inst>.json    -> figures/sensitivity-<inst>.png
  continuity_value.json      -> figures/continuity-value.png
  robustness_<inst>.csv      -> figures/robustness.png

usage: python replot.py
"""
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def insights(path):
    name = os.path.basename(path)[len("insights_"):-4]
    md = name.startswith("D-") or name.startswith("GLA")
    df = pd.read_csv(path).sort_values("satisfaction")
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
    fig.savefig(os.path.join(P.FIGURES, f"insights-{name}.png"), dpi=200)
    plt.close(fig)


def sensitivity(path):
    name = os.path.basename(path)[len("sensitivity_"):-5]
    fronts = json.load(open(path))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, kind, title in ((axes[0], "g", "Centre capacity $g$"), (axes[1], "theta", r"Outsourcing price $l_i=\theta r_i$")):
        keys = sorted([k for k in fronts if k.startswith(kind + "=")], key=lambda k: float(k.split("=")[1]))
        for k, col in zip(keys, ("#4C72B0", "#C44E52", "#55A868")):
            pts = fronts[k]
            lab = k.replace("theta", r"$\theta$").replace("g=", "$g$=")
            ax.plot([s for _, s in pts], [c for c, _ in pts], "-", color=col, lw=1.5, label=lab)
        ax.set_title(title)
        ax.set_xlabel("Total satisfaction")
        ax.set_ylabel("Total operating cost")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(P.FIGURES, f"sensitivity-{name}.png"), dpi=200)
    plt.close(fig)


def continuity(path):
    out = json.load(open(path))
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
    plt.close(fig)


def robustness(paths):
    frames = {os.path.basename(p)[len("robustness_"):-4]: pd.read_csv(p) for p in paths}
    order = [i for i in ("L80", "G100", "D-L80", "D-G100") if i in frames] + sorted(
        set(frames) - {"L80", "G100", "D-L80", "D-G100"})
    ncols = 2 if len(order) == 4 else min(3, len(order))
    nrows = -(-len(order) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.6 * nrows), squeeze=False)
    flat = [ax for row in axes for ax in row]
    for ax in flat[len(order):]:
        ax.set_visible(False)
    for ax, inst in zip(flat, order):
        df = frames[inst]
        for cv, col in zip(sorted(df.cv.unique()), ("#4C72B0", "#DD8452", "#C44E52", "#55A868")):
            s = df[df.cv == cv].sort_values("satisfaction")
            ax.plot(s.satisfaction, s.exp_late_visits, "o-", ms=3, color=col, label=f"CV = {cv:g}")
        ax.set_title(inst)
        ax.set_xlabel("Total satisfaction of the plan")
        ax.set_ylabel("Expected number of late visits")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(P.FIGURES, "robustness.png"), dpi=200)
    plt.close(fig)


def main():
    os.makedirs(P.FIGURES, exist_ok=True)
    for f in glob.glob(P.results("insights_*.csv")):
        insights(f)
        print("insights", f)
    for f in glob.glob(P.results("sensitivity_*.json")):
        sensitivity(f)
        print("sensitivity", f)
    if os.path.exists(P.results("continuity_value.json")):
        continuity(P.results("continuity_value.json"))
        print("continuity value")
    rob = glob.glob(P.results("robustness_*.csv"))
    if rob:
        robustness(rob)
        print("robustness", len(rob))


if __name__ == "__main__":
    main()
