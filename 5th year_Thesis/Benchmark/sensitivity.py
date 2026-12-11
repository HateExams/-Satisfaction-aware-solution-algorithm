# -*- coding: utf-8 -*-
"""
Sensitivity of the Pareto front to the centre capacity g and to the outsourcing price (l_i = theta * r_i).
QMEA-SK, 5 runs per setting, union front per setting.

usage: python sensitivity.py L80   -> results/sensitivity_L80.json, ../Manuscript/figures/sensitivity-L80.png
"""
import copy
import json
import os
import random
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances as I  # noqa: E402
from hhcbench import core as C  # noqa: E402
from hhcbench.algorithms import qmeask  # noqa: E402


def _run(args):
    name, kind, value, seed = args
    raw = copy.deepcopy(I.get(name))
    if kind == "g":
        raw["g"] = int(value)
    random.seed(seed)
    pb = C.Problem(raw)
    if kind == "theta":  # outsourcing price per skill grade (base 50)
        for i in pb.I2:
            pb.l[i] = float(value) * pb.r[i]
    qmeask(pb)
    return kind, value, seed, pb.archive.points()


def nd(points):
    pts = sorted(set(points), key=lambda p: (p[0], -p[1]))
    out, best = [], -1e18
    for c, s in pts:
        if s > best + 1e-9:
            out.append((c, s))
            best = s
    return out


def main(name="L80", runs=5, workers=2):
    n = len(I.get(name)["patients"])
    g0 = I.get(name)["g"]
    settings = [("g", g) for g in (g0 - 5, g0, min(n, g0 + 5))] + [("theta", t) for t in (30, 70)]
    jobs = [(name, k, v, 1000 + r) for k, v in settings for r in range(runs)]
    with Pool(workers) as pool:
        res = pool.map(_run, jobs)
    fronts = {}
    for k, v, _, pts in res:
        fronts.setdefault(f"{k}={v}", []).extend(pts)
    fronts = {k: nd(v) for k, v in fronts.items()}
    fronts["theta=50"] = fronts[f"g={g0}"]
    out = P.results(f"sensitivity_{name}.json")
    json.dump(fronts, open(out, "w"), indent=1)
    for k, v in fronts.items():
        print(k, "points", len(v), "min cost", round(v[0][0], 2), "(sat", v[0][1], ") max sat", v[-1][1],
              "(cost", round(v[-1][0], 2), ")")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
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
    path = os.path.join(P.FIGURES, f"sensitivity-{name}.png")
    fig.savefig(path, dpi=200)
    print("saved", out, path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("instance", nargs="?", default="L80")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2)
    a_ = ap.parse_args()
    main(a_.instance, runs=a_.runs, workers=a_.workers)
