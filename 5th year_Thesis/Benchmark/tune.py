# -*- coding: utf-8 -*-
"""
Taguchi parameter tuning of every algorithm (and sensitivity study of QMEA-SK) on the tuning instances
T60, T120 (single-day) and D-T60 (multi-day), which are never used in the reported comparison.

Each algorithm has 2-4 factors with 4 levels.  Configurations follow the L16(4^5) orthogonal array
(constructed over GF(4) and checked for orthogonality); two-factor designs are the full 4x4 factorial,
which is the same set of 16 runs.  Response = mean HV ratio over the tuning instances and runs, with each
instance's reference front taken as the non-dominated union of all tuning runs of all algorithms.

usage
  python tune.py run --runs 5 [--workers 31] [--algos ...]     # results/tuning_l16/*.json
  python tune.py analyze                                         # results/tuned_params.json + tables/figure
"""
import argparse
import glob
import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
import run_experiments as R  # noqa: E402

TUNE_DIR = P.TUNE
TUNE_INSTANCES = ["T60", "T120", "D-T60"]

DESIGNS = {
    "NSGA-II": {"N": [50, 75, 100, 150], "pm": [0.25, 0.5, 0.8, 1.0]},
    "MOEA/D": {"N": [50, 75, 100, 150], "pm": [0.25, 0.5, 0.8, 1.0], "T": [8, 12, 16, 20]},
    "SPEA2": {"N": [50, 75, 100, 150], "pm": [0.25, 0.5, 0.8, 1.0]},
    "IMOABC": {"N": [25, 50, 75, 100], "limit": [25, 100, 500, 1500]},
    "QMOEA": {"N": [50, 100, 150, 200], "pls": [0.2, 0.4, 0.6, 0.8]},
    "MO-ALNS": {"seg": [50, 100, 200, 400], "react": [0.05, 0.1, 0.2, 0.4]},
    "QMEA-K": {"N": [30, 50, 75, 100], "alpha": [0.2, 0.4, 0.6, 0.8], "beta": [5, 10, 15, 20],
               "T": [10, 15, 20, 25]},
    "QMEA-SK": {"N": [30, 50, 75, 100], "alpha": [0.2, 0.4, 0.6, 0.8], "beta": [5, 10, 15, 20],
                "eps": [0.05, 0.1, 0.15, 0.3]},
}


# ---------------------------------------------------------------------------- orthogonal array
def _gf4_mul(a, b):
    if a == 0 or b == 0:
        return 0
    log = {1: 0, 2: 1, 3: 2}
    exp = [1, 2, 3]
    return exp[(log[a] + log[b]) % 3]


def l16():
    """L16(4^5): rows (a, b) in GF(4)^2, columns a, b, a+b, a+2b, a+3b (addition = XOR)."""
    rows = []
    for a in range(4):
        for b in range(4):
            rows.append([a, b, a ^ b, a ^ _gf4_mul(2, b), a ^ _gf4_mul(3, b)])
    for c1, c2 in itertools.combinations(range(5), 2):  # strength-2 orthogonality check
        pairs = {(r[c1], r[c2]) for r in rows}
        assert len(pairs) == 16, "not orthogonal"
    return rows


def configs(algo):
    factors = list(DESIGNS[algo])
    out = []
    for k, row in enumerate(l16()):
        cfg = {f: DESIGNS[algo][f][row[i]] for i, f in enumerate(factors)}
        out.append((k, cfg, [row[i] for i in range(len(factors))]))
    return out


def expand(algo, cfg):
    """map design factors to algorithm keyword arguments"""
    kw = dict(cfg)
    if algo == "SPEA2":
        kw["NA"] = kw["N"]
    if algo == "QMEA-SK" and "eps" in kw:
        e = kw.pop("eps")
        kw["eps_fw"] = kw["eps_op"] = e
    return kw


def tag(algo, k):
    return f"{algo}#c{k:02d}"


# ---------------------------------------------------------------------------- run
def run(args):
    algos = args.algos or list(DESIGNS)
    for name in TUNE_INSTANCES:
        R.load_raw(name)
    jobs = []
    for algo in algos:
        for k, cfg, _ in configs(algo):
            for inst in TUNE_INSTANCES:
                for r in range(args.runs):
                    jobs.append((inst, algo, r, args.fe_factor, expand(algo, cfg), TUNE_DIR, tag(algo, k)))
    jobs.sort(key=lambda j: j[0] != "T120")  # longest instance first
    errors = R.run_jobs(jobs, args.workers, lambda m: print(m, flush=True))
    sys.exit(1 if errors else 0)


# ---------------------------------------------------------------------------- analyze
def analyze(args):
    import numpy as np
    import pandas as pd
    import analyze as A
    runs = [json.load(open(f, encoding="utf8")) for f in glob.glob(os.path.join(TUNE_DIR, "*.json"))]
    refs, _ = A.reference_fronts(runs)
    m = A.run_metrics(runs, refs)
    m["algo"] = m.algorithm.str.split("#").str[0]
    m["cfg"] = m.algorithm.str.split("#c").str[1].astype(int)
    tuned, rows = {}, []
    for algo in DESIGNS:
        sub = m[m.algo == algo]
        if sub.empty:
            continue
        resp = sub.groupby("cfg").hv.mean()
        best = int(resp.idxmax())
        cfgs = {k: (cfg, lv) for k, cfg, lv in configs(algo)}
        tuned[algo] = expand(algo, cfgs[best][0])
        for f_idx, f in enumerate(DESIGNS[algo]):
            for lv, val in enumerate(DESIGNS[algo][f]):
                ks = [k for k, (cfg, lvs) in cfgs.items() if lvs[f_idx] == lv]
                rows.append(dict(algorithm=algo, factor=f, level=lv + 1, value=val, mean_hv=resp.reindex(ks).mean()))
        print(f"{algo:8s} best config c{best:02d} {cfgs[best][0]}  mean HV {resp.max():.4f}  "
              f"(worst {resp.min():.4f})")
    out = P.results("tuned_params.json")
    json.dump(tuned, open(out, "w"), indent=1)
    eff = pd.DataFrame(rows)
    eff.to_csv(P.results("tuning_main_effects.csv"), index=False)
    # LaTeX: tuned parameters + main effects (delta = range of level means, larger = more influential)
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{Taguchi tuning: levels, selected values and influence of each parameter.}",
             r"\label{tab:taguchi}", r"\begin{tabular}{@{}llllrr@{}}", r"\toprule",
             r"Algorithm & Parameter & Levels & Selected & $\Delta$ & Rank \\", r"\midrule"]
    for algo in DESIGNS:
        e = eff[eff.algorithm == algo]
        if e.empty:
            continue
        deltas = {f: e[e.factor == f].mean_hv.max() - e[e.factor == f].mean_hv.min() for f in DESIGNS[algo]}
        order = sorted(deltas, key=lambda f: -deltas[f])
        for k, f in enumerate(DESIGNS[algo]):
            sel = tuned[algo].get(f, tuned[algo].get("eps_op") if f == "eps" else None)
            name = {"pm": "$p_m$", "alpha": r"$\alpha_A$", "beta": r"$\beta_A$", "eps": r"$\varepsilon$",
                    "pls": "LS rate", "react": "Reaction factor", "seg": "Segment length",
                    "limit": "Limit"}.get(f, f"${f}$" if len(f) == 1 else f)
            lv = ", ".join(str(v) for v in DESIGNS[algo][f])
            first = algo if k == 0 else ""  # algorithm name only on the first row of its group
            lines.append(f"{first} & {name} & {lv} & {sel} & {deltas[f]:.4f} & {order.index(f) + 1} \\\\")
        lines.append(r"\addlinespace")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.95\linewidth}", r"\footnotesize",
              r"Notes: Sixteen configurations per algorithm (L16 orthogonal array), " + str(args.runs_hint) +
              r" runs on each of T60, T120 and D-T60. $\Delta$ is the range of the mean HV ratio over the four levels "
              r"of a parameter (main effect); rank 1 is the most influential parameter.", r"\end{minipage}",
              r"\end{table}"]
    with open(os.path.join(A.TAB, "taguchi.tex"), "w", encoding="utf8") as fh:
        fh.write("\n".join(lines) + "\n")
    # main-effects plot of QMEA-SK (sensitivity study)
    e = eff[eff.algorithm == "QMEA-SK"]
    if not e.empty:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fs = list(DESIGNS["QMEA-SK"])
        fig, axes = plt.subplots(1, len(fs), figsize=(3.2 * len(fs), 3.0), sharey=True)
        lab = {"N": "Population size $N$", "alpha": r"$\alpha_A$", "beta": r"$\beta_A$", "eps": r"$\varepsilon$"}
        for ax, f in zip(axes, fs):
            s = e[e.factor == f]
            ax.plot(range(4), s.mean_hv.values, "o-", color="#C44E52")
            ax.set_xticks(range(4))
            ax.set_xticklabels([str(v) for v in s.value.values])
            ax.set_xlabel(lab[f])
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("Mean HV ratio")
        fig.tight_layout()
        fig.savefig(os.path.join(A.FIG, "sensitivity-qmeask.png"), dpi=200)
    print("saved", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--fe-factor", type=float, default=1200)
    p.add_argument("--algos", nargs="*")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    p = sub.add_parser("analyze")
    p.add_argument("--runs-hint", type=int, default=5)
    a = ap.parse_args()
    run(a) if a.cmd == "run" else analyze(a)
