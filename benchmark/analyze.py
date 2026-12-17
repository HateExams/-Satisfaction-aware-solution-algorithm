# -*- coding: utf-8 -*-
"""
Metrics, statistics, tables (LaTeX + Excel) and figures from results/raw, for both suites:
  sd : single-day instances S10 ... G200
  md : multi-day instances with endogenous familiarity D-S8 ... D-G100 (and GLA-* if present)

Reference front per instance
  S10, S15, S20, D-S8, D-S10 : exact Pareto fronts (exact_front.py, exact_front_md.py; own computation)
  others                     : non-dominated union of every run of every algorithm
Normalisation: ideal / nadir of the reference front; HV reference point (1.1, 1.1).

usage: python analyze.py     -> results/summary_<suite>.xlsx, <manuscript>/tables/*.tex, <manuscript>/figures/*.png
"""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances as I  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402
from hhcbench.algorithms import MAIN, ABLATION  # noqa: E402

RAW = P.RAW
MS = P.MANUSCRIPT
TAB = P.TABLES
FIG = P.FIGURES
PROPOSED = "QMEA-SK"
INF = float("inf")
ORDER = I.ALL_INSTANCES + IM.MD_INSTANCES + IM.REAL_INSTANCES
SUITE_INSTANCES = {"sd": I.ALL_INSTANCES, "md": IM.MD_INSTANCES + IM.REAL_INSTANCES}
SMALL = {"sd": ["S10", "S15", "S20"], "md": ["D-S8", "D-S10"]}
FIG_FRONTS = {"sd": ["S20", "L80", "G200"], "md": ["D-S10", "D-L80", "D-G100", "GLA-40"]}
FIG_CONV = {"sd": ["M60", "L80", "G150", "G200"], "md": ["D-M40", "D-M60", "D-L80", "D-G100"]}
FIG_BOX = {"sd": ["M40", "G100", "G200"], "md": ["D-M40", "D-L80", "D-G100"]}


# ---------------------------------------------------------------------------- metrics
def nd(points):
    pts = sorted(set((round(c, 6), round(s, 6)) for c, s in points), key=lambda p: (p[0], -p[1]))
    out, best = [], -INF
    for c, s in pts:
        if s > best + 1e-9:
            out.append((c, s))
            best = s
    return out


class Norm:
    def __init__(self, ref):
        cs, ss = [c for c, _ in ref], [s for _, s in ref]
        self.c0, self.c1 = min(cs), max(cs)
        self.s0, self.s1 = min(ss), max(ss)
        self.dc = max(self.c1 - self.c0, 1e-9)
        self.ds = max(self.s1 - self.s0, 1e-9)

    def __call__(self, pts):
        return [((c - self.c0) / self.dc, (self.s1 - s) / self.ds) for c, s in pts]


def hv(npts, ref=1.1):
    v, by = 0.0, ref
    for x, y in sorted(npts):
        if x < ref and y < by:
            v += (ref - x) * (by - y)
            by = y
    return v


def igd_plus(napprox, nref):
    if not napprox:
        return INF
    return float(np.mean([min(math.hypot(max(a[0] - r[0], 0), max(a[1] - r[1], 0)) for a in napprox)
                          for r in nref]))


def found_share(front, ref, tol=0.01):
    return float(np.mean([any(abs(c - rc) <= tol and abs(s - rs) < 1e-6 for c, s in front) for rc, rs in ref]))


# ---------------------------------------------------------------------------- loading
def load(raw_dir=None):
    rows = []
    for f in glob.glob(os.path.join(raw_dir or RAW, "*.json")):
        with open(f, encoding="utf8") as fh:
            rows.append(json.load(fh))
    return rows


def exact_fronts():
    ex = {}
    for name in ("exact_fronts.json", "exact_fronts_md.json"):
        path = os.path.join(P.RESULTS, name)
        if os.path.exists(path):
            d = json.load(open(path))
            d.pop("_meta", None)
            ex.update(d)
    return ex


def reference_fronts(runs):
    exact = exact_fronts()
    pool = defaultdict(list)
    for d in runs:
        pool[d["instance"]] += [tuple(p) for p in d["front"]]
    refs, kind = {}, {}
    for inst in pool:
        if inst in exact:
            refs[inst] = nd([(p["cost"], p["sat"]) for p in exact[inst]])
            kind[inst] = "exact"
        else:
            refs[inst] = nd(pool[inst])
            kind[inst] = "best known"
    return refs, kind


def run_metrics(runs, refs):
    out = []
    for d in runs:
        inst = d["instance"]
        ref = refs[inst]
        N = Norm(ref)
        nref = N(ref)
        hv_ref = hv(nref)
        front = [tuple(p) for p in d["front"]]
        nf = N(front)
        out.append(dict(instance=inst, algorithm=d["algorithm"], run=d["run"], cpu_s=d["cpu_s"],
                        hv=hv(nf) / hv_ref, igd=igd_plus(nf, nref), n_front=len(front),
                        found=found_share(front, ref),
                        min_cost=min(c for c, _ in front) if front else np.nan,
                        max_sat=max(s for _, s in front) if front else np.nan,
                        ck_hv=[hv(N([tuple(p) for p in ck])) / hv_ref for ck in d["checkpoints"]],
                        info=d.get("info", {})))
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------- statistics
def ordered(insts):
    return [i for i in ORDER if i in set(insts)] + sorted(set(insts) - set(ORDER))


def compare(df, algos, metric, better):
    """mean (sd) per instance/algorithm + Mann-Whitney U vs the proposed method (+ better, - worse, = n.s.)"""
    insts = ordered(df.instance)
    table, signs = {}, {}
    for inst in insts:
        base = df[(df.instance == inst) & (df.algorithm == PROPOSED)][metric].values
        for a in algos:
            v = df[(df.instance == inst) & (df.algorithm == a)][metric].values
            if len(v) == 0:
                continue
            table[(inst, a)] = (np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0.0)
            if a == PROPOSED or len(base) < 2 or len(v) < 2:
                signs[(inst, a)] = ""
                continue
            if np.ptp(np.concatenate([v, base])) < 1e-12:
                signs[(inst, a)] = "="
                continue
            p = stats.mannwhitneyu(base, v, alternative="two-sided").pvalue
            if p >= 0.05:
                signs[(inst, a)] = "="
            else:
                comp_better = (np.mean(v) > np.mean(base)) if better == "max" else (np.mean(v) < np.mean(base))
                signs[(inst, a)] = "+" if comp_better else "-"
    return insts, table, signs


def friedman(df, algos, metric, better):
    insts = ordered(df.instance)
    M = np.array([[df[(df.instance == i) & (df.algorithm == a)][metric].mean() for a in algos] for i in insts])
    R = np.array([stats.rankdata(-row if better == "max" else row) for row in M])
    avg = R.mean(0)
    chi = stats.friedmanchisquare(*M.T) if len(algos) > 2 and len(insts) > 1 else None
    j0 = algos.index(PROPOSED)
    ps = []
    for j, a in enumerate(algos):
        if j == j0:
            continue
        try:
            p = stats.wilcoxon(M[:, j0], M[:, j], alternative="two-sided").pvalue
        except ValueError:
            p = 1.0
        ps.append((p, a))
    ps.sort()
    holm, m, running = {}, len(ps), 0.0
    for k, (p, a) in enumerate(ps):
        running = max(running, min(1.0, (m - k) * p))
        holm[a] = (p, running)
    return dict(zip(algos, avg)), chi, holm, M


# ---------------------------------------------------------------------------- LaTeX helpers
def write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf8") as fh:
        fh.write("\n".join(lines) + "\n")


SIGN_TEX = {"+": r"$^{+}$", "-": r"$^{-}$", "=": r"$^{\approx}$"}
# phantom superscript so that values without a sign stay aligned with signed ones
SIGN_PHANTOM = r"$^{\phantom{\approx}}$"


def tex_table(path, insts, algos, table, signs, digits, caption, label, note, best="max"):
    """Comparison table in house style: mean with the significance sign as superscript, standard deviation
    in parentheses on a second, smaller line; booktabs rules only; no rescaling."""
    lines = [r"\begin{table}[H]", r"\centering", r"\small", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             r"\setlength{\tabcolsep}{4pt}", "\\begin{tabular}{@{}l" + "r" * len(algos) + "@{}}", r"\toprule",
             "Instance & " + " & ".join(algos) + r" \\", r"\midrule"]
    for k, inst in enumerate(insts):
        vals = {a: table[(inst, a)][0] for a in algos if (inst, a) in table}
        if not vals:
            continue
        top = max(vals.values()) if best == "max" else min(vals.values())
        means, sds = [], []
        for a in algos:
            if (inst, a) not in table:
                means.append("--")
                sds.append("")
                continue
            m, s = table[(inst, a)]
            txt = f"{m:.{digits}f}"
            if abs(m - top) <= 0.5 * 10 ** (-digits):
                txt = f"\\textbf{{{txt}}}"
            means.append(txt + SIGN_TEX.get(signs.get((inst, a), ""), SIGN_PHANTOM))
            sds.append(f"{{\\footnotesize ({s:.{digits}f})}}" + SIGN_PHANTOM)
        if k:
            lines.append(r"\addlinespace")
        lines.append(f"{inst} & " + " & ".join(means) + r" \\")
        lines.append(" & " + " & ".join(sds) + r" \\")
    lines.append(r"\midrule")
    summ = []
    for a in algos:
        if a == PROPOSED:
            summ.append("--" + SIGN_PHANTOM)
            continue
        s = [signs.get((i, a), "") for i in insts]
        summ.append(f"{s.count('+')}/{s.count('-')}/{s.count('=')}" + SIGN_PHANTOM)
    lines += [r"$+/-/\approx$ & " + " & ".join(summ) + r" \\", r"\bottomrule", r"\end{tabular}", "",
              r"\vspace{4pt}", r"\begin{minipage}{0.95\linewidth}", r"\footnotesize", f"Notes: {note}",
              r"\end{minipage}", r"\end{table}"]
    write(path, lines)


# ---------------------------------------------------------------------------- figures
COLORS = {"NSGA-II": "#4C72B0", "MOEA/D": "#DD8452", "SPEA2": "#55A868", "IMOABC": "#DA8BC3", "QMOEA": "#8C613C",
          "MO-ALNS": "#8172B3", "QMEA-K": "#937860", "QMEA-SK": "#C44E52", "QMEA-SK/-PR": "#64B5CD",
          "QMEA-SK/-SK": "#8C8C8C", "QMEA-SK/-QO": "#CCB974"}
MARK = {"NSGA-II": "o", "MOEA/D": "s", "SPEA2": "^", "IMOABC": "X", "QMOEA": "h", "MO-ALNS": "D", "QMEA-K": "v",
        "QMEA-SK": "*", "QMEA-SK/-PR": "<", "QMEA-SK/-SK": ">", "QMEA-SK/-QO": "P"}


def _grid(plt, n, height):
    """n panels: 2x2 for four panels, otherwise at most three per row; unused axes are hidden"""
    ncols = 2 if n == 4 else min(3, n)
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, height * nrows), squeeze=False)
    flat = [ax for row in axes for ax in row]
    for ax in flat[n:]:
        ax.set_visible(False)
    return fig, flat[:n]


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def fig_fronts(runs, refs, kind, insts, algos, path):
    insts = [i for i in insts if i in refs]
    if not insts:
        return
    plt = _plt()
    fig, axs = _grid(plt, len(insts), 3.6)
    for ax, inst in zip(axs, insts):
        for a in algos:
            pts = nd([tuple(p) for d in runs if d["instance"] == inst and d["algorithm"] == a for p in d["front"]])
            if pts:
                ax.plot([s for _, s in pts], [c for c, _ in pts], marker=MARK[a], ms=4, lw=0.8, color=COLORS[a],
                        label=a, alpha=0.9)
        if kind[inst] == "exact":
            ref = refs[inst]
            ax.plot([s for _, s in ref], [c for c, _ in ref], "k.", ms=9, mfc="none", label="exact front")
        ax.set_title(inst)
        ax.set_xlabel("Total satisfaction")
        ax.set_ylabel("Total operating cost")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_convergence(mdf, insts, algos, path):
    insts = [i for i in insts if i in set(mdf.instance)]
    if not insts:
        return
    plt = _plt()
    fig, axs = _grid(plt, len(insts), 3.4)
    for ax, inst in zip(axs, insts):
        for a in algos:
            sub = mdf[(mdf.instance == inst) & (mdf.algorithm == a)]
            M = np.array([r for r in sub.ck_hv if len(r) == 20])
            if len(M):
                ax.plot(np.arange(1, 21) / 20, np.median(M, 0), color=COLORS[a], marker=MARK[a], ms=3, lw=1, label=a)
        ax.set_title(inst)
        ax.set_xlabel("Fraction of FE budget")
        ax.set_ylabel("HV ratio (median)")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_box(mdf, insts, algos, path):
    insts = [i for i in insts if i in set(mdf.instance)]
    if not insts:
        return
    plt = _plt()
    fig, axs = _grid(plt, len(insts), 3.4)
    for ax, inst in zip(axs, insts):
        data = [mdf[(mdf.instance == inst) & (mdf.algorithm == a)].hv.values for a in algos]
        bp = ax.boxplot(data, patch_artist=True, widths=0.6)
        for patch, a in zip(bp["boxes"], algos):
            patch.set_facecolor(COLORS[a])
            patch.set_alpha(0.6)
        ax.set_xticks(range(1, len(algos) + 1))
        ax.set_xticklabels(algos, rotation=45, ha="right", fontsize=7)
        ax.set_title(inst)
        ax.set_ylabel("HV ratio")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------- tables per suite
NOTE_HV = (r"Mean of the HV ratio $\mathrm{HV}(A)/\mathrm{HV}(R)$ over 20 independent runs, with the standard "
           r"deviation in parentheses below; higher is better. The superscripts $+$, $-$ and $\approx$ indicate that "
           r"the algorithm is significantly better than, significantly worse than, or not significantly different "
           r"from QMEA-SK (two-sided Mann--Whitney $U$ test, $\alpha=0.05$); the last row counts them. The best mean "
           r"per instance is in bold.")
NOTE_IGD = NOTE_HV.replace(r"HV ratio $\mathrm{HV}(A)/\mathrm{HV}(R)$", r"IGD$^+$").replace(
    "higher is better", "lower is better")


def instance_table(suite, refs, kind):
    rows = []
    for name in SUITE_INSTANCES[suite]:
        if name not in refs:
            continue
        if suite == "sd":
            d = I.describe(I.get(name))
            rows.append(f"{name} & {d['n']} & {d['vip']} & {d['K']} & {d['q']} & {d['g']} & "
                        f"{kind[name]} ({len(refs[name])}) \\\\")
        else:
            d = IM.describe(IM.get(name))
            rows.append(f"{name} & {d['days']} & {d['patients']} & {d['visits']} & {d['vip']} & {d['K']} & {d['q']} & "
                        f"{d['g']} & {kind[name]} ({len(refs[name])}) \\\\")
    if suite == "sd":
        head = [r"\begin{tabular}{@{}lrrrrrl@{}}", r"\toprule",
                r"Instance & $|I|$ & $|I_1|$ & $|K|$ & $q$ & $g$ & Reference front \\", r"\midrule"]
        cap, lab = "Single-day benchmark instances.", "tab:instances"
    else:
        head = [r"\begin{tabular}{@{}lrrrrrrrl@{}}", r"\toprule",
                r"Instance & $|D|$ & $|I|$ & $|V|$ & $|I_1|$ & $|K|$ & $q$ & $g$ & Reference front \\", r"\midrule"]
        cap, lab = "Multi-day benchmark instances.", "tab:instances-md"
    write(os.path.join(TAB, f"instances_{suite}.tex"),
          [r"\begin{table}[H]", r"\centering", r"\small", f"\\caption{{{cap}}}", f"\\label{{{lab}}}"] + head + rows +
          [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.95\linewidth}", r"\footnotesize",
           r"Notes: $|I_1|$ is the number of VIP patients" + (r", $|V|$ the number of visits" if suite == "md" else "") +
           r". The number in parentheses is the number of points of the reference front.", r"\end{minipage}",
           r"\end{table}"])


def suite_tables(suite, mdf, runs, refs, kind):
    sub_all = mdf[mdf.instance.isin(SUITE_INSTANCES[suite])]
    if sub_all.empty:
        return
    title = {"sd": "single-day", "md": "multi-day"}[suite]
    main_algos = [a for a in MAIN if a in set(sub_all.algorithm)]
    abl_algos = [a for a in ABLATION if a in set(sub_all.algorithm)]
    instance_table(suite, refs, kind)
    with pd.ExcelWriter(P.results(f"summary_{suite}.xlsx"), engine="openpyxl") as xw:
        sub_all.drop(columns=["ck_hv", "info"]).to_excel(xw, sheet_name="runs", index=False)
        for tag, algos in (("main", main_algos), ("ablation", abl_algos)):
            if PROPOSED not in algos or len(algos) < 2:
                continue
            sub = sub_all[sub_all.algorithm.isin(algos)]
            for metric, better, digits, note in (("hv", "max", 3, NOTE_HV), ("igd", "min", 4, NOTE_IGD)):
                insts, table, signs = compare(sub, algos, metric, better)
                cap = {"hv": "HV ratio", "igd": "IGD$^+$"}[metric]
                cap = (f"{cap} of the compared algorithms ({title} instances)." if tag == "main"
                       else f"{cap} of QMEA-SK and its ablated variants ({title} instances).")
                tex_table(os.path.join(TAB, f"{tag}_{metric}_{suite}.tex"), insts, algos, table, signs, digits, cap,
                          f"tab:{tag}-{metric}-{suite}", note, best=better)
                pd.DataFrame([dict(instance=i, algorithm=a, mean=table[(i, a)][0], sd=table[(i, a)][1],
                                   sign=signs.get((i, a), "")) for i in insts for a in algos if (i, a) in table]
                             ).to_excel(xw, sheet_name=f"{tag}_{metric}", index=False)
                if len(insts) < 2:
                    continue
                avg, chi, holm, _ = friedman(sub, algos, metric, better)
                print(f"[{suite} {tag} {metric}] Friedman {chi}; ranks",
                      {a: round(r, 2) for a, r in sorted(avg.items(), key=lambda x: x[1])})
                if metric != "hv":
                    continue
                lines = [r"\begin{table}[H]", r"\centering", r"\small",
                         f"\\caption{{Friedman average ranks on the HV ratio ({title} instances, "
                         f"{'all algorithms' if tag == 'main' else 'ablation study'}).}}",
                         f"\\label{{tab:{tag}-ranks-{suite}}}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
                         r"Algorithm & Average rank & $p$ (Wilcoxon) & $p$ (Holm) \\", r"\midrule"]
                for a in sorted(algos, key=lambda x: avg[x]):
                    p, ph = holm.get(a, (None, None))
                    lines.append(f"{a} & {avg[a]:.2f} & " + ("--" if p is None else f"{p:.4f}") + " & " +
                                 ("--" if ph is None else f"{ph:.4f}") + r" \\")
                lines += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.9\linewidth}",
                          r"\footnotesize", r"Notes: Ranks are computed per instance on the mean HV ratio (1 = best) and "
                          r"averaged over the instances. " + (f"Friedman test: $\\chi^2={chi.statistic:.2f}$, "
                                                             f"$p={chi.pvalue:.2g}$. " if chi else "") +
                          r"The $p$-values compare QMEA-SK with each algorithm by the Wilcoxon signed-rank test on "
                          r"the per-instance means, with Holm's correction.", r"\end{minipage}", r"\end{table}"]
                write(os.path.join(TAB, f"{tag}_ranks_{suite}.tex"), lines)
        # small instances with exact fronts
        ex_rows = []
        for inst in SMALL[suite]:
            if kind.get(inst) != "exact":
                continue
            ref = refs[inst]
            for a in main_algos:
                s = sub_all[(sub_all.instance == inst) & (sub_all.algorithm == a)]
                if not s.empty:
                    ex_rows.append(dict(instance=inst, algorithm=a, found=s.found.mean(),
                                        min_cost_gap=100 * (s.min_cost.mean() / min(c for c, _ in ref) - 1),
                                        max_sat_gap=100 * (1 - s.max_sat.mean() / max(x for _, x in ref))))
        edf = pd.DataFrame(ex_rows)
        if not edf.empty:
            edf.to_excel(xw, sheet_name="small_exact", index=False)
            insts = [i for i in SMALL[suite] if i in set(edf.instance)]
            # rows = algorithms; per instance: share of exact points found, gap to min cost, gap to max satisfaction
            spec = "@{}l" + "".join(r"@{\hspace{14pt}}rrr" for _ in insts) + "@{}"
            lines = [r"\begin{table}[H]", r"\centering", r"\small",
                     f"\\caption{{Accuracy on the {title} instances with exact Pareto fronts.}}",
                     f"\\label{{tab:small-exact-{suite}}}", r"\setlength{\tabcolsep}{4pt}",
                     f"\\begin{{tabular}}{{{spec}}}", r"\toprule",
                     " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{i}}}" for i in insts) + r" \\",
                     "Algorithm" + " & Found & Cost gap & Sat.\\ gap" * len(insts) + r" \\", r"\midrule"]
            best_found = {i: edf[edf.instance == i].found.max() for i in insts}

            def gap(x):  # floating-point round-off can give -0.00; a real negative gap is impossible
                return 0.0 if abs(x) < 0.005 else x

            for a in main_algos:
                cells = []
                for i in insts:
                    r = edf[(edf.instance == i) & (edf.algorithm == a)]
                    if r.empty:
                        cells += ["--", "--", "--"]
                        continue
                    r = r.iloc[0]
                    f = f"{100 * r.found:.1f}"
                    if abs(r.found - best_found[i]) < 1e-12:
                        f = f"\\textbf{{{f}}}"
                    cells += [f, f"{gap(r.min_cost_gap):.2f}", f"{gap(r.max_sat_gap):.2f}"]
                lines.append(f"{a} & " + " & ".join(cells) + r" \\")
            lines += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.95\linewidth}",
                      r"\footnotesize", r"Notes: All values in percent, averaged over 20 independent runs. Found is the "
                      r"share of exact Pareto points reported by a run (same satisfaction, cost within 0.01); the best "
                      r"value per instance is in bold. Cost gap and Sat.\ gap compare the mean best cost and the mean best "
                      r"satisfaction of a run with the extreme points of the exact front.", r"\end{minipage}",
                      r"\end{table}"]
            write(os.path.join(TAB, f"small_exact_{suite}.tex"), lines)
        rt = sub_all.groupby(["instance", "algorithm"]).cpu_s.mean().unstack()
        rt = rt.reindex(ordered(rt.index))[[a for a in main_algos if a in rt.columns]]
        rt.to_excel(xw, sheet_name="cpu_s")
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             f"\\caption{{Mean CPU time per run in seconds ({title} instances).}}", f"\\label{{tab:runtime-{suite}}}",
             r"\setlength{\tabcolsep}{4pt}", "\\begin{tabular}{@{}l" + "r" * len(rt.columns) + "@{}}", r"\toprule",
             "Instance & " + " & ".join(rt.columns) + r" \\", r"\midrule"]
    for inst in rt.index:
        lines.append(f"{inst} & " + " & ".join(f"{rt.loc[inst, a]:.1f}" for a in rt.columns) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.9\linewidth}",
              r"\footnotesize", r"Notes: All algorithms stop after 1200 fitness evaluations per patient "
              r"(single-day) or per visit (multi-day). Single-threaded Python implementation.", r"\end{minipage}",
              r"\end{table}"]
    write(os.path.join(TAB, f"runtime_{suite}.tex"), lines)
    suite_runs = [d for d in runs if d["instance"] in SUITE_INSTANCES[suite]]
    fig_fronts(suite_runs, refs, kind, FIG_FRONTS[suite], main_algos, os.path.join(FIG, f"pareto-fronts-{suite}.png"))
    fig_convergence(sub_all, FIG_CONV[suite], main_algos, os.path.join(FIG, f"convergence-{suite}.png"))
    fig_box(sub_all, FIG_BOX[suite], main_algos, os.path.join(FIG, f"hv-boxplots-{suite}.png"))
    if len(abl_algos) > 1:
        fig_convergence(sub_all, FIG_CONV[suite], abl_algos, os.path.join(FIG, f"ablation-convergence-{suite}.png"))
    q = sub_all[sub_all.algorithm == PROPOSED]
    if not q.empty:
        fw = np.array([r.get("framework_choices", [0, 0]) for r in q["info"]], dtype=float)
        ops = [r.get("operator_choices", []) for r in q["info"]]
        n_ops = max(len(o) for o in ops)
        ops = np.array([o + [0] * (n_ops - len(o)) for o in ops], dtype=float)
        share = pd.DataFrame(dict(instance=q.instance.values, dominance=fw[:, 0] / np.maximum(fw.sum(1), 1)))
        opsh = ops / np.maximum(ops.sum(1, keepdims=True), 1)
        for k in range(n_ops):
            share[f"M{k + 1}"] = opsh[:, k]
        share.groupby("instance").mean().reindex(ordered(share.instance)).to_csv(
            P.results(f"qlearning_usage_{suite}.csv"))


def main():
    os.makedirs(TAB, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    runs = load()
    if not runs:
        print("no runs in", RAW)
        return
    refs, kind = reference_fronts(runs)
    mdf = run_metrics(runs, refs)
    for suite in ("sd", "md"):
        suite_tables(suite, mdf, runs, refs, kind)
    print("saved tables and figures in", MS)


if __name__ == "__main__":
    main()
