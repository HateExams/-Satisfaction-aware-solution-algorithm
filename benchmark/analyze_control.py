# -*- coding: utf-8 -*-
"""
Analysis of the control experiments (control_experiments.py) -> results/control/control_report.md and
results/control/tables/*.tex.  Nothing in the manuscript folder is touched.

HV ratios are computed against the reference front of each instance: the exact front where known, otherwise the
non-dominated union of ALL runs (main runs in results/raw and control runs in results/control/raw).  The values can
therefore differ slightly from the manuscript tables, which use the union of the main runs only.

  A  fairness      baselines with and without the preference-guided repair C1           (remark 3)
  B  ablation      QMEA-SK without C1, with Ma's KLS, without local search, without the
                   operator-level, framework-level or both Q-learning levels           (remark 4)
  C  budget 300    HV at 300|I| (the budget of Ma et al.): 25 % checkpoint of the main runs,
                   MO-ALNS re-run with 300|I|; plus the truncation check                 (remark 5)
  D  equal time    every competitor at the CPU time of QMEA-SK                           (remark 5)
  E  sequential    static vs sequential (day-by-day) vs endogenous familiarity           (remark 1)
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as A  # noqa: E402
from hhcbench import paths as P  # noqa: E402
from hhcbench.algorithms import MAIN  # noqa: E402

CTRL = os.environ.get("HHC_CONTROL", P.results("control"))
TABLES = os.path.join(CTRL, "tables")
SUITES = {"single-day": A.SUITE_INSTANCES["sd"], "multi-day": A.SUITE_INSTANCES["md"]}
FAIR = ["NSGA-II", "NSGA-II+PR", "NSGA-II+PR+OPS", "MOEA/D", "MOEA/D+PR", "QMEA-K", "QMEA-K+PR", "MO-ALNS", "QMEA-SK"]
ABL = ["QMEA-SK/-PR", "QMEA-SK/-SK", "QMEA-SK/-LS", "QMEA-SK/-QO", "QMEA-SK/-FW", "QMEA-SK/-QL", "QMEA-SK"]


def load_light(raw_dir):
    """runs without the stored plans (they are large and not needed here)"""
    rows = []
    for f in glob.glob(os.path.join(raw_dir, "*.json")):
        with open(f, encoding="utf8") as fh:
            d = json.load(fh)
        d.pop("plans", None)
        rows.append(d)
    return rows


def md_table(insts, algos, table, signs, digits=3):
    head = "| Instance | " + " | ".join(algos) + " |"
    lines = [head, "|" + "---|" * (len(algos) + 1)]
    for inst in insts:
        cells = []
        vals = [table[(inst, a)][0] for a in algos if (inst, a) in table]
        top = max(vals) if vals else None
        for a in algos:
            if (inst, a) not in table:
                cells.append("--")
                continue
            m = table[(inst, a)][0]
            txt = f"{m:.{digits}f}{signs.get((inst, a), '')}"
            cells.append(f"**{txt}**" if top is not None and abs(m - top) < 0.5 * 10 ** -digits else txt)
        lines.append(f"| {inst} | " + " | ".join(cells) + " |")
    return lines


def section(title, df, algos, metric, label, caption, note, out):
    """one comparison block per suite: markdown + LaTeX table + Friedman ranks and Holm-corrected Wilcoxon"""
    out += [f"## {title}", ""]
    rank_rows = {}
    for suite, insts in SUITES.items():
        present = [a for a in algos if a in set(df.algorithm)]
        if A.PROPOSED not in present or len(present) < 2:
            continue
        sub = df[df.instance.isin(insts) & df.algorithm.isin(present)]
        full = [i for i in A.ordered(sub.instance)
                if all(((sub.instance == i) & (sub.algorithm == a)).any() for a in present)]
        if not full:
            continue
        sub = sub[sub.instance.isin(full)]
        insts_, table, signs = A.compare(sub, present, metric, "max")
        out += [f"### {suite} instances", ""] + md_table(insts_, present, table, signs) + [""]
        tag = "sd" if suite == "single-day" else "md"
        A.tex_table(os.path.join(TABLES, f"{label}_{tag}.tex"), insts_, present, table, signs, 3,
                    f"{caption} ({suite} instances).", f"tab:{label}-{tag}", note)
        stack_header(os.path.join(TABLES, f"{label}_{tag}.tex"), present)
        if len(full) >= 2 and len(present) >= 3:
            ranks, chi, holm, _ = A.friedman(sub, present, metric, "max")
            rank_rows[suite] = (ranks, chi, holm)
            out.append("Average Friedman rank (1 = best): " + ", ".join(
                f"{a} {r:.2f}" for a, r in sorted(ranks.items(), key=lambda x: x[1])))
            if chi is not None:
                out.append(f"Friedman chi2 = {chi.statistic:.2f}, p = {chi.pvalue:.2g}.")
            out.append("Wilcoxon vs QMEA-SK on the per-instance means (p, Holm-adjusted p): " + ", ".join(
                f"{a} ({p:.3g}, {ph:.3g})" for a, (p, ph) in holm.items()))
            out.append("")
    out.append("Signs: + significantly better, - significantly worse, = no significant difference than QMEA-SK "
               "(two-sided Mann-Whitney U, 5 %).")
    out.append("")
    if rank_rows:
        ranks_table(os.path.join(TABLES, f"{label}_ranks.tex"), rank_rows, caption, f"tab:{label}-ranks")


def stack_header(path, algos):
    """two-line column heads (base name / variant suffix) so that wide comparison tables fit the text width"""
    def head(a):
        m = re.search(r"\+|@|/-", a)
        return a if not m else f"\\shortstack{{{a[:m.start()]}\\\\{a[m.start():]}}}"
    with open(path, encoding="utf8") as fh:
        txt = fh.read()
    old = "Instance & " + " & ".join(algos) + r" \\"
    new = "Instance & " + " & ".join(head(a) for a in algos) + r" \\"
    txt = txt.replace(old, new, 1)
    if len(algos) >= 9:  # nine compared algorithms do not fit the text width with the default column gap
        txt = txt.replace("\\centering\n\\small\n", "\\centering\n\\footnotesize\n", 1)
        txt = txt.replace(r"\setlength{\tabcolsep}{4pt}", r"\setlength{\tabcolsep}{3pt}", 1)
    with open(path, "w", encoding="utf8") as fh:
        fh.write(txt)


def ranks_table(path, rank_rows, caption, label):
    """Friedman average ranks and Holm-adjusted Wilcoxon p-values, single-day and multi-day side by side"""
    suites = [s for s in ("single-day", "multi-day") if s in rank_rows]
    algos = list(rank_rows[suites[0]][0])
    order = sorted(algos, key=lambda a: np.mean([rank_rows[s][0].get(a, np.nan) for s in suites]))
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             f"\\caption{{Friedman average ranks and Holm-adjusted $p$-values: {caption}.}}",
             f"\\label{{{label}}}", "\\begin{tabular}{@{}l" + "rr" * len(suites) + "@{}}", r"\toprule",
             " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{s.capitalize()} instances}}" for s in suites) + r" \\",
             " ".join(f"\\cmidrule(lr){{{2 + 2 * k}-{3 + 2 * k}}}" for k in range(len(suites))),
             "Algorithm" + " & Rank & $p$ (Holm)" * len(suites) + r" \\", r"\midrule"]
    for a in order:
        cells = []
        for s in suites:
            ranks, chi, holm = rank_rows[s]
            ph = holm.get(a, (None, None))[1]
            cells += [f"{ranks[a]:.2f}", "--" if ph is None else f"{ph:.3f}"]
        lines.append(f"{a} & " + " & ".join(cells) + r" \\")
    def pfmt(p):
        return "$p<0.001$" if p < 0.001 else f"$p={p:.3f}$"
    chis = "; ".join(f"{s}: $\\chi^2={rank_rows[s][1].statistic:.2f}$, {pfmt(rank_rows[s][1].pvalue)}"
                     for s in suites if rank_rows[s][1] is not None)
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.9\linewidth}",
              r"\footnotesize", "Notes: Ranks are computed per instance on the mean value (1 = best) and averaged "
              f"over the instances. Friedman test, {chis}. The $p$-values compare QMEA-SK with each algorithm by the "
              "Wilcoxon signed-rank test on the per-instance means, with Holm's correction.", r"\end{minipage}",
              r"\end{table}"]
    with open(path, "w", encoding="utf8") as fh:
        fh.write("\n".join(lines) + "\n")


def main():
    os.makedirs(TABLES, exist_ok=True)
    main_runs = [d for d in load_light(P.RAW) if d["algorithm"] in MAIN or d["algorithm"].startswith("QMEA-SK")]
    ctrl_runs = load_light(os.path.join(CTRL, "raw"))
    runs = main_runs + ctrl_runs
    if not ctrl_runs:
        print("no control runs found in", os.path.join(CTRL, "raw"))
    refs, kind = A.reference_fronts(runs)
    df = A.run_metrics(runs, refs)
    df["hv_ck25"] = df.ck_hv.apply(lambda v: v[4] if len(v) >= 5 else np.nan)
    out = ["# Control experiments", "",
           "HV ratio (higher is better) against the exact front or the union of all runs (main and control).", ""]

    # A fairness
    section("A. Same preference-guided repair for the baselines (remark 3)", df, FAIR, "hv", "control-fair",
            "HV ratio of the baselines with and without the preference-guided repair",
            "+PR: the algorithm with the preference-guided repair C1; +OPS: with the extended mutation pool of "
            "QMEA-SK. Tuned parameters of the base algorithm, 20 runs, budget $1200|I|$.", out)
    cpu = df[df.algorithm.isin(FAIR)].groupby(["instance", "algorithm"]).cpu_s.mean().unstack()
    big = [i for i in ["G200", "D-G100", "GLA-40"] if i in cpu.index]
    if big:
        cols = [a for a in FAIR if a in cpu.columns]
        out += ["Mean CPU seconds per run:", "", "| Instance | " + " | ".join(cols) + " |",
                "|" + "---|" * (len(cols) + 1)]
        out += [f"| {i} | " + " | ".join(f"{cpu.loc[i, a]:.0f}" for a in cols) + " |" for i in big] + [""]

    # A2 fairness at equal CPU time: a +PR variant slower than QMEA-SK on an instance is read at the checkpoint
    # closest to cpu(QMEA-SK) / cpu(variant); a faster one keeps its full run (it is not given the extra time).
    pr = [a for a in FAIR if "+PR" in a]
    cpu_all = df[df.algorithm.isin(pr + ["QMEA-SK"])].groupby(["instance", "algorithm"]).cpu_s.mean()
    rows, full_run = [], 0
    for _, r in df[df.algorithm.isin(pr + ["QMEA-SK"])].iterrows():
        if r.algorithm == "QMEA-SK":
            rows.append((r.instance, r.algorithm, r.run, r.hv))
            continue
        ratio = cpu_all[(r.instance, "QMEA-SK")] / cpu_all[(r.instance, r.algorithm)]
        k = max(1, min(20, int(round(20 * ratio))))
        full_run += k == 20
        if len(r.ck_hv) >= k:
            rows.append((r.instance, r.algorithm, r.run, r.ck_hv[k - 1] if k < 20 else r.hv))
    deq_pr = pd.DataFrame(rows, columns=["instance", "algorithm", "run", "hv_eq"])
    section("A2. Same repair, equal CPU time (remarks 3 and 5)", deq_pr, pr + ["QMEA-SK"], "hv_eq",
            "control-fair-time", "HV ratio of the baselines with the preference-guided repair at the CPU time of "
            "QMEA-SK", "Each +PR variant read at the checkpoint (5\\% steps) closest to the ratio of the mean CPU "
            "time of QMEA-SK to its own on the instance; a variant faster than QMEA-SK keeps its full run.", out)
    out += [f"(+PR runs kept at the full budget because they were not slower than QMEA-SK: {full_run})", ""]

    # B ablation
    section("B. Ablation with real removals (remark 4)", df, ABL, "hv", "control-ablation",
            "HV ratio of QMEA-SK and its ablated variants",
            "/-PR: neutral repair; /-SK: KLS1--4 of Ma et al. instead of SK-LS; /-LS: no archive local search; "
            "/-QO: uniform operator choice; /-FW: random framework choice; /-QL: both Q-learning levels removed.",
            out)

    # C budget 300|I|
    c = df[df.algorithm.isin([a for a in MAIN if a != "MO-ALNS"])][["instance", "algorithm", "run", "hv_ck25"]]
    c = c.rename(columns={"hv_ck25": "hv300"})
    m300 = df[df.algorithm == "MO-ALNS@300"][["instance", "algorithm", "run", "hv"]].rename(columns={"hv": "hv300"})
    m300["algorithm"] = "MO-ALNS"
    d300 = pd.concat([c, m300], ignore_index=True)
    section("C. Budget of Ma et al., 300|I| evaluations (remark 5)", d300, MAIN, "hv300", "control-budget300",
            "HV ratio after $300|I|$ fitness evaluations",
            "MO-ALNS re-run with the budget $300|I|$; the other algorithms read at 25\\% of their $1200|I|$ runs "
            "(identical up to that point, see the truncation check).", out)
    chk = []
    for a in ("QMEA-SK", "NSGA-II"):
        for inst in sorted(set(df[df.algorithm == f"{a}@300"].instance)):
            new = df[(df.algorithm == f"{a}@300") & (df.instance == inst)].hv.mean()
            old = df[(df.algorithm == a) & (df.instance == inst)].hv_ck25.mean()
            chk.append(f"| {a} | {inst} | {new:.4f} | {old:.4f} | {new - old:+.4f} |")
    if chk:
        out += ["Truncation check (mean HV ratio):", "", "| Algorithm | Instance | run with 300|I| | 25 % checkpoint "
                "of the 1200|I| run | difference |", "|---|---|---|---|---|"] + chk + [""]

    # D equal CPU time
    fac_path = os.path.join(CTRL, "equal_time_factors.json")
    if os.path.exists(fac_path):
        fac = json.load(open(fac_path))
        rows = []
        for _, r in df.iterrows():
            a, inst = r.algorithm, r.instance
            if a == "QMEA-SK":
                rows.append((inst, a, r.run, r.hv))
            elif a.endswith("@time"):
                rows.append((inst, a[:-5], r.run, r.hv))
            elif a in MAIN and inst in fac and a in fac[inst] and fac[inst][a] <= 1.0:
                k = max(1, min(20, int(round(20 * fac[inst][a]))))
                if len(r.ck_hv) >= k:
                    rows.append((inst, a, r.run, r.ck_hv[k - 1]))
        deq = pd.DataFrame(rows, columns=["instance", "algorithm", "run", "hv_eq"])
        section("D. Equal CPU time (remark 5)", deq, MAIN, "hv_eq", "control-equaltime",
                "HV ratio at the CPU time used by QMEA-SK",
                "Competitors faster than QMEA-SK re-run with the budget scaled by the CPU-time ratio of the main "
                "runs; slower competitors read at the checkpoint (5\\% steps) closest to that ratio.", out)

    # E sequential baseline
    sv = os.path.join(CTRL, "sequential_value.json")
    if os.path.exists(sv):
        S = json.load(open(sv))
        out += ["## E. Static vs sequential vs endogenous familiarity (remark 1)", "",
                "| Instance | HV static | HV sequential | HV endogenous | satisfaction gain of endogenous over "
                "sequential at equal or lower cost (mean / max) | caregivers per kept patient (seq. / endo.) |",
                "|---|---|---|---|---|---|"]
        for inst, d in S.items():
            hv = d["hv"]
            g = d.get("satisfaction_gain_of_endogenous_over_sequential", {})
            ec = d.get("endogenous_continuity", {}).get("caregivers_per_patient", {})
            out.append(f"| {inst} | {hv.get('static', float('nan')):.3f} | {hv['sequential']:.3f} | "
                       f"{hv.get('endogenous', float('nan')):.3f} | {g.get('mean', float('nan')):.1f} / "
                       f"{g.get('max', float('nan')):.1f} | "
                       f"{d['sequential_continuity']['caregivers_per_patient']:.2f} / "
                       f"{ec.get('endogenous', float('nan')):.2f} |")
        out.append("")
        # budget-matched view: the endogenous front pools the archives of 10 QMEA-SK runs of 1200 FE per visit
        # (workstation/run_all.py runs continuity_value.py with --runs 10); one sequential path uses the same number
        # of evaluations as one such run, so 5, 11 and 55 paths correspond to 0.5, 1.1 and 5.5 times that budget.
        import analyze as A_
        from continuity_value import nd
        n_endo = 10
        out += ["Sequential planner at matched evaluations (HV ratio against the same reference; mean, min, max "
                "over the 5 seeds):", "",
                "| Instance | static, 10 runs | 5 paths of one seed (0.5x) | 11 paths of one seed (1.1x) | "
                "all 55 paths (5.5x) | endogenous, 10 runs (1x) | CPU s per path / per QMEA-SK run |",
                "|---|---|---|---|---|---|---|"]
        tex = [r"\begin{table}[H]", r"\centering", r"\small",
               r"\caption{HV ratio of weekly plans made with static familiarity, with day-by-day updated "
               r"familiarity (sequential planner) and with endogenous familiarity, all evaluated under the "
               r"endogenous-familiarity model.}", r"\label{tab:control-sequential}",
               r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
               r" & & \multicolumn{3}{c}{Sequential, day by day} & & \\", r"\cmidrule(lr){3-5}",
               r"Instance & Static & 5 paths & 11 paths & 55 paths & Endogenous & CPU (s) \\",
               r"Evaluations & 1 & 0.5 & 1.1 & 5.5 & 1 & path / run \\", r"\midrule"]
        main_cpu = df[df.algorithm == "QMEA-SK"].groupby("instance").cpu_s.mean()
        for inst, d in S.items():
            rs = [json.load(open(f)) for f in glob.glob(os.path.join(CTRL, "sequential", f"{inst}__lam*__*.json"))]
            rs = [r for r in rs if "error" not in r]
            fr = {k: [tuple(p) for p in v] for k, v in d["fronts"].items()}
            ref = nd([p for f in fr.values() for p in f])
            N = A_.Norm(ref)
            h0 = A_.hv(N(ref))

            def per_seed(lams):
                vals = []
                for sd in sorted({r["seed"] for r in rs}):
                    f = nd([(p["cost"], p["sat"]) for r in rs if r["seed"] == sd and (lams is None or r["lam"] in lams)
                            for p in r["plans"]])
                    vals.append(A_.hv(N(f)) / h0)
                return np.mean(vals), min(vals), max(vals)
            m5, m11 = per_seed({0.0, 0.2, 0.5, 0.8, 1.0}), per_seed(None)
            cpu_p = np.mean([r["cpu_s"] for r in rs])
            hv = d["hv"]
            out.append(f"| {inst} | {hv.get('static', float('nan')):.3f} | {m5[0]:.3f} ({m5[1]:.3f}--{m5[2]:.3f}) | "
                       f"{m11[0]:.3f} ({m11[1]:.3f}--{m11[2]:.3f}) | {hv['sequential']:.3f} | "
                       f"{hv.get('endogenous', float('nan')):.3f} | {cpu_p:.0f} / {main_cpu.get(inst, float('nan')):.0f} |")
            tex.append(f"{inst} & {hv.get('static', float('nan')):.3f} & {m5[0]:.3f} & {m11[0]:.3f} & "
                       f"{hv['sequential']:.3f} & {hv.get('endogenous', float('nan')):.3f} & "
                       f"{cpu_p:.0f} / {main_cpu.get(inst, float('nan')):.0f} \\\\")
        tex += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.95\linewidth}",
                r"\footnotesize",
                rf"Notes: HV ratio of the non-dominated union of the plans of each planner against the union of "
                rf"all plans. Static and endogenous: archives of {n_endo} QMEA-SK runs of $1200|V|$ evaluations each. "
                r"Sequential: one path fixes the plan of each day with the preference $\lambda$ and keeps the whole "
                r"front of the last day; 5 paths use $\lambda\in\{0,0.2,0.5,0.8,1\}$ and 11 paths "
                r"$\lambda\in\{0,0.1,\dots,1\}$ of one seed (mean over five seeds), 55 paths pool the five seeds. "
                r"Evaluations: budget relative to the 10 runs of the endogenous planner. CPU: mean seconds per "
                r"sequential path and per QMEA-SK run of the main experiment.", r"\end{minipage}", r"\end{table}"]
        with open(os.path.join(TABLES, "control-sequential.tex"), "w", encoding="utf8") as fh:
            fh.write("\n".join(tex) + "\n")
        out.append("")

    path = os.path.join(CTRL, "control_report.md")
    with open(path, "w", encoding="utf8") as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))
    print("written", path)


if __name__ == "__main__":
    main()
