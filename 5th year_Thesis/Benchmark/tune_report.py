# -*- coding: utf-8 -*-
"""Summarise the tuning runs (results/tuning): mean HV ratio / IGD+ against the union reference front,
and write the appendix table ../Manuscript/tables/tuning.tex."""
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import analyze as A  # noqa: E402

DESC = {
    "QMEA-SK": r"Final design (normalised $\rho$, M1--M8)",
    "QMEA-SK(7ops)": r"Without M8",
    "QMEA-SK(sigma)": r"Fixed scale $\rho=\lambda\max_i l_i$, without M8",
    "QMEA-SK(+ext)": r"Final design and extreme-point intensification",
    "MO-ALNS": "Competitor", "NSGA-II": "Competitor", "SPEA2": "Competitor", "MOEA/D": "Competitor",
    "QMEA-K": "Competitor",
}


def main():
    d = os.environ.get("HHC_RAW_DIR", os.path.join(HERE, "results", "tuning"))
    runs = [json.load(open(f, encoding="utf8")) for f in glob.glob(os.path.join(d, "*.json"))]
    refs, kind = A.reference_fronts(runs)
    m = A.run_metrics(runs, refs)
    pd.set_option("display.width", 200)
    print(m.groupby(["instance", "algorithm"])[["hv", "igd", "min_cost", "max_sat", "n_front", "cpu_s"]]
          .mean().round(4).sort_values(["instance", "hv"], ascending=[True, False]).to_string())
    g = m.groupby(["algorithm", "instance"]).hv.agg(["mean", "std"]).unstack()
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{Tuning experiments on T60 and T120 (HV ratio, six runs).}", r"\label{tab:tuning}",
             r"\begin{tabular}{@{}llrr@{}}", r"\toprule", r"Variant & Description & T60 & T120 \\", r"\midrule"]
    for a in DESC:
        if a in g.index:
            lines.append(f"{a} & {DESC[a]} & {g.loc[a, ('mean', 'T60')]:.3f} ({g.loc[a, ('std', 'T60')]:.3f}) & "
                         f"{g.loc[a, ('mean', 'T120')]:.3f} ({g.loc[a, ('std', 'T120')]:.3f}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.9\linewidth}",
              r"\footnotesize",
              r"Notes: Mean (standard deviation) of the HV ratio with respect to the non-dominated union of all "
              r"tuning runs. The tuning instances are generated like G100--G200 with different seeds and are not "
              r"used elsewhere.", r"\end{minipage}", r"\end{table}"]
    out = os.path.join(A.TAB, "tuning.tex")
    os.makedirs(A.TAB, exist_ok=True)
    with open(out, "w", encoding="utf8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("saved", out)


if __name__ == "__main__":
    main()
