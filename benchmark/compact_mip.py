# -*- coding: utf-8 -*-
"""
The compact single-day model of the paper (objectives F1, F2 and all its constraints, with arc variables z_ijk,
assignment variables y_ik, service-start times c_ik and big-M time propagation) solved directly with HiGHS
(internal review, remark 9).

Front     lexicographic epsilon-constraint method: for eps = the satisfaction of the previous point plus one grid
          step (0.5 for E = 2, 1 for E = 1),
             stage 1  min F1  s.t. F2 >= eps                           -> optimal cost C*
             stage 2  max F2  s.t. F2 >= eps, F1 <= C* + 1e-4           -> Pareto-optimal point (C*, F2*)
          until stage 1 is infeasible.  Both stages are solved to zero relative gap; the result is compared with
          the exact front computed by the route-based methods of exact_front.py.
Extremes  only the two lexicographic extreme points (min cost; max satisfaction, then min cost) within a time
          limit, for instances where the whole front is out of reach: optimal values or bounds.

Modelling details (none of them changes the set of feasible assignments and routes):
  * c_ik is restricted to [e_i, L_i] for every caregiver, also where y_ik = 0 (c_ik has no meaning there), so that
    the time-window constraint becomes a bound and the big-M constants can be arc-specific:
        c_jk >= c_ik + u_ik a_i + t_ij - M_ijk (1 - z_ijk),   M_ijk = max(0, L_i + u_ik a_i + t_ij - e_j)
        c_ik >= t_0i - M_0ik (1 - z_0ik),                    M_0ik = max(0, t_0i - e_i)
  * the skill rule is stated as in the paper, s_k - r_i >= -M (1 - y_ik) and s_k - r_i <= E + M (1 - y_ik),
    with M = 10 (HiGHS presolve fixes the excluded y_ik and z_ijk to zero).
Every reported solution is decoded into routes and re-validated with instances.validate.

The multi-day model (class CompactMD) is handled in the same way; outputs of multi-day instances go to
results/compact_mip_md.json.

usage
  python compact_mip.py S10 S10-E1 S15 S15-E1 --time-limit 3600        -> results/compact_mip.json
  python compact_mip.py M40 M60 L80 --extremes --time-limit 1800
  python compact_mip.py D-S8 D-S8-E1 D-S10 D-S10-E1 --time-limit 3600  -> results/compact_mip_md.json
  python compact_mip.py --table                                        -> manuscript/tables/compact-mip.tex
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances as I  # noqa: E402
from hhcbench import core as C  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402

OUT = P.results("compact_mip.json")
OUT_MD = P.results("compact_mip_md.json")


class _Base:
    def solve(self, obj, extra, time_limit):
        cons = [LinearConstraint(self.A, self.lo, self.hi)] + [LinearConstraint(a.reshape(1, -1), l, h)
                                                               for a, l, h in extra]
        t0 = time.time()
        res = milp(obj, constraints=cons, integrality=self.integ, bounds=Bounds(self.lb, self.ub),
                   options=dict(mip_rel_gap=0.0, time_limit=time_limit, disp=False))
        info = dict(status=int(res.status), message=res.message, time_s=time.time() - t0,
                    nodes=int(getattr(res, "mip_node_count", 0) or 0),
                    gap=None if getattr(res, "mip_gap", None) is None else float(res.mip_gap),
                    bound=None if getattr(res, "mip_dual_bound", None) is None else float(res.mip_dual_bound))
        return res, info

    def _finish(self, rows, lo, hi, n):
        A = lil_matrix((len(rows), n))
        for r, coefs in enumerate(rows):
            for j, v in coefs.items():
                A[r, j] = v
        self.A, self.lo, self.hi = A.tocsr(), np.array(lo), np.array(hi)

    def step(self):
        return 0.5 if abs(self.E - 2.0) < 1e-9 else 1.0 / self.E


class Compact(_Base):
    def __init__(self, raw):
        pb = self.pb = C.Problem(raw)
        self.raw = raw
        ids, K = pb.ids, range(pb.K)
        V = [0] + ids
        self.idx, lb, ub, integ = {}, [], [], []

        def var(key, lo, hi, isint):
            self.idx[key] = len(lb)
            lb.append(lo)
            ub.append(hi)
            integ.append(isint)

        for i in ids:
            var(("x", i), 1.0 if pb.vip[i] else 0.0, 1.0, 1)  # x_i = 1 for VIP patients
        for i in ids:
            for k in K:
                var(("y", i, k), 0.0, 1.0, 1)
        for k in K:
            for i in V:
                for j in V:
                    if i != j:
                        var(("z", i, j, k), 0.0, 1.0, 1)
        for i in ids:
            for k in K:
                var(("c", i, k), pb.e[i], pb.L[i], 0)
        n = len(lb)
        self.lb, self.ub, self.integ = np.array(lb), np.array(ub), np.array(integ)
        X = self.idx
        rows, lo, hi = [], [], []

        def row(coefs, l, h):
            rows.append(coefs)
            lo.append(l)
            hi.append(h)

        for i in ids:  # sum_k y_ik = x_i
            row({X["y", i, k]: 1.0 for k in K} | {X["x", i]: -1.0}, 0.0, 0.0)
        for i in ids:  # flow in = flow out = y_ik
            for k in K:
                row({X["z", j, i, k]: 1.0 for j in V if j != i} | {X["y", i, k]: -1.0}, 0.0, 0.0)
                row({X["z", i, j, k]: 1.0 for j in V if j != i} | {X["y", i, k]: -1.0}, 0.0, 0.0)
        for k in K:  # one route per caregiver, leaving and returning to the centre
            row({X["z", 0, j, k]: 1.0 for j in ids} | {X["z", j, 0, k]: -1.0 for j in ids}, 0.0, 0.0)
            row({X["z", 0, j, k]: 1.0 for j in ids}, -np.inf, 1.0)
        T = pb.T
        for k in K:
            for i in ids:  # first visit: c_ik >= t_0i - M0 (1 - z_0ik)
                M0 = max(0.0, T[0][i] - pb.e[i])
                row({X["c", i, k]: 1.0, X["z", 0, i, k]: -M0}, T[0][i] - M0, np.inf)
            for i in ids:  # time propagation
                for j in ids:
                    if i == j:
                        continue
                    d = pb.dur[i][k] + T[i][j]
                    M = max(0.0, pb.L[i] + d - pb.e[j])
                    row({X["c", j, k]: 1.0, X["c", i, k]: -1.0, X["z", i, j, k]: -M}, d - M, np.inf)
        Mskill = 10.0
        for i in ids:  # skill rule as stated: s_k - r_i >= -M (1 - y_ik),  s_k - r_i <= E + M (1 - y_ik)
            for k in K:
                dlt = pb.s[k] - pb.r[i]
                row({X["y", i, k]: Mskill}, -np.inf, Mskill + dlt)
                row({X["y", i, k]: Mskill}, -np.inf, Mskill + pb.E - dlt)
        row({X["x", i]: 1.0 for i in ids}, -np.inf, pb.g)  # centre capacity
        for k in K:  # workload
            row({X["y", i, k]: 1.0 for i in ids}, -np.inf, pb.q)
        self._finish(rows, lo, hi, n)
        self.E = pb.E
        # objectives
        f1 = np.zeros(n)
        self.f1_const = sum(pb.l[i] for i in pb.I2)
        for k in K:
            for j in ids:
                f1[X["z", 0, j, k]] += pb.f[k]
            for i in V:
                for j in V:
                    if i != j:
                        f1[X["z", i, j, k]] += pb.w * T[i][j]
            for i in ids:
                f1[X["y", i, k]] += pb.scost[i][k]
        for i in pb.I2:
            f1[X["x", i]] -= pb.l[i]
        f2 = np.zeros(n)
        for i in ids:
            for k in K:
                f2[X["y", i, k]] = pb.sat[i][k]
        self.f1, self.f2 = f1, f2
        self.size = dict(variables=n, binaries=int(self.integ.sum()), constraints=len(rows), nonzeros=int(self.A.nnz))

    def decode(self, x):
        pb, X = self.pb, self.idx
        routes = {}
        for k in range(pb.K):
            seq, cur = [], 0
            while True:
                nxt = [j for j in [0] + pb.ids if j != cur and x[X["z", cur, j, k]] > 0.5]
                if not nxt or nxt[0] == 0:
                    break
                cur = nxt[0]
                seq.append(cur)
                assert len(seq) <= pb.n, "cycle in decoded route"
            if seq:
                routes[pb.cid[k]] = seq
        v = I.validate(self.raw, routes)
        assert v["feasible"], v["violations"]
        served = sum(len(s) for s in routes.values())
        assert served == int(round(sum(x[X["y", i, k]] for i in pb.ids for k in range(pb.K)))), "subtour"
        return routes, v


class CompactMD(_Base):
    """the multi-day model (md-f1)-(md-fam) of the paper, with the same conventions as Compact"""

    def __init__(self, raw):
        self.raw = raw
        P = {p["id"]: p for p in raw["patients"]}
        Vis = sorted(raw["visits"], key=lambda v: v["id"])
        Cg = raw["caregivers"]
        K = range(len(Cg))
        D = range(raw["days"])
        T, E, b, w = raw["tt"], float(raw["E"]), raw["b"], raw["w"]
        self.E = E
        pat = {v["id"]: v["patient"] for v in Vis}
        vday = {d: [v["id"] for v in Vis if v["day"] == d] for d in D}
        vv = {v["id"]: v for v in Vis}
        r = {v: P[pat[v]]["r"] for v in pat}
        dur = {(v, k): r[v] / Cg[k]["s"] * vv[v]["a"] for v in pat for k in K}
        self.idx, lb, ub, integ = {}, [], [], []

        def var(key, lo, hi, isint):
            self.idx[key] = len(lb)
            lb.append(lo)
            ub.append(hi)
            integ.append(isint)

        for i in P:
            var(("x", i), 1.0 if P[i]["vip"] else 0.0, 1.0, 1)
        for v in pat:
            for k in K:
                var(("y", v, k), 0.0, 0.0 if Cg[k]["shift"][vv[v]["day"]] is None else 1.0, 1)
        for d in D:
            nodes = [0] + vday[d]
            for k in K:
                for u in nodes:
                    for v in nodes:
                        if u != v:
                            var(("z", d, u, v, k), 0.0, 1.0, 1)
        for v in pat:
            for k in K:
                var(("c", v, k), vv[v]["e"], vv[v]["L"], 0)
        for v in pat:
            for k in K:
                var(("h", v, k), 0.0, 1.0, 0)
        n = len(lb)
        self.lb, self.ub, self.integ = np.array(lb), np.array(ub), np.array(integ)
        X = self.idx
        rows, lo, hi = [], [], []

        def row(coefs, l, h):
            rows.append(coefs)
            lo.append(l)
            hi.append(h)

        row({X["x", i]: 1.0 for i in P}, -np.inf, raw["g"])  # caseload
        for v in pat:  # all or none of a patient's visits
            row({X["y", v, k]: 1.0 for k in K} | {X["x", pat[v]]: -1.0}, 0.0, 0.0)
        for d in D:
            nodes = [0] + vday[d]
            for v in vday[d]:
                for k in K:
                    row({X["z", d, u, v, k]: 1.0 for u in nodes if u != v} | {X["y", v, k]: -1.0}, 0.0, 0.0)
                    row({X["z", d, v, u, k]: 1.0 for u in nodes if u != v} | {X["y", v, k]: -1.0}, 0.0, 0.0)
            for k in K:
                row({X["z", d, 0, v, k]: 1.0 for v in vday[d]} | {X["z", d, v, 0, k]: -1.0 for v in vday[d]}, 0.0, 0.0)
                row({X["z", d, 0, v, k]: 1.0 for v in vday[d]}, -np.inf, 1.0)
                row({X["y", v, k]: 1.0 for v in vday[d]}, -np.inf, raw["q"])  # workload per day
                sh = Cg[k]["shift"][d]
                if sh is None:
                    continue
                alpha, beta = sh[0], sh[1]
                for v in vday[d]:  # start of the route
                    t0v = T[0][pat[v]]
                    M0 = max(0.0, alpha + t0v - vv[v]["e"])
                    row({X["c", v, k]: 1.0, X["z", d, 0, v, k]: -M0}, alpha + t0v - M0, np.inf)
                    if beta is not None:  # end of the shift
                        tv0 = T[pat[v]][0]
                        Mb = max(0.0, vv[v]["L"] + dur[v, k] + tv0 - beta)
                        row({X["c", v, k]: 1.0, X["z", d, v, 0, k]: Mb}, -np.inf, beta - dur[v, k] - tv0 + Mb)
                for u in vday[d]:  # time propagation
                    for v in vday[d]:
                        if u == v:
                            continue
                        dd = dur[u, k] + T[pat[u]][pat[v]]
                        M = max(0.0, vv[u]["L"] + dd - vv[v]["e"])
                        row({X["c", v, k]: 1.0, X["c", u, k]: -1.0, X["z", d, u, v, k]: -M}, dd - M, np.inf)
        Mskill = 10.0
        for v in pat:
            for k in K:
                dlt = Cg[k]["s"] - r[v]
                row({X["y", v, k]: Mskill}, -np.inf, Mskill + dlt)
                row({X["y", v, k]: Mskill}, -np.inf, Mskill + E - dlt)
        for v in pat:  # familiarity credits
            i = pat[v]
            earlier = [u for u in pat if pat[u] == i and vv[u]["day"] < vv[v]["day"]]
            for k in K:
                p0 = min(1.0, max(0.0, float(P[i]["fam0"].get(str(Cg[k]["id"]), 0.0))))
                row({X["h", v, k]: 1.0, X["y", v, k]: -1.0}, -np.inf, 0.0)
                row({X["h", v, k]: 1.0} | {X["y", u, k]: -1.0 for u in earlier}, -np.inf, p0)
        self._finish(rows, lo, hi, n)
        f1, f2 = np.zeros(n), np.zeros(n)
        l = {i: 0.0 if P[i]["vip"] else raw["theta"] * P[i]["r"] * sum(1 for v in pat if pat[v] == i) for i in P}
        self.f1_const = sum(l.values())
        for i in P:
            f1[X["x", i]] -= l[i]
        for d in D:
            nodes = [0] + vday[d]
            for k in K:
                for v in vday[d]:
                    f1[X["z", d, 0, v, k]] += Cg[k]["f"]
                for u in nodes:
                    for v in nodes:
                        if u != v:
                            f1[X["z", d, u, v, k]] += w * T[pat.get(u, 0)][pat.get(v, 0)]
        for v in pat:
            for k in K:
                f1[X["y", v, k]] += b * vv[v]["a"] * Cg[k]["s"] / r[v]
                f2[X["y", v, k]] = (Cg[k]["s"] - r[v]) / E
                f2[X["h", v, k]] = 1.0
        self.f1, self.f2 = f1, f2
        self.vday, self.K, self.D, self.Cg = vday, K, D, Cg
        self.size = dict(variables=n, binaries=int(self.integ.sum()), constraints=len(rows), nonzeros=int(self.A.nnz))

    def decode(self, x):
        X = self.idx
        plan = {}
        for d in self.D:
            plan[d] = {}
            for k in self.K:
                seq, cur = [], 0
                while True:
                    nxt = [v for v in [0] + self.vday[d] if v != cur and x[X["z", d, cur, v, k]] > 0.5]
                    if not nxt or nxt[0] == 0:
                        break
                    cur = nxt[0]
                    seq.append(cur)
                    assert len(seq) <= len(self.vday[d]), "cycle in decoded route"
                if seq:
                    plan[d][self.Cg[k]["id"]] = seq
        v = IM.validate(self.raw, plan)
        assert v["feasible"], v["violations"]
        served = sum(len(s) for p in plan.values() for s in p.values())
        assert served == int(round(sum(x[X["y", u, k]] for u in sum(self.vday.values(), []) for k in self.K))), \
            "subtour"
        return plan, v


def model(name):
    return CompactMD(IM.get(name)) if IM.is_md(name) else Compact(I.get(name))


def front(name, time_limit):
    m = model(name)
    pts, solves, eps = [], [], None
    while True:
        extra = [] if eps is None else [(m.f2, eps - 1e-6, np.inf)]
        r1, i1 = m.solve(m.f1, extra, time_limit)
        solves.append(dict(stage=1, eps=eps, **i1))
        if r1.status == 2:  # infeasible: the front is complete
            break
        if r1.status != 0:
            raise RuntimeError(f"{name}: stage 1 not solved to optimality ({r1.message})")
        cstar = r1.fun + m.f1_const
        r2, i2 = m.solve(-m.f2, extra + [(m.f1, -np.inf, r1.fun + 1e-4)], time_limit)
        solves.append(dict(stage=2, eps=eps, **i2))
        if r2.status != 0:
            raise RuntimeError(f"{name}: stage 2 not solved to optimality ({r2.message})")
        routes, v = m.decode(r2.x)
        assert abs(v["cost"] - cstar) < 1e-3 and abs(v["sat"] + r2.fun) < 1e-5, (v, cstar, r2.fun)
        pts.append(dict(cost=v["cost"], sat=v["sat"],
                        routes={str(k): val for k, val in routes.items()}))
        print(f"  {name}: point {len(pts)}  cost {v['cost']:.3f}  sat {v['sat']:.1f}  "
              f"({i1['time_s']:.1f}s + {i2['time_s']:.1f}s, {i1['nodes']}+{i2['nodes']} nodes)", flush=True)
        eps = v["sat"] + m.step()
    return dict(kind="front", size=m.size, points=pts, solves=solves,
                total_time_s=sum(s["time_s"] for s in solves))


def extremes(name, time_limit):
    m = model(name)
    out = dict(kind="extremes", size=m.size)
    r, i = m.solve(m.f1, [], time_limit)  # minimum cost
    out["min_cost"] = dict(i, value=None if r.x is None else r.fun + m.f1_const,
                           bound=None if i["bound"] is None else i["bound"] + m.f1_const)
    print(f"  {name} min_cost done in {i['time_s']:.0f}s", flush=True)
    r, i = m.solve(-m.f2, [], time_limit)  # maximum satisfaction
    out["max_sat"] = dict(i, value=None if r.x is None else -r.fun,
                          bound=None if i["bound"] is None else -i["bound"])
    for key in ("min_cost", "max_sat"):
        e = out[key]
        print(f"  {name} {key}: value {e['value']}  bound {e['bound']}  status {e['status']} "
              f"gap {e['gap']}  {e['time_s']:.0f}s", flush=True)
    return out


def compare(name, res):
    ex = {}
    for f in ("exact_fronts.json", "exact_fronts_md.json", os.path.join("e1", "exact_fronts_e1.json")):
        path = P.results(f)
        if os.path.exists(path):
            ex.update(json.load(open(path)))
    if name not in ex:
        return None
    a = [(round(p["cost"], 4), p["sat"]) for p in res["points"]]
    b = [(round(p["cost"], 4), p["sat"]) for p in ex[name]]
    same = len(a) == len(b) and all(abs(x[0] - y[0]) < 1e-3 and abs(x[1] - y[1]) < 1e-9 for x, y in zip(a, b))
    print(f"  {name}: compact MIP {len(a)} points, exact front {len(b)} points, identical: {same}", flush=True)
    return same


def best_known(inst):
    """minimum cost and maximum satisfaction over the union of all main runs (results/raw)"""
    import glob
    pts = []
    for f in glob.glob(os.path.join(P.RAW, f"{inst}__*.json")):
        with open(f, encoding="utf8") as fh:
            pts += [tuple(p) for p in json.load(fh)["front"]]
    return min(c for c, _ in pts), max(s for _, s in pts)


def table():
    """LaTeX table of the direct solutions -> manuscript/tables/compact-mip.tex"""
    sd = json.load(open(OUT)) if os.path.exists(OUT) else {}
    md = json.load(open(OUT_MD)) if os.path.exists(OUT_MD) else {}
    order = ["S10", "S15", "S20", "D-S8", "D-S10"]
    lines = [r"\begin{table}[H]", r"\centering", r"\small",
             r"\caption{Pareto fronts of the small instances obtained by solving the compact models with HiGHS.}",
             r"\label{tab:compact-mip}", r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r" & & & \multicolumn{2}{c}{$E=2$} & \multicolumn{2}{c}{$E=1$} & \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Instance & Variables & Constraints & Points & Time (s) & Points & Time (s) & Same as exact \\",
             r"\midrule"]
    for b in order:
        d = md if b.startswith("D-") else sd
        if b not in d:
            continue
        r2, r1 = d[b], d.get(b + "-E1")
        same = r2["identical_to_exact_front"] and (r1 is None or r1["identical_to_exact_front"])
        lines.append(f"{b} & {r2['size']['variables']:,} & {r2['size']['constraints']:,} & {len(r2['points'])} & "
                     f"{r2['total_time_s']:.1f} & " + (f"{len(r1['points'])} & {r1['total_time_s']:.1f}"
                                                        if r1 else "-- & --") + f" & {'yes' if same else 'no'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.95\linewidth}",
              r"\footnotesize",
              "Notes: Variables and constraints of the single-day model~\\eqref{eq:f1}--\\eqref{eq:capacity} "
              "(S10--S20) and the multi-day model~\\eqref{eq:md-f1}--\\eqref{eq:md-fam} (D-S8, D-S10) before "
              "presolve. Points: number of Pareto-optimal points found by the lexicographic $\\varepsilon$-constraint "
              "method; Time: total wall-clock time of its MIP solves (zero relative gap). Same as exact: the "
              "fronts coincide with the exact fronts of Section~\\ref{sec:indicators} for both values of $E$.",
              r"\end{minipage}", r"\end{table}"]
    ext = {k.split(":")[0]: v for k, v in sd.items() if k.endswith(":extremes")}
    if ext:
        lines += ["", r"\begin{table}[H]", r"\centering", r"\small",
                  r"\caption{Extreme points of the larger single-day instances from the compact model "
                  r"(HiGHS, time limit per solve).}",
                  r"\label{tab:compact-mip-extremes}", r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
                  r" & \multicolumn{4}{c}{Minimum cost} & \multicolumn{4}{c}{Maximum satisfaction} \\",
                  r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
                  r"Instance & MIP & Bound & Best known & Gap (\%) & MIP & Bound & Best known & Gap (\%) \\",
                  r"\midrule"]
        for b in ("M40", "M60", "L80", "G100"):
            if b not in ext:
                continue
            e = ext[b]
            bc, bs = best_known(b)

            def cell(x, fmt, status):
                return "--" if x is None else format(x, fmt) + ("$^*$" if status == 0 else "")
            mc, ms = e["min_cost"], e["max_sat"]
            gc = max(0.0, 100 * (bc - mc["bound"]) / bc)  # best known minimum cost above the lower bound
            gs = max(0.0, 100 * (ms["bound"] - bs) / bs)  # best known maximum satisfaction below the upper bound
            lines.append(f"{b} & {cell(mc['value'], '.2f', mc['status'])} & {mc['bound']:.2f} & {bc:.2f} & "
                         f"{gc:.2f} & {cell(ms['value'], '.1f', ms['status'])} & {ms['bound']:.1f} & {bs:.1f} & "
                         f"{gs:.2f} \\\\")
        tl = int(next(iter(ext.values()))["time_limit_s"])
        lines += [r"\bottomrule", r"\end{tabular}", "", r"\vspace{4pt}", r"\begin{minipage}{0.95\linewidth}",
                  r"\footnotesize",
                  f"Notes: Each extreme point solved separately by HiGHS with a time limit of {tl // 60} minutes. "
                  "MIP: best solution found by the solver ($^*$: proven optimal). Bound: best bound of the solver "
                  "(lower bound on the cost, upper bound on the satisfaction). Best known: minimum cost and maximum "
                  "satisfaction over all runs of all algorithms (Section~\\ref{sec:results-sd}). Gap: distance of the "
                  "best known value from the bound in \\% of the best known value, an upper bound on its distance "
                  "from the optimum.",
                  r"\end{minipage}", r"\end{table}"]
    path = os.path.join(P.TABLES, "compact-mip.tex")
    with open(path, "w", encoding="utf8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:] == ["--table"]:
        table()
        sys.exit(0)
    ap = argparse.ArgumentParser()
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--time-limit", type=float, default=3600.0, help="seconds per MIP solve")
    ap.add_argument("--extremes", action="store_true")
    args = ap.parse_args()
    out = OUT_MD if all(IM.is_md(n) for n in args.instances) else OUT
    assert out == OUT or all(IM.is_md(n) for n in args.instances), "do not mix single-day and multi-day instances"
    data = json.load(open(out)) if os.path.exists(out) else {}
    for name in args.instances:
        print(f"{name}: building the compact model", flush=True)
        res = extremes(name, args.time_limit) if args.extremes else front(name, args.time_limit)
        res["time_limit_s"] = args.time_limit
        if not args.extremes:
            res["identical_to_exact_front"] = compare(name, res)
        key = name + (":extremes" if args.extremes else "")
        data[key] = res
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(data, open(out, "w"), indent=1)
        print(f"{name}: {res['size']}  total {sum(s['time_s'] for s in res.get('solves', [])):.1f}s", flush=True)
