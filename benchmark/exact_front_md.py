# -*- coding: utf-8 -*-
"""
Exact Pareto fronts of small multi-day instances (endogenous familiarity).

1. For every caregiver c and day d, generate every time- and shift-feasible route over that day's visits by
   label-setting DP and keep the minimum-travel route of each visit subset (cost and the skill part of the
   satisfaction depend on the order only through travel).
2. Solve the epsilon-constraint set-partitioning MILP with HiGHS (relative gap 0):
     min  sum_r cost_r lam_r + sum_{i ordinary} l_i (1 - x_i)
     s.t. sum_{r covers v} lam_r = x_{pi(v)}                       every visit v
          x_i = 1 (VIP),  sum_i x_i <= g,  sum_{r in R(c,d)} lam_r <= 1
          phi_vc <= sum_{r in R(c,d(v)), r covers v} lam_r          familiarity only if c serves v
          phi_vc <= p0_{pi(v)c} + sum_{d' < d(v)} sum_{r in R(c,d') covering pi(v)} lam_r
          sum_r skill_r lam_r + sum_{v,c} phi_vc >= eps,   0 <= phi_vc <= 1
   Satisfaction lies on a 0.5 grid, so eps steps by 0.5 from the satisfaction of the previous solution.
Every point is re-validated with instances_md.validate.

usage: python exact_front_md.py D-S8 D-S10     -> results/exact_fronts_md.json
"""
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402
from hhcbench import mdcore as M  # noqa: E402

OUT = P.results("exact_fronts_md.json")


def day_routes(pb, c, d):
    T, e, L, dur, pat = pb.T, pb.e, pb.L, pb.dur, pb.pat
    sh = pb.shift[c][d]
    if sh is None:
        return {}
    elig = [j for j in pb.vday[d] if pb.can[j][c]]
    bit = {j: 1 << k for k, j in enumerate(elig)}
    layer = {(0, 0): [(sh[0], 0.0, ())]}
    best = {}
    for _ in range(pb.q):
        nxt = defaultdict(list)
        for (mask, last), labels in layer.items():
            for t, tr, seq in labels:
                for j in elig:
                    if mask & bit[j]:
                        continue
                    arr = t + T[last][pat[j]]
                    bj = max(arr, e[j])
                    if bj > L[j] + 1e-9:
                        continue
                    nxt[(mask | bit[j], pat[j])].append((bj + dur[j][c], tr + T[last][pat[j]], seq + (j,)))
        layer = {}
        for key, labels in nxt.items():
            labels.sort()
            keep, btr = [], float("inf")
            for lab in labels:
                if lab[1] < btr - 1e-9:
                    keep.append(lab)
                    btr = lab[1]
            layer[key] = keep
            mask, last = key
            for t, tr, seq in keep:
                ret = t + T[last][0]
                if sh[1] is not None and ret > sh[1] + 1e-9:
                    continue
                total = tr + T[last][0]
                if mask not in best or total < best[mask][0] - 1e-9:
                    best[mask] = (total, seq)
        if not layer:
            break
    return best


def exact_front_md(name, time_limit=3600):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    raw = IM.get(name)
    pb = M.MDProblem(raw)
    t0 = time.time()
    cols = []  # (d, c, seq, cost, skill)
    for d in range(pb.D):
        for c in range(pb.K):
            for mask, (tr, seq) in day_routes(pb, c, d).items():
                cost = pb.f[c] + pb.w * tr + sum(pb.scost[j][c] for j in seq)
                cols.append((d, c, seq, cost, sum(pb.st[j][c] for j in seq)))
    nl = len(cols)
    P = pb.pids
    px = {i: nl + k for k, i in enumerate(P)}
    phis = [(j, c) for j in pb.vids for c in pb.cands[j]]
    pphi = {jc: nl + len(P) + k for k, jc in enumerate(phis)}
    nv = nl + len(P) + len(phis)
    rows, lo, hi = [], [], []
    A = lil_matrix((len(pb.vids) + 1 + pb.D * pb.K + 2 * len(phis) + 1, nv))
    r = 0
    covers = defaultdict(list)  # visit -> columns
    covers_pat = defaultdict(list)  # (patient, c, d) -> columns
    for k, (d, c, seq, cost, sk) in enumerate(cols):
        for j in seq:
            covers[j].append(k)
        for i in {pb.pat[j] for j in seq}:
            covers_pat[(i, c, d)].append(k)
    for j in pb.vids:  # visit served iff patient kept
        for k in covers[j]:
            A[r, k] = 1
        A[r, px[pb.pat[j]]] = -1
        lo.append(0)
        hi.append(0)
        r += 1
    for i in P:  # caseload
        A[r, px[i]] = 1
    lo.append(0)
    hi.append(pb.g)
    r += 1
    for d in range(pb.D):
        for c in range(pb.K):
            for k, col in enumerate(cols):
                if col[0] == d and col[1] == c:
                    A[r, k] = 1
            lo.append(0)
            hi.append(1)
            r += 1
    for (j, c) in phis:
        d, i = pb.day[j], pb.pat[j]
        A[r, pphi[(j, c)]] = 1  # phi <= served by c
        for k in covers[j]:
            if cols[k][1] == c:
                A[r, k] = -1
        lo.append(-np.inf)
        hi.append(0)
        r += 1
        A[r, pphi[(j, c)]] = 1  # phi <= p0 + earlier visits by c
        for dd in range(d):
            for k in covers_pat.get((i, c, dd), []):
                A[r, k] = -1
        lo.append(-np.inf)
        hi.append(1.0 if c in pb.fam0[i] else 0.0)
        r += 1
    sat_row = r
    for k, col in enumerate(cols):
        A[r, k] = col[4]
    for jc in phis:
        A[r, pphi[jc]] = 1
    A = A.tocsr()
    obj = np.zeros(nv)
    for k, col in enumerate(cols):
        obj[k] = col[3]
    for i in pb.I2:
        obj[px[i]] = -pb.l[i]
    const = sum(pb.l[i] for i in pb.I2)
    lb, ub = np.zeros(nv), np.ones(nv)
    for i in pb.I1:
        lb[px[i]] = 1
    integ = np.zeros(nv)
    integ[:nl + len(P)] = 1
    lo, hi = np.array(lo, float), np.array(hi, float)
    front, eps = [], None
    while True:
        lo_e, hi_e = lo.copy(), hi.copy()
        lo_e = np.append(lo_e, -np.inf if eps is None else eps - 1e-6)
        hi_e = np.append(hi_e, np.inf)
        res = milp(obj, constraints=[LinearConstraint(A, lo_e, hi_e)], integrality=integ, bounds=Bounds(lb, ub),
                   options=dict(mip_rel_gap=0.0, time_limit=time_limit, disp=False))
        if res.status != 0:
            if res.status != 2:
                raise RuntimeError(f"HiGHS status {res.status}: {res.message}")
            break
        plan = {d: {} for d in range(pb.D)}
        for k in np.flatnonzero(res.x[:nl] > 0.5):
            d, c, seq, _, _ = cols[k]
            plan[d][pb.cid[c]] = list(seq)
        v = IM.validate(raw, plan)
        assert v["feasible"], v["violations"]
        assert abs(v["cost"] - (res.fun + const)) < 1e-2, (v["cost"], res.fun + const)  # solver round-off
        front.append((v["cost"], v["sat"], plan))
        eps = v["sat"] + 0.5
    front.sort(key=lambda x: (x[0], -x[1]))
    nd, best = [], -1
    for cst, st, plan in front:
        if st > best + 1e-9:
            nd.append(dict(cost=cst, sat=st, plan={str(d): {str(k): v for k, v in p.items()} for d, p in plan.items()}))
            best = st
    print(f"{name}: {len(cols)} daily routes, {len(nd)} Pareto-optimal points in {time.time() - t0:.1f}s", flush=True)
    return nd


if __name__ == "__main__":
    data = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in sys.argv[1:]:
        data[name] = exact_front_md(name)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        json.dump(data, open(OUT, "w"), indent=1)
    for name, pts in data.items():
        print(name, [(round(p["cost"], 2), p["sat"]) for p in pts])
