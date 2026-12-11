# -*- coding: utf-8 -*-
"""
Exact Pareto fronts of the small instances, computed independently of any earlier solver output.

Method "enum" (S10, S15): for every caregiver and every skill-feasible subset of at most q patients, try all
visiting orders; keep the time-feasible order with minimum travel. Combine caregivers by dynamic programming
over disjoint subsets with Pareto pruning.

Method "sp" (S10, S15, S20): generate every time-feasible route of every caregiver by label-setting dynamic
programming (labels (mask, last patient) with (departure time, travel) dominance), keep the minimum-travel
route of each (caregiver, subset), then solve a set-partitioning epsilon-constraint model
    min  sum_r (cost_r - sum_{i in r, i ordinary} l_i) lambda_r + sum_{i ordinary} l_i
    s.t. at most one route per caregiver, each patient at most once (VIP exactly once),
         sum_r |r| lambda_r <= g,  sum_r sat_r lambda_r >= eps,  lambda binary
with HiGHS (scipy.optimize.milp, relative gap 0).  Satisfaction values lie on a 0.5 grid (p_ik in {0,1},
E = 2), so stepping eps by 0.5 from the satisfaction of the last solution enumerates the whole front.
Method "mitm" (default; three caregivers, g >= |I|): DP route generation as above, then pair the routes of the
two smaller caregivers and look up the cheapest compatible route of the third one in a sum-over-subsets table
indexed by (available ordinary patients, satisfaction level).  Seconds for S20, no MIP solver needed.

All methods are exact because cost and satisfaction depend on the visiting order only through travel time
(Proposition 1 of the paper); on S10 and S15 all three give identical fronts.

usage: python exact_front.py S10 S15 S20 [--method mitm|sp|enum]   -> results/exact_fronts.json
"""
import argparse
import itertools
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances as I  # noqa: E402
from hhcbench import core as C  # noqa: E402

OUT = P.results("exact_fronts.json")


def _prune(lst):
    lst.sort(key=lambda x: (x[0], -x[1]))
    out, best = [], -1.0
    for item in lst:
        if item[1] > best + 1e-9:
            out.append(item)
            best = item[1]
    return out


# ---------------------------------------------------------------------------- route generation
def routes_enum(pb, c):
    elig = [i for i in pb.ids if pb.can[i][c]]
    best = {}
    for size in range(1, pb.q + 1):
        for sub in itertools.combinations(elig, size):
            b = None
            for perm in itertools.permutations(sub):
                seq = list(perm)
                if C.route_ok(pb, seq, c):
                    tr = C.route_travel(pb, seq)
                    if b is None or tr < b[0]:
                        b = (tr, perm)
            if b:
                best[sum(1 << (i - 1) for i in sub)] = (b[0], b[1])
    return best


def routes_dp(pb, c):
    """label-setting DP over (mask, last) with (departure time, travel) dominance"""
    T, e, L, dur = pb.T, pb.e, pb.L, pb.dur
    elig = [i for i in pb.ids if pb.can[i][c]]
    layer = {(0, 0): [(0.0, 0.0, ())]}
    best = {}
    for _ in range(pb.q):
        nxt = defaultdict(list)
        for (mask, last), labels in layer.items():
            for t, tr, seq in labels:
                for j in elig:
                    bit = 1 << (j - 1)
                    if mask & bit:
                        continue
                    arr = t + T[last][j]
                    b = arr if arr > e[j] else e[j]
                    if b > L[j] + 1e-9:
                        continue
                    nxt[(mask | bit, j)].append((b + dur[j][c], tr + T[last][j], seq + (j,)))
        layer = {}
        for key, labels in nxt.items():
            labels.sort(key=lambda x: (x[0], x[1]))
            keep, best_tr = [], float("inf")
            for lab in labels:  # Pareto filter on (time, travel)
                if lab[1] < best_tr - 1e-9:
                    keep.append(lab)
                    best_tr = lab[1]
            layer[key] = keep
            mask, last = key
            for t, tr, seq in keep:
                total = tr + T[last][0]
                if mask not in best or total < best[mask][0] - 1e-9:
                    best[mask] = (total, seq)
        if not layer:
            break
    return best


def columns(pb, method):
    cols = []  # (caregiver, mask, cost, sat, seq)
    for c in range(pb.K):
        rs = routes_enum(pb, c) if method == "enum" else routes_dp(pb, c)
        for mask, (tr, seq) in rs.items():
            cost = pb.f[c] + pb.w * tr + sum(pb.scost[i][c] for i in seq)
            sat = sum(pb.sat[i][c] for i in seq)
            cols.append((c, mask, cost, sat, tuple(seq)))
    return cols


# ---------------------------------------------------------------------------- front by DP combination
def front_dp(pb, cols):
    by_c = defaultdict(list)
    for c, mask, cost, sat, seq in cols:
        by_c[c].append((mask, cost, sat, seq))
    cur = {0: [(0.0, 0.0, ())]}
    for c in sorted(range(pb.K), key=lambda k: -len(by_c[k])):
        nxt = defaultdict(list)
        for m, lst in cur.items():
            for cost, sat, plan in lst:
                nxt[m].append((cost, sat, plan))
            for rm, rc, rs, seq in by_c[c]:
                if m & rm:
                    continue
                tgt = nxt[m | rm]
                for cost, sat, plan in lst:
                    tgt.append((cost + rc, sat + rs, plan + ((c, seq),)))
        cur = {m: _prune(v) for m, v in nxt.items()}
    vipmask = sum(1 << (i - 1) for i in pb.I1)
    final = []
    for m, lst in cur.items():
        if m & vipmask != vipmask or bin(m).count("1") > pb.g:
            continue
        oc = sum(pb.l[i] for i in pb.I2 if not (m >> (i - 1)) & 1)
        final += [(cost + oc, sat, plan) for cost, sat, plan in lst]
    return _prune(final)


# ---------------------------------------------------------------------------- front by meet-in-the-middle
def front_mitm(pb, cols, chunk=40000):
    """Exact front for three caregivers and g >= |I| (no capacity restriction).
    A plan is one route (possibly empty) per caregiver with disjoint patient sets. Routes of the two smaller
    caregivers are paired explicitly; for the largest one we tabulate, for every set S of ordinary patients and
    every satisfaction level, the cheapest route whose ordinary patients lie in S (sum-over-subsets transform),
    separately for each set of VIP patients it serves. Satisfaction lies on a 0.5 grid, so levels are integers 2*sat.
    Costs are adjusted by -l_i for every served ordinary patient; the plan cost is the adjusted sum + sum_i l_i."""
    assert pb.K == 3 and pb.g >= pb.n, "front_mitm assumes three caregivers and a non-binding capacity"
    for _, _, _, sat, _ in cols:
        assert abs(2 * sat - round(2 * sat)) < 1e-9, "satisfaction is not on a 0.5 grid"
    by_c = defaultdict(list)
    for c, mask, cost, sat, seq in cols:
        by_c[c].append((mask, cost, sat, seq))
    for c in range(3):
        by_c[c].append((0, 0.0, 0.0, ()))
    big = max(range(3), key=lambda c: len(by_c[c]))
    c1, c2 = [c for c in range(3) if c != big]
    Vm = sum(1 << (i - 1) for i in pb.I1)
    O = [i for i in pb.ids if not pb.vip[i]]
    nO = len(O)
    pos = {i: k for k, i in enumerate(O)}

    def comp(m):  # ordinary patients of mask m as an nO-bit index
        x = 0
        for i in O:
            if m >> (i - 1) & 1:
                x |= 1 << pos[i]
        return x

    def lsum(m):
        return sum(pb.l[i] for i in O if m >> (i - 1) & 1)

    fullO = (1 << nO) - 1
    NS = 4 * pb.n + 1  # 2 * max satisfaction (2 per patient) + 1
    # pairs of the two smaller caregivers, grouped by the VIP patients still to be covered
    groups = defaultdict(list)
    for a, (m1, k1, s1, q1) in enumerate(by_c[c1]):
        for b, (m2, k2, s2, q2) in enumerate(by_c[c2]):
            if m1 & m2:
                continue
            m12 = m1 | m2
            groups[Vm & ~m12].append((fullO & ~comp(m12), k1 + k2 - lsum(m12), int(round(2 * (s1 + s2))), a, b))
    big_by_v = defaultdict(list)
    for r, (m3, k3, s3, q3) in enumerate(by_c[big]):
        big_by_v[m3 & Vm].append((comp(m3), k3 - lsum(m3), int(round(2 * s3)), r))
    G = np.full(2 * NS, np.inf)
    arg = {}
    for v, plist in groups.items():
        routes = big_by_v.get(v, [])
        if not routes:
            continue
        arr = np.full((1 << nO, NS), np.inf)
        o = np.array([x[0] for x in routes])
        sv = np.array([x[2] for x in routes])
        av = np.array([x[1] for x in routes])
        np.minimum.at(arr, (o, sv), av)
        for bit in range(nO):  # sum-over-subsets: arr[S] = min over subsets of S
            view = arr.reshape(1 << (nO - bit - 1), 2, 1 << bit, NS)
            np.minimum(view[:, 1], view[:, 0], out=view[:, 1])
        P = np.array([(p[0], p[1], p[2]) for p in plist], dtype=float)
        for st in range(0, len(P), chunk):
            blk = P[st:st + chunk]
            S = blk[:, 0].astype(np.int64)
            rows = arr[S] + blk[:, 1][:, None]
            s12 = blk[:, 2].astype(np.int64)
            for sval in np.unique(s12):
                sel = np.flatnonzero(s12 == sval)
                sub = rows[sel]
                k = sub.argmin(axis=0)
                vals = sub[k, np.arange(NS)]
                tgt = G[sval:sval + NS]
                better = np.flatnonzero(vals < tgt - 1e-9)
                for s3 in better:
                    tgt[s3] = vals[s3]
                    arg[int(sval + s3)] = (v, st + int(sel[k[s3]]), int(s3))
    total_l = sum(pb.l[i] for i in O)
    pts, best = [], np.inf
    for t in range(len(G) - 1, -1, -1):  # highest satisfaction first, keep strictly cheaper points
        if np.isfinite(G[t]) and G[t] < best - 1e-9:
            best = G[t]
            v, pidx, s3 = arg[t]
            S, _, _, a, b = groups[v][pidx]
            target = G[t] - groups[v][pidx][1]
            r = min((x for x in big_by_v[v] if x[2] == s3 and (x[0] & ~S) == 0 and abs(x[1] - target) < 1e-6),
                    key=lambda x: x[1])[3]
            plan = tuple((c, by_c[c][idx][3]) for c, idx in ((c1, a), (c2, b), (big, r)) if by_c[c][idx][3])
            pts.append((G[t] + total_l, t / 2.0, plan))
    return _prune(pts)


# ---------------------------------------------------------------------------- front by set partitioning
def front_sp(pb, cols, time_limit=3600):
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix
    nC = len(cols)
    lsum = sum(pb.l[i] for i in pb.I2)
    obj = np.array([cost - sum(pb.l[i] for i in seq) for c, m, cost, sat, seq in cols])
    rows = pb.K + pb.n + 1
    A = lil_matrix((rows, nC))
    for j, (c, m, cost, sat, seq) in enumerate(cols):
        A[c, j] = 1
        for i in seq:
            A[pb.K + pb.ids.index(i), j] = 1
        A[pb.K + pb.n, j] = len(seq)
    lo = np.zeros(rows)
    hi = np.ones(rows)
    for k, i in enumerate(pb.ids):
        if pb.vip[i]:
            lo[pb.K + k] = 1
    hi[pb.K + pb.n] = pb.g
    sat = np.array([s for _, _, _, s, _ in cols])
    base = LinearConstraint(A.tocsr(), lo, hi)
    front, eps = [], None
    while True:
        cons = [base]
        if eps is not None:
            cons.append(LinearConstraint(sat.reshape(1, -1), eps - 1e-6, np.inf))
        res = milp(obj, constraints=cons, integrality=np.ones(nC), bounds=Bounds(0, 1),
                   options=dict(mip_rel_gap=0.0, time_limit=time_limit, disp=False))
        if res.status != 0:
            if res.status != 2:  # 2 = infeasible: end of the front; anything else is a solver problem
                raise RuntimeError(f"HiGHS status {res.status}: {res.message}")
            break
        chosen = [cols[j] for j in np.flatnonzero(res.x > 0.5)]
        cost = sum(c_[2] for c_ in chosen) + lsum - sum(pb.l[i] for c_ in chosen for i in c_[4])
        s = sum(c_[3] for c_ in chosen)
        front.append((cost, s, tuple((c_[0], c_[4]) for c_ in chosen)))
        eps = s + 0.5
    return _prune(front)


def exact_front(name, method):
    raw = I.get(name)
    pb = C.Problem(raw)
    t0 = time.time()
    cols = columns(pb, "enum" if method == "enum" else "dp")
    t1 = time.time()
    front = {"enum": front_dp, "sp": front_sp, "mitm": front_mitm}[method](pb, cols)
    pts = []
    for cost, sat, plan in front:  # independent check of every exact point
        rd = {pb.cid[c]: list(seq) for c, seq in plan}
        v = I.validate(raw, rd)
        assert v["feasible"] and abs(v["cost"] - cost) < 1e-6 and abs(v["sat"] - sat) < 1e-6, (v, cost, sat)
        pts.append(dict(cost=cost, sat=sat, routes=rd))
    print(f"{name} [{method}]: {len(cols)} routes in {t1 - t0:.1f}s, {len(pts)} Pareto-optimal points in "
          f"{time.time() - t1:.1f}s", flush=True)
    return pts, dict(method=method, routes=len(cols), route_time_s=t1 - t0, front_time_s=time.time() - t1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--method", choices=["enum", "sp", "mitm"], default="mitm")
    args = ap.parse_args()
    data = json.load(open(OUT)) if os.path.exists(OUT) else {}
    meta = data.pop("_meta", {})
    for name in args.instances:
        pts, info = exact_front(name, args.method)
        if name in data and len(data[name]) == len(pts):
            same = all(abs(a["cost"] - b["cost"]) < 1e-6 and abs(a["sat"] - b["sat"]) < 1e-9
                       for a, b in zip(data[name], pts))
            print(f"  agrees with the stored front ({meta.get(name, {}).get('method')}): {same}")
        data[name] = pts
        meta[name] = info
    data["_meta"] = meta
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(data, open(OUT, "w"), indent=1)
    for name, pts in data.items():
        if name != "_meta":
            print(name, [(round(p["cost"], 2), p["sat"]) for p in pts])
