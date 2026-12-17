# -*- coding: utf-8 -*-
"""
Multi-day model with endogenous familiarity: problem data, exact evaluation, repair, heuristics and operators.
Exposes the same interface as ``core`` so that every algorithm in ``algorithms.py`` runs unchanged.

Model summary (Section "Multi-day extension" of the paper)
  * visits v of patient pi(v) on day d(v) with window [e_v, L_v], service time a_v; requirement r_i
  * caregiver k: one route per working day, starts at alpha_kd, must be back by beta_kd (if given), <= q visits
  * ordinary patients are outsourced for the whole horizon (cost theta*r_i per visit); VIP patients never
  * at most g patients in the caseload
  * F1 = fixed (per caregiver-day used) + travel + service + outsourcing
  * F2 = sum over served visits of (s_k - r_i)/E + phi_vk, where phi_vk = 1 if caregiver k is familiar to the
         patient: initially (p0_ik = 1) or because k served the patient on an earlier day (endogenous familiarity)
Solution: routes[d][c] = list of visit ids; out = outsourced (ordinary) patient ids.
"""
import math
import random
import sys

from .core import (Archive2D, INF, QTable, crowding, dominates, nondominated_sort, nsga2_select,  # noqa: F401
                   tournament, hv_norm)
from . import core as _core


# ============================================================================ problem
class MDProblem:
    def __init__(self, raw, fe_max=None, checkpoints=20, static_fam=False):
        self.name = raw.get("name", "")
        self.raw = raw
        self.static_fam = static_fam  # True: familiarity only from p0 (no learning across days)
        self.D = int(raw["days"])
        P = sorted(raw["patients"], key=lambda p: p["id"])
        self.pids = [p["id"] for p in P]
        self.np_ = len(P)
        mp = max(self.pids) + 1
        self.r, self.vip = [0] * mp, [False] * mp
        C = raw["caregivers"]
        self.K = len(C)
        self.cid = [c["id"] for c in C]
        self.s = [c["s"] for c in C]
        self.f = [c["f"] for c in C]
        self.shift = [[tuple(sh) if sh is not None else None for sh in c["shift"]] for c in C]
        self.fam0 = [set() for _ in range(mp)]
        for p in P:
            i = p["id"]
            self.r[i], self.vip[i] = p["r"], p["vip"]
            for c in range(self.K):
                if float(p["fam0"].get(str(self.cid[c]), 0.0)) >= 1:
                    self.fam0[i].add(c)
        V = sorted(raw["visits"], key=lambda v: v["id"])
        self.vids = [v["id"] for v in V]
        self.n = len(V)  # FE budget is 1200 * number of visits
        mv = max(self.vids) + 1
        self.pat, self.day = [0] * mv, [0] * mv
        self.e, self.L, self.a = [0.0] * mv, [0.0] * mv, [0.0] * mv
        for v in V:
            j = v["id"]
            self.pat[j], self.day[j], self.e[j], self.L[j], self.a[j] = v["patient"], v["day"], v["e"], v["L"], v["a"]
        self.visits_of = {i: [] for i in self.pids}
        for j in self.vids:
            self.visits_of[self.pat[j]].append(j)
        for i in self.pids:
            self.visits_of[i].sort(key=lambda j: (self.day[j], self.e[j]))
        self.vday = [[j for j in self.vids if self.day[j] == d] for d in range(self.D)]
        self.T = [[float(x) for x in row] for row in raw["tt"]]
        self.q, self.g, self.E = int(raw["q"]), int(raw["g"]), float(raw["E"])
        self.b, self.w, self.theta = float(raw["b"]), float(raw["w"]), float(raw["theta"])
        self.I1 = [i for i in self.pids if self.vip[i]]
        self.I2 = [i for i in self.pids if not self.vip[i]]
        self.l = [0.0] * mp  # outsourcing cost of the whole patient
        for i in self.I2:
            self.l[i] = self.theta * self.r[i] * len(self.visits_of[i])
        self.can = [[False] * self.K for _ in range(mv)]
        self.dur = [[0.0] * self.K for _ in range(mv)]
        self.scost = [[0.0] * self.K for _ in range(mv)]
        self.st = [[0.0] * self.K for _ in range(mv)]  # skill term (s_k - r_i)/E
        for j in self.vids:
            i = self.pat[j]
            for c in range(self.K):
                d = self.s[c] - self.r[i]
                self.can[j][c] = 0 <= d <= self.E and self.shift[c][self.day[j]] is not None
                self.dur[j][c] = self.r[i] / self.s[c] * self.a[j]
                self.scost[j][c] = self.s[c] / self.r[i] * self.a[j] * self.b
                self.st[j][c] = d / self.E
        self.cands = {j: [c for c in range(self.K) if self.can[j][c]] for j in self.vids}
        self.sat_ub = max(1e-9, sum(max((self.st[j][c] for c in self.cands[j]), default=0.0) + 1.0 for j in self.vids))
        self.c_ref = sum(self.l) + self.D * sum(self.f) + sum(
            min((self.scost[j][c] for c in self.cands[j]), default=0.0) + 2 * self.w * self.T[0][self.pat[j]]
            for i in self.I1 for j in self.visits_of[i])
        import numpy as _np
        _M = _np.array(self.T)
        self.metric = all(bool((_M[i][None, :] <= _M[i][:, None] + _M + 1e-3).all()) for i in range(len(_M)))
        self.fe = 0
        self.fe_max = fe_max if fe_max is not None else 1200 * self.n
        self.archive = Archive2D()
        self.ops = sys.modules[__name__]
        self.ck_fe = [int(self.fe_max * (k + 1) / checkpoints) for k in range(checkpoints)]
        self.ck_pts = []

    def rho(self, lam):
        lam = min(max(lam, 0.0), 0.995)
        return lam / (1.0 - lam) * self.c_ref / self.sat_ub

    def norm(self, sol):
        return sol.cost / self.c_ref, (self.sat_ub - sol.sat) / self.sat_ub

    def left(self):
        return self.fe_max - self.fe

    def start(self, c, d):
        return self.shift[c][d][0]

    def end(self, c, d):
        return self.shift[c][d][1]


# ============================================================================ solution
class Solution:
    __slots__ = ("routes", "out", "lam", "cost", "sat", "viol", "obj", "rank", "cd", "fit")

    def __init__(self, D, K):
        self.routes = [[[] for _ in range(K)] for _ in range(D)]
        self.out = []
        self.lam = random.random()
        self.cost = self.sat = 0.0
        self.viol = INF
        self.obj = (INF, INF)
        self.rank, self.cd, self.fit = 0, 0.0, 0.0

    def copy(self):
        s = Solution.__new__(Solution)
        s.routes = [[r[:] for r in day] for day in self.routes]
        s.out = self.out[:]
        s.lam, s.cost, s.sat, s.viol, s.obj = self.lam, self.cost, self.sat, self.viol, self.obj
        s.rank, s.cd, s.fit = self.rank, self.cd, self.fit
        return s

    @property
    def feasible(self):
        return self.viol <= 1e-9

    def route_dict(self, pb):
        return {d: {pb.cid[c]: r[:] for c, r in enumerate(day) if r} for d, day in enumerate(self.routes)}


# ============================================================================ timing
def route_ok(pb, seq, c, d):
    if len(seq) > pb.q:
        return False
    sh = pb.shift[c][d]
    if sh is None:
        return not seq
    if not seq:
        return True
    T, e, L, dur, pat = pb.T, pb.e, pb.L, pb.dur, pb.pat
    t, last = sh[0], 0
    for j in seq:
        loc = pat[j]
        t += T[last][loc]
        if t < e[j]:
            t = e[j]
        if t > L[j] + 1e-9:
            return False
        t += dur[j][c]
        last = loc
    return sh[1] is None or t + T[last][0] <= sh[1] + 1e-9


def route_travel(pb, seq):
    if not seq:
        return 0.0
    T, pat = pb.T, pb.pat
    tot, last = 0.0, 0
    for j in seq:
        tot += T[last][pat[j]]
        last = pat[j]
    return tot + T[last][0]


def _lateness(pb, seq, c, d):
    T, e, L, dur, pat = pb.T, pb.e, pb.L, pb.dur, pb.pat
    sh = pb.shift[c][d]
    t, last, late = (sh[0] if sh else 0.0), 0, 0.0
    for j in seq:
        t += T[last][pat[j]]
        t = max(t, e[j])
        late += max(0.0, t - L[j])
        t += dur[j][c]
        last = pat[j]
    if sh and sh[1] is not None:
        late += max(0.0, t + T[last][0] - sh[1])
    return late


def schedule(pb, seq, c, d):
    """start times and forward slacks including the end-of-shift constraint"""
    T, e, L, dur, pat = pb.T, pb.e, pb.L, pb.dur, pb.pat
    sh = pb.shift[c][d]
    n = len(seq)
    b, wt = [0.0] * n, [0.0] * n
    t, last = sh[0], 0
    for k, j in enumerate(seq):
        arr = t + T[last][pat[j]]
        bj = arr if arr > e[j] else e[j]
        wt[k] = bj - arr
        b[k] = bj
        t = bj + dur[j][c]
        last = pat[j]
    F = [0.0] * n
    ret_slack = INF if sh[1] is None else sh[1] - (t + T[last][0])
    for k in range(n - 1, -1, -1):
        v = pb.L[seq[k]] - b[k]
        nxt = wt[k + 1] + F[k + 1] if k + 1 < n else ret_slack
        F[k] = v if v < nxt else nxt
    return b, F, t


def insertion_ok(pb, seq, c, d, sched, x, pos):
    b, F, finish = sched
    T, e, L, dur, pat = pb.T, pb.e, pb.L, pb.dur, pb.pat
    sh = pb.shift[c][d]
    lx = pat[x]
    if pos > 0:
        prev = seq[pos - 1]
        arr = b[pos - 1] + dur[prev][c] + T[pat[prev]][lx]
    else:
        arr = sh[0] + T[0][lx]
    bx = arr if arr > e[x] else e[x]
    if bx > L[x] + 1e-9:
        return False
    if pos < len(seq):
        nx = seq[pos]
        an = bx + dur[x][c] + T[lx][pat[nx]]
        bn = an if an > e[nx] else e[nx]
        return bn - b[pos] <= F[pos] + 1e-9
    return sh[1] is None or bx + dur[x][c] + T[lx][0] <= sh[1] + 1e-9


# ============================================================================ familiarity bookkeeping
def caregivers_by_day(pb, sol):
    """{patient: {day: set(caregiver indices)}} for the current routes"""
    m = {i: {} for i in pb.pids}
    for d in range(pb.D):
        for c, r in enumerate(sol.routes[d]):
            for j in r:
                m[pb.pat[j]].setdefault(d, set()).add(c)
    return m


def familiar(pb, cbd, i, c, d):
    """is caregiver c familiar to patient i on day d (initially or through a visit on an earlier day)?"""
    if c in pb.fam0[i]:
        return True
    if pb.static_fam:
        return False
    for dd, cs in cbd[i].items():
        if dd < d and c in cs:
            return True
    return False


def patient_sat(pb, assign, i):
    """satisfaction of patient i for an assignment {visit: caregiver} of its visits"""
    seen = set(pb.fam0[i])
    tot, cur_day, today = 0.0, None, []
    for j in pb.visits_of[i]:
        if j not in assign:
            continue
        d, c = pb.day[j], assign[j]
        if d != cur_day:
            if not pb.static_fam:
                seen.update(today)
            today, cur_day = [], d
        tot += pb.st[j][c] + (1.0 if c in seen else 0.0)
        today.append(c)
    return tot


# ============================================================================ evaluation
def evaluate(pb, sol):
    pb.fe += 1
    T, e, L, w, pat = pb.T, pb.e, pb.L, pb.w, pb.pat
    cost = sat = late = viol = 0.0
    seen = {i: set(pb.fam0[i]) for i in pb.pids}
    served = set()
    for d in range(pb.D):
        today = []
        for c, seq in enumerate(sol.routes[d]):
            if not seq:
                continue
            sh = pb.shift[c][d]
            if sh is None:
                viol += len(seq)
                continue
            cost += pb.f[c]
            t, last = sh[0], 0
            for j in seq:
                loc = pat[j]
                tr = T[last][loc]
                t += tr
                cost += w * tr
                if t < e[j]:
                    t = e[j]
                if t > L[j] + 1e-9:
                    late += t - L[j]
                if not pb.can[j][c] or pb.day[j] != d:
                    viol += 1.0
                if j in served:
                    viol += 1.0
                served.add(j)
                cost += pb.scost[j][c]
                i = pat[j]
                sat += pb.st[j][c] + (1.0 if c in seen[i] else 0.0)
                today.append((i, c))
                t += pb.dur[j][c]
                last = loc
            t += T[last][0]
            cost += w * T[last][0]
            if sh[1] is not None and t > sh[1] + 1e-9:
                late += t - sh[1]
            if len(seq) > pb.q:
                viol += len(seq) - pb.q
        if not pb.static_fam:
            for i, c in today:
                seen[i].add(c)
    kept, out = 0, []
    for i in pb.pids:
        vs = pb.visits_of[i]
        n_srv = sum(1 for j in vs if j in served)
        if n_srv == len(vs):
            kept += 1
        elif n_srv == 0:
            if pb.vip[i]:
                viol += len(vs)
            else:
                cost += pb.l[i]
                out.append(i)
        else:
            viol += len(vs) - n_srv
    viol += max(0, kept - pb.g)
    viol += late / 60.0
    sol.out = out
    sol.cost, sol.sat, sol.viol = cost, sat, viol
    sol.obj = (cost, -sat)
    added = pb.archive.add(cost, sat, sol) if viol <= 1e-9 else False
    while len(pb.ck_pts) < len(pb.ck_fe) and pb.fe >= pb.ck_fe[len(pb.ck_pts)]:
        pb.ck_pts.append(pb.archive.points())
    return added


def objectives(pb, sol):
    """uncounted exact objectives (used for exact deltas inside the knowledge-based local search)"""
    fe, ck, arc = pb.fe, pb.ck_pts, pb.archive
    pb.archive = Archive2D()
    pb.ck_pts = list(pb.ck_fe)  # suppress checkpoint recording
    s = sol.copy()
    evaluate(pb, s)
    pb.fe, pb.ck_pts, pb.archive = fe, ck, arc
    return s.cost, s.sat, s.viol


# ============================================================================ insertion and repair
def best_insertion(pb, sol, j, lam, cache, cbd):
    best = (INF, -1, -1)
    rho = pb.rho(lam) if lam > 0 else 0.0
    d, i = pb.day[j], pb.pat[j]
    T, w, pat = pb.T, pb.w, pb.pat
    lj = pat[j]
    for c in pb.cands[j]:
        seq = sol.routes[d][c]
        if len(seq) >= pb.q:
            continue
        phi = 1.0 if familiar(pb, cbd, i, c, d) else 0.0
        base = (0.0 if seq else pb.f[c]) + pb.scost[j][c] - rho * (pb.st[j][c] + phi)
        if pb.metric and base >= best[0]:
            continue
        key = (d, c)
        sched = cache.get(key)
        if sched is None:
            sched = schedule(pb, seq, c, d)
            cache[key] = sched
        prev = 0
        for pos in range(len(seq) + 1):
            nx = pat[seq[pos]] if pos < len(seq) else 0
            sc = base + w * (T[prev][lj] + T[lj][nx] - T[prev][nx])
            if sc < best[0] and insertion_ok(pb, seq, c, d, sched, j, pos):
                best = (sc, c, pos)
            prev = nx
    return best


def _remove_patient(pb, sol, i):
    for d in range(pb.D):
        for r in sol.routes[d]:
            r[:] = [j for j in r if pb.pat[j] != i]


def repair(pb, sol, pref=False, lam=None, order="tight"):
    """Feasibility repair (see core.repair).  Patients are (re)inserted visit by visit in day order so that the
    familiarity built on earlier days is visible to the insertion score; an ordinary patient whose visits cannot
    all be inserted (or, with pref=True, whose total insertion score exceeds l_i) is outsourced as a whole."""
    lam = sol.lam if lam is None else lam
    if not pref:
        lam = 0.0
    out = set(i for i in sol.out if not pb.vip[i])
    # 1) structure, skills, workload, time windows / shifts
    seen = set()
    for d in range(pb.D):
        for c in range(pb.K):
            keep = []
            for j in sol.routes[d][c]:
                if j in seen or pb.day[j] != d or pb.pat[j] in out:
                    continue
                seen.add(j)
                if pb.can[j][c]:
                    keep.append(j)
            while len(keep) > pb.q:
                keep.pop(random.randrange(len(keep)))
            while keep and not route_ok(pb, keep, c, d):
                # remove the first late visit, or the last one if only the shift end is violated
                T, e, L, dur, pat = pb.T, pb.e, pb.L, pb.dur, pb.pat
                t, last, removed = pb.shift[c][d][0], 0, False
                for k, j in enumerate(keep):
                    t += T[last][pat[j]]
                    t = max(t, e[j])
                    if t > L[j] + 1e-9:
                        keep.pop(k)
                        removed = True
                        break
                    t += dur[j][c]
                    last = pat[j]
                if not removed:
                    keep.pop()
            sol.routes[d][c] = keep
    present = {}
    for d in range(pb.D):
        for c in range(pb.K):
            for j in sol.routes[d][c]:
                present.setdefault(pb.pat[j], []).append(j)
    kept = set(present)
    # 2) capacity on the caseload
    if len(kept) > pb.g:
        cand = [(pb.l[i] + 1e-6 * random.random(), i) for i in kept if not pb.vip[i]]
        cand.sort()
        for _, i in cand[:len(kept) - pb.g]:
            _remove_patient(pb, sol, i)
            kept.discard(i)
            out.add(i)
    # 3) (re)insert missing visits patient by patient
    todo = [i for i in pb.pids if i not in out]
    if order == "random":
        random.shuffle(todo)
        todo.sort(key=lambda i: not pb.vip[i])
    else:
        todo.sort(key=lambda i: (not pb.vip[i], i not in kept,
                                 min((pb.L[j] - pb.e[j] for j in pb.visits_of[i]), default=0.0), random.random()))
    cbd = caregivers_by_day(pb, sol)
    cache = {}
    for i in todo:
        have = set(present.get(i, []))
        missing = [j for j in pb.visits_of[i] if j not in have]
        if not missing:
            continue
        whole = not have  # patient not yet in the plan: outsourcing it is a real option
        if whole and not pb.vip[i] and len(kept) >= pb.g:
            out.add(i)
            continue
        placed, score, ok = [], 0.0, True
        for j in missing:
            sc, c, pos = best_insertion(pb, sol, j, lam, cache, cbd)
            if c < 0:
                ok = False
                break
            d = pb.day[j]
            sol.routes[d][c].insert(pos, j)
            cache.pop((d, c), None)
            cbd[i].setdefault(d, set()).add(c)
            placed.append((d, c, j))
            score += sc
        reject = not ok or (pref and whole and not pb.vip[i] and score > pb.l[i])
        if reject and not pb.vip[i]:
            for d, c, j in placed:
                sol.routes[d][c].remove(j)
                cache.pop((d, c), None)
            _remove_patient(pb, sol, i)
            for d in range(pb.D):
                for c in range(pb.K):
                    cache.pop((d, c), None)
            cbd[i] = {}
            out.add(i)
            kept.discard(i)
            continue
        if not ok:  # VIP visit without feasible slot: least-lateness position (stays infeasible)
            for j in missing[len(placed):]:
                d = pb.day[j]
                best = None
                for c in pb.cands[j]:
                    seq = sol.routes[d][c]
                    for pos in range(len(seq) + 1):
                        cs = seq[:pos] + [j] + seq[pos:]
                        lt = _lateness(pb, cs, c, d) + 1e3 * max(0, len(cs) - pb.q)
                        if best is None or lt < best[0]:
                            best = (lt, c, pos)
                if best is not None:
                    sol.routes[d][best[1]].insert(best[2], j)
                    cache.pop((d, best[1]), None)
                    cbd[i].setdefault(d, set()).add(best[1])
        kept.add(i)
    sol.out = sorted(i for i in out if not pb.vip[i])


# ============================================================================ initial heuristics
def _random_outsourcing(pb):
    ords = pb.I2[:]
    random.shuffle(ords)
    k = random.randint(0, len(ords) // 3)
    outs = ords[:k]
    need = pb.np_ - len(outs) - pb.g
    if need > 0:
        outs += ords[k:k + need]
    return outs


def _primary_assignment(pb, sol, order, n_groups):
    """give every patient of `order` a primary caregiver (groups of consecutive patients) and put all its visits
    on that caregiver's daily routes at the best feasible position; the repair handles the rest"""
    n_groups = max(1, min(n_groups, pb.K))
    size = max(1, math.ceil(len(order) / n_groups)) if order else 1
    unused = sorted(range(pb.K), key=lambda c: (pb.s[c], random.random()))
    cache, cbd = {}, caregivers_by_day(pb, sol)
    for k in range(0, len(order), size):
        grp = order[k:k + size]
        rmax = max(pb.r[i] for i in grp)
        pick = next((c for c in unused if pb.s[c] >= rmax), None)
        if pick is None:
            continue
        unused.remove(pick)
        for i in grp:
            for j in pb.visits_of[i]:
                if not pb.can[j][pick]:
                    continue
                d = pb.day[j]
                seq = sol.routes[d][pick]
                if len(seq) >= pb.q:
                    continue
                sched = cache.get((d, pick)) or schedule(pb, seq, pick, d)
                cache[(d, pick)] = sched
                best = None
                prev = 0
                for pos in range(len(seq) + 1):
                    nx = pb.pat[seq[pos]] if pos < len(seq) else 0
                    dt = pb.T[prev][pb.pat[j]] + pb.T[pb.pat[j]][nx] - pb.T[prev][nx]
                    if (best is None or dt < best[0]) and insertion_ok(pb, seq, pick, d, sched, j, pos):
                        best = (dt, pos)
                    prev = nx
                if best is not None:
                    seq.insert(best[1], j)
                    cache.pop((d, pick), None)
                    cbd[i].setdefault(d, set()).add(pick)


def heuristic_h1(pb, pref=False):
    sol = Solution(pb.D, pb.K)
    outs = _random_outsourcing(pb)
    so = set(outs)
    inside = [i for i in pb.pids if i not in so]
    random.shuffle(inside)
    inside.sort(key=lambda i: pb.r[i])
    _primary_assignment(pb, sol, inside, pb.K)
    sol.out = outs
    repair(pb, sol, pref)
    return sol


def heuristic_h2(pb, pref=False):
    sol = Solution(pb.D, pb.K)
    outs = _random_outsourcing(pb)
    so = set(outs)
    inside = [i for i in pb.pids if i not in so]
    inside.sort(key=lambda i: (not pb.fam0[i], min(pb.e[j] for j in pb.visits_of[i])))
    _primary_assignment(pb, sol, inside, pb.K)
    sol.out = outs
    repair(pb, sol, pref)
    return sol


def random_solution(pb, pref=False):
    sol = Solution(pb.D, pb.K)
    sol.out = _random_outsourcing(pb)
    repair(pb, sol, pref, order="random")
    return sol


def initial_population(pb, size, pref=False):
    hs = [heuristic_h1, heuristic_h2, random_solution]
    pop = []
    for k in range(size):
        s = hs[k % 3](pb, pref)
        evaluate(pb, s)
        pop.append(s)
    return pop


# ============================================================================ variation
def crossover(pb, p1, p2, pref=False, lam=None):
    """Caregiver-schedule crossover: the whole weekly schedule of a random subset of p1's caregivers, the other
    caregivers' schedules from p2 without already placed visits; missing visits are re-inserted by the repair."""
    child = Solution(pb.D, pb.K)
    child.lam = lam if lam is not None else (random.choice((p1.lam, p2.lam)) if random.random() < 0.8
                                             else random.random())
    used = [c for c in range(pb.K) if any(p1.routes[d][c] for d in range(pb.D))]
    take = set(random.sample(used, random.randint(1, len(used)))) if used else set()
    placed = set()
    for c in take:
        for d in range(pb.D):
            child.routes[d][c] = p1.routes[d][c][:]
            placed.update(child.routes[d][c])
    for c in range(pb.K):
        if c in take:
            continue
        for d in range(pb.D):
            child.routes[d][c] = [j for j in p2.routes[d][c] if j not in placed]
            placed.update(child.routes[d][c])
    kept = {pb.pat[j] for j in placed}
    src = p1 if random.random() < 0.5 else p2
    child.out = [i for i in src.out if i not in kept]
    repair(pb, child, pref)
    return child


def _rand_route(s, min_len=1):
    rs = [(d, c) for d, day in enumerate(s.routes) for c, r in enumerate(day) if len(r) >= min_len]
    return random.choice(rs) if rs else None


def m1_swap_in_route(pb, s):
    dc = _rand_route(s, 2)
    if dc:
        r = s.routes[dc[0]][dc[1]]
        i, j = random.sample(range(len(r)), 2)
        r[i], r[j] = r[j], r[i]


def m2_move_in_route(pb, s):
    dc = _rand_route(s, 2)
    if dc:
        r = s.routes[dc[0]][dc[1]]
        i, j = random.sample(range(len(r)), 2)
        r.insert(j, r.pop(i))


def m3_swap_between_routes(pb, s):
    d = random.randrange(pb.D)
    rs = [r for r in s.routes[d] if r]
    if len(rs) >= 2:
        a, b = random.sample(rs, 2)
        i, j = random.randrange(len(a)), random.randrange(len(b))
        a[i], b[j] = b[j], a[i]


def m4_swap_with_outsourced(pb, s):
    if not s.out:
        return
    kept = {pb.pat[j] for day in s.routes for r in day for j in r if not pb.vip[pb.pat[j]]}
    j = random.choice(s.out)
    s.out.remove(j)
    if kept:
        i = random.choice(sorted(kept))
        _remove_patient(pb, s, i)
        s.out.append(i)


def m5_outsource(pb, s):
    kept = sorted({pb.pat[j] for day in s.routes for r in day for j in r if not pb.vip[pb.pat[j]]})
    if kept:
        i = random.choice(kept)
        _remove_patient(pb, s, i)
        s.out.append(i)


def m6_recall(pb, s):
    if s.out:
        s.out.remove(random.choice(s.out))


def m7_ruin(pb, s):
    dc = _rand_route(s, 1)
    if dc:
        r = s.routes[dc[0]][dc[1]]
        k = random.randint(1, len(r))
        st = random.randint(0, len(r) - k)
        del r[st:st + k]


def m8_related_removal(pb, s):
    d = random.randrange(pb.D)
    served = [(c, j) for c, r in enumerate(s.routes[d]) for j in r]
    if not served:
        return
    _, seed = random.choice(served)
    k = random.randint(2, max(3, int(0.1 * len(pb.vday[d]))))
    T, pat = pb.T, pb.pat
    rel = sorted(served, key=lambda cj: T[pat[seed]][pat[cj[1]]] / 50.0 + abs(pb.e[seed] - pb.e[cj[1]]) / 400.0)
    for c, j in rel[:k]:
        s.routes[d][c].remove(j)
    if s.out and random.random() < 0.5:
        for i in random.sample(s.out, min(len(s.out), random.randint(1, 3))):
            s.out.remove(i)


def m9_patient_reinsert(pb, s):
    """continuity move: remove every visit of one patient; the repair re-inserts them in day order, where the
    familiarity built by the first re-inserted visit makes the same caregiver attractive on later days"""
    kept = sorted({pb.pat[j] for day in s.routes for r in day for j in r})
    if kept:
        i = random.choice(kept)
        _remove_patient(pb, s, i)


MA_MUTATIONS = [m1_swap_in_route, m2_move_in_route, m3_swap_between_routes, m4_swap_with_outsourced]
EXT7_MUTATIONS = MA_MUTATIONS + [m5_outsource, m6_recall, m7_ruin]
EXT_MUTATIONS = EXT7_MUTATIONS + [m8_related_removal, m9_patient_reinsert]


# ============================================================================ Ma et al. KLS (per daily route)
def _kls_last_two(pb, sol, prop):
    new = sol.copy()
    changed = False
    T, L, pat = pb.T, pb.L, pb.pat
    for d in range(pb.D):
        for c, r in enumerate(new.routes[d]):
            if len(r) < 2:
                continue
            i, j = r[-2], r[-1]
            t, last = pb.start(c, d), 0
            for v in r[:-2]:
                t = max(t + T[last][pat[v]], pb.e[v]) + pb.dur[v][c]
                last = pat[v]
            ip = last
            ti, tj, tij, tji = T[ip][pat[i]], T[ip][pat[j]], T[pat[i]][pat[j]], T[pat[j]][pat[i]]
            zi, zj = pb.dur[i][c], pb.dur[j][c]
            if prop == 1:
                ok = L[i] < t + ti and L[j] < t + tj and tj < ti < tij + tj and zi > zj
            elif prop == 2:
                ok = L[i] > t + tj + zj + tji and L[j] < t + tj and tj < ti < tij + tj
            else:
                ok = L[i] > t + tj + zj + tji and (t + tj) < L[j] < (t + ti + zi + tij) and tj < ti < tij + tj
            if ok:
                cand = r[:-2] + [j, i]
                if route_ok(pb, cand, c, d):
                    new.routes[d][c] = cand
                    changed = True
    return new, changed


def kls4(pb, sol):
    """Property 4 at patient level: outsource a served ordinary patient i and serve an outsourced j with r_i < r_j"""
    new = sol.copy()
    kept = sorted({pb.pat[v] for day in new.routes for r in day for v in r if not pb.vip[pb.pat[v]]})
    pairs = [(i, j) for j in new.out for i in kept if pb.r[i] < pb.r[j]]
    if not pairs:
        return new, False
    i, j = random.choice(pairs)
    _remove_patient(pb, new, i)
    new.out = [x for x in new.out if x != j] + [i]
    return new, True


MA_KLS = [lambda pb, s: _kls_last_two(pb, s, 1), lambda pb, s: _kls_last_two(pb, s, 2),
          lambda pb, s: _kls_last_two(pb, s, 3), kls4]


def apply_ma_kls(pb, sol):
    new, changed = random.choice(MA_KLS)(pb, sol)
    if not changed:
        return sol
    repair(pb, new, False)
    evaluate(pb, new)
    return new


# ============================================================================ SK-LS (multi-day)
def _improves(dc, ds):
    return dc <= 1e-9 and ds >= -1e-9 and (dc < -1e-9 or ds > 1e-9)


def _try(pb, s, cand, base):
    """exact bi-objective change of a candidate (uncounted evaluation); returns new base if dominance-improving"""
    c, sat, viol = objectives(pb, cand)
    if viol <= 1e-9 and _improves(c - base[0], sat - base[1]):
        return (c, sat)
    return None


def sk1_resequence(pb, s, max_moves=10):
    moves = 0
    for d in range(pb.D):
        for c, r in enumerate(s.routes[d]):
            n = len(r)
            if n < 2:
                continue
            improved = True
            while improved and moves < max_moves:
                improved = False
                base = route_travel(pb, r)
                for a in range(n - 1):
                    for b in range(a + 1, n):
                        for cand in (r[:a] + r[a:b + 1][::-1] + r[b + 1:], r[:a] + r[a + 1:b + 1] + [r[a]] + r[b + 1:]):
                            if route_travel(pb, cand) < base - 1e-9 and route_ok(pb, cand, c, d):
                                r[:] = cand
                                improved = True
                                moves += 1
                                break
                        if improved:
                            break
                    if improved:
                        break
    return moves


def sk2_relocate(pb, s, max_moves=3, tries=20):
    """move a visit to another caregiver on the same day when the exact change (incl. familiarity effects on
    the patient's later visits) is dominance-improving"""
    base = objectives(pb, s)[:2]
    moves = 0
    allv = [(d, c, j) for d in range(pb.D) for c, r in enumerate(s.routes[d]) for j in r]
    random.shuffle(allv)
    for d, c, j in allv[:tries]:
        if moves >= max_moves:
            break
        if j not in s.routes[d][c]:
            continue
        cand = s.copy()
        cand.routes[d][c].remove(j)
        cbd = caregivers_by_day(pb, cand)
        for c2 in pb.cands[j]:
            if c2 == c or len(cand.routes[d][c2]) >= pb.q:
                continue
            seq = cand.routes[d][c2]
            sched = schedule(pb, seq, c2, d)
            best = None
            for pos in range(len(seq) + 1):
                if insertion_ok(pb, seq, c2, d, sched, j, pos):
                    prev = pb.pat[seq[pos - 1]] if pos > 0 else 0
                    nx = pb.pat[seq[pos]] if pos < len(seq) else 0
                    dt = pb.T[prev][pb.pat[j]] + pb.T[pb.pat[j]][nx] - pb.T[prev][nx]
                    if best is None or dt < best[0]:
                        best = (dt, pos)
            if best is None:
                continue
            trial = cand.copy()
            trial.routes[d][c2].insert(best[1], j)
            res = _try(pb, s, trial, base)
            if res:
                s.routes, base = trial.routes, res
                moves += 1
                break
        del cbd
    return moves


def sk3_recall(pb, s, max_moves=3):
    """recall an outsourced patient whose visits can all be inserted at total cost below l_i: satisfaction cannot
    decrease, so the move is dominance-improving"""
    base = objectives(pb, s)[:2]
    moves = 0
    outs = s.out[:]
    random.shuffle(outs)
    for i in outs:
        if moves >= max_moves:
            break
        trial = s.copy()
        trial.out = [x for x in trial.out if x != i]
        repair(pb, trial, False)
        if i in trial.out:
            continue
        res = _try(pb, s, trial, base)
        if res:
            s.routes, s.out, base = trial.routes, trial.out, res
            moves += 1
    return moves


def sk4_reassign(pb, s, max_moves=3, tries=20):
    """exchange the caregivers of two routes on one day (sequences kept)"""
    base = objectives(pb, s)[:2]
    moves = 0
    cand_pairs = [(d, a, b) for d in range(pb.D) for a in range(pb.K) for b in range(a + 1, pb.K)
                  if s.routes[d][a] or s.routes[d][b]]
    random.shuffle(cand_pairs)
    for d, a, b in cand_pairs[:tries]:
        if moves >= max_moves:
            break
        ra, rb = s.routes[d][a], s.routes[d][b]
        if any(not pb.can[j][b] for j in ra) or any(not pb.can[j][a] for j in rb):
            continue
        if not (route_ok(pb, ra, b, d) and route_ok(pb, rb, a, d)):
            continue
        trial = s.copy()
        trial.routes[d][a], trial.routes[d][b] = rb[:], ra[:]
        res = _try(pb, s, trial, base)
        if res:
            s.routes, base = trial.routes, res
            moves += 1
    return moves


def sk5_continuity(pb, s, max_moves=2, tries=10):
    """continuity alignment: move the visits of a patient to its most frequent caregiver where feasible; the
    first-encounter structure of the familiarity term makes this the satisfaction-maximising assignment"""
    base = objectives(pb, s)[:2]
    moves = 0
    cbd = caregivers_by_day(pb, s)
    pts = [i for i in pb.pids if len({c for cs in cbd[i].values() for c in cs}) > 1]
    random.shuffle(pts)
    for i in pts[:tries]:
        if moves >= max_moves:
            break
        freq = {}
        where = {}
        for d in range(pb.D):
            for c, r in enumerate(s.routes[d]):
                for j in r:
                    if pb.pat[j] == i:
                        freq[c] = freq.get(c, 0) + 1
                        where[j] = (d, c)
        target = max(freq, key=lambda c: (freq[c], c in pb.fam0[i]))
        trial = s.copy()
        ok = True
        for j, (d, c) in where.items():
            if c == target:
                continue
            if not pb.can[j][target]:
                ok = False
                break
            trial.routes[d][c].remove(j)
            seq = trial.routes[d][target]
            if len(seq) >= pb.q:
                ok = False
                break
            sched = schedule(pb, seq, target, d)
            pos = next((p for p in range(len(seq) + 1) if insertion_ok(pb, seq, target, d, sched, j, p)), None)
            if pos is None:
                ok = False
                break
            seq.insert(pos, j)
        if not ok:
            continue
        res = _try(pb, s, trial, base)
        if res:
            s.routes, base = trial.routes, res
            moves += 1
    return moves


SK_LS = [sk1_resequence, sk2_relocate, sk3_recall, sk4_reassign, sk5_continuity]


def apply_sk(pb, sol):
    new = sol.copy()
    moves = random.choice(SK_LS)(pb, new)
    if moves == 0:
        return sol
    pb.fe += moves - 1
    evaluate(pb, new)
    return new


# ============================================================================ ALNS destroy operators
def _removal_size(pb):
    return random.randint(1, max(2, min(30, int(0.3 * pb.n / max(1, pb.D)))))


def d_random(pb, s):
    served = [(d, c, j) for d in range(pb.D) for c, r in enumerate(s.routes[d]) for j in r]
    for d, c, j in random.sample(served, min(len(served), _removal_size(pb))):
        s.routes[d][c].remove(j)


def d_worst(pb, s):
    T, pat = pb.T, pb.pat
    det = []
    for d in range(pb.D):
        for c, r in enumerate(s.routes[d]):
            for k, j in enumerate(r):
                p = pat[r[k - 1]] if k > 0 else 0
                nx = pat[r[k + 1]] if k + 1 < len(r) else 0
                det.append((T[p][pat[j]] + T[pat[j]][nx] - T[p][nx] + pb.scost[j][c] + random.random() * 5, d, c, j))
    det.sort(reverse=True)
    for _, d, c, j in det[:_removal_size(pb)]:
        s.routes[d][c].remove(j)


def d_shaw(pb, s):
    m8_related_removal(pb, s)


def d_route(pb, s):
    dc = _rand_route(s, 1)
    if dc:
        s.routes[dc[0]][dc[1]] = []


def d_patient(pb, s):
    for _ in range(random.randint(1, 3)):
        m9_patient_reinsert(pb, s)


def release_outsourced(pb, s):
    if s.out:
        s.out = random.sample(s.out, random.randint(0, len(s.out)))


DESTROYS = [d_random, d_worst, d_shaw, d_route, d_patient]
