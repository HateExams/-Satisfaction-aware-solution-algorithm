# -*- coding: utf-8 -*-
"""
Shared components used by every algorithm in the benchmark: problem data, solution encoding,
exact MIP-consistent evaluation with a fitness-evaluation (FE) counter and an unbounded
non-dominated recorder, feasibility repair, initial heuristics, variation operators and
local searches.

Objectives (both minimised internally): f1 = total operating cost, f2 = -total satisfaction.
A solution is feasible iff it satisfies every constraint of the MIP (hard time windows,
skill matching with maximum deviation E, workload q, centre capacity g, VIP patients served).
"""
import bisect
import math
import random

INF = float("inf")
PREF_MODE = "norm"


# ============================================================================ problem
class Problem:
    def __init__(self, raw, fe_max=None, checkpoints=20):
        self.name = raw.get("name", "")
        self.raw = raw
        P = sorted(raw["patients"], key=lambda p: p["id"])
        C = raw["caregivers"]
        self.ids = [p["id"] for p in P]
        self.n = len(P)
        m = max(self.ids) + 1
        self.m = m
        self.e, self.L, self.a = [0.0] * m, [0.0] * m, [0.0] * m
        self.r, self.vip, self.l = [0] * m, [False] * m, [0.0] * m
        for p in P:
            i = p["id"]
            self.e[i], self.L[i], self.a[i], self.r[i], self.vip[i] = p["e"], p["L"], p["a"], p["r"], p["vip"]
            self.l[i] = 0.0 if p["vip"] else 50.0 * p["r"]
        self.K = len(C)
        self.cid = [c["id"] for c in C]
        self.s = [c["s"] for c in C]
        self.f = [c["f"] for c in C]
        self.T = [[float(x) for x in row] for row in raw["tt"]]
        import numpy as _np
        _M = _np.array(self.T)
        # triangle inequality T[i][j] <= T[i][k] + T[k][j] for all i, j, k (enables a pruning rule)
        self.metric = all(bool((_M[i][None, :] <= _M[i][:, None] + _M + 1e-3).all()) for i in range(len(_M)))
        self.q, self.g, self.E = int(raw["q"]), int(raw["g"]), float(raw["E"])
        self.b, self.w = float(raw["b"]), float(raw["w"])
        self.I1 = [i for i in self.ids if self.vip[i]]
        self.I2 = [i for i in self.ids if not self.vip[i]]
        fam = {p["id"]: p["fam"] for p in P}
        self.can = [[False] * self.K for _ in range(m)]
        self.dur = [[0.0] * self.K for _ in range(m)]
        self.scost = [[0.0] * self.K for _ in range(m)]
        self.sat = [[0.0] * self.K for _ in range(m)]
        for i in self.ids:
            for c in range(self.K):
                d = self.s[c] - self.r[i]
                self.can[i][c] = 0 <= d <= self.E
                u = self.r[i] / self.s[c]
                v = (self.s[c] / self.r[i]) ** 2
                self.dur[i][c] = u * self.a[i]
                self.scost[i][c] = u * self.a[i] * v * self.b
                pik = min(1.0, max(0.0, float(fam[i].get(str(self.cid[c]), 0.0))))
                self.sat[i][c] = pik + d / self.E
        self.cands = {i: [c for c in range(self.K) if self.can[i][c]] for i in self.ids}
        # scales used by preference-guided repair and fixed objective normalisation
        self.sat_scale = max(self.l) if max(self.l) > 0 else 100.0
        self.sat_ub = max(1e-9, sum(max((self.sat[i][c] for c in self.cands[i]), default=0.0) for i in self.ids))
        self.c_ref = sum(self.l) + sum(self.f) + sum(
            min((self.scost[i][c] for c in self.cands[i]), default=0.0) for i in self.I1) + 2 * self.w * sum(
            self.T[0][i] for i in self.I1)
        # budget + recorder
        self.fe = 0
        self.fe_max = fe_max if fe_max is not None else 1200 * self.n
        self.archive = Archive2D()
        import sys as _sys
        self.ops = _sys.modules[__name__]  # model-specific operators used by the algorithms
        self.ck_fe = [int(self.fe_max * (k + 1) / checkpoints) for k in range(checkpoints)]
        self.ck_pts = []

    def rho(self, lam):
        """cost units per unit of satisfaction implied by preference lam in [0, 1].
        PREF_MODE 'norm': the weighted normalised objective (1-lam) f1/c_ref + lam f2/sat_ub, i.e. the same
        trade-off as the MOEA/D weight vector (lam, 1-lam); 'sigma': fixed scale sigma = max_i l_i."""
        if PREF_MODE == "sigma":
            return lam * self.sat_scale
        lam = min(max(lam, 0.0), 0.995)
        return lam / (1.0 - lam) * self.c_ref / self.sat_ub

    def norm(self, sol):
        """fixed normalisation: cost / c_ref and satisfaction loss / sat_ub (both roughly in [0, 1])"""
        return sol.cost / self.c_ref, (self.sat_ub - sol.sat) / self.sat_ub

    def left(self):
        return self.fe_max - self.fe


# ============================================================================ recorder
class Archive2D:
    """Unbounded archive of feasible non-dominated (cost min, satisfaction max) points."""

    def __init__(self):
        self.costs, self.sats, self.sols = [], [], []

    def add(self, cost, sat, sol):
        i = bisect.bisect_right(self.costs, cost + 1e-7)
        if i > 0 and self.sats[i - 1] >= sat - 1e-7:
            return False
        j = bisect.bisect_left(self.costs, cost - 1e-7)
        k = j
        while k < len(self.costs) and self.sats[k] <= sat + 1e-7:
            k += 1
        del self.costs[j:k], self.sats[j:k], self.sols[j:k]
        self.costs.insert(j, cost)
        self.sats.insert(j, sat)
        self.sols.insert(j, sol.copy())
        return True

    def points(self):
        return list(zip(self.costs, self.sats))

    def __len__(self):
        return len(self.costs)


# ============================================================================ solution
class Solution:
    __slots__ = ("routes", "out", "lam", "cost", "sat", "viol", "obj", "rank", "cd", "fit")

    def __init__(self, K):
        self.routes = [[] for _ in range(K)]
        self.out = []
        self.lam = random.random()
        self.cost = self.sat = 0.0
        self.viol = INF
        self.obj = (INF, INF)
        self.rank, self.cd, self.fit = 0, 0.0, 0.0

    def copy(self):
        s = Solution.__new__(Solution)
        s.routes = [r[:] for r in self.routes]
        s.out = self.out[:]
        s.lam, s.cost, s.sat, s.viol, s.obj = self.lam, self.cost, self.sat, self.viol, self.obj
        s.rank, s.cd, s.fit = self.rank, self.cd, self.fit
        return s

    @property
    def feasible(self):
        return self.viol <= 1e-9

    def route_dict(self, pb):
        return {pb.cid[c]: r[:] for c, r in enumerate(self.routes) if r}


def evaluate(pb, sol):
    """Exact MIP objective values + constraint violation; counts one FE; records feasible ND points."""
    pb.fe += 1
    T, e, L, w = pb.T, pb.e, pb.L, pb.w
    cost = sat = late = viol = 0.0
    seen = set()
    for c, seq in enumerate(sol.routes):
        if not seq:
            continue
        cost += pb.f[c]
        t, last = 0.0, 0
        dur, sc, st = pb.dur, pb.scost, pb.sat
        for i in seq:
            tr = T[last][i]
            t += tr
            cost += w * tr
            if t < e[i]:
                t = e[i]
            if t > L[i] + 1e-9:
                late += t - L[i]
            if not pb.can[i][c]:
                viol += 1.0
            if i in seen:
                viol += 1.0
            seen.add(i)
            cost += sc[i][c]
            sat += st[i][c]
            t += dur[i][c]
            last = i
        cost += w * T[last][0]
        if len(seq) > pb.q:
            viol += len(seq) - pb.q
    if len(seen) > pb.g:
        viol += len(seen) - pb.g
    for i in pb.I1:
        if i not in seen:
            viol += 1.0
    out = []
    for i in pb.I2:
        if i not in seen:
            cost += pb.l[i]
            out.append(i)
    sol.out = out
    viol += late / 60.0
    sol.cost, sol.sat, sol.viol = cost, sat, viol
    sol.obj = (cost, -sat)
    added = pb.archive.add(cost, sat, sol) if viol <= 1e-9 else False
    while len(pb.ck_pts) < len(pb.ck_fe) and pb.fe >= pb.ck_fe[len(pb.ck_pts)]:
        pb.ck_pts.append(pb.archive.points())
    return added


def dominates(a, b):
    """Deb's constrained domination."""
    fa, fb = a.viol <= 1e-9, b.viol <= 1e-9
    if fa and not fb:
        return True
    if fb and not fa:
        return False
    if not fa:
        return a.viol < b.viol
    return (a.obj[0] <= b.obj[0] and a.obj[1] <= b.obj[1]) and (a.obj[0] < b.obj[0] or a.obj[1] < b.obj[1])


# ============================================================================ route timing
def route_ok(pb, seq, c):
    if len(seq) > pb.q:
        return False
    T, e, L, dur = pb.T, pb.e, pb.L, pb.dur
    t, last = 0.0, 0
    for i in seq:
        t += T[last][i]
        if t < e[i]:
            t = e[i]
        if t > L[i] + 1e-9:
            return False
        t += dur[i][c]
        last = i
    return True


def route_travel(pb, seq):
    if not seq:
        return 0.0
    T = pb.T
    d, last = 0.0, 0
    for i in seq:
        d += T[last][i]
        last = i
    return d + T[last][0]


def schedule(pb, seq, c):
    """start times b and forward time slacks F (Savelsbergh) for O(1) insertion feasibility checks"""
    T, e, L, dur = pb.T, pb.e, pb.L, pb.dur
    n = len(seq)
    b, wt = [0.0] * n, [0.0] * n
    t, last = 0.0, 0
    for k, i in enumerate(seq):
        arr = t + T[last][i]
        bi = arr if arr > e[i] else e[i]
        wt[k] = bi - arr
        b[k] = bi
        t = bi + dur[i][c]
        last = i
    F = [0.0] * n
    for k in range(n - 1, -1, -1):
        v = L[seq[k]] - b[k]
        if k + 1 < n:
            v2 = wt[k + 1] + F[k + 1]
            if v2 < v:
                v = v2
        F[k] = v
    return b, F


def insertion_ok(pb, seq, c, sched, x, pos):
    b, F = sched
    T, e, L, dur = pb.T, pb.e, pb.L, pb.dur
    if pos > 0:
        prev = seq[pos - 1]
        arr = b[pos - 1] + dur[prev][c] + T[prev][x]
    else:
        arr = T[0][x]
    bx = arr if arr > e[x] else e[x]
    if bx > L[x] + 1e-9:
        return False
    if pos < len(seq):
        nx = seq[pos]
        an = bx + dur[x][c] + T[x][nx]
        bn = an if an > e[nx] else e[nx]
        if bn - b[pos] > F[pos] + 1e-9:
            return False
    return True


def best_insertion(pb, sol, x, lam, cache):
    """Best feasible (route, position) for x; score = dCost - lam * sat_scale * dSat."""
    best_score, best_c, best_pos = INF, -1, -1
    T, w = pb.T, pb.w
    rho = pb.rho(lam) if lam > 0 else 0.0
    for c in pb.cands[x]:
        seq = sol.routes[c]
        if len(seq) >= pb.q:
            continue
        base = (0.0 if seq else pb.f[c]) + pb.scost[x][c] - rho * pb.sat[x][c]
        if pb.metric and base >= best_score:
            continue  # travel delta >= 0 under the triangle inequality: route cannot improve
        sched = cache.get(c)
        if sched is None:
            sched = schedule(pb, seq, c)
            cache[c] = sched
        prev = 0
        for pos in range(len(seq) + 1):
            nx = seq[pos] if pos < len(seq) else 0
            sc = base + w * (T[prev][x] + T[x][nx] - T[prev][nx])
            if sc < best_score and insertion_ok(pb, seq, c, sched, x, pos):
                best_score, best_c, best_pos = sc, c, pos
            prev = nx
    return best_score, best_c, best_pos


# ============================================================================ repair
def repair(pb, sol, pref=False, lam=None, order="tight"):
    """
    Restore structural validity and feasibility.
      pref=False : neutral repair -- every missing patient is inserted at its cheapest feasible
                   position; ordinary patients are outsourced only if no feasible slot exists
                   (outsourcing decisions are left to the search operators).
      pref=True  : preference-guided repair (proposed) -- insertion score dCost - lam*sigma*dSat and an
                   ordinary patient is outsourced when that score exceeds its outsourcing cost l_i.
    sol.out lists patients explicitly kept outsourced by the operators.
    """
    lam = sol.lam if lam is None else lam
    if not pref:
        lam = 0.0
    K, q = pb.K, pb.q
    pool = []
    seen = set()
    for c in range(K):
        keep = []
        for i in sol.routes[c]:
            if i in seen:
                continue
            seen.add(i)
            if pb.can[i][c]:
                keep.append(i)
            else:
                pool.append(i)
        while len(keep) > q:
            pool.append(keep.pop(random.randrange(len(keep))))
        # hard time windows: pull out the first late patient until the route is feasible
        while keep and not route_ok(pb, keep, c):
            T, e, L, dur = pb.T, pb.e, pb.L, pb.dur
            t, last = 0.0, 0
            for k, i in enumerate(keep):
                t += T[last][i]
                if t < e[i]:
                    t = e[i]
                if t > L[i] + 1e-9:
                    pool.append(keep.pop(k))
                    break
                t += dur[i][c]
                last = i
        sol.routes[c] = keep
    served = {i for r in sol.routes for i in r}
    out = []
    out_set = set()
    for i in sol.out:
        if i not in served and not pb.vip[i] and i not in out_set:
            out.append(i)
            out_set.add(i)
    # centre capacity
    if len(served) > pb.g:
        rho = pb.rho(lam) if lam > 0 else 0.0
        cand = [(pb.l[i] - rho * pb.sat[i][c] + 1e-6 * random.random(), i, c)
                for c in range(K) for i in sol.routes[c] if not pb.vip[i]]
        cand.sort()
        for _, i, c in cand[:len(served) - pb.g]:
            sol.routes[c].remove(i)
            served.discard(i)
            out.append(i)
            out_set.add(i)
    missing = [i for i in pb.ids if i not in served and i not in out_set]
    if order == "random":
        random.shuffle(missing)
        missing.sort(key=lambda i: not pb.vip[i])
    else:
        missing.sort(key=lambda i: (not pb.vip[i], pb.L[i] - pb.e[i], random.random()))
    cache = {}
    for i in missing:
        vip = pb.vip[i]
        if not vip and len(served) >= pb.g:
            out.append(i)
            continue
        sc, c, pos = best_insertion(pb, sol, i, lam, cache)
        if c >= 0 and (vip or not pref or sc <= pb.l[i]):
            sol.routes[c].insert(pos, i)
            cache.pop(c, None)
            served.add(i)
            if vip and len(served) > pb.g:
                cand = [(pb.l[j], j, cc) for cc in range(K) for j in sol.routes[cc] if not pb.vip[j]]
                if cand:
                    _, j, cc = min(cand)
                    sol.routes[cc].remove(j)
                    cache.pop(cc, None)
                    served.discard(j)
                    out.append(j)
        elif not vip:
            out.append(i)
        else:  # VIP without a feasible slot: least-lateness position (solution stays infeasible)
            best = None
            for c in pb.cands[i]:
                seq = sol.routes[c]
                for pos in range(len(seq) + 1):
                    cand_seq = seq[:pos] + [i] + seq[pos:]
                    late = _lateness(pb, cand_seq, c) + 1e3 * max(0, len(cand_seq) - q)
                    if best is None or late < best[0]:
                        best = (late, c, pos)
            if best is not None:
                sol.routes[best[1]].insert(best[2], i)
                cache.pop(best[1], None)
                served.add(i)
    sol.out = [i for i in dict.fromkeys(out) if i not in served]


def _lateness(pb, seq, c):
    T, e, L, dur = pb.T, pb.e, pb.L, pb.dur
    t, last, late = 0.0, 0, 0.0
    for i in seq:
        t += T[last][i]
        t = max(t, e[i])
        late += max(0.0, t - L[i])
        t += dur[i][c]
        last = i
    return late


# ============================================================================ initial heuristics
def _random_outsourcing(pb):
    ords = pb.I2[:]
    random.shuffle(ords)
    k = random.randint(0, len(ords) // 3)
    outs = ords[:k]
    need = pb.n - len(outs) - pb.g
    if need > 0:
        outs += ords[k:k + need]
    return outs


def _split_assign(pb, sol, order, n_routes):
    n_routes = max(1, min(n_routes, pb.K))
    size = max(1, min(pb.q, math.ceil(len(order) / n_routes))) if order else pb.q
    unused = sorted(range(pb.K), key=lambda c: (pb.s[c], random.random()))
    for k in range(0, len(order), size):
        ch = order[k:k + size]
        rmax = max(pb.r[i] for i in ch)
        pick = next((c for c in unused if pb.s[c] >= rmax), None)
        if pick is None:
            continue
        unused.remove(pick)
        keep = [i for i in ch if pb.can[i][pick]]
        keep.sort(key=lambda i: pb.e[i])
        sol.routes[pick] = keep


def heuristic_h1(pb, pref=False):
    """Ma et al. (2025) H1: random outsourcing subset, capacity, ascending skill requirement, split, assign."""
    sol = Solution(pb.K)
    outs = _random_outsourcing(pb)
    so = set(outs)
    inside = [i for i in pb.ids if i not in so]
    random.shuffle(inside)
    inside.sort(key=lambda i: pb.r[i])
    _split_assign(pb, sol, inside, math.ceil(len(inside) / pb.q))
    sol.out = outs
    repair(pb, sol, pref)
    return sol


def heuristic_h2(pb, pref=False):
    """Ma et al. (2025) H2: earliest window first, familiar patients first, ceil(g/q) routes."""
    sol = Solution(pb.K)
    outs = _random_outsourcing(pb)
    so = set(outs)
    inside = [i for i in pb.ids if i not in so]
    inside.sort(key=lambda i: (max(pb.sat[i][c] - (pb.s[c] - pb.r[i]) / pb.E for c in range(pb.K)) < 1, pb.e[i]))
    _split_assign(pb, sol, inside, math.ceil(pb.g / pb.q))
    sol.out = outs
    repair(pb, sol, pref)
    return sol


def random_solution(pb, pref=False):
    sol = Solution(pb.K)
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
    """Route-preserving crossover: a random subset of p1's routes, then p2's routes for the other
    caregivers without already placed patients; missing patients are re-inserted by repair."""
    child = Solution(pb.K)
    if lam is not None:
        child.lam = lam
    else:
        child.lam = random.choice((p1.lam, p2.lam)) if random.random() < 0.8 else random.random()
    used = [c for c in range(pb.K) if p1.routes[c]]
    take = set(random.sample(used, random.randint(1, len(used)))) if used else set()
    placed = set()
    for c in take:
        child.routes[c] = p1.routes[c][:]
        placed.update(child.routes[c])
    for c in range(pb.K):
        if c in take or not p2.routes[c]:
            continue
        child.routes[c] = [i for i in p2.routes[c] if i not in placed]
        placed.update(child.routes[c])
    src = p1 if random.random() < 0.5 else p2
    child.out = [i for i in src.out if i not in placed]
    repair(pb, child, pref)
    return child


def m1_swap_in_route(pb, s):
    rs = [r for r in s.routes if len(r) >= 2]
    if rs:
        r = random.choice(rs)
        i, j = random.sample(range(len(r)), 2)
        r[i], r[j] = r[j], r[i]


def m2_move_in_route(pb, s):
    rs = [r for r in s.routes if len(r) >= 2]
    if rs:
        r = random.choice(rs)
        i, j = random.sample(range(len(r)), 2)
        r.insert(j, r.pop(i))


def m3_swap_between_routes(pb, s):
    rs = [r for r in s.routes if r]
    if len(rs) >= 2:
        a, b = random.sample(rs, 2)
        i, j = random.randrange(len(a)), random.randrange(len(b))
        a[i], b[j] = b[j], a[i]


def m4_swap_with_outsourced(pb, s):
    if not s.out:
        return
    served = [(r, k) for r in s.routes for k, i in enumerate(r) if not pb.vip[i]]
    j = random.choice(s.out)
    s.out.remove(j)
    if served:
        r, k = random.choice(served)
        s.out.append(r[k])
        r[k] = j


def m5_outsource(pb, s):
    served = [(r, i) for r in s.routes for i in r if not pb.vip[i]]
    if served:
        r, i = random.choice(served)
        r.remove(i)
        s.out.append(i)


def m6_recall(pb, s):
    if s.out:
        s.out.remove(random.choice(s.out))


def m7_ruin(pb, s):
    rs = [r for r in s.routes if r]
    if rs:
        r = random.choice(rs)
        k = random.randint(1, len(r))
        st = random.randint(0, len(r) - k)
        del r[st:st + k]


def m8_related_removal(pb, s):
    """Cross-route related removal: a seed patient and the patients closest to it in space and time
    (Shaw-type relatedness) are removed from their routes; the repair re-inserts them."""
    served = [(c, i) for c, r in enumerate(s.routes) for i in r]
    if not served:
        return
    _, seed = random.choice(served)
    k = random.randint(2, max(3, int(0.1 * pb.n)))
    T = pb.T
    rel = sorted(served, key=lambda ci: T[seed][ci[1]] / 50.0 + abs(pb.e[seed] - pb.e[ci[1]]) / 400.0)
    for c, i in rel[:k]:
        s.routes[c].remove(i)
    if s.out and random.random() < 0.5:  # let the repair reconsider a few outsourced patients as well
        for i in random.sample(s.out, min(len(s.out), random.randint(1, 3))):
            s.out.remove(i)


MA_MUTATIONS = [m1_swap_in_route, m2_move_in_route, m3_swap_between_routes, m4_swap_with_outsourced]
EXT7_MUTATIONS = MA_MUTATIONS + [m5_outsource, m6_recall, m7_ruin]
EXT_MUTATIONS = EXT7_MUTATIONS + [m8_related_removal]


# ============================================================================ Ma et al. KLS1-4
def _last_two(pb, r, c):
    T, e, dur = pb.T, pb.e, pb.dur
    t, last = 0.0, 0
    for i in r[:-2]:
        t += T[last][i]
        t = max(t, e[i])
        t += dur[i][c]
        last = i
    return t, last


def _kls_last_two(pb, sol, prop):
    new = sol.copy()
    changed = False
    T, L = pb.T, pb.L
    for c, r in enumerate(new.routes):
        if len(r) < 2:
            continue
        i, j = r[-2], r[-1]
        t0, ip = _last_two(pb, r, c)
        ti, tj, tij, tji = T[ip][i], T[ip][j], T[i][j], T[j][i]
        zi, zj = pb.dur[i][c], pb.dur[j][c]
        if prop == 1:
            ok = L[i] < t0 + ti and L[j] < t0 + tj and tj < ti < tij + tj and zi > zj
        elif prop == 2:
            ok = L[i] > t0 + tj + zj + tji and L[j] < t0 + tj and tj < ti < tij + tj
        else:
            ok = L[i] > t0 + tj + zj + tji and (t0 + tj) < L[j] < (t0 + ti + zi + tij) and tj < ti < tij + tj
        if ok:
            cand = r[:-2] + [j, i]
            if route_ok(pb, cand, c):
                new.routes[c] = cand
                changed = True
    return new, changed


def kls4(pb, sol):
    new = sol.copy()
    T = pb.T
    outs = new.out[:]
    random.shuffle(outs)
    for j in outs:
        for c, r in enumerate(new.routes):
            if not pb.can[j][c]:
                continue
            for k, i in enumerate(r):
                if pb.vip[i] or not pb.r[i] < pb.r[j]:
                    continue
                prev = r[k - 1] if k > 0 else 0
                nx = r[k + 1] if k + 1 < len(r) else 0
                if T[prev][i] + T[i][nx] > T[prev][j] + T[j][nx]:
                    cand = r[:k] + [j] + r[k + 1:]
                    if route_ok(pb, cand, c):
                        new.routes[c] = cand
                        new.out.remove(j)
                        new.out.append(i)
                        return new, True
    return new, False


MA_KLS = [lambda pb, s: _kls_last_two(pb, s, 1), lambda pb, s: _kls_last_two(pb, s, 2),
          lambda pb, s: _kls_last_two(pb, s, 3), kls4]


# ============================================================================ proposed SK-LS
# Satisfaction-aware knowledge-based local search.  Every move is applied only if its exact
# bi-objective delta (dCost <= 0, dSat >= 0, one strict) guarantees Pareto dominance.
def _improves(dc, ds):
    return dc <= 1e-9 and ds >= -1e-9 and (dc < -1e-9 or ds > 1e-9)


def sk1_resequence(pb, s, max_moves=10):
    """Satisfaction is sequence-independent: any TW-feasible resequencing with shorter travel dominates."""
    moves = 0
    for c, r in enumerate(s.routes):
        n = len(r)
        if n < 2:
            continue
        improved = True
        while improved and moves < max_moves:
            improved = False
            base = route_travel(pb, r)
            for a in range(n - 1):
                for b in range(a + 1, n):
                    cand = r[:a] + r[a:b + 1][::-1] + r[b + 1:]          # 2-opt
                    if route_travel(pb, cand) < base - 1e-9 and route_ok(pb, cand, c):
                        r[:] = cand
                        improved = True
                        moves += 1
                        break
                    cand = r[:a] + r[a + 1:b + 1] + [r[a]] + r[b + 1:]   # or-opt (forward)
                    if route_travel(pb, cand) < base - 1e-9 and route_ok(pb, cand, c):
                        r[:] = cand
                        improved = True
                        moves += 1
                        break
                if improved:
                    break
    return moves


def sk2_relocate(pb, s, max_moves=5):
    """Move a patient to another caregiver when the exact (dCost, dSat) is Pareto-improving."""
    T, w = pb.T, pb.w
    moves = 0
    order = [(c, i) for c, r in enumerate(s.routes) for i in r]
    random.shuffle(order)
    for ca, i in order:
        if moves >= max_moves:
            break
        ra = s.routes[ca]
        if i not in ra:
            continue
        k = ra.index(i)
        prev = ra[k - 1] if k > 0 else 0
        nx = ra[k + 1] if k + 1 < len(ra) else 0
        rem_c = w * (T[prev][nx] - T[prev][i] - T[i][nx]) - pb.scost[i][ca] - (pb.f[ca] if len(ra) == 1 else 0.0)
        rem_s = -pb.sat[i][ca]
        best = None
        for cb in pb.cands[i]:
            if cb == ca or len(s.routes[cb]) >= pb.q:
                continue
            ds = rem_s + pb.sat[i][cb]
            if ds < -1e-9:
                continue
            rb = s.routes[cb]
            sched = schedule(pb, rb, cb)
            base = rem_c + pb.scost[i][cb] + (0.0 if rb else pb.f[cb])
            p = 0
            for pos in range(len(rb) + 1):
                q_ = rb[pos] if pos < len(rb) else 0
                dc = base + w * (T[p][i] + T[i][q_] - T[p][q_])
                if _improves(dc, ds) and (best is None or (dc, -ds) < best[:2]) and \
                        insertion_ok(pb, rb, cb, sched, i, pos):
                    best = (dc, -ds, cb, pos)
                p = q_
        if best is not None:
            newa = ra[:k] + ra[k + 1:]
            if route_ok(pb, newa, ca):
                s.routes[ca] = newa
                s.routes[best[2]].insert(best[3], i)
                moves += 1
    return moves


def sk3_outsourcing(pb, s, max_moves=5):
    """Exact-delta outsourcing moves: recall an outsourced patient whose insertion costs less than l_j
    (satisfaction never decreases), or exchange a served ordinary patient with an outsourced one."""
    T, w = pb.T, pb.w
    moves = 0
    served_n = sum(len(r) for r in s.routes)
    outs = s.out[:]
    random.shuffle(outs)
    for j in outs:
        if moves >= max_moves:
            break
        if served_n < pb.g:
            sc, c, pos = best_insertion(pb, s, j, 0.0, {})
            if c >= 0 and _improves(sc - pb.l[j], pb.sat[j][c]):
                s.routes[c].insert(pos, j)
                s.out.remove(j)
                served_n += 1
                moves += 1
                continue
        done = False
        for c in pb.cands[j]:
            r = s.routes[c]
            for k, i in enumerate(r):
                if pb.vip[i]:
                    continue
                prev = r[k - 1] if k > 0 else 0
                nx = r[k + 1] if k + 1 < len(r) else 0
                dc = (w * (T[prev][j] + T[j][nx] - T[prev][i] - T[i][nx]) + pb.scost[j][c] - pb.scost[i][c]
                      + pb.l[i] - pb.l[j])
                ds = pb.sat[j][c] - pb.sat[i][c]
                if _improves(dc, ds):
                    cand = r[:k] + [j] + r[k + 1:]
                    if route_ok(pb, cand, c):
                        s.routes[c] = cand
                        s.out.remove(j)
                        s.out.append(i)
                        moves += 1
                        done = True
                        break
            if done:
                break
    return moves


def sk4_reassign(pb, s, max_moves=3):
    """Exchange the caregivers of two routes (or move a route to an idle caregiver); travel is unchanged,
    service cost, fixed cost and satisfaction change by exact amounts."""
    moves = 0
    K = pb.K
    pairs = [(a, b) for a in range(K) for b in range(a + 1, K) if s.routes[a] or s.routes[b]]
    random.shuffle(pairs)
    for a, b in pairs:
        if moves >= max_moves:
            break
        ra, rb = s.routes[a], s.routes[b]
        if any(not pb.can[i][b] for i in ra) or any(not pb.can[i][a] for i in rb):
            continue
        dc = sum(pb.scost[i][b] - pb.scost[i][a] for i in ra) + sum(pb.scost[i][a] - pb.scost[i][b] for i in rb)
        ds = sum(pb.sat[i][b] - pb.sat[i][a] for i in ra) + sum(pb.sat[i][a] - pb.sat[i][b] for i in rb)
        if bool(ra) != bool(rb):
            dc += (pb.f[b] - pb.f[a]) if ra else (pb.f[a] - pb.f[b])
        if _improves(dc, ds) and route_ok(pb, ra, b) and route_ok(pb, rb, a):
            s.routes[a], s.routes[b] = rb, ra
            moves += 1
    return moves


SK_LS = [sk1_resequence, sk2_relocate, sk3_outsourcing, sk4_reassign]


def apply_sk(pb, sol):
    """Run one randomly chosen SK operator; each applied move is charged one FE (plus the final evaluation)."""
    new = sol.copy()
    moves = random.choice(SK_LS)(pb, new)
    if moves == 0:
        return sol
    pb.fe += moves - 1
    evaluate(pb, new)
    return new


def apply_ma_kls(pb, sol):
    new, changed = random.choice(MA_KLS)(pb, sol)
    if not changed:
        return sol
    repair(pb, new, False)
    evaluate(pb, new)
    return new


# ============================================================================ selection utilities
def nondominated_sort(pop):
    n = len(pop)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    fronts = [[]]
    for p in range(n):
        for q in range(p + 1, n):
            if dominates(pop[p], pop[q]):
                S[p].append(q)
                cnt[q] += 1
            elif dominates(pop[q], pop[p]):
                S[q].append(p)
                cnt[p] += 1
    for p in range(n):
        if cnt[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                cnt[q] -= 1
                if cnt[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    fronts.pop()
    return fronts


def crowding(front, pop):
    d = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: INF for i in front}
    for m in (0, 1):
        fs = sorted(front, key=lambda i: pop[i].obj[m])
        lo, hi = pop[fs[0]].obj[m], pop[fs[-1]].obj[m]
        d[fs[0]] = d[fs[-1]] = INF
        if hi - lo <= 0 or not math.isfinite(hi - lo):
            continue
        for k in range(1, len(fs) - 1):
            d[fs[k]] += (pop[fs[k + 1]].obj[m] - pop[fs[k - 1]].obj[m]) / (hi - lo)
    return d


def nsga2_select(pop, size):
    fronts = nondominated_sort(pop)
    out = []
    for r, f in enumerate(fronts):
        cd = crowding(f, pop)
        for i in f:
            pop[i].rank, pop[i].cd = r, cd[i]
        if len(out) + len(f) <= size:
            out.extend(f)
        else:
            out.extend(sorted(f, key=lambda i: -cd[i])[:size - len(out)])
            break
    return [pop[i] for i in out]


def tournament(pop):
    a, b = random.sample(pop, 2)
    if a.rank != b.rank:
        return a if a.rank < b.rank else b
    if a.cd != b.cd:
        return a if a.cd > b.cd else b
    return random.choice((a, b))


def hv_norm(pb, sols, ref=1.1):
    """HV of feasible solutions under the fixed normalisation (used internally by Q-learning)."""
    pts = sorted(pb.norm(s) for s in sols if s.feasible)
    hv, by = 0.0, ref
    for x, y in pts:
        if x < ref and y < by:
            hv += (ref - x) * (by - y)
            by = y
    return hv


class QTable:
    def __init__(self, n_states, n_actions, alpha=0.1, gamma=0.9, eps=0.1):
        self.Q = [[0.0] * n_actions for _ in range(n_states)]
        self.alpha, self.gamma, self.eps, self.nA = alpha, gamma, eps, n_actions
        self.count = [0] * n_actions

    def act(self, s):
        row = self.Q[s]
        if random.random() < self.eps or max(row) == min(row):
            a = random.randrange(self.nA)
        else:
            m = max(row)
            a = random.choice([k for k, v in enumerate(row) if v == m])
        self.count[a] += 1
        return a

    def update(self, s, a, r, s2):
        self.Q[s][a] += self.alpha * (r + self.gamma * max(self.Q[s2]) - self.Q[s][a])


# ============================================================================ ALNS destroy operators
def _removal_size(pb):
    return random.randint(1, max(2, min(30, int(0.3 * pb.n))))


def d_random(pb, s):
    served = [(c, i) for c, r in enumerate(s.routes) for i in r]
    for c, i in random.sample(served, min(len(served), _removal_size(pb))):
        s.routes[c].remove(i)


def d_worst(pb, s):
    T = pb.T
    det = []
    for c, r in enumerate(s.routes):
        for k, i in enumerate(r):
            p = r[k - 1] if k > 0 else 0
            nx = r[k + 1] if k + 1 < len(r) else 0
            det.append((T[p][i] + T[i][nx] - T[p][nx] + pb.scost[i][c] + random.random() * 5, c, i))
    det.sort(reverse=True)
    for _, c, i in det[:_removal_size(pb)]:
        s.routes[c].remove(i)


def d_shaw(pb, s):
    served = [(c, i) for c, r in enumerate(s.routes) for i in r]
    if not served:
        return
    _, seed = random.choice(served)
    rel = sorted(served, key=lambda ci: pb.T[seed][ci[1]] / 50.0 + abs(pb.e[seed] - pb.e[ci[1]]) / 400.0)
    for c, i in rel[:_removal_size(pb)]:
        s.routes[c].remove(i)


def d_route(pb, s):
    used = [c for c in range(pb.K) if s.routes[c]]
    if used:
        s.routes[random.choice(used)] = []


def release_outsourced(pb, s):
    """let the repair reconsider a random part of the outsourcing list"""
    if s.out:
        s.out = random.sample(s.out, random.randint(0, len(s.out)))


DESTROYS = [d_random, d_worst, d_shaw, d_route]
