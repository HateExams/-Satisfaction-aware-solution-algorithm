# -*- coding: utf-8 -*-
"""
Algorithms compared in the benchmark.  All of them share the encoding, the exact evaluation,
the FE budget (every evaluation is counted), the initial heuristics and -- for the
population-based methods -- the route-preserving crossover and Ma et al.'s four mutations.

The algorithms are model-agnostic: every model-specific operation is taken from ``pb.ops`` (the module
``core`` for the single-day model, ``mdcore`` for the multi-day model with endogenous familiarity).

  NSGA-II   Deb et al. (2002)
  MOEA/D    Zhang and Li (2007), normalised Tchebycheff
  SPEA2     Zitzler et al. (2001)
  IMOABC    multi-objective artificial bee colony as used by Yang et al. (2021) / Ma et al. (2025)
  QMOEA     Q-learning-based MOEA of Qi et al. (2022): NSGA-II + Q-learning-selected local search
  MO-ALNS   Pareto-archive adaptive large neighbourhood search with weighted SA acceptance
  QMEA-K    Ma et al. (2025)
  QMEA-SK   proposed: QMEA-K + (C1) preference-guided repair, (C2) satisfaction-aware knowledge-based
            local search, (C3) operator-level Q-learning over an extended operator pool
  QMEA-SK/-PR, /-SK, /-QO : ablations removing C1, C2 or C3

Control experiments (control_experiments.py)
  NSGA-II+PR, MOEA/D+PR, QMEA-K+PR : the baselines with the preference-guided repair C1 (fair comparison)
  NSGA-II+PR+OPS                   : NSGA-II with C1 and the extended mutation pool of QMEA-SK
  QMEA-SK/-LS                      : QMEA-SK without any archive local search (QMEA-SK/-SK replaces C2 by
                                     Ma et al.'s KLS1-4 instead of removing it)
  QMEA-SK/-FW                      : framework chosen uniformly at random instead of by Q-learning
  QMEA-SK/-QL                      : both Q-learning levels replaced by uniform random choice

Every algorithm accepts keyword parameters (population size N, mutation probability pm, ...); the defaults are
the settings of the first benchmark round, tuned values are passed by run_experiments.py --params.
"""
import math
import random

from . import core as C


# ---------------------------------------------------------------------------- helpers
def _weights(N):
    return [(1 - j / (N - 1), j / (N - 1)) for j in range(N)] if N > 1 else [(0.5, 0.5)]


def _neighbours(lams, T):
    N = len(lams)
    T = max(2, min(T, N))
    return [sorted(range(N), key=lambda k: abs(lams[j][0] - lams[k][0]))[:T] for j in range(N)]


def _tch(pb, s, lam, z):
    f0, f1 = pb.norm(s)
    return max(lam[0] * abs(f0 - z[0]), lam[1] * abs(f1 - z[1])) + 1e3 * s.viol


class UniformSel:
    def __init__(self, n):
        self.n = n
        self.count = [0] * n

    def pick(self):
        a = random.randrange(self.n)
        self.count[a] += 1
        return a

    def feedback(self, a, r):
        pass


class AdaptiveSel:
    """Ma et al.'s self-adaptive operator selection (success-rate roulette)."""

    def __init__(self, n):
        self.score = [1.0] * n
        self.count = [0] * n

    def pick(self):
        tot = sum(self.score)
        x, acc = random.random() * tot, 0.0
        for a, v in enumerate(self.score):
            acc += v
            if x <= acc:
                self.count[a] += 1
                return a
        self.count[-1] += 1
        return len(self.score) - 1

    def feedback(self, a, r):
        self.score[a] = max(0.05, 0.9 * self.score[a] + 0.1 * (1.0 if r > 0 else 0.05))


class QOpSel:
    """(C3) operator-level Q-learning: state = outcome of the previous variation (success / failure)."""

    def __init__(self, n, alpha=0.1, gamma=0.8, eps=0.15):
        self.q = C.QTable(2, n, alpha=alpha, gamma=gamma, eps=eps)
        self.state = 1
        self.count = self.q.count

    def pick(self):
        return self.q.act(self.state)

    def feedback(self, a, r):
        s2 = 0 if r > 0 else 1
        self.q.update(self.state, a, r, s2)
        self.state = s2


def _vary(pb, child, ops, sel, pref, parents, pm=1.0):
    """mutation (with probability pm) + repair + evaluation; reward the operator selector"""
    a = sel.pick() if random.random() < pm else None
    if a is not None:
        ops[a](pb, child)
    pb.ops.repair(pb, child, pref)
    added = pb.ops.evaluate(pb, child)
    if a is not None:
        r = 1.0 if any(C.dominates(child, p) for p in parents) else (0.5 if added else 0.0)
        sel.feedback(a, r)
    return child


def _update_archive(arc, cands, N):
    pool = {}
    for s in arc + cands:
        if s.feasible:
            pool.setdefault((round(s.cost, 6), round(s.sat, 6)), s)
    pool = list(pool.values())
    nd = [s for s in pool if not any(C.dominates(o, s) for o in pool if o is not s)]
    if len(nd) > N:
        cd = C.crowding(list(range(len(nd))), nd)
        nd = [nd[i] for i in sorted(range(len(nd)), key=lambda i: -cd[i])[:N]]
    return nd


# ---------------------------------------------------------------------------- NSGA-II
def nsga2(pb, N=50, pm=1.0, pref=False, ext=False, **_):
    """pref=True: preference-guided repair C1 (each individual carries a preference lambda, inherited as in
    QMEA-SK); ext=True: the extended mutation pool of QMEA-SK, chosen uniformly."""
    O = pb.ops
    ops = O.EXT_MUTATIONS if ext else O.MA_MUTATIONS
    sel = UniformSel(len(ops))
    pop = C.nsga2_select(O.initial_population(pb, N, pref), N)
    while pb.left() > 0:
        off = []
        for _ in range(N):
            if pb.left() <= 0:
                break
            p1, p2 = C.tournament(pop), C.tournament(pop)
            off.append(_vary(pb, O.crossover(pb, p1, p2, pref), ops, sel, pref, (p1, p2), pm))
        pop = C.nsga2_select(pop + off, N)
    return {}


# ---------------------------------------------------------------------------- MOEA/D
def moead(pb, N=50, T=20, nr=2, delta=0.9, pm=1.0, pref=False, ext=False, **_):
    """pref=True: preference-guided repair C1 with the satisfaction weight of the subproblem as preference
    (as in the decomposition framework of QMEA-SK); ext=True: extended mutation pool."""
    O = pb.ops
    ops = O.EXT_MUTATIONS if ext else O.MA_MUTATIONS
    sel = UniformSel(len(ops))
    lams = _weights(N)
    B = _neighbours(lams, T)
    pop = O.initial_population(pb, N, pref)
    z = [min(pb.norm(s)[0] for s in pop), min(pb.norm(s)[1] for s in pop)]
    while pb.left() > 0:
        for j in random.sample(range(N), N):
            if pb.left() <= 0:
                break
            P = B[j] if random.random() < delta else list(range(N))
            a, b = random.sample(P, 2)
            child = O.crossover(pb, pop[a], pop[b], pref, lam=lams[j][1] if pref else None)
            ch = _vary(pb, child, ops, sel, pref, (pop[a], pop[b]), pm)
            f = pb.norm(ch)
            z = [min(z[0], f[0]), min(z[1], f[1])]
            c = 0
            for k in random.sample(P, len(P)):
                if c >= nr:
                    break
                if _tch(pb, ch, lams[k], z) < _tch(pb, pop[k], lams[k], z):
                    pop[k] = ch
                    c += 1
    return {}


# ---------------------------------------------------------------------------- SPEA2
def _spea2_fitness(pb, U):
    n = len(U)
    S = [0] * n
    dom = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i != j and C.dominates(U[i], U[j]):
                dom[i][j] = True
                S[i] += 1
    R = [sum(S[j] for j in range(n) if dom[j][i]) for i in range(n)]
    pts = [(pb.norm(s)[0] + s.viol, pb.norm(s)[1] + s.viol) for s in U]
    k = max(1, int(math.sqrt(n)))
    D = [[math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) for j in range(n)] for i in range(n)]
    for i in range(n):
        dk = sorted(D[i])[min(k, n - 1)]
        U[i].fit = R[i] + 1.0 / (dk + 2.0)
    return D


def spea2(pb, N=50, NA=50, pm=1.0, **_):
    O = pb.ops
    ops, sel = O.MA_MUTATIONS, UniformSel(len(O.MA_MUTATIONS))
    pop = O.initial_population(pb, N)
    arc = []
    while True:
        U = pop + arc
        D = _spea2_fitness(pb, U)
        idx = [i for i, s in enumerate(U) if s.fit < 1.0]
        if len(idx) < NA:
            rest = sorted((i for i in range(len(U)) if U[i].fit >= 1.0), key=lambda i: U[i].fit)
            idx += rest[:NA - len(idx)]
        while len(idx) > NA:  # truncation by nearest-neighbour distances
            dist = {i: sorted(D[i][j] for j in idx if j != i) for i in idx}
            idx.remove(min(idx, key=lambda i: dist[i]))
        arc = [U[i] for i in idx]
        if pb.left() <= 0:
            break
        pop = []
        for _ in range(N):
            if pb.left() <= 0:
                break
            a, b = random.sample(arc, 2)
            p1 = a if a.fit < b.fit else b
            a, b = random.sample(arc, 2)
            p2 = a if a.fit < b.fit else b
            pop.append(_vary(pb, O.crossover(pb, p1, p2), ops, sel, False, (p1, p2), pm))
        if not pop:
            break
    return {}


# ---------------------------------------------------------------------------- IMOABC
def imoabc(pb, N=50, limit=50, **_):
    """Multi-objective artificial bee colony (employed, onlooker and scout phases).  A food source is a
    solution; a neighbour is produced by one random QMEA-K mutation followed by repair; greedy selection keeps
    the neighbour if it dominates the source or, if neither dominates, with probability 0.5; onlookers choose
    sources by roulette on 1 / (1 + rank) with crowding-distance tie-breaking; a source that has not improved
    for `limit` trials is abandoned and replaced by a random solution (scout)."""
    O = pb.ops
    ops = O.MA_MUTATIONS
    src = O.initial_population(pb, N)
    trials = [0] * N

    def neighbour(k):
        y = src[k].copy()
        random.choice(ops)(pb, y)
        O.repair(pb, y, False)
        O.evaluate(pb, y)
        x = src[k]
        if C.dominates(y, x) or (not C.dominates(x, y) and random.random() < 0.5):
            src[k] = y
            trials[k] = 0 if C.dominates(y, x) else trials[k] + 1
        else:
            trials[k] += 1

    while pb.left() > 0:
        for k in range(N):  # employed bees
            if pb.left() <= 0:
                break
            neighbour(k)
        ranked = C.nsga2_select(src[:], N)  # sets rank / crowding on the sources
        w = [1.0 / (1.0 + s.rank) + (0.1 if s.cd == C.INF else 0.0) for s in src]
        for _ in range(N):  # onlooker bees
            if pb.left() <= 0:
                break
            neighbour(random.choices(range(N), weights=w)[0])
        for k in range(N):  # scouts
            if trials[k] > limit and pb.left() > 0:
                s = O.random_solution(pb)
                O.evaluate(pb, s)
                src[k] = s
                trials[k] = 0
        del ranked
    return {}


# ---------------------------------------------------------------------------- QMOEA
def qmoea(pb, N=50, pls=0.6, pm=1.0, moves=5, **_):
    """NSGA-II whose offspring undergo, with probability pls, a Pareto local search whose move type is chosen by
    Q-learning (states: last local search improved / did not improve; actions: the QMEA-K move types; reward 1
    for an improvement).  The local search applies up to `moves` random moves of the chosen type and accepts a
    move when the result dominates the current solution."""
    O = pb.ops
    ops = O.MA_MUTATIONS
    sel = UniformSel(len(ops))
    q = C.QTable(2, len(ops), alpha=0.1, gamma=0.9, eps=0.1)
    state = 1
    pop = C.nsga2_select(O.initial_population(pb, N), N)
    while pb.left() > 0:
        off = []
        for _ in range(N):
            if pb.left() <= 0:
                break
            p1, p2 = C.tournament(pop), C.tournament(pop)
            ch = _vary(pb, O.crossover(pb, p1, p2), ops, sel, False, (p1, p2), pm)
            if random.random() < pls:
                a = q.act(state)
                improved = False
                for _m in range(moves):
                    if pb.left() <= 0:
                        break
                    y = ch.copy()
                    ops[a](pb, y)
                    O.repair(pb, y, False)
                    O.evaluate(pb, y)
                    if C.dominates(y, ch):
                        ch, improved = y, True
                s2 = 0 if improved else 1
                q.update(state, a, 1.0 if improved else 0.0, s2)
                state = s2
            off.append(ch)
        pop = C.nsga2_select(pop + off, N)
    return {"ls_choices": list(q.count)}


# ---------------------------------------------------------------------------- MO-ALNS
def moalns(pb, seg=100, react=0.1, **_):
    O = pb.ops
    destroys = O.DESTROYS
    lam_modes = ["w", "cost", "sat"]
    wd, wr = [1.0] * len(destroys), [1.0] * len(lam_modes)
    sd, sr = [0.0] * len(destroys), [0.0] * len(lam_modes)
    nd_, nr_ = [0] * len(destroys), [0] * len(lam_modes)
    x = O.heuristic_h1(pb, pref=True)
    O.evaluate(pb, x)
    for h in (O.heuristic_h2, O.random_solution):
        y = h(pb, pref=True)
        O.evaluate(pb, y)
    w = random.random()

    def scal(s):
        f0, f1 = pb.norm(s)
        return (1 - w) * f0 + w * f1 + 10.0 * s.viol

    temp = 0.05 / math.log(2)
    cool = (1e-3) ** (1.0 / max(1, pb.left()))
    it = 0
    while pb.left() > 0:
        it += 1
        di = random.choices(range(len(destroys)), weights=wd)[0]
        ri = random.choices(range(len(lam_modes)), weights=wr)[0]
        y = x.copy()
        destroys[di](pb, y)
        if random.random() < 0.5:  # let repair reconsider some outsourced patients
            O.release_outsourced(pb, y)
        lam = {"w": w, "cost": 0.0, "sat": 1.0}[lam_modes[ri]]
        O.repair(pb, y, pref=True, lam=lam)
        y.lam = lam
        added = O.evaluate(pb, y)
        fy, fx = scal(y), scal(x)
        score = 33.0 if added else (9.0 if fy < fx else 0.0)
        if added or fy < fx or random.random() < math.exp(-(fy - fx) / max(temp, 1e-12)):
            if score == 0.0:
                score = 13.0
            x = y
        temp *= cool
        sd[di] += score
        sr[ri] += score
        nd_[di] += 1
        nr_[ri] += 1
        if it % seg == 0:
            for k in range(len(wd)):
                if nd_[k]:
                    wd[k] = (1 - react) * wd[k] + react * sd[k] / nd_[k]
            for k in range(len(wr)):
                if nr_[k]:
                    wr[k] = (1 - react) * wr[k] + react * sr[k] / nr_[k]
            sd, sr = [0.0] * len(destroys), [0.0] * len(lam_modes)
            nd_, nr_ = [0] * len(destroys), [0] * len(lam_modes)
            w = random.random()
            if pb.archive.sols and random.random() < 0.5:
                x = random.choice(pb.archive.sols).copy()
    return {"destroy_weights": wd, "repair_weights": wr}


# ---------------------------------------------------------------------------- QMEA engine
def _intensify_extremes(pb, arc, tries=10):
    """(rejected in tuning) short ruin-and-recreate descent from the two extreme archive solutions."""
    O = pb.ops
    feas = [s for s in arc if s.feasible]
    if not feas:
        return []
    new = []
    for end in (0, 1):
        x = min(feas, key=lambda s: (s.cost, -s.sat)) if end == 0 else max(feas, key=lambda s: (s.sat, -s.cost))
        for _ in range(tries):
            if pb.left() <= 0:
                return new
            y = x.copy()
            y.lam = float(end)
            random.choice((O.m7_ruin, O.m8_related_removal))(pb, y)
            O.repair(pb, y, True)
            O.evaluate(pb, y)
            if not y.feasible:
                continue
            better = (y.cost < x.cost - 1e-9) if end == 0 else (y.sat > x.sat + 1e-9 or (
                abs(y.sat - x.sat) <= 1e-9 and y.cost < x.cost - 1e-9))
            if better or C.dominates(y, x):
                x = y
                new.append(y)
    return new


def _no_local_search(pb, sol):
    return sol


def qmea(pb, N=50, T=20, alpha=0.6, beta=10, pref=False, ops=None, sel="adaptive", ls="ma", extreme=False,
         eps_fw=0.1, eps_op=0.15, pm=1.0, fw_sel="q", **_):
    """QMEA-K skeleton (Ma et al. 2025): Q-learning chooses between a dominance-based (NSGA-II) and a
    decomposition-based (MOEA/D) population evolution; the external archive is evolved with mutations
    and knowledge-based local search.
      ls     : "sk" (C2), "ma" (KLS1-4 of Ma et al.) or "none" (no archive local search)
      fw_sel : "q" (framework chosen by Q-learning) or "random" (uniform choice; control experiment)"""
    O = pb.ops
    ops = ops if ops is not None else O.MA_MUTATIONS
    selector = {"adaptive": AdaptiveSel, "q": lambda n: QOpSel(n, eps=eps_op), "uniform": UniformSel}[sel](len(ops))
    local = {"sk": O.apply_sk, "ma": O.apply_ma_kls, "none": _no_local_search}[ls]
    lams = _weights(N)
    B = _neighbours(lams, T)
    pop = C.nsga2_select(O.initial_population(pb, N, pref), N)
    fw = C.QTable(2, 2, alpha=0.1, gamma=0.9, eps=eps_fw)
    state = 1
    hv_prev = C.hv_norm(pb, [s for s in pop if s.rank == 0])
    arc = _update_archive([], pop, N)
    fw_count = [0, 0]

    def dominance(pop):
        off = []
        for _ in range(N):
            if pb.left() <= 0:
                break
            p1, p2 = C.tournament(pop), C.tournament(pop)
            off.append(_vary(pb, O.crossover(pb, p1, p2, pref), ops, selector, pref, (p1, p2), pm))
        return C.nsga2_select(pop + off, N)

    def decomposition(pop):
        reps, free = [], list(range(len(pop)))
        z = [min(pb.norm(s)[0] for s in pop), min(pb.norm(s)[1] for s in pop)]
        for j in range(N):  # representative assignment
            k = min(free, key=lambda i: _tch(pb, pop[i], lams[j], z))
            reps.append(pop[k])
            if len(free) > 1:
                free.remove(k)
        for j in range(N):
            if pb.left() <= 0:
                break
            a, b = random.sample(B[j], 2)
            ch = O.crossover(pb, reps[a], reps[b], pref, lam=lams[j][1] if pref else None)
            _vary(pb, ch, ops, selector, pref, (reps[a], reps[b]), pm)
            f = pb.norm(ch)
            z = [min(z[0], f[0]), min(z[1], f[1])]
            c = 0
            for k in random.sample(B[j], len(B[j])):
                if c >= 2:
                    break
                if _tch(pb, ch, lams[k], z) < _tch(pb, reps[k], lams[k], z):
                    reps[k] = ch
                    c += 1
        return C.nsga2_select(reps + pop, N)

    while pb.left() > 0:
        a = fw.act(state) if fw_sel == "q" else random.randrange(2)
        fw_count[a] += 1
        pop = dominance(pop) if a == 0 else decomposition(pop)
        hv = C.hv_norm(pb, [s for s in pop if s.rank == 0])
        s2 = 0 if hv > hv_prev + 1e-12 else 1
        fw.update(state, a, 10.0 if s2 == 0 else 0.0, s2)
        state, hv_prev = s2, hv
        # external archive evolution
        arc = _update_archive(arc, pop, N)
        new = []
        for idx in range(len(arc)):
            if pb.left() <= 0:
                break
            if random.random() >= alpha:
                continue
            pi = arc[idx]
            for _ in range(beta):
                if pb.left() <= 0:
                    break
                cand = pi.copy()
                if pref:
                    cand.lam = min(1.0, max(0.0, pi.lam + random.gauss(0.0, 0.1)))
                _vary(pb, cand, ops, selector, pref, (pi,))
                new.append(cand)
                if C.dominates(cand, pi):
                    imp = local(pb, cand)
                    if imp is not cand:
                        new.append(imp)
                    pi = cand if C.dominates(cand, imp) else imp
            arc[idx] = pi
        if extreme:
            new += _intensify_extremes(pb, arc)
        arc = _update_archive(arc, new, N)
    return {"framework_choices": fw_count, "operator_choices": list(selector.count)}


def qmeak(pb, **kw):
    kw = {k: v for k, v in kw.items() if k not in ("pref", "ops", "sel", "ls")}
    return qmea(pb, pref=False, ops=pb.ops.MA_MUTATIONS, sel="adaptive", ls="ma", **kw)


def qmeask(pb, **kw):
    return qmea(pb, pref=True, ops=pb.ops.EXT_MUTATIONS, sel="q", ls="sk", **kw)


def qmeask_no_pr(pb, **kw):
    return qmea(pb, pref=False, ops=pb.ops.EXT_MUTATIONS, sel="q", ls="sk", **kw)


def qmeask_no_sk(pb, **kw):
    return qmea(pb, pref=True, ops=pb.ops.EXT_MUTATIONS, sel="q", ls="ma", **kw)


def qmeask_no_qo(pb, **kw):
    return qmea(pb, pref=True, ops=pb.ops.EXT_MUTATIONS, sel="uniform", ls="sk", **kw)


# ---------------------------------------------------------------------------- control experiments
def _only(kw, *drop):
    return {k: v for k, v in kw.items() if k not in drop}


def nsga2_pr(pb, **kw):
    return nsga2(pb, pref=True, ext=False, **_only(kw, "pref", "ext"))


def nsga2_pr_ops(pb, **kw):
    return nsga2(pb, pref=True, ext=True, **_only(kw, "pref", "ext"))


def moead_pr(pb, **kw):
    return moead(pb, pref=True, ext=False, **_only(kw, "pref", "ext"))


def qmeak_pr(pb, **kw):
    return qmea(pb, pref=True, ops=pb.ops.MA_MUTATIONS, sel="adaptive", ls="ma",
                **_only(kw, "pref", "ops", "sel", "ls"))


def qmeask_no_ls(pb, **kw):
    return qmea(pb, pref=True, ops=pb.ops.EXT_MUTATIONS, sel="q", ls="none", **kw)


def qmeask_no_fw(pb, **kw):
    return qmea(pb, pref=True, ops=pb.ops.EXT_MUTATIONS, sel="q", ls="sk", fw_sel="random", **kw)


def qmeask_no_ql(pb, **kw):
    return qmea(pb, pref=True, ops=pb.ops.EXT_MUTATIONS, sel="uniform", ls="sk", fw_sel="random", **kw)


def _with_pref_mode(mode, fn):
    def run(pb, **kw):
        old = C.PREF_MODE
        C.PREF_MODE = mode
        try:
            return fn(pb, **kw)
        finally:
            C.PREF_MODE = old
    return run


TUNING_VARIANTS = {  # design alternatives evaluated on the tuning instances only
    "QMEA-SK(sigma)": _with_pref_mode("sigma", qmeask),
    "QMEA-SK(7ops)": lambda pb, **kw: qmea(pb, pref=True, ops=pb.ops.EXT7_MUTATIONS, sel="q", ls="sk", **kw),
    "QMEA-SK(+ext)": lambda pb, **kw: qmea(pb, pref=True, ops=pb.ops.EXT_MUTATIONS, sel="q", ls="sk",
                                          extreme=True, **kw),
}

ALGORITHMS = {
    "NSGA-II": nsga2,
    "MOEA/D": moead,
    "SPEA2": spea2,
    "IMOABC": imoabc,
    "QMOEA": qmoea,
    "MO-ALNS": moalns,
    "QMEA-K": qmeak,
    "QMEA-SK": qmeask,
    "QMEA-SK/-PR": qmeask_no_pr,
    "QMEA-SK/-SK": qmeask_no_sk,
    "QMEA-SK/-QO": qmeask_no_qo,
}
ALGORITHMS.update(TUNING_VARIANTS)
CONTROL_VARIANTS = {
    "NSGA-II+PR": nsga2_pr,
    "NSGA-II+PR+OPS": nsga2_pr_ops,
    "MOEA/D+PR": moead_pr,
    "QMEA-K+PR": qmeak_pr,
    "QMEA-SK/-LS": qmeask_no_ls,
    "QMEA-SK/-FW": qmeask_no_fw,
    "QMEA-SK/-QL": qmeask_no_ql,
}
ALGORITHMS.update(CONTROL_VARIANTS)
MAIN = ["NSGA-II", "MOEA/D", "SPEA2", "IMOABC", "QMOEA", "MO-ALNS", "QMEA-K", "QMEA-SK"]
ABLATION = ["QMEA-SK", "QMEA-SK/-PR", "QMEA-SK/-SK", "QMEA-SK/-QO"]
FAIRNESS = ["NSGA-II+PR", "NSGA-II+PR+OPS", "MOEA/D+PR", "QMEA-K+PR"]   # control experiment for remark 3
ABLATION2 = ["QMEA-SK/-LS", "QMEA-SK/-FW", "QMEA-SK/-QL"]             # control experiment for remark 4


def base_of(name):
    """algorithm whose tuned parameters a variant uses: 'NSGA-II+PR' -> 'NSGA-II', 'QMEA-SK/-LS' -> 'QMEA-SK',
    'MO-ALNS@300' -> 'MO-ALNS'"""
    name = name.split("@")[0]
    if name.startswith("QMEA-SK"):
        return "QMEA-SK"
    return name.split("+")[0]
