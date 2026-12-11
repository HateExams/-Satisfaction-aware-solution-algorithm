# -*- coding: utf-8 -*-
"""
QMEA-K (fixed version) for the HHCRSP thesis model (final.mod).

Drop-in replacement for draft.py / run_large_scale.py:
    from qmea_k_fixed import Patient, Caregiver, ProblemData, run_qmea_k
    archive, runtime_sec, hv_history = run_qmea_k(problem, ...)

What was fixed compared with run_large_scale.py / draft_code main.py
---------------------------------------------------------------------
 1. Time windows are HARD again (as in final.mod: e_i <= c_ik <= L_i). The large-scale
    script turned them into a soft penalty that was not counted as infeasibility, so the
    40/60/80-patient "feasible" solutions were late by hundreds/thousands of minutes.
 2. Crossover no longer loses patients. The old crossover copied 2 routes from each parent
    and dropped everyone else: missing VIPs were never reinserted (=> 1e9 penalty) and missing
    ordinary patients were silently outsourced. Now missing patients are reinserted.
 3. Repair uses best-position, time-window-feasible insertion (not "append at the end")
    and enforces the centre capacity g (was never enforced; 40/60/80 have g < n).
 4. Constraint handling by Deb's constrained-domination (feasible > infeasible, then
    smaller violation) instead of adding 1e9 to the cost objective.
 5. Binary tournament uses rank + crowding distance (old code compared cost - satisfaction,
    i.e. effectively cost only).
 6. MOEA/D uses normalised Tchebycheff, updates the ideal point and replaces neighbours
    (old one compared raw cost (~1000) with raw satisfaction (~10), so satisfaction weights
    had almost no effect).
 7. HV is computed on normalised objectives with a fixed reference point (thesis Sec. 4.2.2.2.3).
 8. Every evaluation (population, archive evolution, KLS) is counted in FE, so the stopping
    rule really is FE = FE_factor * n (old code did not count ~300 archive evals/iteration).
 9. H1 / H2 follow the thesis description (random outsourcing subset, capacity g, sort,
    split into routes of size <= q, assign highest-skill caregiver).
10. psi_1/psi_2 mutate ONE route (thesis), psi_4 swaps a served ordinary with an outsourced
    patient (thesis), self-adaptive mutation selection.
11. Export only writes truly feasible solutions (no silent fallback to infeasible ones) and
    writes every caregiver's route, not only CG1-CG3.
"""

import random
import time
from typing import List, Dict, Set, Optional, Tuple

import numpy as np
import pandas as pd


# ===================== 1) Data structures (same API as the original) ===================== #
class Patient:
    def __init__(self, id, skill_required, early_time, due_time, is_vip=False):
        self.id = int(id)
        self.skill_required = int(skill_required)
        self.early_time = float(early_time)
        self.due_time = float(due_time)
        self.is_vip = bool(is_vip)


class Caregiver:
    def __init__(self, id, skill_grade, fixed_cost):
        self.id = int(id)
        self.skill_grade = int(skill_grade)
        self.fixed_cost = float(fixed_cost)


class Route:
    __slots__ = ("caregiver", "patients")

    def __init__(self, caregiver: Caregiver, patients=None):
        self.caregiver = caregiver
        self.patients: List[int] = list(patients) if patients else []


class Solution:
    def __init__(self):
        self.routes: List[Route] = []
        self.outsourced_patients: List[int] = []
        self.objectives = [0.0, 0.0]      # [total cost, -total satisfaction]  (both minimised)
        self.violation = 0.0              # 0 => feasible for final.mod
        self.operating_cost = 0.0
        self.penalty_cost = 0.0           # kept for compatibility: = violation
        self.tw_penalty_cost = 0.0        # total lateness (minutes); 0 when feasible
        self.total_satisfaction = 0.0
        self.lam = random.random()        # cost/satisfaction preference used by the repair

    def copy(self):
        s = Solution.__new__(Solution)
        s.routes = [Route(r.caregiver, r.patients) for r in self.routes]
        s.outsourced_patients = list(self.outsourced_patients)
        s.objectives = list(self.objectives)
        s.violation = self.violation
        s.operating_cost = self.operating_cost
        s.penalty_cost = self.penalty_cost
        s.tw_penalty_cost = self.tw_penalty_cost
        s.total_satisfaction = self.total_satisfaction
        s.lam = self.lam
        return s

    @property
    def feasible(self):
        return self.violation <= 1e-9


class ProblemData:
    def __init__(self, patients, caregivers, travel_time, service_time, service_cost_unit,
                 travel_cost_unit, outsourcing_cost, q_workload, g_center,
                 I1=None, I2=None, familiarity=None, max_skill_dev=1.0):
        self.patients = patients
        self.caregivers = caregivers
        self.travel_time = travel_time
        self.service_time = {int(k): float(v) for k, v in service_time.items()}
        self.service_cost_unit = float(service_cost_unit)
        self.travel_cost_unit = float(travel_cost_unit)
        self.outsourcing_cost = {int(k): float(v) for k, v in outsourcing_cost.items()}
        self.q_workload = int(q_workload)
        self.g_center = int(g_center)
        self.I1 = set(I1) if I1 is not None else {p.id for p in patients if p.is_vip}
        self.I2 = (set(I2) if I2 is not None else {p.id for p in patients if not p.is_vip}) - self.I1
        self.familiarity = familiarity if familiarity is not None else {}
        self.max_skill_dev = float(max_skill_dev) if max_skill_dev > 0 else 1.0
        self.patient_by_id = {p.id: p for p in patients}
        self.caregiver_by_id = {c.id: c for c in caregivers}

        # dense travel matrix indexed by node id
        ids = [0] + [p.id for p in patients]
        m = max(ids) + 1
        T = np.zeros((m, m))
        for i in ids:
            for j in ids:
                if isinstance(travel_time, dict):
                    T[i][j] = float(travel_time.get(i, {}).get(j, 0.0))
                else:
                    T[i][j] = float(travel_time[i][j])
        self.T = T.tolist()

        # pre-computed per (patient, caregiver) quantities
        self.can = {}     # skill feasibility
        self.dur = {}     # u_ik * a_i  (actual service duration)
        self.scost = {}   # u_ik * a_i * v_ik * b
        self.sat = {}     # p_ik + (s_k - r_i)/E
        E = self.max_skill_dev
        for p in patients:
            for c in caregivers:
                key = (p.id, c.id)
                d = c.skill_grade - p.skill_required
                self.can[key] = (0 <= d <= E)
                u = p.skill_required / c.skill_grade
                v = (c.skill_grade / p.skill_required) ** 2
                a = self.service_time.get(p.id, 0.0)
                self.dur[key] = u * a
                self.scost[key] = u * a * v * self.service_cost_unit
                pik = min(1.0, max(0.0, float(self.familiarity.get(key, 0.0))))
                self.sat[key] = pik + d / E

        # scale to trade one unit of satisfaction against cost inside the repair heuristic
        self.sat_scale = max(self.outsourcing_cost.values()) if self.outsourcing_cost else 100.0
        # upper bound of total satisfaction (used to normalise HV)
        self.sat_ub = sum(max((self.sat[(p.id, c.id)] for c in caregivers if self.can[(p.id, c.id)]),
                              default=0.0) for p in patients)


# ===================== 2) Route timing / cost helpers ===================== #
def route_timing(seq: List[int], cg: Caregiver, data: ProblemData) -> Tuple[float, float]:
    """Return (total lateness, travel incl. return). Lateness 0 => route meets every L_i."""
    T, P = data.T, data.patient_by_id
    t, last, late, trav = 0.0, 0, 0.0, 0.0
    for i in seq:
        t += T[last][i]
        trav += T[last][i]
        p = P[i]
        if t < p.early_time:
            t = p.early_time
        if t > p.due_time:
            late += t - p.due_time
        t += data.dur[(i, cg.id)]
        last = i
    if seq:
        trav += T[last][0]
    return late, trav


def route_ok(seq, cg, data) -> bool:
    if len(seq) > data.q_workload:
        return False
    T, P = data.T, data.patient_by_id
    t, last = 0.0, 0
    for i in seq:
        t += T[last][i]
        p = P[i]
        if t < p.early_time:
            t = p.early_time
        if t > p.due_time + 1e-9:
            return False
        t += data.dur[(i, cg.id)]
        last = i
    return True


def route_cost(seq, cg, data) -> float:
    if not seq:
        return 0.0
    _, trav = route_timing(seq, cg, data)
    return cg.fixed_cost + data.travel_cost_unit * trav + sum(data.scost[(i, cg.id)] for i in seq)


def best_insertion(sol: Solution, pid: int, data: ProblemData, lam: float):
    """
    Best TW-feasible insertion of pid over all routes/positions.
    score = delta_cost - lam * sat_scale * delta_sat   (lower is better)
    Returns (score, route, position) or None.
    """
    best = None
    T = data.T
    for r in sol.routes:
        cg = r.caregiver
        key = (pid, cg.id)
        if not data.can[key] or len(r.patients) >= data.q_workload:
            continue
        seq = r.patients
        base_fixed = 0.0 if seq else cg.fixed_cost
        gain_sat = data.sat[key]
        for pos in range(len(seq) + 1):
            prev = seq[pos - 1] if pos > 0 else 0
            nxt = seq[pos] if pos < len(seq) else 0
            d_trav = T[prev][pid] + T[pid][nxt] - T[prev][nxt]
            score = (base_fixed + data.travel_cost_unit * d_trav + data.scost[key]
                     - lam * data.sat_scale * gain_sat)
            if best is not None and score >= best[0]:
                continue
            cand = seq[:pos] + [pid] + seq[pos:]
            if route_ok(cand, cg, data):
                best = (score, r, pos)
    return best


def ensure_routes_for_all_caregivers(sol: Solution, data: ProblemData):
    have = {r.caregiver.id for r in sol.routes}
    for cg in data.caregivers:
        if cg.id not in have:
            sol.routes.append(Route(cg))


# ===================== 3) Repair ===================== #
def repair_solution(sol: Solution, data: ProblemData, lam: Optional[float] = None) -> None:
    """
    Make the solution structurally valid and (when possible) feasible for final.mod:
      - one route per caregiver, each patient at most once, VIP never outsourced
      - skill feasibility, workload q, hard time windows (late patients are pulled out)
      - centre capacity g
      - every patient not in a route and not explicitly outsourced is (re)inserted at its
        best feasible position; ordinary patients that do not fit are outsourced.
    """
    lam = sol.lam if lam is None else lam
    pool: List[int] = []

    # 1) one route per caregiver, unique patients, skill & workload
    seen_cg, seen_p, routes = set(), set(), []
    for r in sol.routes:
        if r.caregiver.id in seen_cg:
            pool.extend(r.patients)
            continue
        seen_cg.add(r.caregiver.id)
        keep = []
        for pid in r.patients:
            if pid in seen_p or pid not in data.patient_by_id:
                continue
            if not data.can[(pid, r.caregiver.id)]:
                pool.append(pid)
                continue
            seen_p.add(pid)
            keep.append(pid)
        while len(keep) > data.q_workload:
            pool.append(keep.pop(random.randrange(len(keep))))
        r.patients = keep
        routes.append(r)
    sol.routes = routes
    ensure_routes_for_all_caregivers(sol, data)

    # 2) hard time windows: remove the first late patient until the route is feasible
    for r in sol.routes:
        while r.patients and not route_ok(r.patients, r.caregiver, data):
            T, P = data.T, data.patient_by_id
            t, last = 0.0, 0
            for idx, i in enumerate(r.patients):
                t += T[last][i]
                t = max(t, P[i].early_time)
                if t > P[i].due_time + 1e-9:
                    pool.append(r.patients.pop(idx))
                    break
                t += data.dur[(i, r.caregiver.id)]
                last = i

    served = {pid for r in sol.routes for pid in r.patients}
    outs = []
    for pid in dict.fromkeys(sol.outsourced_patients):
        if pid in served or pid not in data.I2:
            continue
        outs.append(pid)
    out_set = set(outs)

    # 3) capacity g: outsource ordinary patients with the smallest outsourcing penalty
    if len(served) > data.g_center:
        ords = [(data.outsourcing_cost[pid] - lam * data.sat_scale * data.sat[(pid, r.caregiver.id)]
                 + random.random() * 1e-3, pid, r)
                for r in sol.routes for pid in r.patients if pid in data.I2]
        ords.sort(key=lambda x: x[0])
        excess = len(served) - data.g_center
        for _, pid, r in ords[:excess]:
            r.patients.remove(pid)
            served.discard(pid)
            out_set.add(pid)
            outs.append(pid)

    # 4) reinsert missing patients (VIP first, then most constrained)
    missing = [pid for pid in dict.fromkeys(pool) if pid not in served and pid not in out_set]
    missing += [p.id for p in data.patients
                if p.id not in served and p.id not in out_set and p.id not in missing]
    missing.sort(key=lambda pid: (pid not in data.I1,
                                  data.patient_by_id[pid].due_time - data.patient_by_id[pid].early_time,
                                  random.random()))
    for pid in missing:
        is_vip = pid in data.I1
        if len(served) >= data.g_center and not is_vip:
            outs.append(pid); out_set.add(pid)
            continue
        ins = best_insertion(sol, pid, data, lam)
        if ins is not None and (is_vip or ins[0] <= data.outsourcing_cost[pid]):
            _, r, pos = ins
            r.patients.insert(pos, pid)
            served.add(pid)
            if is_vip and len(served) > data.g_center:
                # make room for the VIP by outsourcing one ordinary patient
                cand = [(data.outsourcing_cost[x], x, rr) for rr in sol.routes for x in rr.patients if x in data.I2]
                if cand:
                    _, x, rr = min(cand, key=lambda c: c[0])
                    rr.patients.remove(x); served.discard(x); outs.append(x); out_set.add(x)
        elif not is_vip:
            outs.append(pid); out_set.add(pid)
        else:
            # VIP with no feasible slot: put it where lateness is smallest (stays infeasible,
            # evaluate() reports the violation; constrained domination will push it out)
            best = None
            for r in sol.routes:
                if not data.can[(pid, r.caregiver.id)]:
                    continue
                for pos in range(len(r.patients) + 1):
                    cand = r.patients[:pos] + [pid] + r.patients[pos:]
                    late, _ = route_timing(cand, r.caregiver, data)
                    late += 1e3 * max(0, len(cand) - data.q_workload)
                    if best is None or late < best[0]:
                        best = (late, r, pos)
            if best is not None:
                best[1].patients.insert(best[2], pid)
                served.add(pid)

    sol.outsourced_patients = [pid for pid in dict.fromkeys(outs) if pid not in served and pid in data.I2]


# ===================== 4) Evaluation (exactly the final.mod objective) ===================== #
_FE = [0]  # global evaluation counter


def evaluate_solution(sol: Solution, data: ProblemData, count: bool = True):
    if count:
        _FE[0] += 1
    cost, sat, late, viol = 0.0, 0.0, 0.0, 0.0
    served = set()
    for r in sol.routes:
        if not r.patients:
            continue
        cg = r.caregiver
        lt, trav = route_timing(r.patients, cg, data)
        late += lt
        cost += cg.fixed_cost + data.travel_cost_unit * trav
        for pid in r.patients:
            key = (pid, cg.id)
            if not data.can[key]:
                viol += 1.0
            if pid in served:
                viol += 1.0
            served.add(pid)
            cost += data.scost[key]
            sat += data.sat[key]
        viol += max(0, len(r.patients) - data.q_workload)
    viol += max(0, len(served) - data.g_center)
    for pid in data.I1:
        if pid not in served:
            viol += 1.0
    for pid in data.I2:
        if pid not in served:
            cost += data.outsourcing_cost[pid]
    viol += late / 60.0  # lateness (hours) as constraint violation
    sol.operating_cost = cost
    sol.total_satisfaction = sat
    sol.tw_penalty_cost = late
    sol.violation = viol
    sol.penalty_cost = viol
    sol.objectives = [cost, -sat]
    sol.outsourced_patients = [pid for pid in data.I2 if pid not in served]


def dominates(a: Solution, b: Solution) -> bool:
    """Deb's constrained domination."""
    if a.violation <= 1e-9 and b.violation > 1e-9:
        return True
    if a.violation > 1e-9 and b.violation <= 1e-9:
        return False
    if a.violation > 1e-9 and b.violation > 1e-9:
        return a.violation < b.violation
    return (a.objectives[0] <= b.objectives[0] and a.objectives[1] <= b.objectives[1] and
            (a.objectives[0] < b.objectives[0] or a.objectives[1] < b.objectives[1]))


pareto_dominates = dominates  # compatibility name


# ===================== 5) Initialisation (thesis H1 / H2 + random) ===================== #
def _split_and_assign(sol: Solution, order: List[int], data: ProblemData, n_routes: int):
    """Split `order` into consecutive chunks (<= q) and give each chunk the cheapest unused
    caregiver able to serve the highest requirement in the chunk; leftovers go to repair."""
    q = data.q_workload
    n_routes = max(1, min(n_routes, len(data.caregivers)))
    size = max(1, min(q, int(np.ceil(len(order) / n_routes)))) if order else q
    chunks = [order[i:i + size] for i in range(0, len(order), size)]
    unused = sorted(data.caregivers, key=lambda c: (c.skill_grade, random.random()))
    sol.routes = []
    for ch in chunks:
        rmax = max(data.patient_by_id[p].skill_required for p in ch)
        pick = None
        for cg in unused:
            if cg.skill_grade >= rmax:
                pick = cg
                break
        if pick is None:
            continue  # patients go back to the pool via repair
        unused.remove(pick)
        keep = [p for p in ch if data.can[(p, pick.id)]]
        keep.sort(key=lambda p: data.patient_by_id[p].early_time)  # visit in time-window order
        sol.routes.append(Route(pick, keep))
    ensure_routes_for_all_caregivers(sol, data)


def _random_outsourcing(data: ProblemData) -> List[int]:
    ords = list(data.I2)
    random.shuffle(ords)
    k = random.randint(0, max(0, len(ords) // 3))
    outs = ords[:k]
    # centre capacity: outsource more ordinary patients if necessary
    need = len(data.patients) - len(outs) - data.g_center
    rest = [p for p in ords if p not in outs]
    if need > 0:
        outs += rest[:need]
    return outs


def heuristic_H1(data: ProblemData) -> Solution:
    sol = Solution()
    outs = _random_outsourcing(data)
    inside = [p.id for p in data.patients if p.id not in outs]
    random.shuffle(inside)
    inside.sort(key=lambda pid: data.patient_by_id[pid].skill_required)
    n_routes = int(np.ceil(len(inside) / data.q_workload))
    _split_and_assign(sol, inside, data, n_routes)
    sol.outsourced_patients = list(outs)
    repair_solution(sol, data)
    return sol


def heuristic_H2(data: ProblemData) -> Solution:
    sol = Solution()
    outs = _random_outsourcing(data)
    inside = [p.id for p in data.patients if p.id not in outs]
    def familiar(pid):
        return any(data.familiarity.get((pid, c.id), 0) >= 1 for c in data.caregivers)
    inside.sort(key=lambda pid: (not familiar(pid), data.patient_by_id[pid].early_time))
    n_routes = int(np.ceil(data.g_center / data.q_workload))
    _split_and_assign(sol, inside, data, n_routes)
    sol.outsourced_patients = list(outs)
    repair_solution(sol, data)
    return sol


def random_initial_solution(data: ProblemData) -> Solution:
    sol = Solution()
    ensure_routes_for_all_caregivers(sol, data)
    sol.outsourced_patients = _random_outsourcing(data)
    repair_solution(sol, data)  # randomised-order best insertion
    return sol


# ===================== 6) Variation operators ===================== #
def crossover(p1: Solution, p2: Solution, data: ProblemData) -> Solution:
    """Route-based crossover: take a random subset of p1's routes, fill the other caregivers
    with p2's routes (minus already placed patients), reinsert everyone still missing."""
    child = Solution()
    child.lam = random.choice([p1.lam, p2.lam]) if random.random() < 0.8 else random.random()
    r1 = [r for r in p1.routes if r.patients]
    take = random.sample(r1, k=random.randint(1, len(r1))) if r1 else []
    placed, used = set(), set()
    for r in take:
        child.routes.append(Route(r.caregiver, r.patients))
        placed.update(r.patients)
        used.add(r.caregiver.id)
    for r in p2.routes:
        if r.caregiver.id in used or not r.patients:
            continue
        seq = [p for p in r.patients if p not in placed]
        child.routes.append(Route(r.caregiver, seq))
        placed.update(seq)
        used.add(r.caregiver.id)
    src = p1 if random.random() < 0.5 else p2
    child.outsourced_patients = [p for p in src.outsourced_patients if p not in placed]
    ensure_routes_for_all_caregivers(child, data)
    repair_solution(child, data)
    return child


def psi_1(sol, data):  # swap two patients inside one route
    rs = [r for r in sol.routes if len(r.patients) >= 2]
    if rs:
        r = random.choice(rs)
        i, j = random.sample(range(len(r.patients)), 2)
        r.patients[i], r.patients[j] = r.patients[j], r.patients[i]


def psi_2(sol, data):  # relocate one patient inside one route
    rs = [r for r in sol.routes if len(r.patients) >= 2]
    if rs:
        r = random.choice(rs)
        i, j = random.sample(range(len(r.patients)), 2)
        r.patients.insert(j, r.patients.pop(i))


def psi_3(sol, data):  # swap two patients between two routes
    rs = [r for r in sol.routes if r.patients]
    if len(rs) >= 2:
        a, b = random.sample(rs, 2)
        i, j = random.randrange(len(a.patients)), random.randrange(len(b.patients))
        a.patients[i], b.patients[j] = b.patients[j], a.patients[i]


def psi_4(sol, data):  # swap a served ordinary patient with an outsourced one (thesis)
    outs = [p for p in sol.outsourced_patients if p in data.I2]
    served = [(r, k) for r in sol.routes for k, p in enumerate(r.patients) if p in data.I2]
    if not outs:
        return
    j = random.choice(outs)
    if served:
        r, k = random.choice(served)
        i = r.patients[k]
        r.patients[k] = j
        sol.outsourced_patients.remove(j)
        sol.outsourced_patients.append(i)
    else:
        sol.outsourced_patients.remove(j)  # repair will insert it


def psi_5(sol, data):  # outsource one served ordinary patient (moves towards low cost)
    served = [(r, p) for r in sol.routes for p in r.patients if p in data.I2]
    if served:
        r, p = random.choice(served)
        r.patients.remove(p)
        sol.outsourced_patients.append(p)


def psi_6(sol, data):  # bring one outsourced patient back (repair inserts it at best position)
    if sol.outsourced_patients:
        p = random.choice(sol.outsourced_patients)
        sol.outsourced_patients.remove(p)
        sol.lam = min(1.0, sol.lam + 0.5)


def psi_7(sol, data):  # remove a random segment and reinsert (ruin & recreate)
    rs = [r for r in sol.routes if r.patients]
    if not rs:
        return
    r = random.choice(rs)
    k = random.randint(1, len(r.patients))
    start = random.randint(0, len(r.patients) - k)
    del r.patients[start:start + k]


MUTATIONS = [psi_1, psi_2, psi_3, psi_4, psi_5, psi_6, psi_7]


class AdaptiveSelector:
    """Self-adaptive mutation selection (success-rate based roulette)."""

    def __init__(self, ops):
        self.ops = ops
        self.score = [1.0] * len(ops)

    def pick(self):
        tot = sum(self.score)
        x, acc = random.random() * tot, 0.0
        for idx, s in enumerate(self.score):
            acc += s
            if x <= acc:
                return idx
        return len(self.ops) - 1

    def reward(self, idx, success):
        self.score[idx] = 0.9 * self.score[idx] + 0.1 * (1.0 if success else 0.05)
        self.score[idx] = max(self.score[idx], 0.05)


def mutate(sol: Solution, data: ProblemData, selector: Optional[AdaptiveSelector] = None) -> int:
    idx = selector.pick() if selector else random.randrange(len(MUTATIONS))
    MUTATIONS[idx](sol, data)
    repair_solution(sol, data)
    return idx


# ===================== 7) KLS (Ma et al. 2025 properties) ===================== #
def _depart_before_last_two(r: Route, data: ProblemData):
    T, P = data.T, data.patient_by_id
    t, last = 0.0, 0
    for i in r.patients[:-2]:
        t += T[last][i]
        t = max(t, P[i].early_time)
        t += data.dur[(i, r.caregiver.id)]
        last = i
    return t, last


def _kls_swap_last_two(sol, data, prop):
    new = sol.copy()
    changed = False
    T, P = data.T, data.patient_by_id
    for r in new.routes:
        if len(r.patients) < 2:
            continue
        i, j = r.patients[-2], r.patients[-1]
        t0, ip = _depart_before_last_two(r, data)
        Li, Lj = P[i].due_time, P[j].due_time
        ti, tj, tij, tji = T[ip][i], T[ip][j], T[i][j], T[j][i]
        zi, zj = data.dur[(i, r.caregiver.id)], data.dur[(j, r.caregiver.id)]
        ok = False
        if prop == 1:
            ok = Li < t0 + ti and Lj < t0 + tj and tj < ti < tij + tj and zi > zj
        elif prop == 2:
            ok = Li > t0 + tj + zj + tji and Lj < t0 + tj and tj < ti < tij + tj
        elif prop == 3:
            ok = Li > t0 + tj + zj + tji and (t0 + tj) < Lj < (t0 + ti + zi + tij) and tj < ti < tij + tj
        if ok:
            cand = r.patients[:-2] + [j, i]
            if route_ok(cand, r.caregiver, data):
                r.patients = cand
                changed = True
    return new, changed


def KLS1(sol, data): return _kls_swap_last_two(sol, data, 1)
def KLS2(sol, data): return _kls_swap_last_two(sol, data, 2)
def KLS3(sol, data): return _kls_swap_last_two(sol, data, 3)


def KLS4(sol, data):
    """Property 4: swap served ordinary i with outsourced ordinary j when
    t(prev,i)+t(i,next) > t(prev,j)+t(j,next) and r_i < r_j (first improving pair)."""
    new = sol.copy()
    T, P = data.T, data.patient_by_id
    outs = [p for p in new.outsourced_patients if p in data.I2]
    random.shuffle(outs)
    for j in outs:
        for r in new.routes:
            for k, i in enumerate(r.patients):
                if i not in data.I2 or not data.can[(j, r.caregiver.id)]:
                    continue
                if not P[i].skill_required < P[j].skill_required:
                    continue
                prev = r.patients[k - 1] if k > 0 else 0
                nxt = r.patients[k + 1] if k + 1 < len(r.patients) else 0
                if T[prev][i] + T[i][nxt] > T[prev][j] + T[j][nxt]:
                    cand = r.patients[:k] + [j] + r.patients[k + 1:]
                    if route_ok(cand, r.caregiver, data):
                        r.patients = cand
                        new.outsourced_patients.remove(j)
                        new.outsourced_patients.append(i)
                        return new, True
    return new, False


def KLS_2opt(sol, data):
    """Extra local search: intra-route 2-opt / relocate that lowers travel and keeps TW."""
    new = sol.copy()
    changed = False
    for r in new.routes:
        n = len(r.patients)
        if n < 3:
            continue
        best_c = route_cost(r.patients, r.caregiver, data)
        for a in range(n - 1):
            for b in range(a + 1, n):
                cand = r.patients[:a] + r.patients[a:b + 1][::-1] + r.patients[b + 1:]
                if route_ok(cand, r.caregiver, data):
                    c = route_cost(cand, r.caregiver, data)
                    if c < best_c - 1e-9:
                        r.patients, best_c, changed = cand, c, True
    return new, changed


KLS_OPS = [KLS1, KLS2, KLS3, KLS4, KLS_2opt]


def execute_one_KLS(sol, data):
    new, changed = random.choice(KLS_OPS)(sol, data)
    if changed:
        repair_solution(new, data)
        evaluate_solution(new, data)
        return new
    return sol


# ===================== 8) NSGA-II / MOEA/D utilities ===================== #
def fast_non_dominated_sort(pop: List[Solution]):
    n = len(pop)
    S = [[] for _ in range(n)]
    cnt = [0] * n
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(pop[p], pop[q]):
                S[p].append(q)
            elif dominates(pop[q], pop[p]):
                cnt[p] += 1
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


def crowding_distance(front, pop):
    dist = {i: 0.0 for i in front}
    if len(front) <= 2:
        for i in front:
            dist[i] = float("inf")
        return dist
    for m in (0, 1):
        fs = sorted(front, key=lambda i: pop[i].objectives[m])
        lo, hi = pop[fs[0]].objectives[m], pop[fs[-1]].objectives[m]
        dist[fs[0]] = dist[fs[-1]] = float("inf")
        if hi - lo <= 0:
            continue
        for k in range(1, len(fs) - 1):
            dist[fs[k]] += (pop[fs[k + 1]].objectives[m] - pop[fs[k - 1]].objectives[m]) / (hi - lo)
    return dist


def environmental_selection(pop, size):
    fronts = fast_non_dominated_sort(pop)
    rank, cd, out = {}, {}, []
    for r, f in enumerate(fronts):
        d = crowding_distance(f, pop)
        for i in f:
            rank[i], cd[i] = r, d[i]
        if len(out) + len(f) <= size:
            out.extend(f)
        else:
            out.extend(sorted(f, key=lambda i: -d[i])[:size - len(out)])
            break
    new = [pop[i] for i in out]
    for s, i in zip(new, out):
        s._rank, s._cd = rank[i], cd[i]
    return new


def binary_tournament(pop):
    a, b = random.sample(pop, 2)
    ra, rb = getattr(a, "_rank", 0), getattr(b, "_rank", 0)
    if ra != rb:
        return a if ra < rb else b
    ca, cb = getattr(a, "_cd", 0.0), getattr(b, "_cd", 0.0)
    if ca != cb:
        return a if ca > cb else b
    return random.choice([a, b])


class Normaliser:
    """Fixed objective bounds for HV and Tchebycheff (cost in [0, c_hi], sat in [0, sat_ub])."""

    def __init__(self, data: ProblemData, pop: List[Solution]):
        worst_cost = sum(data.outsourcing_cost[p] for p in data.I2)
        worst_cost += sum(c.fixed_cost for c in data.caregivers)
        feas = [s.objectives[0] for s in pop if s.feasible]
        self.c_hi = max([worst_cost] + feas) * 1.0
        self.s_ub = max(data.sat_ub, 1e-9)

    def __call__(self, s: Solution):
        return (s.objectives[0] / self.c_hi, (self.s_ub + s.objectives[1]) / self.s_ub)


def hypervolume(front: List[Solution], norm: Normaliser, ref=(1.1, 1.1)) -> float:
    pts = sorted(norm(s) for s in front if s.feasible)
    hv, best_y = 0.0, ref[1]
    for x, y in pts:
        if x >= ref[0] or y >= best_y:
            continue
        hv += (ref[0] - x) * (best_y - y)
        best_y = y
    return hv


def dominance_framework(pop, data, size, selector):
    off = []
    while len(off) < size:
        p1, p2 = binary_tournament(pop), binary_tournament(pop)
        child = crossover(p1, p2, data)
        idx = mutate(child, data, selector)
        evaluate_solution(child, data)
        selector.reward(idx, dominates(child, p1) or dominates(child, p2))
        off.append(child)
    return environmental_selection(pop + off, size)


def decomposition_framework(pop, data, size, lambdas, neighbors, norm, selector):
    reps = list(pop)
    # representative assignment: each weight vector gets the best individual for it
    z = [min(norm(s)[0] for s in reps), min(norm(s)[1] for s in reps)]

    def tch(s, lam):
        f = norm(s)
        g = max(lam[0] * abs(f[0] - z[0]), lam[1] * abs(f[1] - z[1]))
        return g + 1e3 * s.violation

    assigned, free = [], list(range(len(reps)))
    for j in range(size):
        k = min(free, key=lambda i: tch(reps[i], lambdas[j]))
        assigned.append(reps[k])
        if len(free) > 1:
            free.remove(k)
    reps = assigned
    for j in range(size):
        nb = neighbors[j]
        a, b = random.sample(nb, 2) if len(nb) >= 2 else random.sample(range(size), 2)
        child = crossover(reps[a], reps[b], data)
        child.lam = lambdas[j][1]
        idx = mutate(child, data, selector)
        evaluate_solution(child, data)
        f = norm(child)
        z = [min(z[0], f[0]), min(z[1], f[1])]
        improved = False
        replaced = 0
        for k in random.sample(nb, len(nb)):
            if replaced >= 2:
                break
            if tch(child, lambdas[k]) < tch(reps[k], lambdas[k]):
                reps[k] = child
                replaced += 1
                improved = True
        selector.reward(idx, improved)
    return environmental_selection(reps + list(pop), size)


class QLearner:
    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.1):
        self.q = {"improve": [0.0, 0.0], "no_improve": [0.0, 0.0]}
        self.alpha, self.gamma, self.epsilon = alpha, gamma, epsilon

    def choose_action(self, state):
        if random.random() < self.epsilon or self.q[state][0] == self.q[state][1]:
            return random.choice([0, 1])
        return int(np.argmax(self.q[state]))

    def update(self, s, a, r, s2):
        self.q[s][a] += self.alpha * (r + self.gamma * max(self.q[s2]) - self.q[s][a])


# ===================== 9) External archive ===================== #
def update_archive(archive, cands, max_size):
    pool = {}
    for s in archive + cands:
        if not s.feasible:
            continue
        key = (round(s.objectives[0], 6), round(s.objectives[1], 6))
        pool.setdefault(key, s)
    pool = list(pool.values())
    nd = [s for s in pool if not any(dominates(o, s) for o in pool if o is not s)]
    if len(nd) > max_size:
        cd = crowding_distance(list(range(len(nd))), nd)
        nd = [nd[i] for i in sorted(range(len(nd)), key=lambda i: -cd[i])[:max_size]]
    return sorted(nd, key=lambda s: (s.objectives[0], s.objectives[1]))


def evolve_archive(archive, data, max_size, alpha_A, beta_A, selector, fe_left):
    new = []
    for idx in range(len(archive)):
        if fe_left() <= 0:
            break
        pi = archive[idx]
        if random.random() >= alpha_A:
            continue
        for _ in range(beta_A):
            cand = pi.copy()
            op = mutate(cand, data, selector)
            evaluate_solution(cand, data)
            new.append(cand)
            ok = dominates(cand, pi)
            selector.reward(op, ok)
            if ok:
                imp = execute_one_KLS(cand, data)
                if imp is not cand:
                    new.append(imp)
                pi = imp if not dominates(cand, imp) else cand
        archive[idx] = pi
    return update_archive(archive, new, max_size)


# ===================== 10) Main loop ===================== #
def run_qmea_k(data: ProblemData, pop_size=50, T=20, alpha_A=0.6, beta_A=10, FE_factor=1200,
               print_every=10, run_tag="", seed: Optional[int] = None, export=True,
               time_limit: Optional[float] = None, **_ignored):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    _FE[0] = 0
    FE_max = int(FE_factor * len(data.patients))
    t0 = time.perf_counter()

    heur = [heuristic_H1, heuristic_H2, random_initial_solution]
    pop = []
    for i in range(pop_size):
        s = heur[i % 3](data)
        evaluate_solution(s, data)
        pop.append(s)
    pop = environmental_selection(pop, pop_size)
    norm = Normaliser(data, pop)
    selector = AdaptiveSelector(MUTATIONS)
    learner = QLearner()
    lambdas = [(j / (pop_size - 1), 1 - j / (pop_size - 1)) for j in range(pop_size)] if pop_size > 1 else [(0.5, 0.5)]
    neighbors = [sorted(range(pop_size), key=lambda k: abs(lambdas[j][0] - lambdas[k][0]))[:max(2, min(T, pop_size))]
                 for j in range(pop_size)]
    archive = update_archive([], pop, pop_size)
    hv_hist = []
    hv_prev = hypervolume([s for s in pop if getattr(s, "_rank", 1) == 0], norm)
    state = "no_improve"
    it = 0

    def fe_left():
        return FE_max - _FE[0]

    while _FE[0] < FE_max:
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            break
        it += 1
        action = learner.choose_action(state)
        if action == 0:
            pop = dominance_framework(pop, data, pop_size, selector)
        else:
            pop = decomposition_framework(pop, data, pop_size, lambdas, neighbors, norm, selector)
        nd = [s for s in pop if getattr(s, "_rank", 1) == 0]
        hv_now = hypervolume(nd, norm)
        delta = hv_now - hv_prev          # Delta HV of the non-dominated set (thesis state/reward)
        hv_prev = hv_now
        next_state = "improve" if delta > 0 else "no_improve"
        learner.update(state, action, 10.0 if delta > 0 else 0.0, next_state)
        state = next_state

        archive = update_archive(archive, pop, pop_size)
        archive = evolve_archive(archive, data, pop_size, alpha_A, beta_A, selector, fe_left)
        hv_arc = hypervolume(archive, norm)

        best = archive[0] if archive else min(pop, key=lambda s: (s.violation, s.objectives[0]))
        hv_hist.append(dict(run_tag=run_tag, iteration=it, FE=_FE[0], FE_max=FE_max,
                            hv_population=hv_now, hv_archive=hv_arc, state=state,
                            action="dominance" if action == 0 else "decomposition",
                            n_archive=len(archive),
                            n_feasible_pop=sum(s.feasible for s in pop),
                            best_cost=best.objectives[0], best_satisfaction=best.total_satisfaction))
        if print_every and it % print_every == 0:
            msat = max((s.total_satisfaction for s in archive), default=float("nan"))
            print(f"[{run_tag}] it {it} FE {_FE[0]}/{FE_max} | archive {len(archive)} | "
                  f"min cost {best.objectives[0]:.2f} | max sat {msat:.2f} | HV {hv_arc:.4f}")
    runtime = time.perf_counter() - t0
    if export:
        export_results_to_excel(archive, data, runtime, run_tag, f"{run_tag or 'qmea_k'}_archive.xlsx", hv_hist)
    return archive, runtime, hv_hist


# ===================== 11) Output ===================== #
def routes_text(s: Solution) -> str:
    return " | ".join(f"CG{r.caregiver.id}: 0-" + "-".join(map(str, r.patients)) + "-0"
                      for r in sorted(s.routes, key=lambda r: r.caregiver.id) if r.patients)


def export_results_to_excel(solutions, data=None, runtime_sec=None, run_tag="",
                            filename="qmea_k_results.xlsx", hv_history=None):
    rows = []
    for idx, s in enumerate(x for x in solutions if x.feasible):
        row = dict(run_tag=run_tag, sol_id=idx, runtime_sec=runtime_sec,
                   n_patients=len(data.patients) if data else None,
                   caregivers_used=sum(1 for r in s.routes if r.patients),
                   total_cost=s.objectives[0], total_satisfaction=s.total_satisfaction,
                   outsourced_count=len(s.outsourced_patients),
                   outsourced_patients=",".join(map(str, sorted(s.outsourced_patients))),
                   routes_text=routes_text(s))
        for r in sorted(s.routes, key=lambda r: r.caregiver.id):
            row[f"route_cg{r.caregiver.id}"] = ",".join(map(str, r.patients))
        rows.append(row)
    with pd.ExcelWriter(filename, engine="openpyxl") as w:
        pd.DataFrame(rows).to_excel(w, sheet_name="Pareto_Archive", index=False)
        if hv_history:
            pd.DataFrame(hv_history).to_excel(w, sheet_name="HV_History", index=False)
    print(f"Saved: {filename} ({len(rows)} feasible non-dominated solutions)")
