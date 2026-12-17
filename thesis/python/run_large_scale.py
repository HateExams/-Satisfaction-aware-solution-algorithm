# draft.py
# -*- coding: utf-8 -*-

import random
import numpy as np
import copy
import matplotlib.pyplot as plt
import pandas as pd
import time
from typing import List, Dict, Set, Optional, Tuple


# ===================== 1) Data Structures ===================== #
class Patient:
    def __init__(self, id, skill_required, early_time, due_time, is_vip=False):
        self.id = int(id)
        self.skill_required = int(skill_required)   # r[i]
        self.early_time = float(early_time)         # e_i[i]
        self.due_time = float(due_time)             # L_i[i]
        self.is_vip = bool(is_vip)


class Caregiver:
    def __init__(self, id, skill_grade, fixed_cost):
        self.id = int(id)
        self.skill_grade = int(skill_grade)         # s[k]
        self.fixed_cost = float(fixed_cost)         # f[k]


class Route:
    def __init__(self, caregiver: Caregiver):
        self.caregiver = caregiver
        self.patients: List[int] = []

    def add_patient(self, patient_id: int):
        self.patients.append(int(patient_id))


class Solution:
    def __init__(self):
        self.routes: List[Route] = []
        self.outsourced_patients: List[int] = []
        self.tw_penalty_cost = 0.0   # NEW: soft time window penalty (tardiness cost)
        
        # Algorithm objectives (min-min):
        # obj1 = operating_cost + penalty_cost (min)
        # obj2 = -total_satisfaction (min)  <=> maximize satisfaction
        self.objectives = [0.0, 0.0]

        # reporting
        self.operating_cost = 0.0
        self.penalty_cost = 0.0
        self.total_satisfaction = 0.0

    def copy(self):
        return copy.deepcopy(self)


class ProblemData:
    def __init__(self,
                 patients: List[Patient],
                 caregivers: List[Caregiver],
                 travel_time,                    # matrix [V][V] or dict-of-dict
                 service_time: Dict[int, float], # a[i]
                 service_cost_unit: float,       # b
                 travel_cost_unit: float,        # w
                 outsourcing_cost: Dict[int, float],
                 q_workload: int,                # max patients per caregiver
                 g_center: int,                  # max served patients overall
                 I1: Optional[Set[int]] = None,
                 I2: Optional[Set[int]] = None,
                 familiarity: Optional[Dict[tuple, float]] = None,  # p[i,k]
                 max_skill_dev: float = 1.0):   # E

        self.patients = patients
        self.caregivers = caregivers
        self.travel_time = travel_time
        self.service_time = service_time
        self.service_cost_unit = float(service_cost_unit)
        self.travel_cost_unit = float(travel_cost_unit)
        self.outsourcing_cost = outsourcing_cost

        self.q_workload = int(q_workload)
        self.g_center = int(g_center)

        self.I1 = set(I1) if I1 is not None else set()
        self.I2 = set(I2) if I2 is not None else set()

        # ===================== CPLEX CONSISTENCY FIX (ONLY CHANGE) =====================
        # đảm bảo VIP (I1) KHÔNG nằm trong ordinary (I2) để tránh outsource nhầm VIP
        self.I2 = set(self.I2) - set(self.I1)
        # =================== END CPLEX CONSISTENCY FIX ===================

        self.familiarity = familiarity if familiarity is not None else {}
        self.max_skill_dev = float(max_skill_dev) if max_skill_dev > 0 else 1.0

        self.patient_by_id = {p.id: p for p in self.patients}
        self.caregiver_by_id = {c.id: c for c in self.caregivers}


# ===================== helpers ===================== #
def caregiver_can_serve(cg: Caregiver, p: Patient, data: ProblemData) -> bool:
    if cg.skill_grade < p.skill_required:
        return False
    if (cg.skill_grade - p.skill_required) > data.max_skill_dev:
        return False
    return True


def ensure_routes_for_all_caregivers(sol: Solution, data: ProblemData) -> None:
    """
    === FIX (không phá logic cũ) ===
    Đảm bảo solution có route object cho mọi caregiver (có thể route trống).
    Điều này giúp các operator (đặc biệt psi_6) có "slot" để kích hoạt caregiver thứ 3.
    Route trống KHÔNG tạo fixed cost (vì evaluate chỉ cộng fixed cost nếu route có patients).
    """
    existing = {r.caregiver.id for r in sol.routes}
    for cg in data.caregivers:
        if cg.id not in existing:
            sol.routes.append(Route(cg))

def _route_finish_time_if_append(route: Route, pid: int, data: ProblemData) -> Tuple[bool, float, float]:
    """
    SOFT-TW version:
    - Never return False because of due_time
    - Return (ok, finish_time_after_service, tardiness_of_appended_patient)
    """
    cg = route.caregiver
    current_time = 0.0
    last = 0

    # simulate existing route (NO HARD TW rejection)
    for x in route.patients:
        travel = _tt(data, last, x)
        current_time += travel
        px = data.patient_by_id[x]

        if current_time < px.early_time:
            current_time = px.early_time

        a = float(data.service_time.get(x, 0.0))
        r = px.skill_required
        s = cg.skill_grade if cg.skill_grade > 0 else 1
        u = (r / s) if s > 0 else 1.0

        current_time += u * a
        last = x

    # append pid
    travel = _tt(data, last, pid)
    current_time += travel
    p = data.patient_by_id[pid]

    if current_time < p.early_time:
        current_time = p.early_time

    tardiness = max(0.0, current_time - p.due_time)

    a = float(data.service_time.get(pid, 0.0))
    r = p.skill_required
    s = cg.skill_grade if cg.skill_grade > 0 else 1
    u = (r / s) if s > 0 else 1.0

    current_time += u * a
    return (True, current_time, tardiness)

def repair_solution(sol: Solution, data: ProblemData) -> None:
    """
    Enforce:
      - each caregiver appears in at most ONE route
      - each patient appears at most once across all routes + outsourcing
      - outsourcing allowed only for I2 and never for I1
      - (aligned with CPLEX) every I2 patient not served => treated as outsourced
    """
    # --- 0) ensure we have route objects for all caregivers (safe) ---
    # === FIX ===
    ensure_routes_for_all_caregivers(sol, data)

    # --- 1) keep only first route per caregiver, move extra patients away ---
    seen_cg = set()
    new_routes: List[Route] = []
    overflow_patients: List[int] = []

    for r in sol.routes:
        cid = r.caregiver.id
        if cid in seen_cg:
            overflow_patients.extend(r.patients)
            continue
        seen_cg.add(cid)
        new_routes.append(r)
    sol.routes = new_routes

    # --- 2) remove duplicate patients in routes; collect duplicates/overflow ---
    seen_pat = set()
    for r in sol.routes:
        unique_list = []
        for pid in r.patients:
            if pid in seen_pat:
                overflow_patients.append(pid)
            else:
                unique_list.append(pid)
                seen_pat.add(pid)
        r.patients = unique_list

        # --- 3) reinsert overflow: ưu tiên route ít bệnh nhân + dùng nhiều caregiver + TW-feasible ---
    for pid in overflow_patients:
        p = data.patient_by_id.get(pid, None)
        if p is None:
            continue

        placed = False

        # sort routes: ít bệnh nhân trước (giữ nhiều caregiver), rồi skill gần hơn
        candidate_routes = sorted(
            sol.routes,
            key=lambda r: (len(r.patients), abs(r.caregiver.skill_grade - p.skill_required))
        )

        best_r = None
        best_key = (float("inf"), float("inf"))  # (tardiness, finish_time)

        for r in candidate_routes:
            if len(r.patients) >= data.q_workload:
                continue
            if not caregiver_can_serve(r.caregiver, p, data):
                continue

            ok, finish_t, tard = _route_finish_time_if_append(r, pid, data)
            if not ok:
                continue

            key = (tard, finish_t)  # ưu tiên ít trễ, rồi mới tới kết thúc sớm
            if key < best_key:
                best_key = key
                best_r = r


        if best_r is not None:
            best_r.patients.append(pid)
            placed = True

        if not placed:
            if (pid in data.I2) and (pid not in data.I1):
                sol.outsourced_patients.append(pid)
            # else: leave unassigned (I1 missing will be penalized)


    # --- 4) clean outsourcing: unique + valid + not duplicated with routes ---
    served_in_routes = set()
    for r in sol.routes:
        served_in_routes.update(r.patients)

    cleaned = []
    seen_out = set()
    for pid in sol.outsourced_patients:
        if pid in seen_out:
            continue
        if pid in served_in_routes:
            continue
        if pid in data.I1:
            continue
        if pid not in data.I2:
            continue
        cleaned.append(pid)
        seen_out.add(pid)
    sol.outsourced_patients = cleaned

    # ===================== CPLEX CONSISTENCY FIX (ONLY CHANGE) =====================
    # CPLEX: mọi ORDINARY i in I2 nếu không served (x=0) thì tự động tính outsource cost.
    # => ép "missing I2" vào outsourced list NGAY TRONG repair để các operator không làm lệch logic.
    served_in_routes = set()
    for r in sol.routes:
        served_in_routes.update(r.patients)

    for pid in data.I2:
        if pid in data.I1:
            continue
        if pid not in served_in_routes and pid not in sol.outsourced_patients:
            sol.outsourced_patients.append(pid)

    # re-clean after auto-add
    cleaned = []
    seen_out = set()
    for pid in sol.outsourced_patients:
        if pid in seen_out:
            continue
        if pid in served_in_routes:
            continue
        if pid in data.I1:
            continue
        if pid not in data.I2:
            continue
        cleaned.append(pid)
        seen_out.add(pid)
    sol.outsourced_patients = cleaned
    # =================== END CPLEX CONSISTENCY FIX ===================


# ===================== PAPER-ALIGNED ADDITIONS (KLS + HV) ===================== #
def _tt(data: ProblemData, i: int, j: int) -> float:
    """Safe travel time accessor."""
    if isinstance(data.travel_time, dict):
        return float(data.travel_time.get(i, {}).get(j, 0.0))
    return float(data.travel_time[i][j])

def _actual_service_time(pid: int, cg: Caregiver, data: ProblemData) -> float:
    """ζ_i in paper spirit: use your uik * a_i."""
    p = data.patient_by_id[pid]
    a_i = float(data.service_time.get(pid, 0.0))
    r_i = p.skill_required
    s_k = cg.skill_grade if cg.skill_grade > 0 else 1
    uik = (r_i / s_k) if s_k > 0 else 1.0
    return uik * a_i

def _simulate_until(route: Route, data: ProblemData, stop_index: int) -> Tuple[float, int]:
    """
    Simulate route from depot to patients[0..stop_index] inclusive.
    Return (departure_time_from_that_patient, that_patient_id).
    If stop_index < 0: return (0, depot=0)
    """
    if stop_index < 0:
        return 0.0, 0

    cg = route.caregiver
    current_time = 0.0
    last_node = 0
    for idx, pid in enumerate(route.patients[:stop_index + 1]):
        travel = _tt(data, last_node, pid)
        current_time += travel

        patient = data.patient_by_id[pid]
        if current_time < patient.early_time:
            current_time = patient.early_time

        # service start is current_time, depart after service
        current_time += _actual_service_time(pid, cg, data)
        last_node = pid

    return current_time, last_node  # depart time from last_node

def _dominates_obj(a: Solution, b: Solution) -> bool:
    """Alias of pareto_dominates but safe even if objectives not evaluated."""
    return pareto_dominates(a, b)

def _is_ordinary(pid: int, data: ProblemData) -> bool:
    p = data.patient_by_id.get(pid, None)
    return (p is not None) and (not p.is_vip)

def KLS1(solution: Solution, data: ProblemData) -> Solution:
    """
    Paper KLS1 (Property 1):
    For each route, if last two patients satisfy Property 1, swap them.
    Support both len(route)=2 (ip=depot) and >=3 (ip=previous patient).
    """
    sol = solution.copy()
    changed = False

    for r in sol.routes:
        if len(r.patients) < 2:
            continue

        j = r.patients[-1]
        i = r.patients[-2]

        if len(r.patients) == 2:
            ip = 0
            t0 = 0.0
        else:
            ip = r.patients[-3]
            t0, _ = _simulate_until(r, data, len(r.patients) - 3)

        Li = data.patient_by_id[i].due_time
        Lj = data.patient_by_id[j].due_time

        tip_i = _tt(data, ip, i)
        tip_j = _tt(data, ip, j)
        tij = _tt(data, i, j)

        zeta_i = _actual_service_time(i, r.caregiver, data)
        zeta_j = _actual_service_time(j, r.caregiver, data)

        if (Li < t0 + tip_i and
            Lj < t0 + tip_j and
            tip_j < tip_i < tij + tip_j and
            zeta_i > zeta_j):

            r.patients[-2], r.patients[-1] = r.patients[-1], r.patients[-2]
            changed = True

    if changed:
        repair_solution(sol, data)
        evaluate_solution(sol, data)
    return sol


def KLS2(solution: Solution, data: ProblemData) -> Solution:
    """
    Paper KLS2 (Property 2):
    Swap last two patients if Property 2 holds.
    Fix: use t(j,i) instead of t(i,j); allow 2-patient routes (ip=depot).
    """
    sol = solution.copy()
    changed = False

    for r in sol.routes:
        if len(r.patients) < 2:
            continue

        j = r.patients[-1]
        i = r.patients[-2]

        if len(r.patients) == 2:
            ip = 0
            t0 = 0.0
        else:
            ip = r.patients[-3]
            t0, _ = _simulate_until(r, data, len(r.patients) - 3)

        Li = data.patient_by_id[i].due_time
        Lj = data.patient_by_id[j].due_time

        tip_j = _tt(data, ip, j)
        tij = _tt(data, i, j)
        tji = _tt(data, j, i)

        zeta_j = _actual_service_time(j, r.caregiver, data)

        if (Li > t0 + tip_j + zeta_j + tji and
            Lj < t0 + tip_j and
            tip_j < _tt(data, ip, i) < tij + tip_j):

            r.patients[-2], r.patients[-1] = r.patients[-1], r.patients[-2]
            changed = True

    if changed:
        repair_solution(sol, data)
        evaluate_solution(sol, data)
    return sol


def KLS3(solution: Solution, data: ProblemData) -> Solution:
    """
    Paper KLS3 (Property 3):
    Swap last two patients if Property 3 holds.
    Fix: use t(j,i) instead of t(i,j); allow 2-patient routes (ip=depot).
    """
    sol = solution.copy()
    changed = False

    for r in sol.routes:
        if len(r.patients) < 2:
            continue

        j = r.patients[-1]
        i = r.patients[-2]

        if len(r.patients) == 2:
            ip = 0
            t0 = 0.0
        else:
            ip = r.patients[-3]
            t0, _ = _simulate_until(r, data, len(r.patients) - 3)

        Li = data.patient_by_id[i].due_time
        Lj = data.patient_by_id[j].due_time

        tip_i = _tt(data, ip, i)
        tip_j = _tt(data, ip, j)
        tij = _tt(data, i, j)
        tji = _tt(data, j, i)

        zeta_i = _actual_service_time(i, r.caregiver, data)
        zeta_j = _actual_service_time(j, r.caregiver, data)

        if (Li > t0 + tip_j + zeta_j + tji and
            (t0 + tip_j) < Lj < (t0 + tip_i + zeta_i + tij) and
            tip_j < tip_i < tij + tip_j):

            r.patients[-2], r.patients[-1] = r.patients[-1], r.patients[-2]
            changed = True

    if changed:
        repair_solution(sol, data)
        evaluate_solution(sol, data)
    return sol


def KLS4(solution: Solution, data: ProblemData) -> Solution:
    """
    Paper KLS4 (Property 4):
    Swap a served ordinary (I2) with an outsourced ordinary (I2)
    if Property 4 holds: t(prev,i)+t(i,next) > t(prev,j)+t(j,next) and r_i < r_j.
    """
    sol = solution.copy()
    if not sol.outsourced_patients:
        return sol

    outs = [pid for pid in sol.outsourced_patients if (pid in data.I2 and pid not in data.I1 and _is_ordinary(pid, data))]
    if not outs:
        return sol

    j = random.choice(outs)
    pj = data.patient_by_id[j]

    served_positions = []
    for r_idx, r in enumerate(sol.routes):
        for pos in range(len(r.patients)):
            pid = r.patients[pos]
            if pid in data.patient_by_id and _is_ordinary(pid, data) and (pid in data.I2 and pid not in data.I1):
                served_positions.append((r_idx, pos, pid))

    if not served_positions:
        return sol

    r_idx, pos, i = random.choice(served_positions)
    r = sol.routes[r_idx]
    pi = data.patient_by_id[i]

    prev_node = 0 if pos == 0 else r.patients[pos - 1]
    next_node = 0 if pos == len(r.patients) - 1 else r.patients[pos + 1]

    if not (pi.skill_required < pj.skill_required):
        return sol

    lhs = _tt(data, prev_node, i) + _tt(data, i, next_node)
    rhs = _tt(data, prev_node, j) + _tt(data, j, next_node)
    if not (lhs > rhs):
        return sol

    if not caregiver_can_serve(r.caregiver, pj, data):
        return sol

    r.patients[pos] = j
    sol.outsourced_patients.remove(j)
    sol.outsourced_patients.append(i)

    repair_solution(sol, data)
    evaluate_solution(sol, data)
    return sol

def execute_one_KLS(sol: Solution, data: ProblemData) -> Solution:
    kls_ops = [KLS1, KLS2, KLS3, KLS4]
    op = random.choice(kls_ops)
    return op(sol, data)

def hypervolume_2d_min(front: List[Solution], ref: Tuple[float, float]) -> float:
    if not front:
        return 0.0

    pts = [(float(s.objectives[0]), float(s.objectives[1])) for s in front]
    pts.sort(key=lambda x: x[0])

    hv = 0.0
    best_y = float(ref[1])

    for x, y in pts:
        if x >= ref[0]:
            continue
        if y >= best_y:
            continue

        width = ref[0] - x
        height = best_y - y
        if width > 0 and height > 0:
            hv += width * height
        best_y = y

    return hv

def get_hv_reference(solutions: List[Solution], margin_ratio: float = 0.05, margin_abs: float = 1.0) -> Tuple[float, float]:
    if not solutions:
        return (1.0, 1.0)

    max0 = max(float(s.objectives[0]) for s in solutions)
    max1 = max(float(s.objectives[1]) for s in solutions)

    ref0 = max0 + abs(max0) * margin_ratio + margin_abs
    ref1 = max1 + abs(max1) * margin_ratio + margin_abs
    return (ref0, ref1)


# ===================== 2) Evaluation ===================== #
def evaluate_solution(solution: Solution, data: ProblemData):
    operating_cost = 0.0
    penalty_cost = 0.0          # HARD constraints only
    tw_penalty_cost = 0.0       # SOFT time-window penalty only
    total_satisfaction = 0.0

    PEN_HARD = 1e9
    PEN_MED  = 1e6

    # ===== SOFT TW penalty coefficients (tune here) =====
    # đơn vị: cost per minute late (nếu time của bạn là phút)
    TW_COEF_VIP = 2000.0
    TW_COEF_ORD = 1000.0

    repair_solution(solution, data)

    used_caregivers = set()
    caregiver_route_count = {}
    served_patients = set()

    for route in solution.routes:
        cg = route.caregiver
        caregiver_route_count[cg.id] = caregiver_route_count.get(cg.id, 0) + 1

        # fixed cost once
        if route.patients and (cg.id not in used_caregivers):
            operating_cost += cg.fixed_cost
            used_caregivers.add(cg.id)

        # workload hard
        if len(route.patients) > data.q_workload:
            penalty_cost += PEN_HARD

        current_time = 0.0
        last_node = 0

        for pid in route.patients:
            if pid not in data.patient_by_id:
                penalty_cost += PEN_HARD
                continue

            # duplicate served hard
            if pid in served_patients:
                penalty_cost += PEN_HARD
                continue
            served_patients.add(pid)

            patient = data.patient_by_id[pid]
            r_i = patient.skill_required
            s_k = cg.skill_grade
            E = data.max_skill_dev

            # skill hard
            if s_k < r_i:
                penalty_cost += PEN_HARD
                continue

            diff = s_k - r_i
            if diff < 0 or diff > E:
                penalty_cost += PEN_HARD
                continue

            # travel time
            if isinstance(data.travel_time, dict):
                travel = float(data.travel_time.get(last_node, {}).get(pid, 0.0))
            else:
                travel = float(data.travel_time[last_node][pid])

            current_time += travel

            # wait until early time
            if current_time < patient.early_time:
                current_time = patient.early_time

            a_i = float(data.service_time.get(pid, 0.0))

            uik = (r_i / s_k) if s_k > 0 else 1.0
            vik = ((s_k / r_i) ** 2) if r_i > 0 else 1.0

            # operating costs
            operating_cost += data.travel_cost_unit * travel
            operating_cost += uik * a_i * vik * data.service_cost_unit

            # ===================== SOFT TIME WINDOW =====================
            # nếu đến sau due_time => vẫn cho serve, nhưng bị phạt trễ (soft)
            tardiness = max(0.0, current_time - patient.due_time)
            if tardiness > 0:
                tw_penalty_cost += tardiness * (TW_COEF_VIP if patient.is_vip else TW_COEF_ORD)
            # ============================================================

            # satisfaction
            pik = float(data.familiarity.get((pid, cg.id), 0.0))
            pik = min(1.0, max(0.0, pik))
            total_satisfaction += pik + (diff / E if E > 0 else 0.0)

            # service
            current_time += uik * a_i
            last_node = pid

        # return to depot
        if route.patients:
            if isinstance(data.travel_time, dict):
                back = float(data.travel_time.get(last_node, {}).get(0, 0.0))
            else:
                back = float(data.travel_time[last_node][0])

            operating_cost += data.travel_cost_unit * back
            current_time += back

    # each caregiver only one route (hard)
    for cid, cnt in caregiver_route_count.items():
        if cnt > 1:
            penalty_cost += PEN_HARD * (cnt - 1)

    # center capacity (hard)
    if len(served_patients) > data.g_center:
        penalty_cost += PEN_HARD * (len(served_patients) - data.g_center)

    # outsourcing (repair_solution đã auto-fill missing I2)
    for pid in solution.outsourced_patients:
        if pid in data.I1 or pid not in data.I2:
            penalty_cost += PEN_HARD
            continue
        operating_cost += float(data.outsourcing_cost.get(pid, 0.0))

    # I1 must be served internally (hard)
    missing_I1 = [i for i in data.I1 if i not in served_patients]
    if missing_I1:
        penalty_cost += PEN_HARD * len(missing_I1)

    # giữ block bạn đã thêm (thường không kích hoạt vì repair_solution đã lo)
    missing_I2 = [i for i in data.I2 if (i not in served_patients and i not in solution.outsourced_patients)]
    if missing_I2:
        for pid in missing_I2:
            operating_cost += float(data.outsourcing_cost.get(pid, 0.0))
        solution.outsourced_patients.extend(missing_I2)
        solution.outsourced_patients = list(dict.fromkeys(solution.outsourced_patients))

    # ===== save fields =====
    solution.operating_cost = operating_cost
    solution.penalty_cost = penalty_cost              # HARD only
    solution.total_satisfaction = total_satisfaction

    # nếu class Solution chưa có field này thì vẫn set được
    solution.tw_penalty_cost = tw_penalty_cost        # SOFT only

    # ===== objectives for search =====
    # obj1: search_cost = operating + soft_TW + hard_penalty
    # obj2: -satisfaction
    solution.objectives = [operating_cost + tw_penalty_cost + penalty_cost, -total_satisfaction]



# ===================== 3) Initialization ===================== #
def create_routes_one_per_caregiver(solution: Solution, patients: List[Patient], data: ProblemData):
    """
    Greedy assignment that NEVER creates >1 route per caregiver.
    """
    solution.routes = []
    solution.outsourced_patients = []

    unused_caregivers = sorted(data.caregivers, key=lambda c: c.skill_grade)

    for p in patients:
        assigned = False

        # try fit into existing route
        for r in solution.routes:
            if len(r.patients) >= data.q_workload:
                continue
            if caregiver_can_serve(r.caregiver, p, data):
                r.patients.append(p.id)
                assigned = True
                break

        if assigned:
            continue

        # open a new route with an unused caregiver
        for cg in list(unused_caregivers):
            if caregiver_can_serve(cg, p, data):
                nr = Route(cg)
                nr.patients.append(p.id)
                solution.routes.append(nr)
                unused_caregivers.remove(cg)
                assigned = True
                break

        if assigned:
            continue

        # cannot serve -> outsource if allowed
        if (p.id in data.I2) and (p.id not in data.I1):
            solution.outsourced_patients.append(p.id)
        # else leave unassigned (I1 missing will be penalized)

    # === FIX: đảm bảo tồn tại route cho mọi caregiver (có thể trống) ===
    ensure_routes_for_all_caregivers(solution, data)


def heuristic_H1(data: ProblemData):
    sol = Solution()
    pts = sorted(data.patients, key=lambda p: p.skill_required)
    create_routes_one_per_caregiver(sol, pts, data)
    return sol

def heuristic_H2(data: ProblemData):
    sol = Solution()
    pts = sorted(data.patients, key=lambda p: p.due_time)
    create_routes_one_per_caregiver(sol, pts, data)
    return sol

def random_initial_solution(data: ProblemData):
    sol = Solution()
    pts = data.patients.copy()
    random.shuffle(pts)
    create_routes_one_per_caregiver(sol, pts, data)
    return sol


# ===================== 4) Operators ===================== #
def crossover(parent1: Solution, parent2: Solution):
    child = Solution()

    # chỉ lấy route có bệnh nhân (non-empty)
    p1_routes = [r for r in parent1.routes if getattr(r, "patients", [])]
    p2_routes = [r for r in parent2.routes if getattr(r, "patients", [])]

    if p1_routes:
        k1 = min(2, len(p1_routes))
        child.routes.extend(copy.deepcopy(random.sample(p1_routes, k=k1)))
    if p2_routes:
        k2 = min(2, len(p2_routes))
        child.routes.extend(copy.deepcopy(random.sample(p2_routes, k=k2)))

    # outsource union như bạn
    child.outsourced_patients = list(set(parent1.outsourced_patients + parent2.outsourced_patients))

    return child



# --------- ADD: drop low satisfaction served patient to outsource ---------
def psi_5_drop_low_sat(solution: Solution, data: ProblemData):
    """
    NEW mutation:
    Choose 1 served ORDINARY patient (I2) with lowest marginal satisfaction and outsource it.
    VIP (I1) is NEVER allowed to be outsourced.
    """
    candidates = []

    for r in solution.routes:
        cg = r.caregiver
        for pid in r.patients:
            if pid in data.I1:
                continue
            if pid not in data.I2:
                continue
            p = data.patient_by_id.get(pid, None)
            if p is None:
                continue
            if p.is_vip:
                continue

            r_i = p.skill_required
            s_k = cg.skill_grade
            E = data.max_skill_dev

            diff = s_k - r_i
            if diff < 0 or diff > E:
                continue

            pik = float(data.familiarity.get((pid, cg.id), 0.0))
            pik = min(1.0, max(0.0, pik))
            marg_sat = pik + (diff / E if E > 0 else 0.0)

            candidates.append((marg_sat, r, pid))

    if not candidates:
        return

    candidates.sort(key=lambda x: x[0])  # lowest first
    _, route_obj, pid_drop = candidates[0]

    if pid_drop in route_obj.patients:
        route_obj.patients.remove(pid_drop)
    if pid_drop not in solution.outsourced_patients:
        solution.outsourced_patients.append(pid_drop)


def psi_1(solution: Solution, data: ProblemData):
    for r in solution.routes:
        if len(r.patients) >= 2:
            i, j = random.sample(range(len(r.patients)), 2)
            r.patients[i], r.patients[j] = r.patients[j], r.patients[i]

def psi_2(solution: Solution, data: ProblemData):
    for r in solution.routes:
        if len(r.patients) > 1:
            i, j = random.sample(range(len(r.patients)), 2)
            p = r.patients.pop(i)
            r.patients.insert(j, p)

def psi_3(solution: Solution, data: ProblemData):
    if len(solution.routes) < 2:
        return
    r1, r2 = random.sample(solution.routes, 2)
    if r1.patients and r2.patients:
        i = random.randrange(len(r1.patients))
        j = random.randrange(len(r2.patients))
        r1.patients[i], r2.patients[j] = r2.patients[j], r1.patients[i]

def psi_4(solution: Solution, data: ProblemData):
    if not solution.outsourced_patients:
        return

    pid = random.choice(solution.outsourced_patients)
    if pid in data.I1 or pid not in data.I2:
        return

    p = data.patient_by_id.get(pid, None)
    if p is None:
        return

    for r in solution.routes:
        if not r.patients:
            continue
        if len(r.patients) >= data.q_workload:
            continue

        if caregiver_can_serve(r.caregiver, p, data):
            solution.outsourced_patients.remove(pid)
            r.patients.append(pid)
            break


def psi_6_open_new_route_split(solution: Solution, data: ProblemData):
    """
    === FIX quan trọng để dùng đủ caregiver ===
    Mở 1 caregiver CHƯA DÙNG và "split" một phần bệnh nhân từ 1 route đang có sang route mới.
    Đây là thao tác mà CPLEX làm được (quyết định dùng thêm caregiver) nhưng GA của bạn trước đây thiếu.
    Không outsource VIP. Chỉ di chuyển bệnh nhân mà caregiver mới có thể serve.
    """
    # đảm bảo có route object cho mọi caregiver
    ensure_routes_for_all_caregivers(solution, data)

    # caregiver đang được dùng (route có patients)
    used = {r.caregiver.id for r in solution.routes if r.patients}
    unused_cgs = [cg for cg in data.caregivers if cg.id not in used]
    if not unused_cgs:
        return

    # chọn caregiver mới
    new_cg = random.choice(unused_cgs)

    # chọn 1 route nguồn có >=2 bệnh nhân để split
    source_routes = [r for r in solution.routes if len(r.patients) >= 2]
    if not source_routes:
        return
    src = random.choice(source_routes)

    # tạo (hoặc lấy) route của new_cg
    tgt = None
    for r in solution.routes:
        if r.caregiver.id == new_cg.id:
            tgt = r
            break
    if tgt is None:
        tgt = Route(new_cg)
        solution.routes.append(tgt)

    # chọn các bệnh nhân có thể chuyển sang new_cg (đảm bảo skill)
    movable = []
    for pid in src.patients:
        if pid in data.I1:
            continue  # VIP không outsource, nhưng ở đây là move route nên vẫn ok; giữ cứng để tránh phá structure
        p = data.patient_by_id.get(pid, None)
        if p is None:
            continue
        if caregiver_can_serve(new_cg, p, data):
            movable.append(pid)

    if not movable:
        return

    # số lượng chuyển (ít nhất 1, tối đa capacity còn lại)
    cap_left = max(0, data.q_workload - len(tgt.patients))
    if cap_left <= 0:
        return

    move_count = random.randint(1, min(cap_left, len(movable)))

    chosen = random.sample(movable, k=move_count)

    # move
    for pid in chosen:
        if pid in src.patients:
            src.patients.remove(pid)
        if pid not in tgt.patients:
            tgt.patients.append(pid)


def mutate(solution: Solution, data: ProblemData):
    # ADD psi_6 into the list (keep your original 5)
    op = random.choice([psi_1, psi_2, psi_3, psi_4, psi_5_drop_low_sat, psi_6_open_new_route_split])
    op(solution, data)
    repair_solution(solution, data)


# ===================== 5) NSGA-II utils ===================== #
def pareto_dominates(a: Solution, b: Solution):
    better_or_equal = (a.objectives[0] <= b.objectives[0] and a.objectives[1] <= b.objectives[1])
    strictly_better = (a.objectives[0] < b.objectives[0] or a.objectives[1] < b.objectives[1])
    return better_or_equal and strictly_better

def fast_non_dominated_sort(population: List[Solution]):
    S = {}
    n = {}
    fronts = [[]]
    for p_idx, p in enumerate(population):
        S[p_idx] = []
        n[p_idx] = 0
        for q_idx, q in enumerate(population):
            if pareto_dominates(p, q):
                S[p_idx].append(q_idx)
            elif pareto_dominates(q, p):
                n[p_idx] += 1
        if n[p_idx] == 0:
            fronts[0].append(p_idx)

    i = 0
    while fronts[i]:
        next_front = []
        for p_idx in fronts[i]:
            for q_idx in S[p_idx]:
                n[q_idx] -= 1
                if n[q_idx] == 0:
                    next_front.append(q_idx)
        i += 1
        fronts.append(next_front)

    if not fronts[-1]:
        fronts.pop()
    return fronts

def crowding_distance(front, population):
    if len(front) == 0:
        return {}
    distances = {idx: 0.0 for idx in front}
    for m in [0, 1]:
        front_sorted = sorted(front, key=lambda idx: population[idx].objectives[m])
        f_min = population[front_sorted[0]].objectives[m]
        f_max = population[front_sorted[-1]].objectives[m]
        distances[front_sorted[0]] = float("inf")
        distances[front_sorted[-1]] = float("inf")
        if f_max == f_min:
            continue
        for i in range(1, len(front_sorted) - 1):
            prev_idx = front_sorted[i - 1]
            next_idx = front_sorted[i + 1]
            dist = (population[next_idx].objectives[m] - population[prev_idx].objectives[m]) / (f_max - f_min)
            distances[front_sorted[i]] += dist
    return distances

def binary_tournament(population):
    i, j = random.sample(range(len(population)), 2)
    a, b = population[i], population[j]
    if pareto_dominates(a, b):
        return a
    if pareto_dominates(b, a):
        return b
    return a if sum(a.objectives) < sum(b.objectives) else b


def dominance_framework(population, data: ProblemData, pop_size):
    offspring = []
    while len(offspring) < pop_size:
        p1 = binary_tournament(population)
        p2 = binary_tournament(population)
        child = crossover(p1, p2)

        # === FIX: đảm bảo có route cho mọi caregiver trước mutate/repair ===
        ensure_routes_for_all_caregivers(child, data)

        mutate(child, data)
        evaluate_solution(child, data)
        offspring.append(child)

    combined = population + offspring
    fronts = fast_non_dominated_sort(combined)
    new_population = []
    for front in fronts:
        if len(new_population) + len(front) <= pop_size:
            new_population.extend(combined[idx] for idx in front)
        else:
            cd = crowding_distance(front, combined)
            front_sorted = sorted(front, key=lambda idx: cd[idx], reverse=True)
            remaining = pop_size - len(new_population)
            new_population.extend(combined[idx] for idx in front_sorted[:remaining])
            break
    return new_population, len(offspring)


# ===================== 5.5) Archive ===================== #
def extract_non_dominated(solutions):
    nd = []
    for s in solutions:
        dominated = False
        for other in solutions:
            if other is s:
                continue
            if pareto_dominates(other, s):
                dominated = True
                break
        if not dominated:
            nd.append(s)
    return nd

def truncate_by_crowding(solutions, max_size):
    if len(solutions) <= max_size:
        return solutions
    temp_pop = solutions[:]
    idxs = list(range(len(temp_pop)))
    cd = crowding_distance(idxs, temp_pop)
    idxs_sorted = sorted(idxs, key=lambda i: cd[i], reverse=True)
    return [temp_pop[i] for i in idxs_sorted[:max_size]]

def evolve_archive(archive, data: ProblemData, max_size, alpha_A=0.6, beta_A=10):
    if not archive:
        return archive

    newly_generated = []

    for s in archive:
        if s.objectives is None or len(s.objectives) != 2:
            evaluate_solution(s, data)

    for idx in range(len(archive)):
        pi = archive[idx].copy()
        evaluate_solution(pi, data)

        if random.random() < alpha_A:
            i = 0
            while i < beta_A:
                pi_prime = pi.copy()

                op = random.choice([psi_1, psi_2, psi_3, psi_4, psi_5_drop_low_sat, psi_6_open_new_route_split])

                op(pi_prime, data)
                repair_solution(pi_prime, data)
                evaluate_solution(pi_prime, data)
                newly_generated.append(pi_prime.copy())

                if pareto_dominates(pi_prime, pi):
                    improved = execute_one_KLS(pi_prime, data)

                    if (pareto_dominates(improved, pi_prime) or
                        (not pareto_dominates(pi_prime, improved) and not pareto_dominates(improved, pi_prime))):
                        pi = improved.copy()
                        evaluate_solution(pi, data)
                        newly_generated.append(pi.copy())
                    else:
                        pi = pi_prime.copy()
                        evaluate_solution(pi, data)
                        newly_generated.append(pi.copy())

                i += 1

        archive[idx] = pi.copy()

    merged = archive + newly_generated

    merged = list({(round(s.objectives[0], 6), round(s.objectives[1], 6)): s for s in merged}.values())

    nd = extract_non_dominated(merged)
    nd = truncate_by_crowding(nd, max_size)
    return sorted(nd, key=lambda s: (s.objectives[0], s.objectives[1]))


# ===================== 6) Decomposition (simple) ===================== #
def generate_weight_vectors(pop_size):
    if pop_size == 1:
        return [(0.5, 0.5)]
    return [(j/(pop_size-1), 1.0 - j/(pop_size-1)) for j in range(pop_size)]

def build_neighbors(lambdas, T=3):
    pop_size = len(lambdas)
    T = min(T, pop_size)
    neighbors = []
    for i in range(pop_size):
        dists = []
        for j in range(pop_size):
            dx = lambdas[i][0] - lambdas[j][0]
            dy = lambdas[i][1] - lambdas[j][1]
            dists.append(((dx*dx + dy*dy)**0.5, j))
        dists.sort(key=lambda x: x[0])
        neighbors.append([idx for (_, idx) in dists[:T]])
    return neighbors

def tchebycheff(s: Solution, z, lam):
    return max(
        lam[0] * abs(s.objectives[0] - z[0]),
        lam[1] * abs(s.objectives[1] - z[1]),
    )

def decomposition_framework(population, data: ProblemData, pop_size, lambdas, neighbors):
    reps = population[:]
    fe_added = 0

    z0 = min(s.objectives[0] for s in reps)
    z1 = min(s.objectives[1] for s in reps)
    z = (z0, z1)

    for j in range(pop_size):
        lam_j = lambdas[j]
        neigh = neighbors[j]
        parents = [reps[idx] for idx in neigh]
        if len(parents) < 2:
            parents = reps
        p1, p2 = random.sample(parents, 2)

        child = crossover(p1, p2)

        # === FIX ===
        ensure_routes_for_all_caregivers(child, data)

        mutate(child, data)
        evaluate_solution(child, data)
        fe_added += 1

        if tchebycheff(child, z, lam_j) < tchebycheff(reps[j], z, lam_j):
            reps[j] = child

    fronts = fast_non_dominated_sort(reps)
    new_pop = []
    for front in fronts:
        if len(new_pop) + len(front) <= pop_size:
            new_pop.extend(reps[idx] for idx in front)
        else:
            cd = crowding_distance(front, reps)
            front_sorted = sorted(front, key=lambda idx: cd[idx], reverse=True)
            remaining = pop_size - len(new_pop)
            new_pop.extend(reps[idx] for idx in front_sorted[:remaining])
            break

    return new_pop, fe_added


# ===================== 7) Q-Learning ===================== #
class QLearner:
    def __init__(self):
        self.q_table = {"improve": [0.0, 0.0], "no_improve": [0.0, 0.0]}
        self.alpha = 0.1
        self.gamma = 0.9
        self.epsilon = 0.1

        self.alpha_q = self.alpha  # alias

    def choose_action(self, state):
        if random.random() < self.epsilon:
            return random.choice([0, 1])
        return int(np.argmax(self.q_table[state]))

    def update(self, state, action, reward, next_state):
        predict = self.q_table[state][action]
        target = reward + self.gamma * max(self.q_table[next_state])
        self.q_table[state][action] += self.alpha * (target - predict)


# ===================== 8) Main Loop ===================== #
def run_qmea_k(data: ProblemData,
              pop_size=50,
              T=20,
              alpha_A=0.6,
              beta_A=10,
              FE_factor=1200,
              print_every=10,
              run_tag="",
              seed: Optional[int] = None,
              hv_margin_ratio: float = 0.50,
              hv_margin_abs: float = 1e4):
    """
    MOD:
    - Lưu HV sau mỗi vòng lặp vào hv_history
    - Dùng ref point CỐ ĐỊNH để HV convergence plot có ý nghĩa (so sánh qua iteration)
    - Return thêm hv_history
    """

    # optional seed (wrapper của bạn vẫn seed bên ngoài được)
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    population = []
    FE = 0
    n = len(data.patients)
    FE_max = int(FE_factor * n)

    heuristics = [heuristic_H1, heuristic_H2, random_initial_solution]
    for i in range(pop_size):
        sol = heuristics[i % 3](data)

        # === FIX: đảm bảo route cho mọi caregiver ngay từ init ===
        ensure_routes_for_all_caregivers(sol, data)

        evaluate_solution(sol, data)
        population.append(sol)
        FE += 1

    learner = QLearner()
    archive: List[Solution] = []
    it = 0

    lambdas = generate_weight_vectors(pop_size)
    neighbors = build_neighbors(lambdas, T=T)

    # ===================== NEW: fixed ref point for HV =====================
    # dùng nd_init (hoặc toàn population) để tạo ref cố định
    nd_init = extract_non_dominated(population)
    base_for_ref = nd_init if nd_init else population
    ref_point_fixed = get_hv_reference(base_for_ref, margin_ratio=hv_margin_ratio, margin_abs=hv_margin_abs)

    # ===================== NEW: HV history =====================
    hv_history = []  # list of dict rows
    best_hv_so_far = -1e18

    t0 = time.perf_counter()

    while FE < FE_max:
        it += 1

        nd_before = extract_non_dominated(population)
        hv_before = hypervolume_2d_min(nd_before, ref_point_fixed)

        state = "improve" if hv_before > best_hv_so_far else "no_improve"
        action = learner.choose_action(state)

        if action == 0:
            population, fe_add = dominance_framework(population, data, pop_size)
            action_name = "dominance"
        else:
            population, fe_add = decomposition_framework(population, data, pop_size, lambdas, neighbors)
            action_name = "decomposition"

        FE += fe_add

        nd_after = extract_non_dominated(population)
        hv_after = hypervolume_2d_min(nd_after, ref_point_fixed)

        next_state = "improve" if hv_after > hv_before else "no_improve"
        reward = 10.0 if hv_after > hv_before else 0.0
        learner.update(state, action, reward, next_state)

        best_hv_so_far = max(best_hv_so_far, hv_after)

        # keep archive
        archive.extend(population)
        archive = list({(round(s.objectives[0], 3), round(s.objectives[1], 3)): s for s in archive}.values())
        archive = extract_non_dominated(archive)
        archive = evolve_archive(archive, data, max_size=pop_size, alpha_A=alpha_A, beta_A=beta_A)

        # best current solution snapshot (for logging)
        population = sorted(population, key=lambda s: (s.objectives[0], s.objectives[1]))
        best = population[0]

        # ===================== NEW: store HV each iteration =====================
        hv_history.append({
            "run_tag": run_tag,
            "iteration": it,
            "FE": FE,
            "FE_max": FE_max,
            "hv_current": float(hv_after),
            "hv_best_so_far": float(best_hv_so_far),
            "ref_x": float(ref_point_fixed[0]),
            "ref_y": float(ref_point_fixed[1]),
            "state": state,
            "action": action_name,
            "n_nd": int(len(nd_after)),
            "best_tw_penalty_cost": float(getattr(best, "tw_penalty_cost", 0.0)),
            "best_operating_cost": float(best.operating_cost),
            "best_satisfaction": float(best.total_satisfaction),
            "best_hard_penalty_cost": float(best.penalty_cost),
            "best_search_cost": float(best.objectives[0]),
            "best_outsourced": int(len(best.outsourced_patients)),
        })

        if it % max(1, print_every) == 0:
            print(f"Iter {it} | FE={FE}/{FE_max} | "
                  f"HV={hv_after:.6f} (best={best_hv_so_far:.6f}) | "
                  f"Cost(search)={best.objectives[0]:.3f} | "
                  f"OperatingCost={best.operating_cost:.3f} | "
                  f"Sat={best.total_satisfaction:.6f} | "
                  f"Penalty={best.penalty_cost:.3f} | Outs={len(best.outsourced_patients)}")

    t1 = time.perf_counter()
    runtime_sec = t1 - t0

    print(f"[{run_tag}] Run time (sec) = {runtime_sec:.6f}")

    # ===================== MOD: export with HV sheet =====================
    export_results_to_excel(
        archive,
        data=data,
        runtime_sec=runtime_sec,
        run_tag=run_tag,
        filename=f"{run_tag}_archive.xlsx",
        hv_history=hv_history
    )

    # ===================== MOD: return hv_history =====================
    return archive, runtime_sec, hv_history


# ===================== 9) Output ===================== #
def export_results_to_excel(
    solutions: List[Solution],
    data: Optional[ProblemData] = None,
    runtime_sec: Optional[float] = None,
    run_tag: str = "",
    filename: str = "qmea_k_results.xlsx",
    allow_fallback_infeasible: bool = True,
    hv_history: Optional[List[Dict]] = None
):
    feasible = [s for s in solutions if abs(getattr(s, "penalty_cost", 0.0)) < 1e-9]
    if (not feasible) and allow_fallback_infeasible:
        feasible = solutions

    n_patients = len(data.patients) if data is not None else None
    n_caregivers = len(data.caregivers) if data is not None else None
    instance_text = f"|I|={n_patients}, |K|={n_caregivers}" if (n_patients is not None and n_caregivers is not None) else ""

    rows = []
    for idx, s in enumerate(feasible):
        if getattr(s, "objectives", None) is None or len(s.objectives) != 2:
            if data is not None:
                evaluate_solution(s, data)

        caregivers_used = len({r.caregiver.id for r in s.routes if getattr(r, "patients", [])})

        route_map = {}
        route_text_parts = []
        for r in s.routes:
            cid = r.caregiver.id
            plist = [int(x) for x in r.patients]
            route_map[cid] = plist
            if plist:
                route_text_parts.append(f"CG{cid}: 0-" + "-".join(map(str, plist)) + "-0")

        cg1 = route_map.get(1, [])
        cg2 = route_map.get(2, [])
        cg3 = route_map.get(3, [])

        outsourced_list = [int(x) for x in s.outsourced_patients]
        outsourced_list_sorted = sorted(outsourced_list)

        # ===== COST STRUCTURE =====
        operating_cost = float(getattr(s, "operating_cost", 0.0))
        hard_penalty_cost = float(getattr(s, "penalty_cost", 0.0))
        tw_penalty_cost = float(getattr(s, "tw_penalty_cost", 0.0))
        search_cost = operating_cost + tw_penalty_cost + hard_penalty_cost
        total_satisfaction = float(getattr(s, "total_satisfaction", 0.0))

        routes_text = " | ".join(route_text_parts)
        outsourced_text = ",".join(map(str, outsourced_list_sorted))
        schedule_summary = (routes_text + " || Outsourced: " + outsourced_text) if outsourced_text else (routes_text + " || Outsourced: -")

        rows.append({
            "run_tag": run_tag,
            "instance": instance_text,
            "n_patients": n_patients,
            "n_caregivers": n_caregivers,
            "runtime_sec": runtime_sec,

            "caregivers_used": caregivers_used,
            "sol_id": idx,

            # === COST BREAKDOWN ===
            "total_cost (report)": operating_cost,             # cost thực tế (không gồm penalty)
            "tw_penalty_cost (soft TW)": tw_penalty_cost,      # phạt trễ
            "hard_penalty_cost": hard_penalty_cost,            # vi phạm cứng
            "search_cost (for GA)": search_cost,               # cost thuật toán dùng để search
            "total_satisfaction": total_satisfaction,
            "outsourced_count": len(s.outsourced_patients),

            "schedule_summary": schedule_summary,
            "outsourced_patients": outsourced_text,
            "route_cg1_patients": ",".join(map(str, cg1)),
            "route_cg2_patients": ",".join(map(str, cg2)),
            "route_cg3_patients": ",".join(map(str, cg3)),
            "routes_text": routes_text,
        })

    df_archive = pd.DataFrame(rows)

    # ========= EXPORT WITH HV HISTORY (if exists) =========
    if hv_history is not None and len(hv_history) > 0:
        df_hv = pd.DataFrame(hv_history)
        with pd.ExcelWriter(filename, engine="openpyxl") as writer:
            df_archive.to_excel(writer, sheet_name="Pareto_Archive", index=False)
            df_hv.to_excel(writer, sheet_name="HV_History", index=False)
        print(f"Saved: {filename} (Pareto_Archive + HV_History)")
    else:
        df_archive.to_excel(filename, index=False)
        print(f"Saved: {filename}")
