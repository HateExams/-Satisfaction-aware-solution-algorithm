# -*- coding: utf-8 -*-
"""
Multi-day instances (HHCRSP with patient classification, outsourcing and endogenous familiarity).

Raw multi-day instance (JSON-serialisable dict):
  days       : number of days |D|
  patients   : [{id, r, vip, fam0: {caregiver id: 0/1}}]      fam0 = familiarity before the horizon
  visits     : [{id, patient, day, e, L, a}]                   day in 0..|D|-1, one location per patient
  caregivers : [{id, s, f, shift: [[alpha_d, beta_d] or null for every day]}]   null = not working that day
  tt         : travel times between locations, node 0 = HHC centre, node i = home of patient i
  q (visits per caregiver and day), g (patients in the caseload), E, b, w, theta (l_v = theta * r_i per visit)

Instance families
  D-S8 ... D-G100 : built from the single-day instances by give each patient a weekly visit pattern
  GLA-*           : real visits / availability / travel times (Polnik et al. Glasgow data), see glasgow.py
"""
import json
import os
import random

import numpy as np

from . import instances as I

INST_DIR = I.INST_DIR

# name: (single-day base instance, number of patients kept (None = all), days, seed)
MD_BASE = {
    "D-S8": ("S10", 8, 3, 11),
    "D-S10": ("S10", None, 3, 12),
    "D-M40": ("M40", None, 5, 41),
    "D-M60": ("M60", None, 5, 61),
    "D-L80": ("L80", None, 5, 81),
    "D-G100": ("G100", None, 5, 101),
}
MD_TUNING = {"D-T60": ("T60", None, 5, 601)}
MD_INSTANCES = ["D-S8", "D-S10", "D-M40", "D-M60", "D-L80", "D-G100"]
REAL_INSTANCES = ["GLA-20", "GLA-40"]  # Polnik et al. (2018) Glasgow data, see glasgow.py


def from_single_day(base, n_keep, days, seed):
    """Weekly visit patterns on top of a single-day instance.
    VIP patients are visited on 3-5 days, ordinary patients on 1-5 days (uniform), on randomly chosen days.
    The daily window keeps its width and is shifted by U[-30, 30] minutes (clipped at 0); service time,
    skill requirement, VIP status and initial familiarity p_ik are those of the base instance.
    Caregivers work every day without a shift limit; q and g are those of the base instance."""
    raw = I.get(base)
    rng = random.Random(seed)
    P = sorted(raw["patients"], key=lambda p: p["id"])
    if n_keep is not None:
        P = P[:n_keep]
    ids = [p["id"] for p in P]
    # renumber patients 1..n (travel matrix rows/cols follow)
    pos = {pid: k + 1 for k, pid in enumerate(ids)}
    tt = [[raw["tt"][a][b] for b in [0] + ids] for a in [0] + ids]
    patients, visits = [], []
    vid = 0
    for p in P:
        i = pos[p["id"]]
        patients.append(dict(id=i, r=p["r"], vip=p["vip"], fam0=p["fam"]))
        freq = rng.randint(3, 5) if p["vip"] else rng.randint(1, 5)
        freq = min(freq, days)
        width = p["L"] - p["e"]
        for d in sorted(rng.sample(range(days), freq)):
            shift = rng.uniform(-30, 30)
            e = max(0.0, round(p["e"] + shift, 1))
            vid += 1
            visits.append(dict(id=vid, patient=i, day=d, e=e, L=round(e + width, 1), a=p["a"]))
    cgs = [dict(id=c["id"], s=c["s"], f=c["f"], shift=[[0.0, None] for _ in range(days)]) for c in raw["caregivers"]]
    g = raw["g"] if n_keep is None else min(raw["g"], n_keep)
    return dict(name=None, days=days, patients=patients, visits=visits, caregivers=cgs, tt=tt, q=raw["q"], g=g,
                E=raw["E"], b=raw["b"], w=raw["w"], theta=50.0,
                source=f"{base} + weekly patterns (seed {seed})")


def get(name):
    path = os.path.join(INST_DIR, f"{name}.json")
    if os.path.exists(path):
        with open(path, encoding="utf8") as fh:
            return json.load(fh)
    if name.endswith("-E1"):  # same instance with the binding skill bound E = 1 (review remark 7)
        raw = dict(get(name[:-3]))
        raw.update(E=1.0, source=raw["source"] + "; E = 1")
    elif name in MD_BASE or name in MD_TUNING:
        raw = from_single_day(*(MD_BASE.get(name) or MD_TUNING[name]))
    elif name.startswith("GLA"):
        from . import glasgow
        raw = glasgow.build(name)
    else:
        raise KeyError(name)
    raw["name"] = name
    os.makedirs(INST_DIR, exist_ok=True)
    with open(path, "w", encoding="utf8") as fh:
        json.dump(raw, fh)
    return raw


def is_md(name):
    return name.startswith("D-") or name.startswith("GLA")


def describe(raw):
    P = raw["patients"]
    return dict(name=raw["name"], days=raw["days"], patients=len(P), visits=len(raw["visits"]),
                vip=sum(p["vip"] for p in P), K=len(raw["caregivers"]), q=raw["q"], g=raw["g"],
                source=raw["source"])


def validate(raw, plan):
    """Independent check of a multi-day plan.  plan: {day: {caregiver id: [visit ids in order]}}.
    Patients without served visits are outsourced (ordinary) or violate the VIP rule."""
    V = {v["id"]: v for v in raw["visits"]}
    P = {p["id"]: p for p in raw["patients"]}
    Cg = {c["id"]: c for c in raw["caregivers"]}
    tt, E, w, b = raw["tt"], raw["E"], raw["w"], raw["b"]
    viol, served = [], {}
    cost = sat = 0.0
    seen = {i: {int(k) for k, v in P[i]["fam0"].items() if v >= 1} for i in P}
    for d in range(raw["days"]):
        today = []
        for k, seq in plan.get(d, {}).items():
            if not seq:
                continue
            c = Cg[k]
            sh = c["shift"][d]
            if sh is None:
                viol.append(f"CG{k} not working on day {d}")
                continue
            cost += c["f"]
            if len(seq) > raw["q"]:
                viol.append(f"workload CG{k} day {d}")
            t, last = sh[0], 0
            for v in seq:
                vis = V[v]
                if vis["day"] != d:
                    viol.append(f"visit {v} on wrong day")
                i = vis["patient"]
                p = P[i]
                served[v] = served.get(v, 0) + 1
                t += tt[last][i]
                cost += w * tt[last][i]
                t = max(t, vis["e"])
                if t > vis["L"] + 1e-6:
                    viol.append(f"late visit {v}")
                if not (0 <= c["s"] - p["r"] <= E):
                    viol.append(f"skill visit {v}")
                cost += (c["s"] / p["r"]) * vis["a"] * b
                sat += (c["s"] - p["r"]) / E + (1.0 if k in seen[i] else 0.0)
                today.append((i, k))
                t += (p["r"] / c["s"]) * vis["a"]
                last = i
            ret = t + tt[last][0]
            cost += w * tt[last][0]
            if sh[1] is not None and ret > sh[1] + 1e-6:
                viol.append(f"shift overrun CG{k} day {d}")
        for i, k in today:
            seen[i].add(k)
    if any(c > 1 for c in served.values()):
        viol.append("duplicate visit")
    kept = 0
    for i, p in P.items():
        vs = [v["id"] for v in raw["visits"] if v["patient"] == i]
        n_srv = sum(1 for v in vs if v in served)
        if n_srv == len(vs):
            kept += 1
        elif n_srv == 0:
            if p["vip"]:
                viol.append(f"VIP {i} not served")
            else:
                cost += raw["theta"] * p["r"] * len(vs)
        else:
            viol.append(f"patient {i} partially served")
    if kept > raw["g"]:
        viol.append("capacity")
    return dict(feasible=not viol, cost=cost, sat=sat, violations=viol)
