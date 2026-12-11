# -*- coding: utf-8 -*-
"""
Real-data case study: Polnik, Riccardi and Akartunali, "Dataset of Home Care Scheduling and Routing Problems with
Synchronized Visits", University of Strathclyde, 2018, DOI 10.15129/2d4885e1-bc24-414b-83ce-a846fb5c9689,
Open Data Commons Attribution License (ODC-BY), released by Glasgow City Council.  Anonymised visits of a home care
provider in one district of a major UK city, 1-14 October 2017: visits.csv (VisitId, UserId, Date, Time = preferred
start, Duration in seconds, CarerCount), carers.csv (CarerId, Date, Begin, End availability slots) and
distance.csv (symmetric travel-time matrix in seconds indexed by UserId).

Mapping to the multi-day model (stated in the paper)
  * horizon: week 1, Monday 2 to Sunday 8 October 2017 (7 days)
  * patients: the n service users with the shortest travel time to the district's medoid location, which serves as
    HHC centre (the data contain no depot); all their visits of the week
  * visits requiring two carers (synchronised visits) are not part of the model and are removed; users who needed
    such visits in the two weeks are given the highest skill requirement r_i = 3, the others r_i in {1, 2}
    (probability 1/2 each)
  * time window = preferred start +- 60 minutes (the README does not state the width); service time = Duration
  * caregivers: the K = round(n * 58 / 236) carers with the most available hours in the week (58 carers per day
    serve the 236 users of the district on average); shift of a day = [earliest begin, latest end] of the carer's
    slots that day (breaks between split shifts are not modelled); grades cycle through 1, 2, 3 starting with 3
  * synthesised (not in the data): VIP status (25 % of users, random), initial familiarity p0 = 0 (familiarity is
    learned within the week only), q = 12 visits per caregiver and day, g = n - round(0.06 n), theta = 50
"""
import math
import os
import random

from . import instances as I

GLA_DIR = os.path.join(I.DATA_DIR, "glasgow")
FILES = ("visits.csv", "carers.csv", "distance.csv")
GLA_INSTANCES = {"GLA-20": (20, 2001), "GLA-40": (40, 4001)}
WEEK = ["2017-10-02", "2017-10-03", "2017-10-04", "2017-10-05", "2017-10-06", "2017-10-07", "2017-10-08"]
WINDOW_HALF = 60.0


def _minutes(hhmmss):
    h, m, s = (int(x) for x in str(hhmmss).split(":"))
    return h * 60 + m + s / 60.0


def build(name):
    import pandas as pd
    missing = [f for f in FILES if not os.path.exists(os.path.join(GLA_DIR, f))]
    if missing:
        raise FileNotFoundError(
            f"Glasgow data not found ({', '.join(missing)} missing in {GLA_DIR}). Download visits.csv, carers.csv, "
            "distance.csv and README.pdf from https://doi.org/10.15129/2d4885e1-bc24-414b-83ce-a846fb5c9689")
    n, seed = GLA_INSTANCES[name]
    rng = random.Random(seed)
    vis = pd.read_csv(os.path.join(GLA_DIR, "visits.csv"))
    car = pd.read_csv(os.path.join(GLA_DIR, "carers.csv"))
    dist = pd.read_csv(os.path.join(GLA_DIR, "distance.csv"))
    dist = dist.drop(columns=[c for c in dist.columns if c.startswith("Unnamed")]).set_index("UserId")
    dist.columns = [int(c) for c in dist.columns]
    dist.index = [int(i) for i in dist.index]
    users_all = sorted(set(vis.UserId))
    assert set(users_all) <= set(dist.index), "users without travel times"
    M = dist.loc[users_all, users_all] / 60.0
    medoid = int(M.sum(axis=1).idxmin())
    double_users = set(vis[vis.CarerCount > 1].UserId)
    week = vis[vis.Date.isin(WEEK) & (vis.CarerCount == 1)]
    cand = [u for u in M.loc[medoid].sort_values().index if u in set(week.UserId)]
    users = cand[:n]
    # caregivers: most available hours in the week
    car = car[car.Date.isin(WEEK)].copy()
    car["b"] = car.Begin.str[11:].map(_minutes)
    car["e"] = car.End.str[11:].map(_minutes)
    car["h"] = car.e - car.b
    K = max(3, int(round(n * 58 / 236)))
    top = car.groupby("CarerId").h.sum().sort_values(ascending=False).index[:K].tolist()
    grades = [3, 1, 2]
    caregivers = []
    for k, cid in enumerate(top, start=1):
        shifts = []
        for day in WEEK:
            sl = car[(car.CarerId == cid) & (car.Date == day)]
            shifts.append([float(sl.b.min()), float(sl.e.max())] if len(sl) else None)
        s = grades[(k - 1) % 3]
        caregivers.append(dict(id=k, s=s, f=2.0 * s, shift=shifts, source_carer=int(cid)))
    # patients and visits (node i = i-th selected user; node 0 = medoid)
    nodes = [medoid] + users
    tt = [[round(float(M.loc[a, b]), 3) for b in nodes] for a in nodes]
    patients, visits = [], []
    n_vip = int(round(0.25 * n))
    vip_users = set(rng.sample(users, n_vip))
    vid = 0
    for i, u in enumerate(users, start=1):
        r = 3 if u in double_users else rng.choice([1, 2])
        patients.append(dict(id=i, r=r, vip=u in vip_users, fam0={}, source_user=int(u)))
        for _, row in week[week.UserId == u].sort_values(["Date", "Time"]).iterrows():
            pref = _minutes(row.Time)
            vid += 1
            visits.append(dict(id=vid, patient=i, day=WEEK.index(row.Date), e=max(0.0, pref - WINDOW_HALF),
                               L=pref + WINDOW_HALF, a=round(row.Duration / 60.0, 2), source_visit=int(row.VisitId)))
    return dict(name=name, days=len(WEEK), patients=patients, visits=visits, caregivers=caregivers, tt=tt, q=12,
                g=n - int(round(0.06 * n)), E=2.0, b=0.5, w=1.0, theta=50.0,
                source=f"Polnik et al. (2018) Glasgow data, week 2-8 Oct 2017, {n} users nearest the medoid",
                removed_double_handed=int(((vis.Date.isin(WEEK)) & (vis.CarerCount > 1) &
                                           (vis.UserId.isin(users))).sum()))
