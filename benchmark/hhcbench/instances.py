# -*- coding: utf-8 -*-
"""
Benchmark instances for the HHCRSP with patient classification, outsourcing and
preference satisfaction.

Instance sets
  S10, S15, S20 : input data of the MIP study (data/data_cplex.xlsx); exact fronts from exact_front.py
  M40, M60, L80 : thesis instances (data/data_python1_<n>patients.xlsx); two L_i < e_i records of L80 corrected
  G100 ... G200 : generated with generate() (same spatial design as Code/Python/coordinate.py,
                  attributes resampled from the empirical distributions of M40/M60/L80)

A raw instance is a plain dict (JSON-serialisable):
  patients  : [{id, r, e, L, a, vip, fam:{k: p_ik}}]
  caregivers: [{id, s, f}]
  tt        : travel-time matrix as list of lists indexed by node id (0 = HHC centre)
  q, g, E, b, w
"""
import json
import math
import os
import re
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.normpath(os.path.join(HERE, ".."))
DATA_DIR = os.path.normpath(os.path.join(BENCH_DIR, "..", "data"))
INST_DIR = os.path.join(BENCH_DIR, "instances")

_CG3 = [2, 3, 1]
_CG6 = [2, 3, 1, 3, 1, 2]
_CG10 = _CG6 + [1, 2, 3, 1]
_CG15 = _CG10 + [3, 2, 1, 3, 1]

# n : (file, q, g, skill grades)
THESIS = {
    40: ("data_python1_40patients.xlsx", 6, 35, _CG6),
    60: ("data_python1_60patients.xlsx", 6, 55, _CG10),
    80: ("data_python1_80patients.xlsx", 8, 75, _CG15),
}
# ranges from Code/Cplex/*/*.dat : (sheet, last travel col, e, L, first p col, r, a, n_vip, q, g)
CPLEX = {
    10: (1, "L", "O", "P", "Q", "T", "U", 2, 4, 10),
    15: (2, "Q", "T", "U", "V", "Y", "Z", 4, 5, 15),
    20: (3, "V", "Y", "Z", "AA", "AD", "AE", 6, 8, 20),
}

GENERATED = {  # name: (n, seed)
    "G100": (100, 101),
    "G150": (150, 151),
    "G200": (200, 201),
}

# tuning instances: used only to set design choices / parameters, never in the reported comparison
TUNING = {
    "T60": (60, 61),
    "T120": (120, 121),
}

ALL_INSTANCES = ["S10", "S15", "S20", "M40", "M60", "L80"] + list(GENERATED)


# ----------------------------------------------------------------------------- readers
def _col(c):
    n = 0
    for ch in c:
        n = n * 26 + ord(ch) - 64
    return n


def _read_strict_sheet(path, idx):
    """Reader for 'strict OOXML' workbooks (openpyxl cannot open data_cplex.xlsx)."""
    z = zipfile.ZipFile(path)
    ss = []
    if "xl/sharedStrings.xml" in z.namelist():
        x = z.read("xl/sharedStrings.xml").decode("utf8")
        ss = ["".join(re.findall(r"<t[^>]*>([^<]*)</t>", si)) for si in re.findall(r"<si>(.*?)</si>", x, flags=re.S)]
    x = z.read(f"xl/worksheets/sheet{idx}.xml").decode("utf8")
    cells = {}
    for m in re.finditer(r'<c r="([A-Z]+)(\d+)"([^>]*?)(?:/>|>(.*?)</c>)', x, flags=re.S):
        c, r, attr, body = m.groups()
        v = re.search(r"<v>([^<]*)</v>", body or "")
        if v:
            v = v.group(1)
            cells[(int(r), _col(c))] = ss[int(v)] if 't="s"' in attr else float(v)
    return cells


def _caregivers(grades):
    return [dict(id=k, s=int(s), f=2.0 * s) for k, s in enumerate(grades, start=1)]


def load_cplex(n):
    sheet, tlast, ce, cL, cp, cr, ca, nvip, q, g = CPLEX[n]
    c = _read_strict_sheet(os.path.join(DATA_DIR, "data_cplex.xlsx"), sheet)
    tt = [[float(c[(3 + i, 2 + j)]) for j in range(n + 1)] for i in range(n + 1)]
    pts = []
    for i in range(1, n + 1):
        row = 2 + i
        fam = {str(k): float(c.get((row, _col(cp) + k - 1), 0.0)) for k in range(1, 4)}
        pts.append(dict(id=i, r=int(c[(row, _col(cr))]), e=float(c[(row, _col(ce))]), L=float(c[(row, _col(cL))]),
                        a=float(c[(row, _col(ca))]), vip=i <= nvip, fam=fam))
    return dict(name=f"S{n}", patients=pts, caregivers=_caregivers(_CG3), tt=tt, q=q, g=g, E=2.0, b=0.5, w=1.0,
                source="data_cplex.xlsx")


def load_thesis(n, fix=True):
    """fix=True repairs records with L_i < e_i (two patients of L80) by setting L_i = e_i + W, where W is the
    median window width of the remaining patients of the instance, rounded up to whole minutes."""
    import pandas as pd
    fname, q, g, grades = THESIS[n]
    path = os.path.join(DATA_DIR, fname)
    df = pd.read_excel(path, sheet_name="Sheet_patient")
    df = df.dropna(subset=["Patients", "Skill grade requirements", "l_i", "e_i", "a_i", "VIP/Ordinary"])
    pts = []
    for _, row in df.iterrows():
        fam = {}
        for k in range(1, len(grades) + 1):
            col = f"Caregiver {k}"
            fam[str(k)] = float(row[col]) if col in df.columns and not pd.isna(row[col]) else 0.0
        pts.append(dict(id=int(float(row["Patients"])), r=int(float(row["Skill grade requirements"])),
                        e=float(row["e_i"]), L=float(row["l_i"]), a=float(row["a_i"]),
                        vip=str(row["VIP/Ordinary"]).strip().upper() == "VIP", fam=fam))
    pts.sort(key=lambda p: p["id"])
    fixed = []
    if fix:
        widths = sorted(p["L"] - p["e"] for p in pts if p["L"] >= p["e"])
        W = float(math.ceil(float(np.median(widths))))
        for p in pts:
            if p["L"] < p["e"]:
                fixed.append(dict(id=p["id"], e=p["e"], L_old=p["L"], L_new=p["e"] + W))
                p["L"] = p["e"] + W
    ids = [p["id"] for p in pts]
    assert ids == list(range(1, n + 1)), "patient ids must be 1..n"
    dt = pd.read_excel(path, sheet_name="Sheet_travel_time", header=0, index_col=0)
    dt.index = dt.index.map(lambda x: int(float(x)))
    dt.columns = dt.columns.map(lambda x: int(float(x)))
    dt = dt.reindex(index=range(n + 1), columns=range(n + 1))
    tt = dt.to_numpy(dtype=float).tolist()
    name = {40: "M40", 60: "M60", 80: "L80"}[n]
    return dict(name=name, patients=pts, caregivers=_caregivers(grades), tt=tt, q=q, g=g, E=2.0, b=0.5, w=1.0,
                source=fname, corrections=fixed)


# ----------------------------------------------------------------------------- generator
_DISTRICTS = [  # (latitude, longitude, weight) as in Code/Python/coordinate.py (Ho Chi Minh City)
    (10.77556, 106.69694, 50), (10.78161, 106.68450, 15), (10.77455, 106.66803, 10),
    (10.80899, 106.71461, 15), (10.84077, 106.67100, 10),
]


def generate(n, seed, pool=None):
    """Generate an instance with n patients.

    Locations: patients scattered (+-0.02 deg) around five Ho Chi Minh City district centres with
    weights 50/15/10/15/10, centre in District 1; coordinates scaled so that the largest pairwise
    distance is 10 and t_ij = 5 d_ij (Code/Python/distance_time.py).  Patient attributes
    (release time e_i, window width L_i - e_i, service time a_i, skill requirement r_i) are
    resampled from the pooled empirical distributions of M40/M60/L80; p_ik ~ Bernoulli(1/3);
    25 % VIP patients; |K| = round(n / 5.3) caregivers with the thesis skill-grade pattern;
    q = 8; g = n - round(0.06 n).
    """
    rng = np.random.default_rng(seed)
    if pool is None:
        pool = _empirical_pool()
    w = np.array([d[2] for d in _DISTRICTS], dtype=float)
    w /= w.sum()
    lat0, lon0 = _DISTRICTS[0][:2]
    pts = [(0.0, 0.0)]
    for _ in range(n):
        d = rng.choice(len(_DISTRICTS), p=w)
        lat = _DISTRICTS[d][0] + rng.uniform(-0.02, 0.02)
        lon = _DISTRICTS[d][1] + rng.uniform(-0.02, 0.02)
        pts.append((lat - lat0, lon - lon0))
    X = np.array(pts)
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    D *= 10.0 / D.max()
    tt = np.round(5.0 * D, 4).tolist()
    K = max(3, int(round(n / 5.3)))
    grades = [_CG15[k % len(_CG15)] for k in range(K)]
    nvip = int(round(0.25 * n))
    patients = []
    for i in range(1, n + 1):
        e = float(rng.choice(pool["e"]))
        width = float(rng.choice(pool["width"]))
        patients.append(dict(id=i, r=int(rng.choice(pool["r"])), e=e, L=e + width, a=float(rng.choice(pool["a"])),
                             vip=i <= nvip, fam={str(k): float(rng.random() < 1 / 3) for k in range(1, K + 1)}))
    return dict(name=f"G{n}", patients=patients, caregivers=_caregivers(grades), tt=tt, q=8,
                g=n - int(round(0.06 * n)), E=2.0, b=0.5, w=1.0, source=f"generate(n={n}, seed={seed})")


def _empirical_pool():
    e, width, a, r = [], [], [], []
    for n in THESIS:
        for p in load_thesis(n, fix=False)["patients"]:
            if p["L"] < p["e"]:
                continue  # two records of L80 have L_i < e_i (data errors); not resampled
            e.append(p["e"]); width.append(p["L"] - p["e"]); a.append(p["a"]); r.append(p["r"])
    return dict(e=np.array(e), width=np.array(width), a=np.array(a), r=np.array(r))


# ----------------------------------------------------------------------------- cache
def get(name):
    """Return the raw instance (from instances/<name>.json, created on first use)."""
    path = os.path.join(INST_DIR, f"{name}.json")
    if os.path.exists(path):
        with open(path, encoding="utf8") as fh:
            return json.load(fh)
    if name.endswith("-E1"):  # same instance with the binding skill bound E = 1 (review remark 7)
        raw = dict(get(name[:-3]))
        raw.update(name=name, E=1.0, source=raw["source"] + "; E = 1")
    elif name.startswith("S"):
        raw = load_cplex(int(name[1:]))
    elif name in ("M40", "M60", "L80"):
        raw = load_thesis(int(name[1:]))
    elif name in GENERATED or name in TUNING:
        raw = generate(*(GENERATED.get(name) or TUNING[name]))
        raw["name"] = name
    else:
        raise KeyError(name)
    os.makedirs(INST_DIR, exist_ok=True)
    with open(path, "w", encoding="utf8") as fh:
        json.dump(raw, fh)
    return raw


def describe(raw):
    P = raw["patients"]
    return dict(name=raw["name"], n=len(P), K=len(raw["caregivers"]), vip=sum(p["vip"] for p in P),
                q=raw["q"], g=raw["g"], source=raw["source"],
                infeasible_windows=sum(p["L"] < p["e"] for p in P))


# ----------------------------------------------------------------------------- validator
def validate(raw, routes):
    """Independent check of a schedule against the MIP (final.mod).
    routes: {caregiver id: [patient ids in visiting order]}; unserved ordinary patients are outsourced."""
    P = {p["id"]: p for p in raw["patients"]}
    C = {c["id"]: c for c in raw["caregivers"]}
    tt, E = raw["tt"], raw["E"]
    viol, served = [], []
    cost, sat = 0.0, 0.0
    for k, seq in routes.items():
        if not seq:
            continue
        s = C[k]["s"]
        cost += C[k]["f"]
        if len(seq) > raw["q"]:
            viol.append(f"workload CG{k}")
        t, last = 0.0, 0
        for i in seq:
            p = P[i]
            served.append(i)
            t += tt[last][i]
            cost += raw["w"] * tt[last][i]
            t = max(t, p["e"])
            if t > p["L"] + 1e-6:
                viol.append(f"late {i}")
            if not (0 <= s - p["r"] <= E):
                viol.append(f"skill {i}")
            cost += (p["r"] / s) * p["a"] * (s / p["r"]) ** 2 * raw["b"]
            sat += p["fam"].get(str(k), 0.0) + (s - p["r"]) / E
            t += (p["r"] / s) * p["a"]
            last = i
        cost += raw["w"] * tt[last][0]
    if len(served) != len(set(served)):
        viol.append("duplicate")
    if len(served) > raw["g"]:
        viol.append("capacity")
    for i, p in P.items():
        if i not in served:
            if p["vip"]:
                viol.append(f"VIP {i} unserved")
            else:
                cost += 50.0 * p["r"]
    return dict(feasible=not viol, cost=cost, sat=sat, violations=viol)
