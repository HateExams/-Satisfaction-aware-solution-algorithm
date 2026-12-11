# -*- coding: utf-8 -*-
"""
Shared instance loader + CPLEX-model validator for the HHCRSP thesis.

- load_instance(n): builds the same ProblemData the original run_*.py scripts build,
  but reads from ../../Data relative to this file (no hard-coded C:\\Users\\LINH paths).
- validate(...): checks a schedule against the HARD constraints of final.mod
  (time window c_ik <= L_i, skill, workload q, capacity g, VIP served) and
  recomputes the cost/satisfaction exactly as CPLEX does.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.normpath(os.path.join(HERE, "..", "..", "Data"))

# caregiver skill grades used by the original run scripts (fixed cost = 2 * s_k)
_CG3 = [2, 3, 1]
_CG6 = [2, 3, 1, 3, 1, 2]
_CG10 = _CG6 + [1, 2, 3, 1]
_CG15 = _CG10 + [3, 2, 1, 3, 1]

INSTANCES = {
    # n : (file, q, g, skill grades)
    10: ("data_python1_test.xlsx", 4, 10, _CG3),
    15: ("data_python1_15patients.xlsx", 5, 15, _CG3),
    20: ("data_python1_20patients.xlsx", 8, 20, _CG3),
    40: ("data_python1_40patients.xlsx", 6, 35, _CG6),
    60: ("data_python1_60patients.xlsx", 6, 55, _CG10),
    80: ("data_python1_80patients.xlsx", 8, 75, _CG15),
}


def load_raw(n, data2=False):
    fname, q, g, grades = INSTANCES[n]
    if data2:
        fname = fname.replace(".xlsx", "_data2.xlsx")
    path = os.path.join(DATA_DIR, fname)
    df = pd.read_excel(path, sheet_name="Sheet_patient")
    df = df.dropna(subset=["Patients", "Skill grade requirements", "l_i", "e_i", "a_i", "VIP/Ordinary"]).copy()
    pts = []
    for _, row in df.iterrows():
        pid = int(float(row["Patients"]))
        fam = {}
        for k in range(1, len(grades) + 1):
            col = f"Caregiver {k}"
            fam[k] = float(row[col]) if col in df.columns and pd.notna(row[col]) else 0.0
        pts.append(dict(id=pid, r=int(float(row["Skill grade requirements"])),
                        e=float(row["e_i"]), L=float(row["l_i"]), a=float(row["a_i"]),
                        vip=str(row["VIP/Ordinary"]).strip().upper() == "VIP", fam=fam))
    ids = sorted(p["id"] for p in pts)
    dt = pd.read_excel(path, sheet_name="Sheet_travel_time", header=0, index_col=0)
    dt.index = dt.index.map(lambda x: int(float(x)))
    dt.columns = dt.columns.map(lambda x: int(float(x)))
    nodes = [0] + ids
    dt = dt.reindex(index=nodes, columns=nodes)
    if dt.isna().any().any():
        raise ValueError(f"travel-time matrix has NaN after reindex in {path}")
    # travel_time indexed by node id (0..n); ids are 1..n in every data file
    tt = {i: {j: float(dt.loc[i, j]) for j in nodes} for i in nodes}
    cgs = [dict(id=k, s=s, f=2.0 * s) for k, s in enumerate(grades, start=1)]
    return dict(patients=pts, caregivers=cgs, tt=tt, q=q, g=g, E=2.0, b=0.5, w=1.0, path=path)


# ---------- CPLEX data (data_cplex.xlsx / data_new_cplex.xlsx, "strict" OOXML) ---------- #
# ranges copied from Code/Cplex/*/*.dat : (sheet, travel cols B..last, e, L, p_first, r, a, n_vip)
_CPLEX_LAYOUT = {
    10: (1, "L", "O", "P", "Q", "T", "U", 2),
    15: (2, "Q", "T", "U", "V", "Y", "Z", 4),
    20: (3, "V", "Y", "Z", "AA", "AD", "AE", 6),
    40: (4, "AP", "AS", "AT", "AU", "BA", "BB", 10),
}


def _col(c):
    n = 0
    for ch in c:
        n = n * 26 + ord(ch) - 64
    return n


def _read_strict_sheet(path, idx):
    import re
    import zipfile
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
        if not v:
            continue
        v = v.group(1)
        cells[(int(r), _col(c))] = ss[int(v)] if 't="s"' in attr else float(v)
    return cells


def load_cplex_raw(n, file="data_cplex.xlsx"):
    """Exactly the data CPLEX reads (case*.dat ranges). data_cplex.xlsx = 'data 1' results."""
    sheet, tlast, ce, cL, cp, cr, ca, nvip = _CPLEX_LAYOUT[n]
    _, q, g, grades = INSTANCES[n]
    path = os.path.join(DATA_DIR, file)
    c = _read_strict_sheet(path, sheet)
    nodes = list(range(n + 1))
    tt = {i: {j: float(c[(3 + i, 2 + j)]) for j in nodes} for i in nodes}
    pts = []
    for i in range(1, n + 1):
        row = 2 + i
        fam = {k: float(c.get((row, _col(cp) + k - 1), 0.0)) for k in range(1, len(grades) + 1)}
        pts.append(dict(id=i, r=int(c[(row, _col(cr))]), e=float(c[(row, _col(ce))]),
                        L=float(c[(row, _col(cL))]), a=float(c[(row, _col(ca))]), vip=i <= nvip, fam=fam))
    cgs = [dict(id=k, s=s, f=2.0 * s) for k, s in enumerate(grades, start=1)]
    return dict(patients=pts, caregivers=cgs, tt=tt, q=q, g=g, E=2.0, b=0.5, w=1.0, path=path)


def build_problem(module, n, data2=False, E=2.0, raw=None):
    """Build a ProblemData object of the given QMEA-K module (original or fixed)."""
    raw = raw if raw is not None else load_raw(n, data2)
    patients = [module.Patient(p["id"], p["r"], p["e"], p["L"], p["vip"]) for p in raw["patients"]]
    caregivers = [module.Caregiver(c["id"], c["s"], c["f"]) for c in raw["caregivers"]]
    I1 = {p["id"] for p in raw["patients"] if p["vip"]}
    I2 = {p["id"] for p in raw["patients"] if not p["vip"]}
    out_cost = {p["id"]: (0.0 if p["vip"] else 50.0 * p["r"]) for p in raw["patients"]}
    fam = {(p["id"], k): v for p in raw["patients"] for k, v in p["fam"].items()}
    return module.ProblemData(
        patients=patients, caregivers=caregivers, travel_time=raw["tt"],
        service_time={p["id"]: p["a"] for p in raw["patients"]},
        service_cost_unit=raw["b"], travel_cost_unit=raw["w"], outsourcing_cost=out_cost,
        q_workload=raw["q"], g_center=raw["g"], I1=I1, I2=I2, familiarity=fam, max_skill_dev=E)


def parse_routes_text(text):
    """'CG1: 0-3-10-0 | CG2: 0-4-8-0' -> {1:[3,10], 2:[4,8]}"""
    routes = {}
    if not isinstance(text, str) or not text.strip():
        return routes
    for part in text.replace(";", "|").split("|"):
        part = part.strip()
        if not part:
            continue
        cg, seq = part.split(":")
        k = int(cg.strip().upper().replace("CG", ""))
        nodes = [int(x) for x in seq.strip().split("-") if x.strip() != ""]
        routes[k] = [x for x in nodes if x != 0]
    return routes


def validate(raw, routes, E=None):
    """
    routes: {caregiver_id: [patient ids in visiting order]}
    Returns dict with CPLEX-consistent cost, satisfaction and list of violations.
    Unserved ordinary patients are outsourced (as in final.mod).
    """
    E = raw["E"] if E is None else E
    P = {p["id"]: p for p in raw["patients"]}
    C = {c["id"]: c for c in raw["caregivers"]}
    tt = raw["tt"]
    viol = []
    cost = dict(fixed=0.0, travel=0.0, service=0.0, outsource=0.0)
    sat = 0.0
    lateness = 0.0
    served = []
    for k, seq in routes.items():
        if not seq:
            continue
        s = C[k]["s"]
        cost["fixed"] += C[k]["f"]
        if len(seq) > raw["q"]:
            viol.append(f"CG{k}: workload {len(seq)} > q={raw['q']}")
        t, last = 0.0, 0
        for i in seq:
            p = P[i]
            served.append(i)
            t += tt[last][i]
            cost["travel"] += raw["w"] * tt[last][i]
            t = max(t, p["e"])
            if t > p["L"] + 1e-6:
                viol.append(f"CG{k}: patient {i} starts at {t:.1f} > L_i={p['L']:.0f} (late {t - p['L']:.1f})")
                lateness += t - p["L"]
            if s < p["r"] or s - p["r"] > E:
                viol.append(f"CG{k}: skill mismatch patient {i} (r={p['r']}, s={s})")
            u = p["r"] / s
            v = (s / p["r"]) ** 2
            cost["service"] += u * p["a"] * v * raw["b"]
            sat += p["fam"].get(k, 0.0) + (s - p["r"]) / E
            t += u * p["a"]
            last = i
        cost["travel"] += raw["w"] * tt[last][0]
    if len(served) != len(set(served)):
        viol.append("patient served twice")
    if len(set(served)) > raw["g"]:
        viol.append(f"capacity {len(set(served))} > g={raw['g']}")
    for i, p in P.items():
        if i in served:
            continue
        if p["vip"]:
            viol.append(f"VIP patient {i} not served")
        else:
            cost["outsource"] += 50.0 * p["r"]
    total = sum(cost.values())
    return dict(total_cost=total, satisfaction=sat, feasible=not viol, violations=viol,
                lateness=lateness, n_late=sum(1 for v in viol if "starts at" in v), **cost)


if __name__ == "__main__":
    # Re-check the schedules reported in Result_final against the CPLEX hard constraints.
    import sys
    root = os.path.normpath(os.path.join(HERE, "..", ".."))
    files = {
        10: "Result_final/python 10 patients.xlsx",
        15: "Result_final/python 15 patients.xlsx",
        20: "Result_final/python 20 patients.xlsx",
        40: "Result_final/40 patients/result_40 patients.xlsx",
        60: "Result_final/60 patients/result_60patients.xlsx",
        80: "Result_final/80 patients/Result_80 patients.xlsx",
    }
    for n, rel in files.items():
        raw = load_raw(n)
        try:
            df = pd.read_excel(os.path.join(root, rel), sheet_name="MinCost_MaxSat")
        except Exception as ex:
            print(f"[{n}] cannot read {rel}: {ex}")
            continue
        df = df[df["routes_text"].notna()]
        nfeas, ntot, worst, cost_diff = 0, 0, 0.0, 0.0
        for _, row in df.iterrows():
            res = validate(raw, parse_routes_text(row["routes_text"]))
            ntot += 1
            nfeas += res["feasible"]
            worst = max(worst, res["lateness"])
            cost_diff = max(cost_diff, abs(res["total_cost"] - float(row["total_cost"])))
        print(f"[{n:>2} patients] reported schedules: {ntot:3d} | feasible under CPLEX hard TW: {nfeas:3d} "
              f"| max total lateness (min) = {worst:8.1f} | max |cost recomputed - reported| = {cost_diff:.3f}")
