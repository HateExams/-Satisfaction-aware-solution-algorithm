# -*- coding: utf-8 -*-
"""
Sequential (day-by-day) baseline for the value of endogenous familiarity -- remark 1 of the internal review.

Xiang et al. (2021, Sect. 5.2.5) solve the daily problem, update p_ik with the caregivers who served each patient,
and solve the next day.  This script builds that planner for the multi-day model and compares it with planning
under static familiarity and under endogenous familiarity (results/continuity_value.json).

Sequential planner, for one preference lam in [0, 1] and one seed:
  for day d = 1..|D|:
    * sub-instance of day d: the visits of day d of every patient that is not outsourced; familiarity = history p0
      plus every caregiver who served the patient on an earlier day of this plan;
    * patients admitted on an earlier day must be served (they are marked as VIP in the sub-instance); an ordinary
      patient seen for the first time may be outsourced at theta * r_i per visit of the day, and that decision is
      kept for the rest of the horizon; the caseload limit g is enforced with capacity reserved for VIP patients
      who appear later;
    * QMEA-SK (tuned parameters, 1200 evaluations per visit of the day) solves the sub-instance;
    * days 1..|D|-1: the plan minimising (1 - lam) f1/c_ref + lam (1 - f2/sat_ub) is fixed;
      last day: every plan of the final front gives one weekly plan.
  Every weekly plan is re-evaluated under the true (endogenous) model and checked independently.

usage: python sequential_value.py D-M40 D-L80 GLA-40 [--runs 5] [--workers W] [--lams 0 0.1 ... 1]
       -> results/control/sequential/*.json, results/control/sequential_value.json, figure sequential-value.png
"""
import argparse
import json
import os
import random
import sys
import time
import traceback
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hhcbench import paths as P  # noqa: E402
from hhcbench import instances_md as IM  # noqa: E402
from hhcbench import mdcore as M  # noqa: E402
from hhcbench.algorithms import qmeask  # noqa: E402
from continuity_value import continuity_stats, nd  # noqa: E402

LAMS = [round(0.1 * k, 1) for k in range(11)]


def control_dir():
    return os.environ.get("HHC_CONTROL", P.results("control"))


def day_instance(raw, d, fam, kept, outsourced):
    """one-day sub-instance of day d (see module docstring); fam: {patient: set(caregiver ids)}"""
    P_ = {p["id"]: p for p in raw["patients"]}
    vis = [v for v in raw["visits"] if v["day"] == d and v["patient"] not in outsourced]
    pids = sorted({v["patient"] for v in vis})
    first_day = {}
    for v in raw["visits"]:
        first_day[v["patient"]] = min(first_day.get(v["patient"], 10 ** 9), v["day"])
    future_vip = sum(1 for i, p in P_.items() if p["vip"] and i not in kept and first_day[i] > d)
    patients = []
    for i in pids:
        p = dict(P_[i])
        p["vip"] = bool(P_[i]["vip"] or i in kept)
        p["fam0"] = {str(c["id"]): 1.0 if c["id"] in fam[i] else 0.0 for c in raw["caregivers"]}
        patients.append(p)
    kept_today = sum(1 for i in pids if i in kept)
    g = kept_today + max(0, raw["g"] - len(kept) - future_vip)
    caregivers = [dict(c, shift=[c["shift"][d]]) for c in raw["caregivers"]]
    sub = {k: v for k, v in raw.items() if k not in ("patients", "visits", "caregivers", "source")}
    sub.update(name=f"{raw['name']}-day{d}", days=1, patients=patients, caregivers=caregivers, g=g,
               visits=[dict(v, day=0) for v in vis])
    return sub


def pick(pb, sols, lam):
    def score(s):
        f1, f2 = pb.norm(s)
        return (1 - lam) * f1 + lam * f2
    return min(sols, key=score)


def path(args):
    """one preference path: returns the weekly plans (true-model cost and satisfaction, continuity statistics)"""
    inst, lam, seed, params, fe_factor = args
    out_path = os.path.join(control_dir(), "sequential", f"{inst}__lam{lam:.1f}__{seed}.json")
    if os.path.exists(out_path):
        return json.load(open(out_path))
    try:
        raw = IM.get(inst)
        random.seed(seed)
        cids = [c["id"] for c in raw["caregivers"]]
        fam = {p["id"]: {int(k) for k, v in p["fam0"].items() if v >= 1} for p in raw["patients"]}
        kept, outsourced = set(), set()
        fixed = []  # routes of the fixed days: list over days of {caregiver index: [visit ids]}
        cpu, fe = 0.0, 0
        last_front = None
        for d in range(raw["days"]):
            sub = day_instance(raw, d, fam, kept, outsourced)
            if not sub["visits"]:
                fixed.append({})
                continue
            pb = M.MDProblem(sub, fe_max=int(fe_factor * len(sub["visits"])))
            t0 = time.process_time()
            qmeask(pb, **params)
            cpu += time.process_time() - t0
            fe += pb.fe
            sols = pb.archive.sols
            if not sols:
                raise RuntimeError(f"no feasible plan on day {d}")
            if d < raw["days"] - 1:
                s = pick(pb, sols, lam)
                fixed.append({c: r[:] for c, r in enumerate(s.routes[0]) if r})
                for c, r in enumerate(s.routes[0]):
                    for j in r:
                        i = pb.pat[j]
                        fam[i].add(cids[c])
                        kept.add(i)
                outsourced.update(s.out)
            else:
                last_front = list(sols)
        true = M.MDProblem(raw)
        plans = []
        for s_last in (last_front or [None]):
            sol = M.Solution(true.D, true.K)
            for dd, routes in enumerate(fixed):
                for c, r in routes.items():
                    sol.routes[dd][c] = r[:]
            if s_last is not None:
                for c, r in enumerate(s_last.routes[0]):
                    sol.routes[true.D - 1][c] = r[:]
            M.evaluate(true, sol)
            v = IM.validate(raw, sol.route_dict(true))
            if not v["feasible"]:
                continue  # e.g. a patient admitted earlier whose last-day visit could not be served
            assert abs(v["cost"] - sol.cost) < 1e-6 and abs(v["sat"] - sol.sat) < 1e-6
            plans.append(dict(cost=sol.cost, sat=sol.sat, **continuity_stats(true, sol)))
        res = dict(instance=inst, lam=lam, seed=seed, cpu_s=cpu, fe=fe, plans=plans)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        json.dump(res, open(out_path, "w"))
        return res
    except Exception:
        return dict(instance=inst, lam=lam, seed=seed, error=traceback.format_exc(), plans=[])


def gap_at_equal_cost(front_a, front_b):
    """for each plan of front_a: satisfaction of the best plan of front_b with equal or lower cost minus its own
    (plans of front_a cheaper than every plan of front_b are skipped); mean and max"""
    gaps = []
    for c, s in front_a:
        cand = [sb for cb, sb in front_b if cb <= c + 1e-6]
        if cand:
            gaps.append(max(cand) - s)
    return (sum(gaps) / len(gaps), max(gaps)) if gaps else (float("nan"), float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instances", nargs="+")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--lams", type=float, nargs="*", default=LAMS)
    ap.add_argument("--fe-factor", type=float, default=1200.0)
    args = ap.parse_args()
    params = json.load(open(P.results("tuned_params.json"))).get("QMEA-SK", {})
    jobs = [(i, lam, 1000 + r, params, args.fe_factor) for i in args.instances for r in range(args.runs)
            for lam in args.lams]
    jobs.sort(key=lambda j: -len(IM.get(j[0])["visits"]))
    print(f"{len(jobs)} sequential paths, {args.workers} workers", flush=True)
    t0 = time.time()
    res = []
    with Pool(args.workers) as pool:
        for k, r in enumerate(pool.imap_unordered(path, jobs), 1):
            res.append(r)
            status = "ERROR " + r["error"].splitlines()[-1] if "error" in r else f"{len(r['plans'])} plans"
            print(f"[{k}/{len(jobs)}] {r['instance']} lam={r['lam']} seed={r['seed']}: {status} "
                  f"(elapsed {time.time() - t0:.0f}s)", flush=True)
    errors = [r for r in res if "error" in r]
    for r in errors:
        print(r["error"], flush=True)

    import analyze as A
    cv_path = P.results("continuity_value.json")
    cv = json.load(open(cv_path)) if os.path.exists(cv_path) else {}
    out = {}
    for inst in args.instances:
        rs = [r for r in res if r["instance"] == inst and "error" not in r]
        plans = [p for r in rs for p in r["plans"]]
        if not plans:
            continue
        seq = nd([(p["cost"], p["sat"]) for p in plans])
        fronts = {"sequential": seq}
        if inst in cv:
            fronts["endogenous"] = [tuple(p) for p in cv[inst]["front_endogenous"]]
            fronts["static"] = [tuple(p) for p in cv[inst]["front_static"]]
        ref = nd([p for f in fronts.values() for p in f])
        N = A.Norm(ref)
        hv_ref = A.hv(N(ref))
        d = dict(fronts={k: v for k, v in fronts.items()},
                 hv={k: A.hv(N(v)) / hv_ref for k, v in fronts.items()},
                 max_sat={k: max(s for _, s in v) for k, v in fronts.items()},
                 min_cost={k: min(c for c, _ in v) for k, v in fronts.items()},
                 sequential_cpu_s_per_path=sum(r["cpu_s"] for r in rs) / len(rs),
                 sequential_paths=len(rs),
                 sequential_continuity=dict(
                     caregivers_per_patient=sum(p["caregivers_per_patient"] for p in plans) / len(plans),
                     familiar_share=sum(p["familiar_share"] for p in plans) / len(plans)))
        if "endogenous" in fronts:
            g_mean, g_max = gap_at_equal_cost(seq, fronts["endogenous"])
            d["satisfaction_gain_of_endogenous_over_sequential"] = dict(mean=g_mean, max=g_max)
            g_mean, g_max = gap_at_equal_cost(fronts["static"], seq)
            d["satisfaction_gain_of_sequential_over_static"] = dict(mean=g_mean, max=g_max)
            d["endogenous_continuity"] = dict(caregivers_per_patient=cv[inst]["mean_caregivers_per_patient"],
                                              familiar_share=cv[inst]["mean_familiar_share"])
        out[inst] = d
        print(inst, {k: v for k, v in d.items() if k != "fronts"}, flush=True)
    path_json = os.path.join(control_dir(), "sequential_value.json")
    merged = json.load(open(path_json)) if os.path.exists(path_json) else {}
    merged.update(out)
    json.dump(merged, open(path_json, "w"), indent=1)

    if merged:
        plt = A._plt()
        fig, axes = plt.subplots(1, len(merged), figsize=(5 * len(merged), 3.6), squeeze=False)
        style = {"endogenous": ("planned with endogenous familiarity", "#C44E52"),
                 "sequential": ("planned day by day, familiarity updated", "#55A868"),
                 "static": ("planned with static familiarity", "#4C72B0")}
        for ax, (inst, d) in zip(axes[0], merged.items()):
            for key, (lab, col) in style.items():
                if key in d["fronts"]:
                    pts = d["fronts"][key]
                    ax.plot([s for _, s in pts], [c for c, _ in pts], "o-", ms=3, color=col, label=lab)
            ax.set_title(inst)
            ax.set_xlabel("Total satisfaction (true model)")
            ax.set_ylabel("Total operating cost")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(control_dir(), "sequential-value.png"), dpi=200)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
