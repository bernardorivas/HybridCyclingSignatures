"""Cross-checks of the final topology outputs (2026-11-19). Reads only; writes one JSON report.

1. Every daughter row: integer class over m, cocycle condition, scan reached h, h equal to the largest gap edge,
   index and F_43, F_3, F_2 ranks at t = h, F_2 category, and the lag-class strand separations against h.
2. Shared tubes: class, containment and cocycle condition of each period-1 loop.
3. Determinism: the archived and exact rows against the reviewed reference arm
   (``reference_archived_reviewed_2026-11-18``), and the joint seed-1 rows against the pilot run.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

NUM = ["h", "h_flow", "gap_max", "delta", "F43_threshold_t", "F2_threshold_t", "F3_threshold_t", "sup_distance_to_core",
       "tube_R", "min_odd_lag_separation", "max_abs_theta_edges", "integer_class", "index_at_bound"]


def rd(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def fl(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def key(r):
    return (r["set"], r["C"], r["tube"], r["slope"])


def compare(rows_a, rows_b, sets):
    A = {key(r): r for r in rows_a if r["set"] in sets}
    B = {key(r): r for r in rows_b if r["set"] in sets}
    common = sorted(set(A) & set(B))
    worst = 0.0
    diffs = []
    for k in common:
        for c in NUM:
            x, y = fl(A[k].get(c)), fl(B[k].get(c))
            if x is None and y is None:
                continue
            if x is None or y is None:
                diffs.append({"row": k, "col": c, "a": x, "b": y})
                continue
            d = abs(x - y)
            worst = max(worst, d)
            if d > 1e-12:
                diffs.append({"row": k, "col": c, "a": x, "b": y})
    return {"n_common_rows": len(common), "only_in_a": len(set(A) - set(B)), "only_in_b": len(set(B) - set(A)),
            "max_abs_diff": worst, "diffs_above_1e-12": diffs[:20], "n_diffs": len(diffs)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    F = a.out_root / "analysis_final_2026-11-19"
    rows = rd(F / "main_C1" / "topology.csv") + rd(F / "main_C0p3" / "topology.csv")
    rep = {"rows": [], "counts": {}}
    for r in rows:
        if r.get("error"):
            rep["rows"].append({"row": key(r), "error": r["error"]})
            continue
        h = fl(r["h"])
        seps = json.loads(r["strand_separations"])
        rep["rows"].append({
            "row": key(r), "arm": r["arm"], "m": int(r["m"]), "class_over_m": fl(r["class_ratio_to_m"]),
            "cocycle": r["cocycle_condition_holds"] == "True", "scan_reached_h": r["scan_reached_h"] == "True",
            "h_is_gap": abs(h - fl(r["gap_max"])) < 1e-12, "h_over_h_flow": h / fl(r["h_flow"]),
            "index_at_bound": r["index_at_bound"], "F43_rank_at_bound": r["F43_rank_at_bound"],
            "F3_rank_at_bound": r["F3_rank_at_bound"], "F2_rank_at_bound": r["F2_rank_at_bound"],
            "F43_category": r["F43_category"], "F2_category": r["F2_category"],
            "separations": seps, "separations_above_h": {k: v >= h for k, v in seps.items()},
            "contained": r["contained"] == "True", "class_status": r.get("integer_class_status_reviewed")})
    ok = [x for x in rep["rows"] if "error" not in x]
    learned = [x for x in ok if x["arm"] not in ("exact",)]
    rep["counts"] = {
        "rows": len(rep["rows"]), "errors": len(rep["rows"]) - len(ok),
        "class_over_m_all_1": all(x["class_over_m"] == 1.0 for x in ok),
        "cocycle_all": all(x["cocycle"] for x in ok), "scan_reached_h_all": all(x["scan_reached_h"] for x in ok),
        "learned_h_is_gap_all": all(x["h_is_gap"] for x in learned),
        "learned_h_over_h_flow_min": min(x["h_over_h_flow"] for x in learned),
        "learned_h_over_h_flow_max": max(x["h_over_h_flow"] for x in learned),
        "learned_F43_rank_at_bound_all_1": all(x["F43_rank_at_bound"] == "1" for x in learned),
        "learned_F2_category_a": sorted({(x["row"][0], x["row"][1], x["row"][2]) for x in learned if x["F2_category"] == "(a)"}),
        "learned_index_at_bound_values": sorted({x["index_at_bound"] for x in learned}),
        "status_counts": {s: sum(x["class_status"] == s for x in ok) for s in sorted({x["class_status"] for x in ok})},
    }
    # Shared-tube period-1 loops.
    sh = []
    for C, sub in (("1.0", "main_C1"), ("0.3", "main_C0p3")):
        T = json.loads((F / sub / "topology.json").read_text())
        for name, res in T.items():
            s = res["C"][C].get("shared")
            if not s or not s.get("period1"):
                continue
            for lab, v in s["period1"].items():
                sh.append({"set": name, "C": C, "slope": lab, "class": v["integer_class"], "contained": v["contained"],
                           "cocycle": v["cocycle_condition_holds"]})
    rep["shared_period1"] = {"n": len(sh), "all_class_1": all(x["class"] == 1 for x in sh),
                             "all_contained": all(x["contained"] for x in sh), "all_cocycle": all(x["cocycle"] for x in sh),
                             "rows": sh}
    ref = rd(a.out_root / "reference_archived_reviewed_2026-11-18" / "topology.csv")
    rep["determinism_vs_reviewed_reference"] = compare(rows, ref, {"archived", "exact"})
    pilot = rd(F / "pilot_joint_s1" / "topology.csv")
    rep["determinism_vs_pilot"] = compare(rows, pilot, {"joint_seed1", "exact"})
    fit_ref = {(r["slope"]): r for r in rd(a.out_root / "reference_archived_reviewed_2026-11-18" / "fit.csv")}
    fit_new = {(r["slope"]): r for r in rd(F / "main_C1" / "fit.csv") if r["set"] == "archived"}
    cols = ["reconstruction.mean", "rollout_rms_per_trajectory.mean", "gluing_gap.mean", "seam_angle_entry_rad.mean"]
    rep["fit_archived_vs_reviewed_reference_max_abs_diff"] = max(
        abs(float(fit_ref[s][c]) - float(fit_new[s][c])) for s in fit_ref for c in cols)
    pfit = {r["slope"]: r for r in rd(F / "pilot_joint_s1" / "fit.csv")}
    jfit = {r["slope"]: r for r in rd(F / "main_C1" / "fit.csv") if r["set"] == "joint_seed1"}
    rep["fit_joint_seed1_vs_pilot_max_abs_diff"] = max(abs(float(pfit[s][c]) - float(jfit[s][c])) for s in pfit for c in cols)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(rep, indent=1, default=str) + "\n")
    print(json.dumps({k: rep[k] for k in ("counts",)}, indent=1, default=str))
    print(json.dumps({k: {kk: vv for kk, vv in rep[k].items() if kk != "rows"} for k in ("shared_period1",)}, default=str))
    print(json.dumps({k: rep[k] for k in ("determinism_vs_reviewed_reference", "determinism_vs_pilot",
                                          "fit_archived_vs_reviewed_reference_max_abs_diff",
                                          "fit_joint_seed1_vs_pilot_max_abs_diff")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
