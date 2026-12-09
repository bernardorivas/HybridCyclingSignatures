"""Old (gap edge) against new (M6 seam segment) Ex3 topology rows, decision 31 of 2026-11-19.

Reads ``analysis_final_2026-11-19/main_C1`` and ``main_C0p3`` (the reviewed batch, read only) and the seam-segment
runs ``ex3_seam_segment_2026-11-19/main_C1`` and ``main_C0p3``, joins the rows on (set, C, tube, slope) and writes
``ex3_seam_segment_2026-11-19/compare/rows.csv``, ``summary.json`` and ``summary.md`` (refuses to overwrite).

Per row and field (F_43 first, F_2 alongside): old and new onset t and offset radius r = t/2, old and new category by
the audit rule (t >= h of the lift is (a), otherwise (b-cloud)), the new curve-resolution bound h and h/2, the old h
(the gap edge), the gluing gap |E(g, 1) - E(r(g), 0)|, the largest new seam angle, and eps_seg, the Hausdorff bound of
the segment construction to the set R_E of M6. A category (a) label on the new polyline is a statement about that
polyline, not about the encoder (see the note). Category (a) statements of the old rows are rechecked on the new lift:
the index g and the F_p ranks at t = h_old (read from the new gcd events), the F_2 onsets that were (a), and every
column of the exact-suspension rows.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLANNED = HERE.parent
OLD = PLANNED / "outputs" / "ex3_training_comparison_2026-11-18" / "analysis_final_2026-11-19"
NEW = PLANNED / "outputs" / "ex3_seam_segment_2026-11-19"
FIELDS = ("F43", "F2")


def read(path):
    return {(r["set"], r["C"], r["tube"], r["slope"]): r for r in csv.DictReader(open(path))}


def fnum(x):
    return None if x in (None, "", "None") else float(x)


def g_at(events_json, t):
    g = 0
    for tt, gg in json.loads(events_json):
        if tt <= t:
            g = gg
    return g


def rank(g, p):
    return int(g != 0 and g % p != 0)


def main():
    out_dir = NEW / "compare"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} exists and is not empty")
    out_dir.mkdir(exist_ok=True)
    only = {"only_old": [], "only_new": []}
    rows = []
    for tag in ("C1", "C0p3"):
        old = read(OLD / f"main_{tag}" / "topology.csv")
        new = read(NEW / f"main_{tag}" / "topology.csv")
        only["only_old"] += [list(k) for k in sorted(set(old) - set(new))]
        only["only_new"] += [list(k) for k in sorted(set(new) - set(old))]
        for key in sorted(set(old) & set(new)):
            o, n = old[key], new[key]
            if "error" in o or "error" in n:
                rows.append({"set": key[0], "C": key[1], "tube": key[2], "slope": key[3],
                             "error_old": o.get("error"), "error_new": n.get("error")})
                continue
            h_old, h_new = float(o["h"]), float(n["h"])
            r = {"set": key[0], "arm": o["arm"], "C": key[1], "tube": key[2], "slope": key[3], "m": o["m"],
                 "h_old": h_old, "h_old_over_2": h_old / 2, "gap_edge_old": fnum(o["gap_max"]), "h_flow_old": fnum(o["h_flow"]),
                 "h_new": h_new, "h_new_over_2": h_new / 2, "h_flow_new": fnum(n["h_flow"]), "h_junction_new": fnum(n["h_junction"]),
                 "gluing_gap_max": fnum(n["seam_gap_position_max"]), "gluing_gap_min": fnum(n["seam_gap_position_min"]),
                 "seam_beta_max": fnum(n["seam_beta_max"]), "seam_theta_old_max": fnum(n["seam_theta_old_max"]),
                 "eps_seg": fnum(n["seam_eps_seg"]), "segment_mode_seams": n["seam_n_segment_mode"],
                 "index_at_bound_old": o["index_at_bound"], "index_at_bound_new": n["index_at_bound"],
                 "index_new_at_h_old": g_at(n["gcd_events"], h_old),
                 "integer_class_old": o["integer_class"], "integer_class_new": n["integer_class"],
                 "class_status_old": o["integer_class_status_reviewed"], "class_status_new": n["integer_class_status_reviewed"],
                 "contained_old": o["contained"], "contained_new": n["contained"],
                 "tube_R_old": fnum(o["tube_R"]), "tube_R_new": fnum(n["tube_R"]),
                 "tube_t_max_old": fnum(o["tube_t_max"]), "tube_t_max_new": fnum(n["tube_t_max"]),
                 "consecutive_edges_above_t_max_new": n["consecutive_edges_above_t_max"],
                 "cocycle_condition_holds_new": n["cocycle_condition_holds"],
                 "scan_reached_h_new": n["scan_reached_h"],
                 "scan_stopped_new": n["scan_stopped"], "radius_scanned_new": fnum(n["radius_scanned"]),
                 "new_scan_covers_h_old": bool(n["scan_stopped"] == "g = 1" or fnum(n["radius_scanned"]) >= h_old),
                 "min_odd_lag_separation_old": fnum(o["min_odd_lag_separation"]),
                 "min_odd_lag_separation_new": fnum(n["min_odd_lag_separation"]),
                 "stages_resolved_old": o["stages_resolved"], "stages_resolved_new": n["stages_resolved"]}
            for f in FIELDS:
                p = int(f[1:])
                to, tn = fnum(o[f"{f}_threshold_t"]), fnum(n[f"{f}_threshold_t"])
                r[f"{f}_t_old"], r[f"{f}_r_old"], r[f"{f}_cat_old"] = to, None if to is None else to / 2, o[f"{f}_category"]
                r[f"{f}_t_new"], r[f"{f}_r_new"], r[f"{f}_cat_new"] = tn, None if tn is None else tn / 2, n[f"{f}_category"]
                r[f"{f}_r_new_above_eps_seg"] = n[f"{f}_offset_radius_above_eps_seg"]
                r[f"{f}_rank_at_bound_old"] = o[f"{f}_rank_at_bound"]
                r[f"{f}_rank_at_bound_new"] = n[f"{f}_rank_at_bound"]
                r[f"{f}_rank_new_at_h_old"] = rank(r["index_new_at_h_old"], p)
                r[f"{f}_onset_changed"] = (to != tn)
            rows.append(r)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(out_dir / "rows.csv", "x", newline="") as h:
        w = csv.DictWriter(h, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    # Summary
    learned = [r for r in rows if r.get("arm") not in (None, "exact")]
    exact = [r for r in rows if r.get("arm") == "exact"]
    S = {"rows_in_one_run_only": only, "n_rows": len(rows), "n_learned": len(learned), "n_exact": len(exact),
         "errors": [r for r in rows if "error_new" in r]}
    # exact rows unchanged in every compared column?
    old_all = {**{("C1",) + k: v for k, v in read(OLD / "main_C1" / "topology.csv").items()},
               **{("C0p3",) + k: v for k, v in read(OLD / "main_C0p3" / "topology.csv").items()}}
    new_all = {**{("C1",) + k: v for k, v in read(NEW / "main_C1" / "topology.csv").items()},
               **{("C0p3",) + k: v for k, v in read(NEW / "main_C0p3" / "topology.csv").items()}}
    diffs = {}
    for k, o in old_all.items():
        if o.get("arm") != "exact":
            continue
        n = new_all.get(k)
        if n is None:
            diffs["|".join(k)] = "missing in new"
            continue
        d = [c for c in o if c not in ("analysis_version",) and o[c] != n.get(c)]
        if d:
            diffs["|".join(k)] = d
    S["exact_rows_columns_that_differ"] = diffs
    for f in FIELDS:
        S[f] = {
            "old_categories": _count([r[f"{f}_cat_old"] for r in learned]),
            "new_categories": _count([r[f"{f}_cat_new"] for r in learned]),
            "onset_changed": sum(1 for r in learned if r[f"{f}_onset_changed"]),
            "new_onset_above_eps_seg": sum(1 for r in learned if r[f"{f}_r_new_above_eps_seg"] in ("True", True)),
            "old_rank_at_bound_vs_new_rank_at_h_old_differs": [
                (r["set"], r["C"], r["tube"], r["slope"], r[f"{f}_rank_at_bound_old"], r[f"{f}_rank_new_at_h_old"])
                for r in learned if str(r[f"{f}_rank_at_bound_old"]) != str(r[f"{f}_rank_new_at_h_old"])],
            "old_a_onsets": [(r["set"], r["C"], r["tube"], r["slope"], r[f"{f}_t_old"], r[f"{f}_t_new"])
                             for r in learned if r[f"{f}_cat_old"] == "(a)"],
        }
    S["index_at_h_old_differs"] = [(r["set"], r["C"], r["tube"], r["slope"], r["index_at_bound_old"], r["index_new_at_h_old"])
                                   for r in learned if str(r["index_at_bound_old"]) != str(r["index_new_at_h_old"])]
    S["integer_class_differs"] = [(r["set"], r["C"], r["tube"], r["slope"], r["integer_class_old"], r["integer_class_new"])
                                  for r in learned if r["integer_class_old"] != r["integer_class_new"]]
    S["contained_differs"] = [(r["set"], r["C"], r["tube"], r["slope"], r["contained_old"], r["contained_new"])
                              for r in learned if r["contained_old"] != r["contained_new"]]
    S["class_status_differs"] = [(r["set"], r["C"], r["tube"], r["slope"], r["class_status_old"], r["class_status_new"])
                                 for r in learned if r["class_status_old"] != r["class_status_new"]]
    for k in ("h_new", "h_old", "gluing_gap_max", "seam_beta_max", "eps_seg"):
        vals = [r[k] for r in learned if r.get(k) is not None]
        S[f"range_{k}"] = [min(vals), max(vals)] if vals else None
    S["range_h_old_over_h_new"] = [min(r["h_old"] / r["h_new"] for r in learned), max(r["h_old"] / r["h_new"] for r in learned)]
    S["scan_reached_h_all"] = all(r["scan_reached_h_new"] == "True" for r in rows if "scan_reached_h_new" in r)
    S["cocycle_condition_all"] = all(r["cocycle_condition_holds_new"] == "True" for r in rows if "cocycle_condition_holds_new" in r)
    (out_dir / "summary.json").write_text(json.dumps(S, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in S.items()}, indent=1, default=str)[:20000])


def _count(xs):
    out = {}
    for x in xs:
        out[str(x)] = out.get(str(x), 0) + 1
    return out


if __name__ == "__main__":
    raise SystemExit(main())
