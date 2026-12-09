"""Tables of the curve hypothesis audit of E1, from the outputs of E1_modes.jl, the stored E1 signatures and the stable-window tables.

Every rank is recomputed here from births written at full precision (stored births from signatures.csv; mode births from segment_audit.csv). A birth b counts at radius r when b <= r + tol, tol = 1e-12 * max(r, 1e-6); a row where this differs from b <= r is marked as a tie. The package's curve_hypothesis_violations counts come from radius_audit.csv (computed by the package in E1_modes.jl).

Category of a package result at a reported radius r (stored rank at r):
  (a)       r > largest consecutive d_C of the segment: the curve hypothesis holds (mode curve equals mode cloud).
  (b-cloud) r <= that bound, and mode cloud (no consecutive edge for free) gives the stored rank at r.
  (b-split) r <= that bound, cloud differs, and mode split (flow and cylinder edges free; seam and jump edges at their length) gives the stored rank.
  (c)       r <= that bound, and neither split nor cloud gives the stored rank: the result depends on bridged consecutive edges.
(b-cloud), (b-split) and (c) are flagged results.

Usage (from code/):
  .venv/bin/python experiments_planned/curve_hypothesis_audit/families/E1_assemble.py --e1-out <E1 output dir> --audit-dir <audit dir>/E1
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

RUN_SPACE = {"tube_main": "tube", "tube_noise": "tube", "tube_raw": "tube", "ideal_main": "ideal", "tube_unscaled_main": "tube"}
ARM_NAMES = {"0": "a0 dense reference", "1": "a1 raw", "2": "a2 exact dirs", "3": "a3 event-localized", "4": "a4 noise", "5": "a5 learned", "6": "a6 fd dirs"}
LABELS = {"window_lo_pkg2r": "2 eps (window, package radius read as 2r)", "window_lo_pkgr": "eps (window, package radius read as r)",
          "first_birth": "package first birth b", "r_max": "r_max = 0.3 (raw arm, no bar claim)"}


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def births(s):
    s = (s or "").strip()
    return [float(x) for x in s.split(";")] if s else []


def tol(r):
    return 1e-12 * max(abs(r), 1e-6)


def rank_at(bl, r):
    return sum(1 for b in bl if b <= r + tol(r))


def rank_exact(bl, r):
    return sum(1 for b in bl if b <= r)


def first_birth(bl):
    return min(bl) if bl else math.inf


def g(x, d=4):
    if x is None or x == "":
        return ""
    x = float(x)
    if math.isinf(x):
        return "none"
    if x == 0:
        return "0"
    return f"{x:.{d}g}"


def category(below, stored, split, cloud):
    if not below:
        return "a"
    if cloud == stored:
        return "b-cloud"
    if split is not None and split == stored:
        return "b-split"
    if stored < max(cloud, split if split is not None else 0):
        # a mode without free consecutive edges has a larger rank than the package: the edge map, not the curve hypothesis, decides
        return "x"
    return "c"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-out", required=True)
    ap.add_argument("--audit-dir", required=True)
    ap.add_argument("--runs", default="tube_raw,tube_main,tube_noise,ideal_main,tube_unscaled_main")
    args = ap.parse_args()
    e1 = Path(args.e1_out)
    aud = Path(args.audit_dir)
    cases = {c["case"]: c for c in read_csv(e1 / "cases.csv")}
    sw = {sp: {(r["case"], r["segment_id"]): r for r in read_csv(e1 / "analysis_reviewed" / f"stable_window_{sp}.csv")} for sp in ("tube", "ideal")}
    prep = json.loads((aud / "prep" / "prepare_report.json").read_text())

    results = {"runs": {}}
    all_rows = []
    for run in args.runs.split(","):
        rd = aud / run
        if not (rd / "run_summary.json").exists():
            print(f"{run}: not finished, skipped")
            continue
        summ = json.loads((rd / "run_summary.json").read_text())
        maps = summ["edge_maps"]
        segs = {(r["case"], r["segment_id"]): r for r in read_csv(rd / "segment_audit.csv")}
        rad = read_csv(rd / "radius_audit.csv")
        space = RUN_SPACE[run]
        out_rows = []
        for r in rad:
            key = (r["case"], r["segment_id"])
            s = segs[key]
            w = sw[space][key]
            rho = float(r["radius"])
            bound = float(r["bound_segment"])
            below = not (rho > bound)
            st = births(s["stored_births"])
            row = {"run": run, "case": key[0], "segment_id": key[1], "arm": cases[key[0]]["arm"], "start": s["start"], "length": s["length"],
                   "n_samples_lift": s["n_samples_lift"], "dim": s["dim"], "stride": s["stride"], "boxsize": s["boxsize"], "sb_radius": s["sb_radius"],
                   "C": s["C"], "beta1_Y": s["beta1_Y"], "label": r["label"], "radius": rho, "bound_segment": bound, "margin": rho - bound,
                   "flag_below_bound": below, "package_violations_segment": int(r["package_violations_segment"]), "n_pairs_segment": int(r["n_pairs_segment"]),
                   "package_violations_lift": int(r["package_violations_lift"]), "n_pairs_lift": int(r["n_pairs_lift"]),
                   "argmax_class": s["argmax_class"], "pos_at_argmax": s["position_part_at_argmax"], "dir_at_argmax": s["direction_part_at_argmax"]}
            for c in ("flow", "cylinder", "seam", "seam_arc_to_cyl", "seam_cyl_to_arc", "jump"):
                row[f"max_{c}"] = s[f"max_{c}"]
                row[f"pos_at_max_{c}"] = s[f"pos_at_max_{c}"]
                row[f"dir_at_max_{c}"] = s[f"dir_at_max_{c}"]
                row[f"violations_{c}"] = r[f"violations_{c}"]
            row["stored_rank"] = rank_at(st, rho)
            row["stored_rank_exact"] = rank_exact(st, rho)
            row["stored_first_birth"] = first_birth(st)
            r0P = float(w["r0_P"])
            row["r0_P"] = r0P
            row["admissible_offset"] = (rho / 2.0) < r0P
            fa = s["first_grid_radius_above_bound"]
            fe = float(s["first_ext_radius_above_bound"])
            row["first_grid_radius_above_bound"] = fa
            row["first_ext_radius_above_bound"] = fe
            row["first_ext_admissible_offset"] = (fe / 2.0) < r0P
            row["stored_rank_at_first_grid_above"] = rank_at(st, float(fa)) if fa != "" else ""
            ties = []
            for mp in maps:
                for mode in ("curve", "split", "splitdet", "cloud"):
                    col = f"births_{mode}_{mp}"
                    if col not in s or (mode == "splitdet" and s["splitdet_available"] != "true"):
                        row[f"rank_{mode}_{mp}"] = ""
                        row[f"rank_first_above_{mode}_{mp}"] = ""
                        row[f"first_birth_{mode}_{mp}"] = ""
                        continue
                    bl = births(s[col])
                    row[f"rank_{mode}_{mp}"] = rank_at(bl, rho)
                    if rank_at(bl, rho) != rank_exact(bl, rho):
                        ties.append(f"{mode}_{mp}")
                    row[f"rank_first_above_{mode}_{mp}"] = rank_at(bl, fe)
                    row[f"first_birth_{mode}_{mp}"] = first_birth(bl)
                sp = row[f"rank_split_{mp}"]
                row[f"category_{mp}"] = category(below, row["stored_rank"], sp if sp != "" else None, row[f"rank_cloud_{mp}"])
                row[f"cloud_equals_stored_{mp}"] = row[f"rank_cloud_{mp}"] == row["stored_rank"]
            if row["stored_rank"] != row["stored_rank_exact"]:
                ties.append("stored")
            row["ties"] = ";".join(ties)
            # E1 verdicts and the window
            row["corollary_applies"] = w["corollary_applies"]
            row["eps_upper"] = float(w["eps_upper"])
            row["window_hi"] = w["window_hi"]
            row["cech_onset"] = float(w["cech_onset_F2"])
            row["agreement_package_radius_2r"] = w["agreement_package_radius_2r"]
            row["agreement_package_radius_r"] = w["agreement_package_radius_r"]
            row["curve_literal_equals_stored"] = s["curve_literal_equals_stored"]
            out_rows.append(row)
        # fraction of the stored segments of a case with a violating pair at the radius of its full-cycle row
        consec = {}
        for case in sorted({r["case"] for r in out_rows}):
            consec[case] = read_csv(rd / "consecutive" / f"{case}.csv")
        case_segs = defaultdict(list)
        for (case, sid), s in segs.items():
            case_segs[case].append((int(s["start"]), int(s["length"])))
        for row in out_rows:
            d = [float(x["d_C"]) for x in consec[row["case"]]]
            rho = row["radius"]
            n_aff = sum(1 for (a, L) in case_segs[row["case"]] if any(d[k - 1] >= rho for k in range(a, a + L - 1)))
            row["fraction_case_segments_with_violating_pair"] = n_aff / len(case_segs[row["case"]])
        fields = list(out_rows[0].keys())
        with open(rd / "audit_rows.csv", "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=fields)
            wr.writeheader()
            wr.writerows(out_rows)
        all_rows += out_rows

        # aggregated by arm and label
        agg = []
        groups = defaultdict(list)
        for row in out_rows:
            groups[(row["label"], row["arm"])].append(row)
        mp0 = maps[0]

        def cmax(rr, c):
            vals = [x for x in rr if x[f"max_{c}"] != ""]
            if not vals:
                return ""
            x = max(vals, key=lambda x: float(x[f"max_{c}"]))
            return f"{g(x[f'max_{c}'])} ({g(x[f'pos_at_max_{c}'], 3)}/{g(x[f'dir_at_max_{c}'], 3)})"
        for (label, arm), rr in sorted(groups.items()):
            cats = Counter(x[f"category_{mp0}"] for x in rr)
            agg.append({"run": run, "label": label, "arm": arm, "n_rows": len(rr),
                        "samples_min": min(int(x["n_samples_lift"]) for x in rr), "samples_max": max(int(x["n_samples_lift"]) for x in rr),
                        "seg_len_min": min(int(x["length"]) for x in rr), "seg_len_max": max(int(x["length"]) for x in rr),
                        "flow_max": cmax(rr, "flow"), "cylinder_max": cmax(rr, "cylinder"), "seam_max": cmax(rr, "seam"), "jump_max": cmax(rr, "jump"),
                        "n_below_bound": sum(x["flag_below_bound"] for x in rr),
                        "n_with_violation": sum(x["package_violations_segment"] > 0 for x in rr),
                        "max_violation_fraction": max(x["package_violations_segment"] / x["n_pairs_segment"] for x in rr),
                        "bound_min": min(x["bound_segment"] for x in rr), "bound_max": max(x["bound_segment"] for x in rr),
                        "radius_min": min(x["radius"] for x in rr), "radius_max": max(x["radius"] for x in rr),
                        "stored_rank1": sum(x["stored_rank"] >= 1 for x in rr),
                        "split_rank1": sum((x[f"rank_split_{mp0}"] or 0) >= 1 for x in rr),
                        "cloud_rank1": sum(x[f"rank_cloud_{mp0}"] >= 1 for x in rr),
                        "splitdet_rows": sum(x[f"rank_splitdet_{mp0}"] != "" for x in rr),
                        "splitdet_rank1": sum((x[f"rank_splitdet_{mp0}"] or 0) >= 1 for x in rr),
                        "a": cats.get("a", 0), "b_cloud": cats.get("b-cloud", 0), "b_split": cats.get("b-split", 0), "c": cats.get("c", 0), "x": cats.get("x", 0),
                        "a_cloud_differs": sum(1 for x in rr if x[f"category_{mp0}"] == "a" and not x[f"cloud_equals_stored_{mp0}"]),
                        "n_ties": sum(x["ties"] != "" for x in rr),
                        "first_above_in_grid": sum(x["first_grid_radius_above_bound"] != "" for x in rr),
                        "stored_rank1_first_above": sum((x["stored_rank_at_first_grid_above"] or 0) >= 1 for x in rr if x["first_grid_radius_above_bound"] != ""),
                        "split_rank1_first_above": sum((x[f"rank_first_above_split_{mp0}"] or 0) >= 1 for x in rr),
                        "cloud_rank1_first_above": sum(x[f"rank_first_above_cloud_{mp0}"] >= 1 for x in rr),
                        "first_above_admissible": sum(x["first_ext_admissible_offset"] for x in rr)})
        results["runs"][run] = {"summary": summ, "aggregate": agg}

    # ---------------- headline restatements (tube and ideal stable-window rows) ----------------
    head = {}
    for run in ("tube_main", "tube_noise", "tube_raw", "ideal_main"):
        rr = [x for x in all_rows if x["run"] == run]
        for label in ("window_lo_pkg2r", "window_lo_pkgr", "first_birth", "r_max"):
            sel = [x for x in rr if x["label"] == label]
            if not sel:
                continue
            key = f"{run}|{label}"
            h = {"n": len(sel), "categories": dict(Counter(x["category_literal"] for x in sel)),
                 "n_below_bound": sum(x["flag_below_bound"] for x in sel)}
            if label.startswith("window"):
                verdict_col = "agreement_package_radius_2r" if label == "window_lo_pkg2r" else "agreement_package_radius_r"
                h["e1_verdicts"] = dict(Counter(x[verdict_col] for x in sel))
                h["e1_yes_unflagged"] = sum(x[verdict_col] == "yes" and not x["flag_below_bound"] for x in sel)
                h["e1_no_unflagged"] = sum(x[verdict_col] == "no" and not x["flag_below_bound"] for x in sel)
                h["e1_yes_by_category"] = dict(Counter(x["category_literal"] for x in sel if x[verdict_col] == "yes"))
                h["e1_no_by_category"] = dict(Counter(x["category_literal"] for x in sel if x[verdict_col] == "no"))
                h["cloud_yes"] = sum(x["rank_cloud_literal"] >= 1 for x in sel)
                h["split_yes"] = sum((x["rank_split_literal"] or 0) >= 1 for x in sel)
                h["by_arm"] = {}
                for arm in sorted({x["arm"] for x in sel}):
                    sa = [x for x in sel if x["arm"] == arm]
                    h["by_arm"][arm] = {"n": len(sa), "e1_yes": sum(x[verdict_col] == "yes" for x in sa),
                                        "flagged": sum(x["flag_below_bound"] for x in sa),
                                        "categories": dict(Counter(x["category_literal"] for x in sa)),
                                        "cloud_yes": sum(x["rank_cloud_literal"] >= 1 for x in sa),
                                        "split_yes": sum((x["rank_split_literal"] or 0) >= 1 for x in sa)}
            head[key] = h
    # combined tube rows (tube_main, tube_noise, tube_raw: the 1140 rows of stable_window_tube.csv)
    tube_rows = [x for x in all_rows if x["run"] in ("tube_main", "tube_noise", "tube_raw")]
    for label in ("window_lo_pkg2r", "window_lo_pkgr"):
        sel = [x for x in tube_rows if x["label"] == label]
        if not sel:
            continue
        vc = "agreement_package_radius_2r" if label == "window_lo_pkg2r" else "agreement_package_radius_r"
        h = {"n": len(sel), "runs_included": sorted({x["run"] for x in sel}), "e1_verdicts": dict(Counter(x[vc] for x in sel)),
             "n_below_bound": sum(x["flag_below_bound"] for x in sel), "categories": dict(Counter(x["category_literal"] for x in sel)),
             "e1_yes_by_category": dict(Counter(x["category_literal"] for x in sel if x[vc] == "yes")),
             "e1_no_by_category": dict(Counter(x["category_literal"] for x in sel if x[vc] == "no")),
             "cloud_rank1": sum(x["rank_cloud_literal"] >= 1 for x in sel), "split_rank1": sum((x["rank_split_literal"] or 0) >= 1 for x in sel),
             "unflagged_rows": sum(not x["flag_below_bound"] for x in sel),
             "unflagged_yes": sum(not x["flag_below_bound"] and x[vc] == "yes" for x in sel),
             "unflagged_no": sum(not x["flag_below_bound"] and x[vc] == "no" for x in sel),
             "rows_by_segment_fraction": dict(Counter(x["segment_id"][1:] for x in sel))}
        # cloud birth over 2 against the Cech onset on these rows
        eq = lo = hi = 0
        for x in sel:
            cb = x["first_birth_cloud_literal"]
            cb = math.inf if cb == "" else float(cb)
            ce = x["cech_onset"]
            if abs(cb / 2.0 - ce) <= 1e-9 * max(1.0, ce):
                eq += 1
            elif cb / 2.0 < ce:
                lo += 1
            else:
                hi += 1
            # package b / 2 against the Cech onset, as in the E1 note
        h["cloud_half_birth_vs_cech_onset"] = {"equal_1e-9": eq, "below": lo, "above": hi}
        pb_lo = sum(1 for x in sel if x["stored_first_birth"] / 2.0 < x["cech_onset"] - 1e-12)
        pb_eq = sum(1 for x in sel if abs(x["stored_first_birth"] / 2.0 - x["cech_onset"]) <= 1e-12)
        h["package_half_birth_vs_cech_onset"] = {"below_by_more_than_1e-12": pb_lo, "equal_within_1e-12": pb_eq, "other": len(sel) - pb_lo - pb_eq}
        h["by_arm"] = {arm: {"n": len([x for x in sel if x["arm"] == arm]),
                             "e1_yes": sum(x[vc] == "yes" for x in sel if x["arm"] == arm),
                             "flagged": sum(x["flag_below_bound"] for x in sel if x["arm"] == arm),
                             "categories": dict(Counter(x["category_literal"] for x in sel if x["arm"] == arm)),
                             "cloud_rank1": sum(x["rank_cloud_literal"] >= 1 for x in sel if x["arm"] == arm),
                             "split_rank1": sum((x["rank_split_literal"] or 0) >= 1 for x in sel if x["arm"] == arm)}
                       for arm in sorted({x["arm"] for x in sel})}
        head[f"tube_combined|{label}"] = h
    fb0 = [x for x in all_rows if x["run"] in ("tube_main", "tube_noise") and x["label"] == "first_birth" and x["radius"] <= 1e-12]
    head["tube_first_birth_zero"] = {"n": len(fb0), "categories": dict(Counter(x["category_literal"] for x in fb0)),
                                     "by_fraction": dict(Counter(x["segment_id"][1:] for x in fb0)),
                                     "by_arm": dict(Counter(x["arm"] for x in fb0)),
                                     "cloud_first_birth_range": [min((float(x["first_birth_cloud_literal"]) for x in fb0 if x["first_birth_cloud_literal"] != ""), default=None),
                                                                 max((float(x["first_birth_cloud_literal"]) for x in fb0 if x["first_birth_cloud_literal"] != ""), default=None)]}

    # cloud births against twice the Cech onset (point-cloud rank with straight segments and winding numbers)
    cmp = {}
    for run in ("tube_main", "tube_noise", "tube_raw", "ideal_main"):
        rd = aud / run
        if not (rd / "segment_audit.csv").exists():
            continue
        space = RUN_SPACE[run]
        n = n_eq = n_both_inf = n_lower = n_higher = 0
        examples = []
        for s in read_csv(rd / "segment_audit.csv"):
            w = sw[space][(s["case"], s["segment_id"])]
            cb = first_birth(births(s["births_cloud_literal"]))
            ce = 2.0 * float(w["cech_onset_F2"])
            n += 1
            emax = float(s["edge_max"])
            if (math.isinf(ce) and (math.isinf(cb) or cb > 0.32)) or (math.isinf(cb) and ce > emax):
                # no Cech onset for r <= 0.16 and no cloud birth at package radius <= 0.32, or the Cech value lies beyond the range of the cloud computation
                n_both_inf += 1
            elif not math.isinf(cb) and not math.isinf(ce) and abs(cb - ce) <= 1e-9 * max(1.0, ce):
                n_eq += 1
            else:
                if cb < ce:
                    n_lower += 1
                else:
                    n_higher += 1
                if len(examples) < 40:
                    examples.append({"case": s["case"], "segment": s["segment_id"], "cloud_first_birth": cb, "twice_cech_onset": ce,
                                     "r0_P": float(w["r0_P"]), "cech_admissible": w["cech_onset_admissible"]})
        cmp[run] = {"segments": n, "equal": n_eq, "both_none": n_both_inf, "cloud_lower": n_lower, "cloud_higher": n_higher, "examples": examples,
                    "note": "the Cech onset is computed for r <= 0.16 (2r <= 0.32); cloud births are exact up to the edge_max of the case"}
    results["cloud_vs_twice_cech_onset"] = cmp
    results["headline"] = head

    # unscaled run: corrected map against the rescaled stored births
    if (aud / "tube_unscaled_main" / "segment_audit.csv").exists() and (aud / "tube_main" / "segment_audit.csv").exists():
        un = {(s["case"], s["segment_id"]): s for s in read_csv(aud / "tube_unscaled_main" / "segment_audit.csv")}
        sc = {(s["case"], s["segment_id"]): s for s in read_csv(aud / "tube_main" / "segment_audit.csv")}
        out = Counter()
        for k, s in un.items():
            a = [b for b in births(s["births_curve_corrected"]) if b <= 0.3]
            b = births(sc[k]["stored_births"])
            same = len(a) == len(b) and all(abs(x - y) <= 1e-9 * max(1.0, abs(y)) + 1e-15 for x, y in zip(a, b))
            out["curve_corrected_equals_rescaled_stored" if same else "differs"] += 1
            stl = births(s["stored_births"])
            out["unscaled_stored_has_bar"] += bool(stl)
            out["rescaled_stored_has_bar"] += bool(b)
            for mp in ("literal", "corrected"):
                for mode in ("split", "cloud"):
                    out[f"{mode}_{mp}_has_bar_le_0.3"] += any(x <= 0.3 for x in births(s[f"births_{mode}_{mp}"]))
        results["unscaled_vs_rescaled"] = dict(out)

    # review reruns: identical files?
    rer = {}
    for run in ("tube_main", "tube_noise", "tube_raw", "ideal_main", "tube_unscaled_main"):
        a = e1 / "signatures" / run
        b = e1 / "review" / "signatures_rerun" / run
        if not b.exists():
            continue
        ga = (a / "rank_grid.csv").read_text() == (b / "rank_grid.csv").read_text()
        sa = {(r["case"], r["segment_id"]): r["births"] for r in read_csv(a / "signatures.csv")}
        sb = {(r["case"], r["segment_id"]): r["births"] for r in read_csv(b / "signatures.csv")}
        rer[run] = {"rank_grid_identical": ga, "n_segments": len(sa), "births_identical": sum(sa[k] == sb.get(k) for k in sa)}
    f3 = e1 / "review" / "signatures_rerun" / "tube_all_F3" / "signatures.csv"
    if f3.exists():
        s3 = {(r["case"], r["segment_id"]): r["births"] for r in read_csv(f3)}
        s2 = {}
        for run in ("tube_main", "tube_noise", "tube_raw"):
            s2.update({(r["case"], r["segment_id"]): r["births"] for r in read_csv(e1 / "signatures" / run / "signatures.csv")})
        rer["tube_all_F3_vs_F2"] = {"n_segments": len(s3), "births_identical": sum(s3[k] == s2.get(k) for k in s3)}
    results["review_reruns"] = rer
    results["prepare"] = {k: v for k, v in prep.items() if k != "cases"}
    results["detection"] = {k: v["detection"] for k, v in prep["cases"].items() if "detection" in v}
    (aud / "assembled.json").write_text(json.dumps(results, indent=1, default=str))
    with open(aud / "aggregate.csv", "w", newline="") as fh:
        rows = [a for v in results["runs"].values() for a in v["aggregate"]]
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    md = ["| run | reported radius | arm | rows | lift samples | segment length | flow max (pos/dir) | cylinder max | seam max (pos/dir) | jump max (pos/dir) | bound range | radius range | rows with a violation | max violation fraction | flagged | stored rank 1 | split rank 1 | cloud rank 1 | (a) | (a), cloud differs | (b-cloud) | (b-split) | (c) | (x) | ties | first above in stored grid | there: stored / split / cloud rank 1 | first above admissible |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for a in rows:
        md.append(f"| {a['run']} | {a['label']} | {ARM_NAMES[a['arm']]} | {a['n_rows']} | {a['samples_min']}-{a['samples_max']} | {a['seg_len_min']}-{a['seg_len_max']} | {a['flow_max'] or '-'} | {a['cylinder_max'] or '-'} | {a['seam_max'] or '-'} | {a['jump_max'] or '-'} | {g(a['bound_min'])}-{g(a['bound_max'])} | {g(a['radius_min'])}-{g(a['radius_max'])} | {a['n_with_violation']} | {g(a['max_violation_fraction'], 3)} | {a['n_below_bound']} | {a['stored_rank1']} | {a['split_rank1']} | {a['cloud_rank1']} | {a['a']} | {a['a_cloud_differs']} | {a['b_cloud']} | {a['b_split']} | {a['c']} | {a['x']} | {a['n_ties']} | {a['first_above_in_grid']} | {a['stored_rank1_first_above']} / {a['split_rank1_first_above']} / {a['cloud_rank1_first_above']} | {a['first_above_admissible']} |")
    (aud / "aggregate.md").write_text("\n".join(md) + "\n")

    # one row per run and reported radius, all arms together
    md2 = ["| run | reported radius | rows (segments) | lift samples | dim | stride | boxsize | sb_radius | C | beta_1(Y) | radius range | bound range (largest consecutive d_C of the segment) | rows with a package violation | flagged (radius <= bound) | stored rank 1 | split rank 1 | cloud rank 1 | (a) | (b-cloud) | (b-split) | (c) | (x) | segments with a first stored grid radius above the bound | rank 1 there: stored / split / cloud |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in results["runs"]:
        rr_all = [x for x in all_rows if x["run"] == run]
        mp0 = results["runs"][run]["summary"]["edge_maps"][0]
        for label in ("window_lo_pkg2r", "window_lo_pkgr", "first_birth", "r_max"):
            rr = [x for x in rr_all if x["label"] == label]
            if not rr:
                continue
            cats = Counter(x[f"category_{mp0}"] for x in rr)
            ingrid = [x for x in rr if x["first_grid_radius_above_bound"] != ""]
            x0 = rr[0]
            md2.append(f"| {run} | {LABELS[label]} | {len(rr)} | {min(int(x['n_samples_lift']) for x in rr)}-{max(int(x['n_samples_lift']) for x in rr)} | {x0['dim']} | {x0['stride']} | {x0['boxsize']} | {x0['sb_radius']} | {g(x0['C'], 6)} | {x0['beta1_Y']} | "
                       f"{g(min(x['radius'] for x in rr))}-{g(max(x['radius'] for x in rr))} | {g(min(x['bound_segment'] for x in rr))}-{g(max(x['bound_segment'] for x in rr))} | "
                       f"{sum(x['package_violations_segment'] > 0 for x in rr)} | {sum(x['flag_below_bound'] for x in rr)} | {sum(x['stored_rank'] >= 1 for x in rr)} | "
                       f"{sum((x[f'rank_split_{mp0}'] or 0) >= 1 for x in rr)} | {sum(x[f'rank_cloud_{mp0}'] >= 1 for x in rr)} | {cats.get('a', 0)} | {cats.get('b-cloud', 0)} | {cats.get('b-split', 0)} | {cats.get('c', 0)} | {cats.get('x', 0)} | "
                       f"{len(ingrid)} | {sum((x['stored_rank_at_first_grid_above'] or 0) >= 1 for x in ingrid)} / {sum((x[f'rank_first_above_split_{mp0}'] or 0) >= 1 for x in ingrid)} / {sum(x[f'rank_first_above_cloud_{mp0}'] >= 1 for x in ingrid)} |")
    (aud / "aggregate_by_run.md").write_text("\n".join(md2) + "\n")

    # largest consecutive d_C per run, arm and edge class over all stored segments (position part / direction part at the maximum)
    md3 = ["| run | arm | segments | overall | flow | cylinder | seam arc to cylinder | seam cylinder to arc | jump |", "|---|---|---|---|---|---|---|---|---|"]
    for run in results["runs"]:
        sa = read_csv(aud / run / "segment_audit.csv")
        by_arm = defaultdict(list)
        for s in sa:
            by_arm[cases[s["case"]]["arm"]].append(s)
        for arm in sorted(by_arm):
            ss = by_arm[arm]

            def cm(c):
                vals = [s for s in ss if s[f"max_{c}"] != ""]
                if not vals:
                    return "-"
                s = max(vals, key=lambda s: float(s[f"max_{c}"]))
                return f"{g(s[f'max_{c}'])} ({g(s[f'pos_at_max_{c}'], 3)}/{g(s[f'dir_at_max_{c}'], 3)}; `{s['case']}`)"
            so = max(ss, key=lambda s: float(s["bound_segment"]))
            md3.append(f"| {run} | {ARM_NAMES[arm]} | {len(ss)} | {g(so['bound_segment'])} ({so['argmax_class']}; {g(so['position_part_at_argmax'], 3)}/{g(so['direction_part_at_argmax'], 3)}) | {cm('flow')} | {cm('cylinder')} | {cm('seam_arc_to_cyl')} | {cm('seam_cyl_to_arc')} | {cm('jump')} |")
    (aud / "class_maxima.md").write_text("\n".join(md3) + "\n")

    # per-run tables for the full-cycle segment
    for run in results["runs"]:
        rr = [x for x in all_rows if x["run"] == run and x["segment_id"] == "a1.00"]
        mp0 = results["runs"][run]["summary"]["edge_maps"][0]
        lines = [f"Run `{run}`, full-cycle segment `a1.00`, one row per case and reported radius. Radii and distances in the original unit (d_C with C = 1/pi). bound = largest consecutive d_C in the segment (class at the argmax; position part / direction part). viol = package curve_hypothesis_violations on the segment / consecutive pairs. Ranks: stored (package, curve hypothesis), split, cloud (edge map `{mp0}`). first above = smallest stored grid radius above the bound (ext = grid step 0.001 continued beyond r_max = 0.3). adm = radius/2 < r_0(Y;P). Category as in SUMMARY.md.", "",
                 "| case | samples | bound (class; pos/dir) | flow max (pos/dir) | cyl max | seam max (pos/dir) | jump max (pos/dir) | label | radius | viol | flag | stored | split | cloud | first above | stored/split/cloud there | adm there | category | ties |",
                 "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for x in sorted(rr, key=lambda x: (x["arm"], x["case"], x["label"])):
            def pd(c):
                if x[f"max_{c}"] == "":
                    return "-"
                return f"{g(x[f'max_{c}'])} ({g(x[f'pos_at_max_{c}'],3)}/{g(x[f'dir_at_max_{c}'],3)})"
            fa = x["first_grid_radius_above_bound"]
            fa_s = g(fa) if fa != "" else f"ext {g(x['first_ext_radius_above_bound'])}"
            there = f"{x['stored_rank_at_first_grid_above'] if fa != '' else 'n/a'}/{x[f'rank_first_above_split_{mp0}']}/{x[f'rank_first_above_cloud_{mp0}']}"
            lines.append(f"| `{x['case']}` | {x['n_samples_lift']} | {g(x['bound_segment'])} ({x['argmax_class']}; {g(x['pos_at_argmax'],3)}/{g(x['dir_at_argmax'],3)}) | {pd('flow')} | {g(x['max_cylinder']) if x['max_cylinder'] else '-'} | {pd('seam')} | {pd('jump')} | {x['label']} | {g(x['radius'],5)} | {x['package_violations_segment']}/{x['n_pairs_segment']} | {'flagged' if x['flag_below_bound'] else 'no'} | {x['stored_rank']} | {x[f'rank_split_{mp0}']} | {x[f'rank_cloud_{mp0}']} | {fa_s} | {there} | {'yes' if x['first_ext_admissible_offset'] else 'no'} | {x[f'category_{mp0}']} | {x['ties']} |")
        (aud / run / "audit_table_a1.00.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in results.items() if k in ("headline", "unscaled_vs_rescaled", "review_reruns")}, indent=1, default=str)[:6000])
    for run, c in cmp.items():
        print(run, {k: v for k, v in c.items() if k != "examples"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
