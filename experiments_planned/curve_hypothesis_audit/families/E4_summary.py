#!/usr/bin/env python3
"""Tables of the E4 curve hypothesis audit, generated from the audit outputs only.

Reads E4/lifts/*/T1_C*/consecutive_summary.json (T1), E4/<run>/b<b>/<trajectory>_{summary.json,births.csv,radii.csv,rank_grid.csv,integer_events.csv} (E4_modes_full_loop.jl) and E4/subsegments_*/{summary.json,rank_ge1_counts.csv,segments_modes.csv} (E4_modes_subsegments.jl), and writes E4/tables.md, E4/rows_full_loop.csv, E4/rows_subsegments.csv and E4/lifts_table.csv.

Classification of a reported radius r of a run (stored birth of a field, or a reported subsegment threshold): bound h = the package's max_consecutive_distance of the trajectory (consecutive pairs only; the E4 drivers do not add a consecutive edge from the last sample to the first, the closing pair enters at its length). r > h: (a), the curve hypothesis holds. r <= h: flagged; (b) when the rank in mode split or mode cloud at r equals the stored rank at r, (c) otherwise.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E4")


def g(x, n=7):
    if x is None or x == "":
        return ""
    if isinstance(x, str):
        return x
    return f"{x:.{n}g}"


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def births(s):
    return [float(x) for x in s.split(";")] if s else []


def lift_label(path, ctag):
    p = Path(path)
    return f"{p.parent.name.replace('lifts_', '').replace('tiled_lifts_', 'tiled_')}__{p.name}", ctag


def ctag_of(C):
    return "C1" if abs(C - 1.0) < 1e-12 else ("C0p2" if abs(C - 0.2) < 1e-12 else f"C{C}")


def load_lifts():
    out = {}
    for d in sorted((ROOT / "lifts").iterdir()):
        for t1 in sorted(d.glob("T1_C*")):
            s = json.loads((t1 / "consecutive_summary.json").read_text())
            out[(d.name, t1.name[3:])] = s
    return out


def lifts_table(lifts):
    rows = []
    for (label, ctag), s in lifts.items():
        pc = s["per_class"]
        r = {"lift": label, "C": s["C"], "n_samples": s["n_samples"], "dimension": s["dim"], "stride": s["stride"],
             "n_consecutive_pairs": s["n_consecutive_pairs"], "bound_max_consecutive_d_C": s["max_consecutive_distance_package"],
             "consecutive_d_C_min": s["consecutive_d_C_min"], "consecutive_d_C_median": s["consecutive_d_C_median"]}
        top = max(pc.items(), key=lambda kv: kv[1]["d_C_max"])[0]
        r["class_of_largest_edge"] = top
        for c in ("flow", "cylinder", "corner_fill", "seam", "jump", "other"):
            if c in pc:
                r[f"{c}_n"] = pc[c]["n_edges"]
                r[f"{c}_max"] = pc[c]["d_C_max"]
                r[f"{c}_pos_at_max"] = pc[c]["position_part_at_argmax"]
                r[f"{c}_dir_at_max"] = pc[c]["direction_part_at_argmax"]
                r[f"{c}_pos_max"] = pc[c]["position_part_max"]
                r[f"{c}_dir_max"] = pc[c]["direction_part_max"]
            else:
                r[f"{c}_n"] = 0
        rows.append(r)
    return rows


def full_loop_rows():
    rows, grids, ints, runs = [], [], [], []
    for run in sorted(ROOT.glob("C*_slope*")):
        for bdir in sorted(run.glob("b*"), key=lambda p: float(p.name[1:])):
            for traj in ("daughter", "period1"):
                sp = bdir / f"{traj}_summary.json"
                if not sp.exists():
                    continue
                s = json.loads(sp.read_text())
                h = s["max_consecutive_distance_package"]
                rad = read_csv(bdir / f"{traj}_radii.csv")
                bth = read_csv(bdir / f"{traj}_births.csv")
                grid = read_csv(bdir / f"{traj}_rank_grid.csv")
                fields = sorted({r["field"] for r in bth}, key=lambda f: int(f[1:]))
                maps = s["edge_maps_run"]
                val = s["validation_curve_literal_vs_stored"]
                runs.append({"run": run.name, "boxsize": s["boxsize"], "trajectory": traj, "beta1_Y": s["beta1_Y"],
                             "validation": all(val[f]["births_equal_stored"] and val[f]["grid_cells_differing"] == 0 for f in fields)
                             and (val.get("Z_gcd_sequence", {"equal": True})["equal"]),
                             "n_sb_branch": s["edge_map_report"]["n_sb_branch"], "n_annotation_differs": s["edge_map_report"]["n_sb_annotation_differs"],
                             "max_box_distance_all_edges": s["max_box_distance_all_edges"], "endpoint_box_missing": s["edge_map_report"]["n_endpoint_box_missing"],
                             "mapping_errors": s["edge_map_report"]["n_mapping_errors"], "emax": s["emax"], "n_edges": s["n_edges_consecutive"] + s["n_edges_other"]})
                # index rows
                by = {}
                for r in rad:
                    by[(float(r["radius"]), r["mode"], r["map"])] = r
                r_above = s["smallest_stored_radius_above_bound"]
                for f in fields:
                    stored_all = val[f]["stored_births_all"]
                    for k, rb in enumerate(stored_all):
                        stored_rank = sum(1 for x in stored_all if x <= rb)
                        row = {"run": run.name, "C": s["C"], "boxsize": s["boxsize"], "trajectory": traj, "lift": Path(s["lift"]).name,
                               "n_samples": s["n_samples"], "dimension": s["dimension"], "stride": s["stride"], "sb_radius": s["sb_radius"],
                               "beta1_Y": s["beta1_Y"], "r_max": s["r_max"], "field": f, "reported_radius": rb,
                               "what": f"stored birth {k + 1} of {len(stored_all)}"}
                        rc = by.get((rb, "curve", "literal"))
                        row["package_violations"] = int(rc["package_violations"]) if rc else ""
                        row["n_consecutive_pairs"] = s["n_edges_consecutive"]
                        row["bound_h"] = h
                        row["closing_pair"] = s["closing_pair_distance"]
                        row["flag_below_bound"] = rb <= h
                        row["full_loop_segment_with_violating_pair"] = (f"1/1" if (rc and int(rc["package_violations"]) > 0) else "0/1")
                        row["smallest_stored_radius_above_bound"] = r_above
                        row["stored_rank"] = stored_rank
                        for mp in maps:
                            sfx = "" if mp == "literal" else "_corrected"
                            for mode in ("curve", "split", "cloud"):
                                rr = by.get((rb, mode, mp))
                                row[f"{mode}{sfx}_rank"] = int(rr[f"rank_{f}"]) if rr else ""
                                row[f"{mode}{sfx}_components"] = int(rr["n_components"]) if rr else ""
                        # births of each mode (literal map), and the rank at r allowing a relative tolerance of 1e-12 (equal corner chords of the
                        # exact-suspension lifts differ by a few 1e-16 after rounding, so a mode can miss a tie at r by that amount)
                        for mode in ("curve", "split", "cloud"):
                            bm = next((births(x["births"]) for x in bth if x["mode"] == mode and x["map"] == "literal" and x["field"] == f), [])
                            row[f"{mode}_births"] = ";".join(g(x, 10) for x in bm)
                            row[f"{mode}_rank_tol"] = sum(1 for x in bm if x <= rb * (1 + 1e-12))
                            nearest = [x for x in bm if x > rb]
                            row[f"{mode}_next_birth_minus_r"] = (min(nearest) - rb) if nearest else ""
                        ra = {(r["mode"], r["map"]): r for r in grid if r["field"] == f and abs(float(r["radius"]) - r_above) < 1e-15}
                        row["stored_rank_at_r_above"] = int(ra[("curve", "literal")]["stored_rank"]) if ("curve", "literal") in ra else ""
                        for mode in ("curve", "split", "cloud"):
                            x = ra.get((mode, "literal"))
                            row[f"{mode}_rank_at_r_above"] = x["rank"] if x else ""
                        if not row["flag_below_bound"]:
                            cl = "a"
                        else:
                            rep = [m for m in ("split", "cloud") if row.get(f"{m}_rank") == stored_rank]
                            rep_tol = [m for m in ("split", "cloud") if row.get(f"{m}_rank_tol") == stored_rank and m not in rep]
                            cl = "b" if (rep or rep_tol) else "c"
                            row["reproduced_by"] = ",".join(rep + [m + " (tie within 1e-12 relative)" for m in rep_tol])
                        row["class"] = cl
                        rows.append(row)
                    # grid radii below the bound
                    gl = [r for r in grid if r["field"] == f and r["map"] == "literal"]
                    below = sorted({float(r["radius"]) for r in gl if r["below_bound"] == "true"})
                    diff = {m: sum(1 for r in gl if r["mode"] == m and r["below_bound"] == "true" and r["rank"] != "NA" and int(r["rank"]) != int(r["stored_rank"])) for m in ("curve", "split", "cloud")}
                    diff_all = {m: sum(1 for r in gl if r["mode"] == m and r["rank"] != "NA" and int(r["rank"]) != int(r["stored_rank"])) for m in ("curve", "split", "cloud")}
                    na = sum(1 for r in gl if r["mode"] == "cloud" and r["rank"] == "NA")
                    diff_above = {m: sum(1 for r in gl if r["mode"] == m and r["below_bound"] != "true" and r["rank"] != "NA" and int(r["rank"]) != int(r["stored_rank"])) for m in ("curve", "split", "cloud")}
                    n_above = len({float(r["radius"]) for r in gl if r["below_bound"] != "true" and r["rank"] != "NA"})
                    grids.append({"run": run.name, "boxsize": s["boxsize"], "trajectory": traj, "field": f, "n_grid": len({float(r['radius']) for r in gl}),
                                  "n_grid_below_bound": len(below), "grid_below_bound": (f"{g(min(below), 5)} to {g(max(below), 5)}" if below else ""),
                                  "stored_ranks_below_bound": ", ".join(f"rank {k}: {v}" for k, v in sorted(__import__('collections').Counter(int(r["stored_rank"]) for r in gl if r["mode"] == "curve" and r["below_bound"] == "true").items())),
                                  "cells_differing_below_bound_curve": diff["curve"], "cells_differing_below_bound_split": diff["split"], "cells_differing_below_bound_cloud": diff["cloud"],
                                  "cells_differing_all_split": diff_all["split"], "cells_differing_all_cloud": diff_all["cloud"], "cells_not_computed": na,
                                  "n_grid_above_bound_computed": n_above, "cells_differing_above_bound_curve": diff_above["curve"],
                                  "cells_differing_above_bound_split": diff_above["split"], "cells_differing_above_bound_cloud": diff_above["cloud"]})
                # integer events
                ip = bdir / f"{traj}_integer_events.csv"
                if ip.exists():
                    ev = read_csv(ip)
                    rec = {"run": run.name, "boxsize": s["boxsize"], "trajectory": traj, "bound_h": h}
                    stored = val.get("Z_gcd_sequence", {}).get("stored", [])
                    rec["stored"] = "; ".join(f"{int(x[1])} from {g(x[0])}{' (below bound)' if x[0] <= h else ''}" for x in stored)
                    for mode in ("curve", "split", "cloud"):
                        e = [r for r in ev if r["mode"] == mode and r["map"] == "literal"]
                        rec[mode] = "; ".join(f"{r['gcd_after']} from {g(float(r['threshold']))}{' (below bound)' if float(r['threshold']) <= h else ''}" for r in e)
                        above = [r for r in e if float(r["threshold"]) > h]
                        at_h = [r for r in e if float(r["threshold"]) <= h]
                        rec[f"{mode}_gcd_at_bound"] = at_h[-1]["gcd_after"] if at_h else "0"
                    ints.append(rec)
    return rows, grids, ints, runs


def subsegment_rows():
    rows = []
    for run in sorted(ROOT.glob("subsegments_*")):
        sp = run / "summary.json"
        if not sp.exists():
            continue
        s = json.loads(sp.read_text())
        h = s["max_consecutive_distance_package"]
        cnt = read_csv(run / "rank_ge1_counts.csv")
        segs = read_csv(run / "segments_modes.csv")
        for f in sorted({r["field"] for r in cnt}, key=lambda x: int(x[1:])):
            for r in s["report_radii"]:
                sel = [x for x in cnt if x["field"] == f and abs(float(x["radius"]) - r) < 1e-12 and x["map"] == "literal"]
                durs = sorted({float(x["target_duration"]) for x in sel})
                def series(mode, key):
                    return ", ".join(next(x[key] for x in sel if x["mode"] == mode and float(x["target_duration"]) == D) for D in durs)
                nseg = len({(x["run"], x["target_duration"]) for x in segs if x["field"] == f})
                row = {"run": run.name, "lift": Path(s["lift"]).name, "n_samples": s["n_samples"], "dimension": s["dimension"], "stride": s["stride"],
                       "boxsize": s["boxsize"], "sb_radius": s["sb_radius"], "C": s["C"], "beta1_Y": s["beta1_Y"], "field": f, "reported_radius": r,
                       "package_violations_full_lift": s["package_violations_full_lift"][str(r)], "bound_h": h, "flag_below_bound": r <= h,
                       "segments_with_violating_pair": f"{s['segments_with_violating_pair'][str(r)]}/{s['n_segments']}",
                       "stored_runs_rank_ge1_by_duration": series("curve", "stored_runs_rank_ge1"),
                       "curve_runs_rank_ge1_by_duration": series("curve", "runs_rank_ge1"),
                       "split_runs_rank_ge1_by_duration": series("split", "runs_rank_ge1"),
                       "cloud_runs_rank_ge1_by_duration": series("cloud", "runs_rank_ge1"),
                       "n_segments_field": nseg,
                       "validation_curve_births": f"{s['validation_curve_literal_births_vs_stored']['n_equal']}/{s['validation_curve_literal_births_vs_stored']['n']}",
                       "n_sb_branch": s["edge_map_report"]["n_sb_branch"]}
                # per segment agreement of ranks at r
                ri = s["report_radii"].index(r)
                key = f"rank_r{r}"
                skey = f"stored_rank_r{r}"
                for mode in ("curve", "split", "cloud"):
                    xs = [x for x in segs if x["field"] == f and x["mode"] == mode and x["map"] == "literal"]
                    row[f"{mode}_segments_rank_equal_stored"] = f"{sum(1 for x in xs if x[key] == x[skey])}/{len(xs)}"
                row["class"] = "a" if r > h else "flagged"
                rows.append(row)
    return rows


def md_table(rows, cols, head=None):
    head = head or cols
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(g(r.get(c, "")) if not isinstance(r.get(c, ""), bool) else ("yes" if r.get(c) else "no") for c in cols) + " |")
    return "\n".join(out)


def write_csv(path, rows):
    if not rows:
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    lifts = load_lifts()
    lt = lifts_table(lifts)
    fl, grids, ints, runs = full_loop_rows()
    ss = subsegment_rows()
    write_csv(ROOT / "lifts_table.csv", lt)
    write_csv(ROOT / "rows_full_loop.csv", fl)
    write_csv(ROOT / "rows_subsegments.csv", ss)
    write_csv(ROOT / "grid_radii_below_bound.csv", grids)
    write_csv(ROOT / "integer_index_sequences.csv", ints)
    write_csv(ROOT / "runs_validation.csv", runs)
    parts = []
    parts.append("## Table 1. Lifts: consecutive distances (T1, consecutive_report.jl)\n")
    parts.append("Bound = the package's max_consecutive_distance (consecutive pairs (k, k+1), k < N; the closing pair of a closed loop is not among them). No lift has a seam or jump edge: every arc to bridge and bridge to arc transition goes through corner-fill samples, so those edges are in the class corner_fill. pos and dir are the position part |p - q| and the direction part C |u - w| at the largest edge of the class.\n")
    parts.append(md_table(lt, ["lift", "C", "n_samples", "dimension", "stride", "bound_max_consecutive_d_C", "class_of_largest_edge",
                               "flow_max", "flow_pos_at_max", "flow_dir_at_max", "cylinder_max", "cylinder_pos_at_max", "cylinder_dir_at_max",
                               "corner_fill_max", "corner_fill_pos_at_max", "corner_fill_dir_at_max", "seam_n", "jump_n"],
                          ["lift", "C", "N", "dim", "stride", "bound", "largest class", "flow max", "pos", "dir", "cylinder max", "pos", "dir", "corner-fill max", "pos", "dir", "seam edges", "jump edges"]))
    parts.append("\n## Table 2. Validation of mode curve against the stored E4 runs\n")
    parts.append(md_table(runs, ["run", "boxsize", "trajectory", "beta1_Y", "emax", "n_edges", "validation", "max_box_distance_all_edges", "n_sb_branch", "n_annotation_differs", "endpoint_box_missing", "mapping_errors"],
                          ["run", "b", "trajectory", "beta1(Y)", "emax", "edges mapped", "curve = stored (births, grid, Z)", "max box distance", "edges in sb branch", "annotation differs (literal vs corrected)", "endpoint box not in Y", "mapping errors"]))
    parts.append("\n## Table 3. Full-loop runs: one row per run (field) and reported radius (each stored birth)\n")
    parts.append("viol = package curve_hypothesis_violations at r (pairs with d_C >= r, out of the consecutive pairs of the loop). flag = r <= bound. r_above = smallest stored grid radius above the bound. Ranks: stored, then modes curve, split, cloud (literal map; the corrected map is identical where Table 2 shows no edge in the sb branch); comp = number of components of the graph at r in that mode. class: a = above the bound; b = flagged, reproduced by split or cloud (listed); c = flagged, not reproduced.\n")
    parts.append(md_table(fl, ["run", "boxsize", "trajectory", "n_samples", "beta1_Y", "r_max", "field", "reported_radius", "package_violations", "n_consecutive_pairs", "bound_h", "flag_below_bound",
                               "full_loop_segment_with_violating_pair", "smallest_stored_radius_above_bound", "stored_rank", "curve_rank", "split_rank", "split_components", "cloud_rank", "cloud_components", "split_births", "cloud_births",
                               "stored_rank_at_r_above", "split_rank_at_r_above", "cloud_rank_at_r_above", "class", "reproduced_by"],
                          ["run", "b", "traj", "N", "beta1(Y)", "r_max", "field", "r", "viol", "pairs", "bound", "flag", "segment with violating pair", "r_above", "stored", "curve", "split", "comp", "cloud", "comp", "split births", "cloud births", "stored at r_above", "split at r_above", "cloud at r_above", "class", "reproduced by"]))
    parts.append("\n## Table 4. Stored rank-against-radius grids: radii below the bound\n")
    parts.append(md_table(grids, ["run", "boxsize", "trajectory", "field", "n_grid", "n_grid_below_bound", "grid_below_bound", "stored_ranks_below_bound", "cells_differing_below_bound_split", "cells_differing_below_bound_cloud", "n_grid_above_bound_computed", "cells_differing_above_bound_split", "cells_differing_above_bound_cloud", "cells_not_computed"],
                          ["run", "b", "traj", "field", "grid radii", "below bound", "those radii", "stored ranks there", "split differs (below)", "cloud differs (below)", "radii above bound computed", "split differs (above)", "cloud differs (above)", "cells not computed (r > emax, rank < beta1)"]))
    parts.append("\n## Table 5. Integer index (gcd of the integer classes of the cycles born up to t), beta1(Y) = 1\n")
    parts.append(md_table(ints, ["run", "boxsize", "trajectory", "bound_h", "stored", "curve", "split", "cloud", "split_gcd_at_bound", "cloud_gcd_at_bound"],
                          ["run", "b", "traj", "bound", "stored (package, one class per component)", "curve", "split", "cloud", "split gcd at t = bound", "cloud gcd at t = bound"]))
    parts.append("\n## Table 6. Subsegment runs: one row per run, field and reported threshold\n")
    parts.append(md_table(ss, ["run", "lift", "n_samples", "dimension", "stride", "boxsize", "sb_radius", "C", "beta1_Y", "field", "reported_radius", "package_violations_full_lift", "bound_h", "flag_below_bound",
                               "segments_with_violating_pair", "stored_runs_rank_ge1_by_duration", "curve_runs_rank_ge1_by_duration", "split_runs_rank_ge1_by_duration", "cloud_runs_rank_ge1_by_duration",
                               "curve_segments_rank_equal_stored", "split_segments_rank_equal_stored", "cloud_segments_rank_equal_stored", "validation_curve_births", "n_sb_branch", "class"],
                          ["run", "lift", "N", "dim", "stride", "b", "sb_radius", "C", "beta1(Y)", "field", "t", "viol (whole lift)", "bound", "flag", "segments with violating pair", "stored runs with rank >= 1 (durations 0.5:0.5:8)", "curve", "split", "cloud", "curve = stored", "split = stored", "cloud = stored", "curve births = stored", "sb branch edges", "class"]))
    (ROOT / "tables.md").write_text("\n".join(parts) + "\n")
    n_flag = sum(1 for r in fl if r["flag_below_bound"])
    print(f"full-loop rows {len(fl)} (flagged {n_flag}: b {sum(1 for r in fl if r['class'] == 'b')}, c {sum(1 for r in fl if r['class'] == 'c')}), subsegment rows {len(ss)}, runs {len(runs)}, validation failures {sum(1 for r in runs if not r['validation'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
