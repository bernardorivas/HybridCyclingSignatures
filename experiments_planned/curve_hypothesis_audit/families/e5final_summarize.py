"""E5 final (2026-11-19): tables of the E5 audit (watcher outputs) and of the field reruns (e5final_driver.py).

Reads only. Writes into E5_final_2026-11-19/summary/ (refuses existing files):
  runs.csv            one row per lane, experiment and seed: bound, class, stored radius and its category,
                      first threshold above the bound, onsets per mode and field, beta_1(Y) per field
  counts_by_length.csv  every count: lane, experiment, seed, threshold, source, field, mode, length, n, rank-one
  validation.csv      F_2 rerun against the watcher's F_2 outputs and the stored package counts
  field_grid.csv      per run and field: grid and ext-grid cells above the bound that differ from F_2
  spread.json         distributions over seeds per lane and experiment, and the lane comparison per seed
  summary.json        everything above in one file
    python e5final_summarize.py [SUMMARY_DIR]   (default E5_final_2026-11-19/summary; another folder for a test)

Conventions: t is the package threshold, the offset radius is r = t/2 and the bound h converts to h/2. The bound
is the package's max_consecutive_distance (watcher T1). Category of a stored result (curve-hypothesis-audit.md,
section (b)): (a) t > h; below the bound (b-cloud) when the cloud onset / final equals the stored one, (b-split)
when only split does, (c) otherwise, and "rank 0 forced" when beta_1(Y) = 0. Rank one: rank exactly 1 at t; every
run has beta_1(Y) <= 1, so this is rank >= 1. 95-percent onset: smallest length with rank one in >= 95 percent.
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
OUTPUTS = CODE / "experiments_planned/outputs"
WATCH = OUTPUTS / "curve_hypothesis_audit_2026-11-18/E5"
OUT = OUTPUTS / "curve_hypothesis_audit_2026-11-18/E5_final_2026-11-19"
LANES = ("matched_gpu", "matched_cpu")
EXPS = ("rimless", "phi007", "phi_3")
SEEDS = (1, 2, 3, 4, 5)
FIELDS = (2, 43, 3)
CITED = {"rimless": [0.275], "phi007": [0.28, 0.435], "phi_3": []}
TOL = 1e-9


def read_heatmap(p: Path):
    with open(p) as fh:
        rows = list(csv.reader(fh))
    lens = [int(x) for x in rows[0][1:]]
    return lens, [(float(r[0]), [int(x) for x in r[1:]]) for r in rows[1:]]


def heat_row(tab, r):
    for x, row in tab:
        if abs(x - r) <= TOL:
            return row
    return None


def rank_at_radius(p: Path, r: float):
    lens, n, c = [], [], []
    with open(p) as fh:
        for x in csv.DictReader(fh):
            if abs(float(x["radius"]) - r) <= TOL:
                lens.append(int(x["segment_length"]))
                n.append(int(x["n_segments"]))
                c.append(int(x["rank1"]))
    return (lens, n, c) if lens else None


def read_births(p: Path) -> dict:
    out = {}
    with open(p) as fh:
        for x in csv.DictReader(fh):
            s = x["births"].strip()
            b = [float(v) for v in s.replace(";", " ").replace(",", " ").split()] if s else []
            out[(int(x["segment_length"]), int(x["run_index"]))] = sorted(b)
    return out


def onset(lens, n, c):
    for L, m, k in zip(lens, n, c):
        if m and k / m >= 0.95:
            return L
    return None


def window_of(lens, n, c):
    """Lengths whose count is neither 0 nor full."""
    return [L for L, m, k in zip(lens, n, c) if 0 < k < m]


def bound_class(cm: dict, bound: float) -> str:
    best = None
    for k, v in cm.items():
        if k in ("all", "seam"):
            continue
        if abs(v["d_C_max"] - bound) <= 1e-12:
            best = k
    if best is None:
        return "?"
    v = cm[best]
    part = "direction" if v["direction_at_argmax"] >= v["position_at_argmax"] else "position"
    return f"{best} ({part} part)"


def category(status_res: dict, beta1: int) -> str:
    pr = status_res["per_radius"][0]
    if not pr["below_bound"]:
        return "(a)"
    if beta1 == 0:
        return "rank 0 forced by beta_1(Y) = 0"
    st = (pr["stored"]["rank1_onset_95pct"], pr["stored"]["final_rank1_fraction"])
    cl = (pr["modes"]["cloud_literal"]["rank1_onset_95pct"], pr["modes"]["cloud_literal"]["final_rank1_fraction"])
    sp = (pr["modes"]["split_literal"]["rank1_onset_95pct"], pr["modes"]["split_literal"]["final_rank1_fraction"])
    # the stored counts against the mode counts at every length, for a stricter reading
    same_cloud = pr["stored"]["rank1_counts"] == pr["modes"]["cloud_literal"]["rank1_counts"]
    same_split = pr["stored"]["rank1_counts"] == pr["modes"]["split_literal"]["rank1_counts"]
    if st == cl:
        return "(b-cloud)" + ("" if same_cloud else " by onset / final only")
    if st == sp:
        return "(b-split)" + ("" if same_split else " by onset / final only")
    return "(c)"


def fmt(x):
    return "none" if x is None else x


def main(sdir: Path | None = None) -> None:
    sdir = sdir or OUT / "summary"
    sdir.mkdir(exist_ok=True)
    for name in ("runs.csv", "counts_by_length.csv", "validation.csv", "field_grid.csv", "spread.json", "summary.json"):
        if (sdir / name).exists():
            raise SystemExit(f"{sdir / name} exists; move it aside first")
    runs, counts, valid, fgrid = [], [], [], []
    for lane in LANES:
        for exp in EXPS:
            for seed in SEEDS:
                wdir = WATCH / lane / exp / f"seed_{seed:03d}"
                fdir = OUT / lane / exp / f"seed_{seed:03d}"
                st = json.loads((wdir / "status.json").read_text()) if (wdir / "status.json").exists() else None
                if not st or st.get("status") != "done":
                    runs.append({"lane": lane, "experiment": exp, "seed": seed, "watcher_status": None if not st else st.get("status")})
                    continue
                res = st["results"]
                meta = st["stored_metadata"]
                beta1 = int(meta["beta1_Y"])
                h = float(res["bound"])
                t_s = float(meta["eval_radius"])
                pr0 = res["per_radius"][0]
                pr1 = res["per_radius"][1] if len(res["per_radius"]) > 1 else None
                t1 = float(res["first_radius_above_bound"]["radius"])
                lens = [int(x) for x in meta["segment_lengths"].split(",")]
                nrun = int(meta["n_runs"])
                nn = [nrun] * len(lens)
                row = {"lane": lane, "experiment": exp, "seed": seed, "watcher_status": "done",
                       "n_samples": res["n_samples"], "boxsize": res["boxsize"], "C": res["C"], "beta1_Y_package": beta1,
                       "bound_h": h, "h_over_2": h / 2, "bound_class": bound_class(res["class_maxima"], h),
                       "n_consecutive_pairs": res["n_consecutive_pairs"], "stored_grid_max": res["stored_grid_max"],
                       "stored_grid_has_threshold_above_bound": res["smallest_stored_radius_above_bound"] is not None,
                       "stored_t": t_s, "stored_r": t_s / 2, "stored_violations": pr0.get("package_violations"),
                       "stored_category": category(res, beta1),
                       "stored_onset_final": f"{fmt(pr0['stored']['rank1_onset_95pct'])} / {pr0['stored']['final_rank1_fraction']}",
                       "stored_split_onset_final": f"{fmt(pr0['modes']['split_literal']['rank1_onset_95pct'])} / {pr0['modes']['split_literal']['final_rank1_fraction']}",
                       "stored_cloud_onset_final": f"{fmt(pr0['modes']['cloud_literal']['rank1_onset_95pct'])} / {pr0['modes']['cloud_literal']['final_rank1_fraction']}",
                       "t1": t1, "r1": t1 / 2, "t1_grid": res["first_radius_above_bound"]["grid"], "t1_margin": t1 - h,
                       "annotation_differs_between_maps": res.get("n_edges_annotation_differs_between_maps"),
                       "t3_variant": st["t3_variant"]}
                # watcher counts at t1 (F_2, all modes, both maps)
                if pr1 is not None:
                    for m, v in pr1["modes"].items():
                        counts.append({"lane": lane, "experiment": exp, "seed": seed, "t": t1, "source": "watcher", "field": 2,
                                       "mode": m, "counts": v["rank1_counts"], "lens": lens, "n": nn})
                        row[f"t1_onset_F2_watcher_{m}"] = v["rank1_onset_95pct"]
                    if (pr1.get("stored") or {}).get("rank1_counts") is not None:
                        counts.append({"lane": lane, "experiment": exp, "seed": seed, "t": t1, "source": "package_stored",
                                       "field": 2, "mode": "package", "counts": pr1["stored"]["rank1_counts"], "lens": lens, "n": nn})
                        row["t1_onset_package_stored"] = pr1["stored"]["rank1_onset_95pct"]
                # beta_1(Y) by field
                bj = fdir / "beta1_Y_by_field.json"
                if bj.exists():
                    B = json.loads(bj.read_text())
                    row["Y_boxes_edges_triangles"] = f"{B.get('n_boxes')}/{B.get('n_edges')}/{B.get('n_triangles')}"
                    row["cocycle_h1_d2_zero_over_Z"] = B.get("cocycle_h1_d2_zero_over_Z")
                    for f in FIELDS:
                        val = B.get("fields", {}).get(f"F_{f}")
                        row[f"beta1_Y_F{f}"] = None if val is None else val["beta_1_Y"]
                        row[f"annotation_faithful_F{f}"] = None if val is None else val["annotation_faithful"]
                # field reruns
                inputs = json.loads((fdir / "inputs.json").read_text()) if (fdir / "inputs.json").exists() else None
                thresholds = inputs["radii"] if inputs else [t1]
                row["thresholds_rerun"] = json.dumps(thresholds)
                row["cited_below_bound"] = json.dumps([t for t in CITED[exp] if t <= h])
                births2 = {}
                for f in FIELDS:
                    t3 = fdir / f"F{f}"
                    if not (t3 / "modes_summary.json").exists():
                        continue
                    ms = json.loads((t3 / "modes_summary.json").read_text())
                    row[f"F{f}_beta1_Y_package"] = ms["beta1_Y"]
                    row[f"F{f}_edge_max"] = ms["edge_max"]
                    row[f"F{f}_n_unmapped"] = json.dumps(ms["n_unmapped_edges"])
                    tri = [x for x in ms.get("triangles", []) if isinstance(x, dict)]
                    row[f"F{f}_triangles_nonzero"] = json.dumps([(x.get("kind"), x.get("map"), x.get("radius"), x.get("n_nonzero", x.get("nonzero")), x.get("n_sampled", x.get("n"))) for x in tri])[:300]
                    for mode in ("curve", "cloud"):
                        v = f"{mode}_corrected"
                        for t in thresholds:
                            got = rank_at_radius(t3 / f"rank_at_radius_{v}.csv", t)
                            if got is None:
                                continue
                            L, n, c = got
                            counts.append({"lane": lane, "experiment": exp, "seed": seed, "t": t, "source": "rerun", "field": f,
                                           "mode": v, "counts": c, "lens": L, "n": n})
                            key = "t1" if abs(t - t1) <= TOL else f"t{t}"
                            row[f"{key}_onset_F{f}_{v}"] = onset(L, n, c)
                            row[f"{key}_total_F{f}_{v}"] = sum(c)
                        births = read_births(t3 / f"births_{v}.csv")
                        if f == 2:
                            births2[v] = births
                        elif v in births2:
                            ndiff = sum(1 for k in births if births[k] != births2[v].get(k))
                            row[f"F{f}_{v}_segments_births_differ_from_F2"] = ndiff
                    # grid and ext-grid cells above the bound that differ from F_2
                    if f != 2 and (fdir / "F2" / "modes_summary.json").exists():
                        for mode in ("curve", "cloud"):
                            for g in ("grid", "ext"):
                                a, b = fdir / "F2" / f"rank_heatmap_{mode}_corrected_{g}_rank1.csv", t3 / f"rank_heatmap_{mode}_corrected_{g}_rank1.csv"
                                if not (a.exists() and b.exists()):
                                    continue
                                la, ta = read_heatmap(a)
                                lb, tb = read_heatmap(b)
                                cells = diff = cells_above = diff_above = 0
                                for (ra, xa), (rb, xb) in zip(ta, tb):
                                    for u, w in zip(xa, xb):
                                        cells += 1
                                        diff += u != w
                                        if ra > h:
                                            cells_above += 1
                                            diff_above += u != w
                                fgrid.append({"lane": lane, "experiment": exp, "seed": seed, "field": f, "mode": mode, "grid": g,
                                              "cells": cells, "cells_differ": diff, "cells_above_bound": cells_above,
                                              "cells_above_bound_differ": diff_above})
                # validation of the F_2 rerun against the watcher (counts at t1 and births up to the common edge max)
                if (fdir / "F2" / "modes_summary.json").exists() and pr1 is not None:
                    ms2 = json.loads((fdir / "F2" / "modes_summary.json").read_text())
                    wt3 = Path(st["t3_dir"])
                    wms = json.loads((wt3 / "modes_summary.json").read_text())
                    emax = min(float(ms2["edge_max"]), float(wms["edge_max"]))
                    for v in ("curve_corrected", "cloud_corrected"):
                        mine = rank_at_radius(fdir / "F2" / f"rank_at_radius_{v}.csv", t1)
                        theirs = pr1["modes"][v]["rank1_counts"]
                        bm = read_births(fdir / "F2" / f"births_{v}.csv")
                        bw = read_births(wt3 / f"births_{v}.csv")
                        keys = sorted(set(bm) | set(bw))
                        neq = sum(1 for k in keys if [x for x in bm.get(k, []) if x <= emax] == [x for x in bw.get(k, []) if x <= emax])
                        rec = {"lane": lane, "experiment": exp, "seed": seed, "variant": v, "t1": t1,
                               "counts_equal_watcher_at_t1": mine is not None and mine[2] == theirs,
                               "births_compared_up_to": emax, "segments": len(keys), "segments_identical_births": neq}
                        if (pr1.get("stored") or {}).get("rank1_counts") is not None and v == "curve_corrected":
                            rec["curve_equals_package_stored_at_t1"] = mine is not None and mine[2] == pr1["stored"]["rank1_counts"]
                        # stored package counts at the cited thresholds on the stored grid (phi007)
                        if v == "curve_corrected":
                            heat1 = Path(st["run"]["data_dir"]) / f"subsegments_{st['run']['base']}_rank_heatmap_rank1.csv"
                            pl, ptab = read_heatmap(heat1)
                            for t in thresholds:
                                prow = heat_row(ptab, t)
                                m2 = rank_at_radius(fdir / "F2" / f"rank_at_radius_{v}.csv", t)
                                if prow is not None and m2 is not None:
                                    rec[f"curve_equals_package_stored_at_{t}"] = m2[2] == prow
                                    counts.append({"lane": lane, "experiment": exp, "seed": seed, "t": t, "source": "package_stored",
                                                   "field": 2, "mode": "package", "counts": prow, "lens": pl, "n": [nrun] * len(pl)})
                        valid.append(rec)
                runs.append(row)
    # spread over seeds
    spread = {}
    for lane in LANES:
        for exp in EXPS:
            R = [r for r in runs if r["lane"] == lane and r["experiment"] == exp and r.get("watcher_status") == "done"]
            def dist(key):
                xs = [r.get(key) for r in R]
                ys = [x for x in xs if isinstance(x, (int, float))]
                return {"values": xs, "min": min(ys) if ys else None, "median": statistics.median(ys) if ys else None,
                        "max": max(ys) if ys else None, "n_none": sum(1 for x in xs if x is None)}
            spread[f"{lane}/{exp}"] = {"seeds": [r["seed"] for r in R], "bound_h": dist("bound_h"), "t1": dist("t1"),
                                       "onset_t1_F43_cloud": dist("t1_onset_F43_cloud_corrected"),
                                       "onset_t1_F2_cloud": dist("t1_onset_F2_cloud_corrected"),
                                       "onset_t1_F43_curve": dist("t1_onset_F43_curve_corrected"),
                                       **{f"onset_{t}_F43_cloud": dist(f"t{t}_onset_F43_cloud_corrected") for t in CITED[exp]},
                                       **{f"onset_{t}_F2_cloud": dist(f"t{t}_onset_F2_cloud_corrected") for t in CITED[exp]},
                                       "bound_class": [r.get("bound_class") for r in R], "beta1_Y": [r.get("beta1_Y_package") for r in R]}
    lanecmp = []
    for exp in EXPS:
        for seed in SEEDS:
            g = next((r for r in runs if r["lane"] == "matched_gpu" and r["experiment"] == exp and r["seed"] == seed), None)
            c = next((r for r in runs if r["lane"] == "matched_cpu" and r["experiment"] == exp and r["seed"] == seed), None)
            if not g or not c or g.get("watcher_status") != "done" or c.get("watcher_status") != "done":
                lanecmp.append({"experiment": exp, "seed": seed, "complete": False})
                continue
            rec = {"experiment": exp, "seed": seed, "complete": True, "h_gpu": g["bound_h"], "h_cpu": c["bound_h"],
                   "h_diff": g["bound_h"] - c["bound_h"], "class_gpu": g["bound_class"], "class_cpu": c["bound_class"],
                   "t1_gpu": g["t1"], "t1_cpu": c["t1"], "beta1_gpu": g["beta1_Y_package"], "beta1_cpu": c["beta1_Y_package"],
                   "stored_gpu": g["stored_onset_final"], "stored_cpu": c["stored_onset_final"],
                   "cat_gpu": g["stored_category"], "cat_cpu": c["stored_category"],
                   "onset_t1_F43_cloud_gpu": g.get("t1_onset_F43_cloud_corrected"), "onset_t1_F43_cloud_cpu": c.get("t1_onset_F43_cloud_corrected")}
            for t in CITED[exp]:
                a = [x for x in counts if x["lane"] == "matched_gpu" and x["experiment"] == exp and x["seed"] == seed and x["source"] == "rerun" and x["field"] == 43 and x["mode"] == "cloud_corrected" and abs(x["t"] - t) <= TOL]
                b = [x for x in counts if x["lane"] == "matched_cpu" and x["experiment"] == exp and x["seed"] == seed and x["source"] == "rerun" and x["field"] == 43 and x["mode"] == "cloud_corrected" and abs(x["t"] - t) <= TOL]
                if a and b:
                    rec[f"F43_cloud_at_{t}_gpu_minus_cpu_by_length"] = [u - w for u, w in zip(a[0]["counts"], b[0]["counts"])]
                    rec[f"F43_cloud_at_{t}_onset_gpu_cpu"] = [onset(a[0]["lens"], a[0]["n"], a[0]["counts"]), onset(b[0]["lens"], b[0]["n"], b[0]["counts"])]
            lanecmp.append(rec)
    # files
    keys = sorted({k for r in runs for k in r}, key=lambda k: (k not in runs[0], k))
    with open(sdir / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in runs:
            w.writerow(r)
    with open(sdir / "counts_by_length.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lane", "experiment", "seed", "t", "r", "source", "field", "mode", "segment_length", "n_segments", "rank1", "onset_95", "partial_window"])
        for x in counts:
            on = onset(x["lens"], x["n"], x["counts"])
            win = window_of(x["lens"], x["n"], x["counts"])
            for L, m, c in zip(x["lens"], x["n"], x["counts"]):
                w.writerow([x["lane"], x["experiment"], x["seed"], x["t"], x["t"] / 2, x["source"], x["field"], x["mode"], L, m, c, on,
                            f"{win[0]}-{win[-1]}" if win else ""])
    for name, rows in (("validation.csv", valid), ("field_grid.csv", fgrid)):
        ks = sorted({k for r in rows for k in r}) if rows else ["empty"]
        with open(sdir / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ks)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    (sdir / "spread.json").write_text(json.dumps({"spread": spread, "lane_comparison": lanecmp}, indent=1))
    (sdir / "summary.json").write_text(json.dumps({"runs": runs, "validation": valid, "field_grid": fgrid, "spread": spread,
                                                    "lane_comparison": lanecmp}, indent=1, default=str))
    print(f"wrote {sdir}: {len(runs)} runs, {len(counts)} count rows, {len(valid)} validation rows, {len(fgrid)} field-grid rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
