"""E5b final (2026-11-19): tables of the E5b audit (watcher outputs) and of the field reruns (e5bfinal_driver.py).

The method of e5final_summarize.py (E5), for the two E5b arms and the experiments rimless, phi007, phi_3
(encoder JVP tangents) and phi_3_fd (finite-difference tangents). Reads only. Writes into
E5b_final_2026-11-19/summary/ (refuses existing files):
  runs.csv              one row per arm, experiment and seed: bound, class, stored threshold and its category,
                        first threshold above the bound and its source, onsets per mode and field, beta_1(Y)
  counts_by_length.csv  every count: lane, experiment, seed, t, r, source, field, mode, rank (1, 2 or ge1), length
  validation.csv        F_2 rerun against the watcher's F_2 outputs and the stored package counts
  field_grid.csv        per run and field: grid and ext-grid cells above the bound that differ from F_2
  spread.json           distributions over seeds per arm and experiment, and the arm comparison per seed
  summary.json          everything above in one file
    python e5bfinal_summarize.py [SUMMARY_DIR]

Conventions (as E5): t is the package threshold, r = t/2, the bound h converts to h/2, h is the package's
max_consecutive_distance (watcher T1). Category of a stored result: (a) t > h; below the bound (b-cloud) when
the cloud onset / final equals the stored one, (b-split) when only split does, (c) otherwise, and "rank 0
forced" when beta_1(Y) = 0. Rank one: rank exactly 1 at t. Where beta_1(Y) = 2 the counts of rank 2 and of
rank >= 1 are given too. 95-percent onset: smallest length with the property in >= 95 percent of the segments.
Where the watcher has no threshold above the bound (ext grid dropped for memory), the watcher-type counts at
t1 (modes curve, split, cloud, both maps, F_2) come from the F_2 rerun of this step (source rerun_full).
"""
from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5bfinal_driver as DRV  # noqa: E402

OUT = DRV.OUT
WATCH = DRV.WATCH
LANES = tuple(DRV.LANES)
EXPS = DRV.EXPS
SEEDS = DRV.SEEDS
FIELDS = DRV.FIELDS
CITED = DRV.CITED
TOL = 1e-9
WMODES = ("curve_literal", "curve_corrected", "split_literal", "split_corrected", "cloud_literal", "cloud_corrected")


def read_heatmap(p: Path):
    with open(p) as fh:
        rows = list(csv.reader(fh))
    lens = [int(x) for x in rows[0][1:]]
    return lens, [(float(r[0]), [int(float(x)) for x in r[1:]]) for r in rows[1:] if r]


def heat_row(tab, r):
    for x, row in tab:
        if abs(x - r) <= TOL:
            return row
    return None


def rank_at_radius(p: Path, r: float):
    """(lens, n, {k: counts}) at radius r, with k = 0..max_rank and 'ge1'."""
    if not p.exists():
        return None
    lens, n, by = [], [], {}
    with open(p) as fh:
        for x in csv.DictReader(fh):
            if "radius" not in x or abs(float(x["radius"]) - r) <= TOL:  # the stored file has one radius, no column
                lens.append(int(x["segment_length"]))
                n.append(int(x["n_segments"]) if "n_segments" in x else sum(int(x[k]) for k in x if k.startswith("rank")))
                for k in x:
                    if k.startswith("rank"):
                        by.setdefault(int(k[4:]), []).append(int(x[k]))
    if not lens:
        return None
    by["ge1"] = [m - c for m, c in zip(n, by[0])]
    return lens, n, by


def heat_counts(t3: Path, v: str, r: float, maxrank: int):
    """Counts by rank at r from the heatmaps (grid or ext) of a T3 folder."""
    for g in ("grid", "ext"):
        out = {}
        for k in range(maxrank + 1):
            f = t3 / f"rank_heatmap_{v}_{g}_rank{k}.csv"
            if not f.exists():
                break
            lens, tab = read_heatmap(f)
            row = heat_row(tab, r)
            if row is None:
                break
            out[k] = row
        if len(out) == maxrank + 1:
            n = [sum(out[k][i] for k in out) for i in range(len(lens))]
            out["ge1"] = [m - c for m, c in zip(n, out[0])]
            return lens, n, out
    return None


def counts_at(t3: Path, v: str, r: float, maxrank: int):
    return rank_at_radius(t3 / f"rank_at_radius_{v}.csv", r) or heat_counts(t3, v, r, maxrank)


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
    same_cloud = pr["stored"]["rank1_counts"] == pr["modes"]["cloud_literal"]["rank1_counts"]
    same_split = pr["stored"]["rank1_counts"] == pr["modes"]["split_literal"]["rank1_counts"]
    if st == cl:
        return "(b-cloud)" + ("" if same_cloud else " by onset / final only")
    if st == sp:
        return "(b-split)" + ("" if same_split else " by onset / final only")
    return "(c)"


def t3dir(fdir: Path, f: int):
    """The field rerun folder of a run: F<p> (full window), else F<p>_w200 (reduced window), else None."""
    for name in (f"F{f}", f"F{f}_w{DRV.RED_W}"):
        if (fdir / name / "modes_summary.json").exists():
            return fdir / name
    return None


def fmt(x):
    return "none" if x is None else x


def add_counts(counts, lane, exp, seed, t, source, field, mode, got):
    lens, n, by = got
    for k, c in by.items():
        if k == 0:
            continue
        counts.append({"lane": lane, "experiment": exp, "seed": seed, "t": t, "source": source, "field": field, "mode": mode,
                       "rank": k, "counts": c, "lens": lens, "n": n})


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
                maxrank = max(beta1, 1)
                h = float(res["bound"])
                t_s = float(meta["eval_radius"])
                pr0 = res["per_radius"][0]
                pr1 = res["per_radius"][1] if len(res["per_radius"]) > 1 else None
                inputs = json.loads((fdir / "inputs.json").read_text()) if (fdir / "inputs.json").exists() else DRV.run_info(lane, exp, seed)
                t1 = float(inputs["first"])
                lens = [int(x) for x in meta["segment_lengths"].split(",")]
                nrun = int(meta["n_runs"])
                wt3 = Path(st["t3_dir"]) if st.get("t3_dir") else None
                row = {"lane": lane, "experiment": exp, "seed": seed, "watcher_status": "done",
                       "n_samples": res["n_samples"], "boxsize": res["boxsize"], "C": res["C"], "beta1_Y_package": beta1,
                       "bound_h": h, "h_over_2": h / 2, "bound_class": bound_class(res["class_maxima"], h),
                       "class_maxima": json.dumps({k: round(v["d_C_max"], 4) for k, v in res["class_maxima"].items()}),
                       "n_consecutive_pairs": res["n_consecutive_pairs"], "stored_grid_max": res["stored_grid_max"],
                       "stored_t": t_s, "stored_r": t_s / 2, "stored_violations": pr0.get("package_violations"),
                       "stored_category": category(res, beta1),
                       "stored_onset_final": f"{fmt(pr0['stored']['rank1_onset_95pct'])} / {pr0['stored']['final_rank1_fraction']}",
                       "stored_split_onset_final": f"{fmt(pr0['modes']['split_literal']['rank1_onset_95pct'])} / {pr0['modes']['split_literal']['final_rank1_fraction']}",
                       "stored_cloud_onset_final": f"{fmt(pr0['modes']['cloud_literal']['rank1_onset_95pct'])} / {pr0['modes']['cloud_literal']['final_rank1_fraction']}",
                       "t1": t1, "r1": t1 / 2, "t1_source": inputs["t1_source"], "t1_margin": t1 - h,
                       "t1_over_boxsize": t1 / float(res["boxsize"]),
                       "annotation_differs_between_maps": res.get("n_edges_annotation_differs_between_maps"),
                       "watcher_unmapped": json.dumps(res.get("n_unmapped_edges")), "t3_variant": st["t3_variant"],
                       "watcher_validation": json.dumps(res.get("validation")),
                       "watcher_independent": json.dumps({k: (res.get("independent_check") or {}).get(k) for k in ("comparisons", "differing")})}
                # stored package result with ranks >= 1 and 2 (stored rank_at_radius)
                sp = rank_at_radius(Path(inputs["data_dir"]) / f"subsegments_{inputs['base']}_rank_at_radius.csv", t_s)
                if sp:
                    add_counts(counts, lane, exp, seed, t_s, "package_stored", 2, "package", sp)
                # where beta_1(Y) >= 2 the watcher's category (rank exactly 1) can miss a stored rank-2 result: the same
                # rule on the counts of rank >= 1 (stored package against the watcher's split and cloud, literal map)
                if beta1 >= 2 and sp and wt3 is not None:
                    def of(c, n):
                        return (onset(c[0], c[1], c[2]["ge1"]), round(c[2]["ge1"][-1] / c[1][-1], 6))
                    stg = of(sp, None)
                    row["stored_ge1_onset_final"] = f"{fmt(stg[0])} / {stg[1]}"
                    cat = "(c)"
                    for m in ("cloud_literal", "split_literal"):
                        got = rank_at_radius(wt3 / f"rank_at_radius_{m}.csv", t_s)
                        if got is None:
                            continue
                        mm = of(got, None)
                        row[f"stored_ge1_{m}_onset_final"] = f"{fmt(mm[0])} / {mm[1]}"
                        add_counts(counts, lane, exp, seed, t_s, "watcher", 2, m, got)
                        if mm == stg and cat == "(c)":
                            cat = "(b-cloud)" if m == "cloud_literal" else "(b-split)"
                    if not pr0["below_bound"]:
                        cat = "(a)"
                    row["stored_category_ge1"] = cat
                # watcher-type counts at t1, F_2, all modes and maps
                wsrc = None
                if pr1 is not None and wt3 is not None:
                    wsrc, wdir_t3 = "watcher", wt3
                elif t3dir(fdir, 2) is not None:
                    wsrc, wdir_t3 = "rerun_full", t3dir(fdir, 2)
                if wsrc:
                    for m in WMODES:
                        got = counts_at(wdir_t3, m, t1, maxrank)
                        if got is None:
                            continue
                        add_counts(counts, lane, exp, seed, t1, wsrc, 2, m, got)
                        row[f"t1_onset_F2_{wsrc}_{m}"] = onset(got[0], got[1], got[2][1])
                        if maxrank >= 2:
                            row[f"t1_onsetge1_F2_{wsrc}_{m}"] = onset(got[0], got[1], got[2]["ge1"])
                    if pr1 is not None:
                        for m, v in pr1["modes"].items():
                            got = counts_at(wdir_t3, m, t1, maxrank)
                            if got is not None and got[2][1] != v["rank1_counts"]:
                                row.setdefault("watcher_status_vs_heatmap_mismatch", []).append(m)
                row["t1_watcher_source"] = wsrc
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
                thresholds = inputs["radii"]
                row["thresholds_rerun"] = json.dumps(thresholds)
                row["cited_below_bound"] = json.dumps([t for t in CITED[exp] if t <= h])
                births2 = {}
                for f in FIELDS:
                    t3 = t3dir(fdir, f)
                    if t3 is None:
                        continue
                    row[f"F{f}_folder"] = t3.name
                    ms = json.loads((t3 / "modes_summary.json").read_text())
                    row[f"F{f}_beta1_Y_package"] = ms["beta1_Y"]
                    row[f"F{f}_edge_max"] = ms["edge_max"]
                    row[f"F{f}_n_unmapped"] = json.dumps(ms["n_unmapped_edges"])
                    row[f"F{f}_annotation_differs_between_maps"] = ms.get("n_edges_annotation_differs_between_maps")
                    tri = [x for x in ms.get("triangles", []) if isinstance(x, dict)]
                    row[f"F{f}_triangles"] = json.dumps([{k: x.get(k) for k in x if k in ("kind", "map", "radius", "n_nonzero", "nonzero", "n_sampled", "n", "n_skipped")} for x in tri])[:600]
                    for mode in ("curve", "cloud"):
                        v = f"{mode}_corrected"
                        for t in thresholds:
                            got = rank_at_radius(t3 / f"rank_at_radius_{v}.csv", t)
                            if got is None:
                                continue
                            add_counts(counts, lane, exp, seed, t, "rerun", f, v, got)
                            key = "t1" if abs(t - t1) <= TOL else f"t{t}"
                            row[f"{key}_onset_F{f}_{v}"] = onset(got[0], got[1], got[2][1])
                            row[f"{key}_total_F{f}_{v}"] = sum(got[2][1])
                            if maxrank >= 2:
                                row[f"{key}_onsetge1_F{f}_{v}"] = onset(got[0], got[1], got[2]["ge1"])
                                row[f"{key}_total2_F{f}_{v}"] = sum(got[2][2])
                        births = read_births(t3 / f"births_{v}.csv")
                        if f == 2:
                            births2[v] = births
                        elif v in births2:
                            row[f"F{f}_{v}_segments_births_differ_from_F2"] = sum(1 for k in births if births[k] != births2[v].get(k))
                    if f != 2 and t3dir(fdir, 2) is not None:
                        for mode in ("curve", "cloud"):
                            for g in ("grid", "ext"):
                                for k in range(1, maxrank + 1):
                                    a = t3dir(fdir, 2) / f"rank_heatmap_{mode}_corrected_{g}_rank{k}.csv"
                                    b = t3 / f"rank_heatmap_{mode}_corrected_{g}_rank{k}.csv"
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
                                                  "rank": k, "cells": cells, "cells_differ": diff, "cells_above_bound": cells_above,
                                                  "cells_above_bound_differ": diff_above})
                # validation of the F_2 rerun against the watcher
                F2d = t3dir(fdir, 2)
                if F2d is not None and wt3 is not None:
                    ms2 = json.loads((F2d / "modes_summary.json").read_text())
                    wms = json.loads((wt3 / "modes_summary.json").read_text())
                    emax = min(float(ms2["edge_max"]), float(wms["edge_max"]))
                    vlist = ("curve_corrected", "cloud_corrected") + (("curve_literal", "split_literal", "split_corrected", "cloud_literal") if wsrc == "rerun_full" else ())
                    for v in vlist:
                        if not (F2d / f"births_{v}.csv").exists() or not (wt3 / f"births_{v}.csv").exists():
                            continue
                        bm = read_births(F2d / f"births_{v}.csv")
                        bw = read_births(wt3 / f"births_{v}.csv")
                        # a reduced-window rerun has the segments of length <= 200 only: compare those
                        keys = sorted(set(bm) | set(bw)) if F2d.name == "F2" else sorted(set(bm))
                        neq = sum(1 for k in keys if [x for x in bm.get(k, []) if x <= emax] == [x for x in bw.get(k, []) if x <= emax])
                        rec = {"lane": lane, "experiment": exp, "seed": seed, "variant": v, "t1": t1, "watcher_has_t1": pr1 is not None,
                               "births_compared_up_to": emax, "segments": len(keys), "segments_identical_births": neq}
                        if pr1 is not None and v in pr1["modes"]:
                            mine = rank_at_radius(F2d / f"rank_at_radius_{v}.csv", t1)
                            wl = [int(x) for x in meta["segment_lengths"].split(",")]
                            wc = dict(zip(wl, pr1["modes"][v]["rank1_counts"]))
                            rec["counts_equal_watcher_at_t1"] = mine is not None and all(c == wc.get(L) for L, c in zip(mine[0], mine[2][1]))
                            rec["lengths_compared"] = None if mine is None else len(mine[0])
                            wg = counts_at(wt3, v, t1, maxrank)
                            if mine is not None and wg is not None:
                                rec["all_ranks_equal_watcher_at_t1"] = all(dict(zip(wg[0], wg[2][k])).get(L) == c for k in range(maxrank + 1) for L, c in zip(mine[0], mine[2][k]))
                        if v == "curve_literal":
                            vv = ms2.get("validation", {}).get("curve_vs_stored_births")
                            if vv:
                                rec["curve_literal_vs_stored_births"] = f"{vv.get('n_identical_births')} of {vv.get('n_segments')}"
                        if v == "curve_corrected":
                            heat1 = Path(inputs["data_dir"]) / f"subsegments_{inputs['base']}_rank_heatmap_rank1.csv"
                            pl, ptab = read_heatmap(heat1)
                            for t in thresholds:
                                prow = heat_row(ptab, t)
                                m2 = rank_at_radius(F2d / f"rank_at_radius_{v}.csv", t)
                                if prow is not None and m2 is not None:
                                    rec[f"curve_equals_package_stored_at_{t}"] = all(dict(zip(pl, prow)).get(L) == c for L, c in zip(m2[0], m2[2][1]))
                                    counts.append({"lane": lane, "experiment": exp, "seed": seed, "t": t, "source": "package_stored",
                                                   "field": 2, "mode": "package", "rank": 1, "counts": prow, "lens": pl, "n": [nrun] * len(pl)})
                        valid.append(rec)
                runs.append(row)
    # spread over seeds per arm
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
                                       "onsetge1_t1_F43_cloud": dist("t1_onsetge1_F43_cloud_corrected"),
                                       **{f"onset_{t}_F43_cloud": dist(f"t{t}_onset_F43_cloud_corrected") for t in CITED[exp]},
                                       "bound_class": [r.get("bound_class") for r in R], "beta1_Y": [r.get("beta1_Y_package") for r in R],
                                       "stored_category": [r.get("stored_category") for r in R]}
    armcmp = []
    for exp in EXPS:
        for seed in SEEDS:
            a = next((r for r in runs if r["lane"] == LANES[0] and r["experiment"] == exp and r["seed"] == seed), None)
            b = next((r for r in runs if r["lane"] == LANES[1] and r["experiment"] == exp and r["seed"] == seed), None)
            if not a or not b or a.get("watcher_status") != "done" or b.get("watcher_status") != "done":
                armcmp.append({"experiment": exp, "seed": seed, "complete": False})
                continue
            rec = {"experiment": exp, "seed": seed, "complete": True}
            for tag, r in (("spec", a), ("e5w", b)):
                for k in ("bound_h", "bound_class", "t1", "beta1_Y_package", "stored_onset_final", "stored_category",
                          "t1_onset_F43_cloud_corrected", "t1_onsetge1_F43_cloud_corrected", "t1_onset_F2_cloud_corrected"):
                    rec[f"{k}_{tag}"] = r.get(k)
                for t in CITED[exp]:
                    rec[f"onset_{t}_F43_cloud_{tag}"] = r.get(f"t{t}_onset_F43_cloud_corrected")
            rec["h_spec_minus_e5w"] = a["bound_h"] - b["bound_h"]
            armcmp.append(rec)
    keys = sorted({k for r in runs for k in r}, key=lambda k: (k not in runs[0], k))
    with open(sdir / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in runs:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})
    with open(sdir / "counts_by_length.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lane", "experiment", "seed", "t", "r", "source", "field", "mode", "rank", "segment_length", "n_segments", "count", "onset_95"])
        for x in counts:
            on = onset(x["lens"], x["n"], x["counts"])
            for L, m, c in zip(x["lens"], x["n"], x["counts"]):
                w.writerow([x["lane"], x["experiment"], x["seed"], x["t"], x["t"] / 2, x["source"], x["field"], x["mode"], x["rank"], L, m, c, on])
    for name, rows in (("validation.csv", valid), ("field_grid.csv", fgrid)):
        ks = sorted({k for r in rows for k in r}) if rows else ["empty"]
        with open(sdir / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ks)
            w.writeheader()
            for r in rows:
                w.writerow(r)
    (sdir / "spread.json").write_text(json.dumps({"spread": spread, "arm_comparison": armcmp}, indent=1))
    (sdir / "summary.json").write_text(json.dumps({"runs": runs, "validation": valid, "field_grid": fgrid, "spread": spread,
                                                    "arm_comparison": armcmp, "counts": counts}, indent=1, default=str))
    print(f"wrote {sdir}: {len(runs)} runs, {len(counts)} count rows, {len(valid)} validation rows, {len(fgrid)} field-grid rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
