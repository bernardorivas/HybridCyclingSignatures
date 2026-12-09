"""Tables of the odd_prime follow-up (called by fu_prime_driver.py summarize). Reads only output files.

Writes into OUT: summary.json, counts_by_length_at_t.csv, grid_agreement.csv, table.md (tables only, the hand-written
reading is appended from reading.md when that file exists).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import fu_prime_driver as D

FIELDS = D.FIELDS
MODES = ("curve", "split", "cloud")
MAPS = ("corrected", "literal")
VARIANTS = [f"{m}_{e}" for m in MODES for e in MAPS]


def read_heat(path: Path):
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    lens = [int(x) for x in lines[0].split(",")[1:]]
    rows = {}
    order = []
    for ln in lines[1:]:
        f = ln.split(",")
        r = float(f[0])
        rows[round(r, 9)] = [int(float(x)) for x in f[1:]]
        order.append(round(r, 9))
    return lens, order, rows


def key(r: float) -> float:
    return round(r, 9)


def onset95(lens, counts, n):
    for L, c in zip(lens, counts):
        if c >= 0.95 * n:
            return L
    return None


def births_dict(path: Path):
    """segment_length,run_index,start_index,rank_at_r_stop,births,...: births quoted, separated by ';'."""
    out = {}
    with open(path) as fh:
        rd = csv.reader(fh)
        next(rd)
        for row in rd:
            out[(int(row[0]), int(row[1]))] = row[4]
    return out


def fmt_counts(lens, counts, lo, hi):
    return " ".join(f"{c}" for L, c in zip(lens, counts) if lo <= L <= hi)


def main():
    out = D.OUT
    summary = {}
    csv_rows = []
    agree_rows = []
    for run, R in D.RUNS.items():
        d = out / run
        t = R["t"]
        t1 = json.loads(R["t1"].read_text())
        h = t1["max_consecutive_distance_package"]
        # package violations at t from T1 (violations_by_radius.csv has every grid radius)
        viol = None
        vfile = R["t1"].parent / "violations_by_radius.csv"
        for row in csv.DictReader(open(vfile)):
            if abs(float(row["radius"]) - t) < 1e-9:
                viol = int(row["package_violations"])
        # class of the largest consecutive pair
        cls_max = max(((c, v["d_C_max"]) for c, v in t1["per_class"].items() if c in ("flow", "cylinder", "seam", "jump", "corner_fill", "other")),
                      key=lambda kv: kv[1])
        S = {"label": run, "system": R["system"], "source": R["source"], "t": t, "r_offset": t / 2, "h": h, "h_half": h / 2,
             "t_above_bound": t > h, "package_violations_at_t": viol, "largest_consecutive_class": cls_max[0],
             "boxsize": D.BOXSIZE, "fields": {}}
        # stored counts (package run over F_2)
        lens_s, order_s, st1 = read_heat(R["heat1"])
        _, _, st0 = read_heat(R["heat0"])
        S["stored_rank1_at_t"] = st1[key(t)]
        S["stored_rank0_at_t"] = st0[key(t)]
        n_per = [a + b for a, b in zip(st0[key(t)], st1[key(t)])]
        S["segments_per_length"] = dict(zip(lens_s, n_per))
        # beta_1(Y)
        bj = d / "beta1_Y_by_field.json"
        S["beta"] = json.loads(bj.read_text()) if bj.exists() else None
        meta = {}
        for ln in R["metadata"].read_text().splitlines():
            if "=" in ln:
                k, v = ln.split("=", 1)
                meta[k] = v
        S["metadata_beta1_Y"] = meta.get("beta1_Y")
        S["metadata_n_runs"] = meta.get("n_runs")
        # outputs by field
        H = {}   # (field, variant) -> (lens, order, rows1, rows0)
        B = {}   # (field, variant) -> births dict
        MS = {}
        for p in FIELDS:
            fd = d / f"F{p}"
            if not (fd / "modes_summary.json").exists():
                continue
            MS[p] = json.loads((fd / "modes_summary.json").read_text())
            for v in VARIANTS:
                lens, order, r1 = read_heat(fd / f"rank_heatmap_{v}_grid_rank1.csv")
                _, _, r0 = read_heat(fd / f"rank_heatmap_{v}_grid_rank0.csv")
                H[(p, v)] = (lens, order, r1, r0)
                B[(p, v)] = births_dict(fd / f"births_{v}.csv")
        S["have_fields"] = sorted(MS)
        # ---- validation of F_2 ----
        val = {}
        if 2 in MS:
            v2 = MS[2].get("validation", {})
            cb = v2.get("curve_vs_stored_births", {})
            val["births_identical"] = f"{cb.get('n_identical_births')} of {cb.get('n_segments')}"
            hf = v2.get("curve_vs_stored_heatmap_files", {})
            val["heatmap_files"] = {k: f"{x['cells_differing']} of {x['cells_compared']} cells differ" for k, x in hf.items()}
            pd_ = v2.get("package_direct", {})
            val["package_check"] = f"{pd_.get('n_package_equals_stored')} of {pd_.get('n_checked')} equal stored, {pd_.get('n_package_equals_curve_mode')} equal mode curve"
            lens, order, r1, r0 = H[(2, "curve_literal")]
            val["curve_literal_counts_at_t_equal_stored"] = (r1[key(t)] == st1[key(t)]) and (r0[key(t)] == st0[key(t)])
            diff = 0; cells = 0
            for r in order:
                if r in st1:
                    cells += 1
                    if r1[r] != st1[r] or r0[r] != st0[r]:
                        diff += 1
            val["curve_literal_full_grid_vs_stored_cells_differing"] = f"{diff} of {cells}"
        S["validation_F2"] = val
        # ---- per field results ----
        for p in sorted(MS):
            F = {"n_edges_annotation_differs_between_maps": MS[p].get("n_edges_annotation_differs_between_maps"),
                 "n_unmapped_edges": MS[p].get("n_unmapped_edges"), "beta1_Y_package": MS[p].get("beta1_Y"), "variants": {}}
            vp = MS[p].get("validation", {}).get("package_direct", {})
            F["package_check"] = f"{vp.get('n_package_equals_curve_mode')} of {vp.get('n_checked')} equal mode curve (literal)"
            cb = MS[p].get("validation", {}).get("curve_vs_stored_births", {})
            F["curve_literal_births_identical_to_stored_F2"] = f"{cb.get('n_identical_births')} of {cb.get('n_segments')}"
            # triangles
            tri = []
            for row in csv.DictReader(open(d / f"F{p}" / "triangles.csv")):
                tri.append(row)
            F["triangles_at_t"] = {f"{r['kind']}|{r['map']}": f"{r['n_nonzero_boundary']} of {r['n_sampled']}" for r in tri if abs(float(r["radius"]) - t) < 1e-9}
            for v in VARIANTS:
                lens, order, r1, r0 = H[(p, v)]
                c1 = r1[key(t)]; c0 = r0[key(t)]
                F["variants"][v] = {"rank1": c1, "rank0": c0, "onset95": onset95(lens, c1, n_per[0] if len(set(n_per)) == 1 else max(n_per)),
                                    "total_rank1": sum(c1), "n_segments": sum(n_per)}
                for L, a, b in zip(lens, c0, c1):
                    csv_rows.append([run, t, f"F_{p}", v, L, a, b])
            S["fields"][f"F_{p}"] = F
        # ---- agreement ----
        ag = {}
        lens = H[(2, "curve_corrected")][0] if (2, "curve_corrected") in H else None
        for v in VARIANTS:
            for p in FIELDS[1:]:
                if (2, v) not in H or (p, v) not in H:
                    continue
                lens, order, r1a, r0a = H[(2, v)]
                _, _, r1b, r0b = H[(p, v)]
                at_t = r1a[key(t)] == r1b[key(t)] and r0a[key(t)] == r0b[key(t)]
                diff_len = [L for L, x, y in zip(lens, r1a[key(t)], r1b[key(t)]) if x != y]
                nd_all = sum(1 for r in order if r1a[r] != r1b[r])
                nd_above = sum(1 for r in order if r > h and r1a[r] != r1b[r])
                nd_below = sum(1 for r in order if r <= h and r1a[r] != r1b[r])
                n_above = sum(1 for r in order if r > h); n_below = sum(1 for r in order if r <= h)
                ba = B[(2, v)]; bb = B[(p, v)]
                nb_diff = sum(1 for k in ba if ba[k] != bb.get(k))
                # direction of the differences: the first birth over F_p against the first birth over F_2 (inf = none up to the largest grid radius)
                def first(sv):
                    return float(sv.split(";")[0]) if sv.strip() else float("inf")
                n_early = n_late = n_rdiff = 0
                for k in ba:
                    if ba[k] != bb.get(k):
                        x2, xp = first(ba[k]), first(bb[k])
                        n_early += xp < x2
                        n_late += xp > x2
                        n_rdiff += max(x2, xp) > h   # the ranks differ on [min, max), which then meets (h, r_stop]
                ag[f"F_2 vs F_{p}|{v}"] = {"counts_equal_at_t": at_t, "lengths_differing_at_t": diff_len,
                                          "grid_radii_differing_rank1": nd_all, "grid_radii_total": len(order),
                                          "differing_above_bound": nd_above, "radii_above_bound": n_above,
                                          "differing_at_or_below_bound": nd_below, "radii_at_or_below_bound": n_below,
                                          "segments_with_different_births": nb_diff, "segments": len(ba),
                                          "differing_births_p_earlier": int(n_early), "differing_births_p_later": int(n_late),
                                          "differing_births_with_rank_difference_above_h": int(n_rdiff)}
                agree_rows.append([run, f"F_2 vs F_{p}", v, int(at_t), len(diff_len), nd_above, n_above, nd_below, n_below, nb_diff, len(ba)])
            if (3, v) in H and (43, v) in H:
                lens, order, r1a, r0a = H[(3, v)]
                _, _, r1b, r0b = H[(43, v)]
                ba = B[(3, v)]; bb = B[(43, v)]
                ag[f"F_3 vs F_43|{v}"] = {"counts_equal_at_t": r1a[key(t)] == r1b[key(t)],
                                         "grid_radii_differing_rank1": sum(1 for r in order if r1a[r] != r1b[r]),
                                         "segments_with_different_births": sum(1 for k in ba if ba[k] != bb.get(k))}
        # cross-mode and cross-map at t, per field
        cm = {}
        for p in sorted(MS):
            cm[f"F_{p}"] = {
                "curve=split=cloud at t (corrected)": all(H[(p, f"{m}_corrected")][2][key(t)] == H[(p, "curve_corrected")][2][key(t)] for m in MODES),
                "corrected=literal at t (all modes)": all(H[(p, f"{m}_corrected")][2][key(t)] == H[(p, f"{m}_literal")][2][key(t)] for m in MODES),
                "corrected=literal on the whole grid (all modes)": all(H[(p, f"{m}_corrected")][2] == H[(p, f"{m}_literal")][2] for m in MODES),
                "curve=split=cloud on the grid above the bound (corrected)": all(
                    all(H[(p, f"{m}_corrected")][2][r] == H[(p, "curve_corrected")][2][r] for r in H[(p, "curve_corrected")][1] if r > h) for m in MODES),
            }
        # headline radius (below the bound, listed only to show where the fields differ)
        hr = 0.001 if run.startswith("rimless") else 0.05
        S["headline_radius"] = hr
        S["headline"] = {}
        for p in sorted(MS):
            for m in MODES:
                lens, order, r1, r0 = H[(p, f"{m}_corrected")]
                S["headline"][f"F_{p}|{m}"] = {"rank1": r1[key(hr)], "onset95": onset95(lens, r1[key(hr)], max(n_per)), "total_rank1": sum(r1[key(hr)])}
        # independent checks
        ic = {}
        for p in FIELDS:
            f = d / f"independent_check_F{p}.json"
            if f.exists():
                j = json.loads(f.read_text())
                ic[f"F_{p}"] = {"comparisons": j["comparisons"], "differing": j["differing"], "radii": j["radii"], "n_segments": j["n_segments"],
                                "antisymmetry_failures": sum(x["n_annotation_not_antisymmetric"] + x["n_chain_not_antisymmetric"] for x in j["antisymmetry"].values())}
        S["independent_checks"] = ic
        S["agreement"] = ag
        S["cross_mode_map"] = cm
        # first grid radius with a rank-one segment per field and mode (corrected)
        fr = {}
        for p in sorted(MS):
            for m in MODES:
                lens, order, r1, r0 = H[(p, f"{m}_corrected")]
                first = next((r for r in order if any(r1[r])), None)
                full = next((r for r in order if r1[r][-1] == n_per[-1]), None)
                fr[f"F_{p}|{m}"] = {"first_radius_with_rank_one": first, "first_radius_all_segments_rank_one_at_longest_length": full}
        S["first_radius"] = fr
        summary[run] = S
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    with open(out / "counts_by_length_at_t.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "t", "field", "variant", "segment_length", "rank0", "rank1"])
        w.writerows(csv_rows)
    with open(out / "grid_agreement.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "comparison", "variant", "counts_equal_at_t", "n_lengths_differing_at_t", "grid_radii_differing_above_bound",
                    "grid_radii_above_bound", "grid_radii_differing_at_or_below_bound", "grid_radii_at_or_below_bound",
                    "segments_with_different_births", "segments"])
        w.writerows(agree_rows)
    write_table(summary)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def window(S, run):
    """Lengths from the first length with a nonzero count in any variant to the first length where every variant is full."""
    lens = sorted(int(x) for x in S["segments_per_length"])
    allc = []
    for fk, F in S["fields"].items():
        for v, X in F["variants"].items():
            allc.append(X["rank1"])
    n = [S["segments_per_length"][L] if L in S["segments_per_length"] else S["segments_per_length"][str(L)] for L in lens]
    first = next((i for i in range(len(lens)) if any(c[i] > 0 for c in allc)), 0)
    full = next((i for i in range(len(lens)) if all(c[i] == n[i] for c in allc)), len(lens) - 1)
    return lens[first], lens[min(full + 1, len(lens) - 1)]


def write_table(summary):
    L = []
    L.append("# Odd-prime recomputation of the walker results above the bound")
    L.append("")
    L.append("Date 2026-11-18. Task oddprime (decision 4). Driver `code/experiments_planned/curve_hypothesis_audit/families/fu_prime_driver.py` "
             "with `fu_prime_betti.jl` and `fu_prime_summarize.py`. Outputs are in this folder. Every number below was read from the files named in the text "
             "(`summary.json` collects them, `counts_by_length_at_t.csv` holds every count, `grid_agreement.csv` the field comparison on the whole grid).")
    L.append("")
    L.append("## Rules fixed before any rank was computed")
    L.append("")
    L.append("- Runs and thresholds. t is the package threshold of the audit tools (an edge enters at its length d_C, the rank at t counts the births at most t). "
             "The offset radius is r = t/2 and the bound h (the package's `max_consecutive_distance`, the largest consecutive d_C of the lift) converts to h/2. "
             "The conversion is stated here once and applies to every row. Rimless wheel, both direction sources, t = 0.275 (r = 0.1375). "
             "Compass gait at phi = 0.07: vector-field directions at t = 0.28 (r = 0.14) and finite differences at t = 0.435 (r = 0.2175).")
    L.append("- Comparison space. The stored box cover Y of each run (box size 0.3, sb_radius 1, stride 1, positions and tangents of the lift as stored), "
             "rebuilt by `utb_trajectory_space_from_trajectory`. It is built from the samples and is therefore not a comparison space fixed before the data in the sense of T0, decision 8. "
             "Segments: the stored segment starts of each run, the same for every field. Radius grid: the stored grid of the run.")
    L.append("- Fields F_2, F_3, F_43. Modes: curve (every consecutive edge enters at 0, the package's cycles), split (only flow and cylinder consecutive edges enter at 0), "
             "cloud (every edge enters at its length). Both edge maps are run. The corrected map is the one reported and the literal map (the package's `map_edge_to_cubes`) validates against the stored package outputs. "
             "A rank-one segment has rank 1 at t. beta_1(Y) = 1 for every run (below), so rank 1 is the maximal rank. "
             "The 95-percent onset is the smallest segment length with at least 95 percent of the segments at rank one (95 of 100 for the rimless runs, 190 of 200 for the compass runs).")
    L.append("- Category. Every threshold t here is above the bound h of its lift (column t > h), so every result is category (a) in the sense of `curve-hypothesis-audit.md`: "
             "no consecutive pair has d_C >= t, and the package's cycles are the cycles of the Vietoris--Rips graph at t. "
             "The category (b-cloud), (b-split) and (c) results of the same lifts, at radii below h, are not recomputed here.")
    L.append("")
    # --- table 1: inputs
    L.append("## Runs, thresholds and bounds")
    L.append("")
    rows = []
    for run, S in summary.items():
        rows.append([run, S["system"], S["source"], S["t"], S["r_offset"], f"{S['h']:.6f}", f"{S['h_half']:.6f}", S["largest_consecutive_class"],
                     S["package_violations_at_t"], "a" if S["t_above_bound"] else "NOT ABOVE THE BOUND", f"t = {S['t']} {'<=' if S['t'] <= D.BOXSIZE else '>'} box size {D.BOXSIZE}"])
    L.append(md_table(["run", "system", "direction source", "t", "offset radius r = t/2", "bound h", "h/2", "class of the largest consecutive pair",
                       "consecutive pairs with d_C >= t", "category", "against the box size"], rows))
    L.append("")
    L.append("Sources: `archived/archived_compass_phi007_*/T1/consecutive_summary.json` and `followup_2026-11-18/rimless_above_bound/audit/*/T1/consecutive_summary.json` (h and its class), "
             "the `violations_by_radius.csv` next to each (pairs with d_C >= t). The compass finite-difference lift has t = 0.435 above the package's default r_max = box size 0.3 "
             "(that comparison is between the package threshold t and the box size). The offset radius 0.2175 is below the box size.")
    L.append("")
    # --- table 2: beta
    L.append("## beta_1(Y) over each field")
    L.append("")
    L.append("How it was obtained. The package's `betti_1` is `size(h1, 1)`, the number of rows of an integer cohomology basis computed by integer row reductions "
             "(`H1Cohomology/H1.jl`, no field), so it is not a mod-p quantity. It is listed as `package`. `fu_prime_betti.jl` rebuilds Y exactly as `signature_modes.jl` does, "
             "takes the nerve of Y that the package stores (clique complex of the box centers at Chebyshev distance at most 1, 2-skeleton), and computes "
             "beta_1(Y) over F_p = dim Z_1 - rank_p(d_2), with dim Z_1 = E - (V - c) and rank_p(d_2) by sparse column reduction of the triangle boundaries mod p. "
             "The last column of each field is the rank over F_p of the integer annotation h1 mod p on the fundamental cycles of a spanning forest, which is the map from H_1(Y) over F_p to F_p^beta that `signature_modes.jl` and the package use. "
             "It equals beta_1(Y) over F_p exactly when the annotation is faithful on H_1(Y) over F_p. The cocycle property h1 * d_2 = 0 over Z was checked. "
             "A large prime (1000003) stands in for the rational Betti number.")
    L.append("")
    rows = []
    for run, S in summary.items():
        b = S["beta"]
        if not b:
            rows.append([run, "not yet computed"] + [""] * 9)
            continue
        f = b["fields"]
        rows.append([run, b["beta_package_size_h1"], b["n_boxes"], b["n_edges"], b["n_triangles"], b["n_components"], b["cocycle_h1_d2_zero_over_Z"]] +
                    [f"{f[k]['beta_1_Y']} (annotation rank {f[k]['annotation_rank_on_H1']})" for k in ("F_2", "F_3", "F_43", "F_1000003")])
    L.append(md_table(["run", "package betti_1 = size(h1,1)", "boxes", "edges", "triangles", "components", "h1 d_2 = 0 over Z",
                       "beta_1(Y) over F_2", "beta_1(Y) over F_3", "beta_1(Y) over F_43", "beta_1(Y) over F_1000003"], rows))
    L.append("")
    L.append("Sources: `<run>/beta1_Y_by_field.json`. The `beta1_Y` of the stored metadata files is 1 for all four runs, and `modes_summary.json` of every signature run reports the package value.")
    L.append("")
    # --- table 3: validation
    L.append("## Validation: F_2 reproduces the stored counts")
    L.append("")
    rows = []
    for run, S in summary.items():
        v = S["validation_F2"]
        if not v:
            rows.append([run, "not yet computed", "", "", "", ""])
            continue
        hf = v.get("heatmap_files", {})
        rows.append([run, v["births_identical"], ", ".join(f"{k}: {x}" for k, x in hf.items()), v["curve_literal_full_grid_vs_stored_cells_differing"],
                     v["curve_literal_counts_at_t_equal_stored"], v["package_check"]])
    L.append(md_table(["run", "curve_literal births identical to the stored births (segments)", "curve_literal heatmaps vs the stored heatmap files", "own comparison of the whole grid (rank 0 and 1)",
                       "rank counts at t equal the stored counts at every length", "package rerun on random segments (F_2)"], rows))
    L.append("")
    L.append("Sources: `<run>/F2/modes_summary.json` (`validation`), `<run>/F2/rank_heatmap_curve_literal_grid_rank{0,1}.csv` against the stored `*_rank_heatmap_rank{0,1}.csv` named in `fu_prime_driver.py`. "
             "The stored files are the package runs: for the rimless wheel the rerun of 2026-11-18 over the grid [0, 0.3] (`rimless_above_bound/continuous_lift_*/`), "
             "for the compass gait the archived run (`chyll_v2/cycling_signature/data/compass_gait_phi007/`).")
    L.append("")
    L.append("Tool checks at each field.")
    L.append("")
    rows = []
    for run, S in summary.items():
        for fk, F in S["fields"].items():
            tri = ", ".join(f"{k.split('|')[0]} ({k.split('|')[1]}): {x}" for k, x in F["triangles_at_t"].items() if k.endswith("corrected"))
            rows.append([run, fk, F["package_check"], F["curve_literal_births_identical_to_stored_F2"], F["n_edges_annotation_differs_between_maps"],
                         f"literal {F['n_unmapped_edges']['literal']}, corrected {F['n_unmapped_edges']['corrected']}", tri])
    L.append(md_table(["run", "field", "package `cycling_signature` over this field on 40 random segments", "curve_literal births identical to the stored F_2 births (field dependence for F_3, F_43)",
                       "edges whose annotation differs between literal and corrected map", "unmapped edges (literal, corrected)", "sampled triangles at t with nonzero boundary"], rows))
    L.append("")
    # --- main results
    L.append("## Rank-one counts at t by length")
    L.append("")
    L.append("Counts of segments with rank 1 at t (corrected edge map), per field and mode, over the window of lengths in which any count is neither 0 nor full. "
             "Every length is in `counts_by_length_at_t.csv`. Lengths outside the window have 0 (shorter) or all segments (longer) in every row. "
             "The stored row is the package over F_2.")
    L.append("")
    for run, S in summary.items():
        if not S["fields"]:
            continue
        lo, hi = window(S, run)
        lens = sorted(int(x) for x in S["segments_per_length"])
        n_all = {int(k): v for k, v in S["segments_per_length"].items()}
        L.append(f"### {run}: t = {S['t']} (r = {S['r_offset']}), h = {S['h']:.6f} (h/2 = {S['h_half']:.6f}), category a, beta_1(Y) = {S['metadata_beta1_Y']}, segments per length {sorted(set(n_all.values()))}")
        L.append("")
        hdr = ["field", "mode"] + [str(x) for x in lens if lo <= x <= hi] + ["95% onset", "rank-one segments in total"]
        rows = [["stored (F_2 package)", "curve"] + [str(c) for x, c in zip(lens, S["stored_rank1_at_t"]) if lo <= x <= hi] +
                ["none" if onset95(lens, S["stored_rank1_at_t"], max(n_all.values())) is None else str(onset95(lens, S["stored_rank1_at_t"], max(n_all.values()))), str(sum(S["stored_rank1_at_t"]))]]
        for fk, F in S["fields"].items():
            for m in MODES:
                X = F["variants"][f"{m}_corrected"]
                rows.append([fk.replace("_", " ").replace("F ", "F_"), m] + [str(c) for x, c in zip(lens, X["rank1"]) if lo <= x <= hi] +
                            ["none" if X["onset95"] is None else str(X["onset95"]), str(X["total_rank1"])])
        L.append(md_table(hdr, rows))
        L.append("")
        cm = S["cross_mode_map"]
        L.append("Checks per field: " + ". ".join(f"{fk}: " + ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in x.items()) for fk, x in cm.items()) + ".")
        L.append("")
    # --- agreement
    L.append("## Do F_2 and the odd primes agree?")
    L.append("")
    L.append("Comparison of the rank-one counts of the same mode and edge map. `at t` is the vector of counts over all lengths at the threshold t. "
             "`grid above h` counts the radii of the stored grid above the bound h at which some length has a different count, `grid at or below h` the same at radii at or below h (where the results are category (b-cloud), (b-split) or (c), listed only to show where the fields differ). "
             "`births` is the number of segments whose list of births (every birth, up to the largest grid radius) differs. Equal births mean equal ranks at every radius.")
    L.append("")
    rows = []
    for run, S in summary.items():
        for k, a in S["agreement"].items():
            comp, v = k.split("|")
            if not v.endswith("corrected") and not v.startswith("curve"):
                continue
            rows.append([run, comp, v, "equal" if a["counts_equal_at_t"] else f"DIFFERENT at lengths {a.get('lengths_differing_at_t')}",
                         f"{a.get('differing_above_bound', '')} of {a.get('radii_above_bound', '')}" if "radii_above_bound" in a else "",
                         f"{a.get('differing_at_or_below_bound', '')} of {a.get('radii_at_or_below_bound', '')}" if "radii_at_or_below_bound" in a else "",
                         f"{a['segments_with_different_births']} of {a['segments']}" if "segments" in a else f"{a['segments_with_different_births']}",
                         f"{a['differing_births_p_earlier']} / {a['differing_births_p_later']}" if "segments" in a else "",
                         f"{a['differing_births_with_rank_difference_above_h']}" if "segments" in a else ""])
    L.append(md_table(["run", "comparison", "mode and map", "counts at t", "grid radii above h with a difference", "grid radii at or below h with a difference", "births differing (segments)", "of these, first birth over F_p earlier / later than over F_2", "of these, ranks differ somewhere above h"], rows))
    L.append("")
    L.append("Source: `grid_agreement.csv` and `summary.json` (`agreement`), computed from `<run>/F<p>/rank_heatmap_<mode>_<map>_grid_rank1.csv` and `births_<mode>_<map>.csv`. "
             "The table lists mode curve with both maps and modes split and cloud with the corrected map. The other combinations are in `grid_agreement.csv`.")
    L.append("")
    L.append("## Independent check")
    L.append("")
    L.append("`independent_checks.jl` (breadth-first spanning forests with potentials, no union-find, no `cha_common.jl`, and the edge annotations are the package's `annotate_chain` of the corrected edge map reduced mod p) recomputes the ranks of 30 random stored segments "
             "(seed 7, lengths where the counts move: rimless 170 to 200, compass 100 to 140) at the radii listed, in every mode, and compares them with the `births_<mode>_corrected.csv` of this follow-up and, in mode curve, with the package's `cycling_signature` over the same field. "
             "The radii include radii below the bound, so that the field dependence there is also checked independently.")
    L.append("")
    rows = []
    for run, S in summary.items():
        for fk, x in S["independent_checks"].items():
            c = x["comparisons"]
            rows.append([run, fk, ", ".join(str(r) for r in x["radii"]), x["n_segments"], ", ".join(f"{k} {v}" for k, v in sorted(c.items())),
                         "none" if not x["differing"] else str(x["differing"]), x["antisymmetry_failures"]])
    L.append(md_table(["run", "field", "radii", "segments", "comparisons made", "differing", "edge-map antisymmetry failures (4000 sampled edges)"], rows))
    L.append("")
    L.append("Source: `<run>/independent_check_F<p>.json`.")
    L.append("")
    L.append("## The stored headline radius over each field (below the bound, for the record)")
    L.append("")
    L.append("These radii are below the bound of their lift. The audit (`archived/SUMMARY.md`, over F_2) puts the rimless wheel at 0.001 (both sources) and the compass finite differences at 0.05 in category (c) and the compass vector field at 0.05 in category (b-split). "
             "None of them is covered by the theory and none is recomputed as a result here. The table shows only whether the field changes the counts there (corrected edge map). Rank-one segments in total over all lengths of the stored grid.")
    L.append("")
    rows = []
    for run, S in summary.items():
        for k, x in S["headline"].items():
            fk, m = k.split("|")
            cat = {"rimless_diff": "c", "rimless_vfield": "c", "compass_diff": "c", "compass_vfield": "b-split"}[run]
            rows.append([run, S["headline_radius"], S["headline_radius"] / 2, f"{S['h']:.6f} ({S['h_half']:.6f})", f"below the bound, audit category ({cat}) over F_2", fk, m,
                         "none" if x["onset95"] is None else x["onset95"], x["total_rank1"]])
    L.append(md_table(["run", "t", "offset radius r = t/2", "bound h (h/2)", "status", "field", "mode", "95% onset length", "rank-one segments in total"], rows))
    L.append("")
    L.append("## First grid radius with a rank-one segment (corrected map)")
    L.append("")
    rows = []
    for run, S in summary.items():
        for k, x in S["first_radius"].items():
            fk, m = k.split("|")
            hh = S["h"]
            def rel(r):
                return "none" if r is None else f"{r} ({'above h' if r > hh else 'at or below h'})"
            rows.append([run, f"{hh:.6f}", fk, m, rel(x["first_radius_with_rank_one"]), rel(x["first_radius_all_segments_rank_one_at_longest_length"])])
    L.append(md_table(["run", "bound h", "field", "mode", "first grid radius (t units) with a rank-one segment at some length", "first grid radius with every segment at the longest length at rank one"], rows))
    L.append("")
    L.append("Radii in this table are package thresholds t of the stored grid. The offset radius is half of each. Below the bound h these are category (b) or (c) radii and are listed only to compare the fields.")
    L.append("")
    reading = D.OUT / "reading.md"
    if reading.exists():
        L.append(reading.read_text().rstrip())
        L.append("")
    (D.OUT / "table.md").write_text("\n".join(L))
    print("wrote", D.OUT / "table.md")


if __name__ == "__main__":
    main()
