"""Curve hypothesis audit, family E2: summary tables from the audit outputs.

Reads, for every run of families/E2_descriptors/queue.txt that has an audit_summary.json, the
outputs of T1 (consecutive_summary.json, segments_affected.csv), T3 (modes_summary.json,
births_<mode>_<map>.csv), the independent check (independent_check.json) and the stored births of
the E2 cell, and writes into <out-root>:

  SUMMARY.md               per-run table, per-run-and-radius table, raw arms side by side,
                           classification of the headline numbers
  summary_rows.csv         one row per run and reported radius, every column of the two tables
  <run>/rank_by_mode.csv   per run: for each radius of the stored grid and of the extended grid
                           and each length, the number of trials with rank 0, 1 and >= 2 in the
                           stored run and in every T3 variant (raw arms: chord-filled = stored and
                           curve, split at resets = split, point cloud = cloud)

Definitions (as in the E2 note): the rank of a trial at r is the number of births <= r. The rank-one
fraction F over the window is the minimum over the window lengths of the fraction of trials with
rank exactly one. The onset O is the smallest length at which at least 95 percent of the trials
have rank exactly one ("none" if there is none). The bound h is the largest consecutive d_C
distance of the lift (T1, the package's max_consecutive_distance); a radius r is below the bound
when r <= h.

    python E2_summarize.py [--out-root DIR]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
DESC_DIR = HERE / "E2_descriptors"
DEFAULT_OUT = CODE / "experiments_planned" / "outputs" / "curve_hypothesis_audit_2026-11-18" / "E2"
CLASS_ORDER = ["flow", "cylinder", "seam", "seam_arc_to_cyl", "seam_cyl_to_arc", "jump", "corner_fill", "other"]


def read_births(path: Path, stored: bool) -> dict:
    """{L: matrix (n_trials x max_bars) of births, padded with +inf}"""
    per = {}
    with open(path) as fh:
        for row in csv.DictReader(fh):
            b = row["births"].strip().strip('"')
            per.setdefault(int(row["segment_length"]), []).append([float(x) for x in b.split(";")] if b else [])
    out = {}
    for L, lst in per.items():
        k = max([len(x) for x in lst] + [1])
        M = np.full((len(lst), k), np.inf)
        for t, x in enumerate(lst):
            M[t, :len(x)] = x
        out[L] = M
    return out


def rank_counts(births: dict, r: float, lengths) -> dict:
    """{L: (n, n_rank0, n_rank1, n_rank_ge2, max_rank)}; the rank of a trial is #births <= r"""
    out = {}
    for L in lengths:
        M = births.get(L)
        if M is None or M.shape[0] == 0:
            continue
        ranks = np.sum(M <= r, axis=1)
        out[L] = (int(M.shape[0]), int(np.sum(ranks == 0)), int(np.sum(ranks == 1)), int(np.sum(ranks >= 2)), int(ranks.max()))
    return out


def window_stats(counts: dict, window) -> dict:
    lo, hi = window
    win = [L for L in counts if lo <= L <= hi]
    if not win:
        return {"F": None, "O": None, "max_rank_window": None, "frac_ge1_window_min": None}
    F = min(counts[L][2] / counts[L][0] for L in win)
    G = min((counts[L][2] + counts[L][3]) / counts[L][0] for L in win)
    O = next((L for L in sorted(counts) if counts[L][2] >= 0.95 * counts[L][0]), None)
    return {"F": F, "O": O, "max_rank_window": max(counts[L][4] for L in win), "frac_ge1_window_min": G}


def fmt_FO(s: dict | None) -> str:
    if s is None or s.get("F") is None:
        return "n/a"
    F = s["F"]
    Fs = "1" if F == 1 else ("0" if F == 0 else f"{F:.3g}")
    extra = ""
    if s["max_rank_window"] and s["max_rank_window"] > 1:
        G = s["frac_ge1_window_min"]
        Gs = "1" if G == 1 else ("0" if G == 0 else f"{G:.3g}")
        extra = f" (rank >= 1: {Gs}; rank <= {s['max_rank_window']})"
    return f"{Fs} / {s['O'] if s['O'] is not None else 'none'}{extra}"


def fnum(x, nd=4):
    if x is None:
        return ""
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{x:.{nd}g}"


def same(a: dict | None, b: dict | None) -> bool:
    """Same rank result: F, O, the window fraction with rank >= 1 and the largest window rank all equal."""
    keys = ("F", "O", "frac_ge1_window_min", "max_rank_window")
    return a is not None and b is not None and all(a.get(k) == b.get(k) for k in keys)


def grid_of(path: Path) -> list[float]:
    return [float(ln.split(",")[0]) for ln in path.read_text().splitlines()[1:] if ln.strip()]


def summarize_run(out_root: Path, run: str) -> dict | None:
    rd = out_root / run
    if not (rd / "audit_summary.json").exists():
        return None
    D = json.loads((rd / "descriptor.json").read_text())
    e2 = D["e2"]
    t1 = json.loads((rd / "T1" / "consecutive_summary.json").read_text())
    t3p = rd / "T3" / "modes_summary.json"
    t3 = json.loads(t3p.read_text()) if t3p.exists() else None
    h = float(t1["max_consecutive_distance_package"])
    window = tuple(e2["longest_lengths"])
    lengths = [int(x) for x in e2["segment_lengths"].split(",")]
    stored_dir = Path(D["stored_dir"])
    pref = D["stored_prefix"]
    stored = read_births(stored_dir / f"{pref}_birth_summary.csv", True)
    grid = grid_of(stored_dir / f"{pref}_rank_heatmap_rank0.csv")
    ext = list(np.linspace(0.0, D["ext_r_max"], D["ext_subdivisions"])) if "ext_r_max" in D else []
    variants = {}
    if t3 is not None:
        for v in t3["variants"]:
            f = rd / "T3" / f"births_{v}.csv"
            if f.exists():
                variants[v] = read_births(f, False)
    # corrected-map variants of a literal-only run, from the follow-up (E2_corrected_followup.sh)
    corr_dir = out_root / f"{run}__corrected_map" / "T3"
    if (corr_dir / "modes_summary.json").exists():
        for v in json.loads((corr_dir / "modes_summary.json").read_text())["variants"]:
            if v not in variants and (corr_dir / f"births_{v}.csv").exists():
                variants[v] = read_births(corr_dir / f"births_{v}.csv", False)
    r_stop = max(grid + ext + list(D["report_radii"]) + [D["r_max"]])

    # per-run rank table on the stored grid and the extended grid
    with open(rd / "rank_by_mode.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        names = ["stored"] + list(variants)
        hdr = ["grid", "radius", "segment_length", "n_trials"]
        for nm in names:
            hdr += [f"{nm}_rank0", f"{nm}_rank1", f"{nm}_rank_ge2"]
        w.writerow(hdr)
        for gname, g in (("stored", grid), ("extended", ext)):
            for r in g:
                cs = {"stored": rank_counts(stored, r, lengths) if r <= D["r_max"] + 1e-15 else {}}
                for v, b in variants.items():
                    cs[v] = rank_counts(b, r, lengths)
                for L in lengths:
                    n = next((cs[k][L][0] for k in cs if L in cs[k]), None)
                    if n is None:
                        continue
                    row = [gname, repr(float(r)), L, n]
                    for nm in names:
                        c = cs.get(nm, {}).get(L)
                        row += list(c[1:4]) if c else ["", "", ""]
                    w.writerow(row)

    # radius of first rank statement above the bound
    cand = sorted(r for r in grid + ext if r > h)
    r_star = cand[0] if cand else None
    r_star_in_stored_grid = r_star is not None and any(abs(r_star - g) < 1e-12 for g in grid)

    def stats_at(r):
        res = {}
        if r <= D["r_max"] + 1e-15:
            res["stored"] = window_stats(rank_counts(stored, r, lengths), window)
        for v, b in variants.items():
            if r <= r_stop + 1e-15:
                res[v] = window_stats(rank_counts(b, r, lengths), window)
        return res

    # segments affected
    aff = {}
    with open(rd / "T1" / "segments_affected.csv") as fh:
        for row in csv.DictReader(fh):
            aff.setdefault(float(row["radius"]), []).append((int(row["segment_length"]), int(row["n_segments"]), int(row["n_affected"])))

    def affected(r):
        rows = next((v for k, v in aff.items() if abs(k - r) < 1e-12), None)
        if rows is None:
            return None, None
        tot = sum(n for _, n, _ in rows); a = sum(x for _, _, x in rows)
        win = [(n, x) for L, n, x in rows if window[0] <= L <= window[1]]
        return a / tot, (sum(x for _, x in win) / sum(n for n, _ in win)) if win else None

    pc = t1["per_class"]
    free_max = max([pc[c]["d_C_max"] for c in ("flow", "cylinder") if c in pc] or [0.0])
    rows = []
    for r in sorted(D["report_radii"]):
        rr = next((v for k, v in t1["reported_radii"].items() if abs(float(k) - r) < 1e-12), None)
        st = stats_at(r)
        fa, fw = affected(r)
        below = r <= h
        lit = lambda m: st.get(f"{m}_literal")
        cor = lambda m: st.get(f"{m}_corrected")
        ref = st.get("stored") if "stored" in st else lit("curve")
        # map used for the classification: the corrected map wherever it changes a split or cloud result at r. The
        # literal map (the package's) sends every edge whose endpoint boxes are two or more apart to a chain that is
        # not a path between them, so cycle values through such edges are not homology classes of Y.
        use_cor = any(cor(m) is not None and lit(m) is not None and not same(cor(m), lit(m)) for m in ("split", "cloud"))
        sel = cor if use_cor else lit
        if not below:
            cls = "(a) above the bound: the curve hypothesis holds"
            if ref is not None and sel("cloud") is not None and not same(sel("cloud"), ref):
                cls += f"; the stored result differs from mode cloud ({'corrected' if use_cor else 'literal'} map: {fmt_FO(sel('cloud'))})"
        elif int(e2["beta1_Y_stored"]) == 0:
            cls = "(b) flagged: rank zero in every mode, forced by beta_1(Y) = 0"
        else:
            parts = []
            if same(sel("cloud"), ref):
                parts.append("(b) flagged: reproduced in mode cloud, no bridged edge")
            elif same(sel("split"), ref):
                if free_max > r:
                    parts.append(f"(c) flagged: reproduced only in mode split, which still joins consecutive flow and cylinder edges up to {free_max:.4g} > r; no bridged reset, seam or corner edge")
                else:
                    parts.append("(b) flagged: reproduced in mode split with every free edge <= r")
            else:
                parts.append("(c) flagged: not reproduced in mode split or cloud; depends on bridged consecutive edges")
            Fs = [x for x in (sel("split"), sel("cloud")) if x is not None]
            if ref is not None and ref.get("F") is not None and Fs and not any(same(x, ref) for x in Fs):
                if ref["F"] > 0 and any(x["F"] == ref["F"] and x["O"] == ref["O"] for x in Fs):
                    parts.append("F and O are reproduced, the distribution of ranks above one is not")
                elif ref["F"] > 0 and any(x["F"] == ref["F"] and x["frac_ge1_window_min"] == ref["frac_ge1_window_min"] for x in Fs):
                    parts.append("the window fraction F is reproduced, the onset O is not")
            cls = "; ".join(parts)
        n_diff_maps = (t3 or {}).get("n_edges_annotation_differs_between_maps") or 0
        if n_diff_maps > 0 and cor("cloud") is None and lit("cloud") is not None:
            cls += f"; PENDING: {n_diff_maps} edges have different annotations under the two edge maps and the corrected map has not been run, so split and cloud may change"
        if use_cor:
            notes = [f"{m} {fmt_FO(cor(m))} (literal {fmt_FO(lit(m))})" for m in ("split", "cloud") if cor(m) is not None and not same(cor(m), lit(m))]
            cls += "; classified with the corrected edge map, which changes the result: " + ", ".join(notes)
        row = {"run": run, "system": e2["system"], "arm": e2["arm"], "cell": e2["cell"], "r": r,
               "package_violations": rr["package_violations"] if rr else None, "n_pairs": t1["n_consecutive_pairs"],
               "violations_per_class": rr["per_class"] if rr else None, "below_bound": below,
               "frac_segments_with_violation_all": fa, "frac_segments_with_violation_window": fw,
               "stored": st.get("stored"), "curve_literal": lit("curve"), "split_literal": lit("split"), "cloud_literal": lit("cloud"),
               "split_corrected": cor("split"), "cloud_corrected": cor("cloud"), "class": cls}
        rows.append(row)
    star = stats_at(r_star) if r_star is not None else {}
    beta_t3 = t3["beta1_Y"] if t3 else None
    val = (t3 or {}).get("validation", {})
    indep = None
    if (rd / "independent_check.json").exists():
        ij = json.loads((rd / "independent_check.json").read_text())
        indep = {"comparisons": ij["comparisons"], "differing": ij["differing"]}
    det = None
    if (rd / "T2_detection" / "detection_detection.json").exists():
        dj = json.loads((rd / "T2_detection" / "detection_detection.json").read_text())
        db = json.loads((rd / "T2_detection" / "declared_bounds.json").read_text())
        det = {"status": dj["fixed_threshold"]["status"], "tau": dj["fixed_threshold"]["tau"],
               "bound": dj["fixed_threshold"]["validity_bound_2Vdt_plus_4sigma"], "V": db["V"], "dt": db["dt"],
               "sigma": db["sigma"], "J_min": db["J_min"], "vs_truth": dj.get("fixed_threshold_vs_truth"),
               "largest_gap_vs_truth": dj.get("largest_gap_vs_truth"), "max_flow_step": db["measured_max_flow_step"]}
    # stored grid radii in (h, min(boxsize, r_max)] with rank exactly one in every trial of the window, per arm
    above = [r for r in grid if h < r <= min(float(D["boxsize"]), float(D["r_max"])) + 1e-12]
    full_above = {}
    if above:
        for nm, b in [("stored", stored)] + [(v, variants[v]) for v in ("split_literal", "cloud_literal", "split_corrected", "cloud_corrected") if v in variants]:
            full_above[nm] = sum(1 for r in above if window_stats(rank_counts(b, r, lengths), window)["F"] == 1)
    # first radius of the stored grid at which mode curve (literal map) and the stored run give a different rank
    first_diff = None; diff_at_report = {}
    cl = variants.get("curve_literal")
    if cl is not None:
        for r in grid:
            n = 0
            for L, M in stored.items():
                C2 = cl.get(L)
                if C2 is None or C2.shape[0] != M.shape[0]:
                    continue
                n += int(np.sum(np.sum(M <= r, axis=1) != np.sum(C2 <= r, axis=1)))
            if n and first_diff is None:
                first_diff = (r, n)
        for r in D["report_radii"]:
            if r <= D["r_max"] + 1e-15:
                diff_at_report[r] = sum(int(np.sum(np.sum(M <= r, axis=1) != np.sum(cl[L] <= r, axis=1))) for L, M in stored.items() if L in cl)
    # consecutive edges whose chain is not a path between the endpoint boxes, and unmapped edges, per class and map
    nonpath = {}
    for key, st in ((t3 or {}).get("repair_stats") or {}).items():
        g, mp = key.split("|")
        if not g.startswith("consecutive_") or g[len("consecutive_"):] not in ("flow", "cylinder", "seam", "jump", "corner_fill", "other"):
            continue
        n = st["n_edges"]
        bad = int(round((1.0 - st["frac_boundary_equals_endpoints"]) * n))
        unm = int(round(st["frac_unmapped"] * n))
        nonpath.setdefault(mp, {})[g[len("consecutive_"):]] = (bad, unm, int(st["n_sb_branch"]), n)
    return {"run": run, "D": D, "e2": e2, "t1": t1, "h": h, "beta_t3": beta_t3, "rows": rows, "r_star": r_star, "nonpath": nonpath, "first_diff": first_diff, "diff_at_report": diff_at_report, "n_above": len(above), "full_above": full_above,
            "r_star_in_stored_grid": r_star_in_stored_grid, "star": star, "validation": val,
            "annot_differs": (t3 or {}).get("n_edges_annotation_differs_between_maps"), "n_edges": ((t3 or {}).get("n_edges_consecutive", 0) + (t3 or {}).get("n_edges_other", 0)) if t3 else None,
            "edge_maps": (t3 or {}).get("edge_maps"), "indep": indep, "det": det, "free_max": free_max,
            "smallest_grid_above": t1.get("smallest_grid_radius_above_bound"), "grid_max": max(grid), "ext_max": max(ext) if ext else None}


def class_cell(pc: dict, c: str) -> str:
    if c not in pc:
        return ""
    s = pc[c]
    return f"{s['d_C_max']:.4g} (p {s['position_part_max']:.3g}, u {s['direction_part_max']:.3g})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    out_root = Path(a.out_root)
    queue = [ln.strip() for ln in (DESC_DIR / "queue.txt").read_text().splitlines() if ln.strip()]
    res = [s for s in (summarize_run(out_root, r) for r in queue) if s is not None]
    missing = [r for r in queue if not (out_root / r / "audit_summary.json").exists()]
    no_t3 = [s["run"] for s in res if s["beta_t3"] is None]

    # CSV, one row per run and reported radius
    with open(out_root / "summary_rows.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "samples", "dimension", "stride", "boxsize", "sb_radius", "C", "beta1_Y", "r", "package_violations", "n_pairs",
                    "h_max_consecutive", "max_jump", "max_seam", "max_seam_arc_to_cyl", "max_seam_cyl_to_arc", "max_flow", "max_cylinder", "max_corner_fill",
                    "below_bound", "frac_stored_segments_with_violation", "frac_window_segments_with_violation", "smallest_stored_radius_above_bound",
                    "stored_F_O", "curve_F_O", "split_F_O", "cloud_F_O", "split_corrected_F_O", "cloud_corrected_F_O",
                    "first_radius_above_bound", "first_radius_in_stored_grid", "stored_F_O_there", "split_F_O_there", "cloud_F_O_there", "class"])
        for s in res:
            pc = s["t1"]["per_class"]
            for row in s["rows"]:
                w.writerow([s["run"], s["t1"]["n_samples"], s["e2"]["dimension"], 1, s["D"]["boxsize"], s["D"]["sb_radius"], s["t1"]["C"], s["beta_t3"],
                            row["r"], row["package_violations"], row["n_pairs"], s["h"],
                            *[class_cell(pc, c) for c in ("jump", "seam", "seam_arc_to_cyl", "seam_cyl_to_arc", "flow", "cylinder", "corner_fill")],
                            row["below_bound"], fnum(row["frac_segments_with_violation_all"]), fnum(row["frac_segments_with_violation_window"]),
                            s["smallest_grid_above"], fmt_FO(row["stored"]), fmt_FO(row["curve_literal"]), fmt_FO(row["split_literal"]),
                            fmt_FO(row["cloud_literal"]), fmt_FO(row["split_corrected"]), fmt_FO(row["cloud_corrected"]),
                            s["r_star"], s["r_star_in_stored_grid"], fmt_FO(s["star"].get("stored")), fmt_FO(s["star"].get("split_literal")),
                            fmt_FO(s["star"].get("cloud_literal")), row["class"]])

    L = []
    L.append("# Curve hypothesis audit, family E2 (exact-suspension control)")
    L.append("")
    L.append("Generated by `code/experiments_planned/curve_hypothesis_audit/families/E2_summarize.py` from the files in this folder; every number is read from an output file. Runs listed in `families/E2_descriptors/queue.txt` (" + str(len(queue)) + "), with an audit: " + str(len(res)) + ".")
    if missing:
        L.append("")
        L.append("Runs not yet audited: " + ", ".join(f"`{m}`" for m in missing) + ".")
    L.append("")
    L.append("Definitions. h is the largest consecutive d_C distance of the lift, d_C((p, u), (q, w)) = max(|p - q|, C |u - w|), C = boxsize * sb_radius (T1, the package's `max_consecutive_distance`). Violations at r: the package's `curve_hypothesis_violations`, the number of consecutive pairs with d_C >= r. A radius is below the bound when r <= h. The rank of a trial at r is the number of births <= r. F / O: the rank-one fraction over the window (minimum over the window lengths of the fraction of trials with rank exactly one) and the 95 percent onset length (smallest length with at least 95 percent of the trials at rank exactly one), as in the E2 note. Modes of T3 in the run's own Y: curve (every consecutive edge free, a reimplementation of the package's construction; Table 1 gives its agreement with the stored births, which is not exact in every cell), split (only flow and cylinder consecutive edges free; jump, seam and corner-fill edges enter at their length), cloud (no free edge). Ranks of T3 with the literal edge map (the package's `map_edge_to_cubes`) unless stated; the classification uses the corrected edge map wherever the two maps give different split or cloud results at the radius, and says so. Field F_2.")
    L.append("")
    L.append("Classes. (a) r above the bound, so the curve hypothesis holds. (b) flagged: below the bound, reproduced without any bridged edge (mode cloud, or mode split when no free edge is longer than r). (c) flagged: below the bound and dependent on bridged consecutive edges; when mode split reproduces the result while keeping flow or cylinder edges longer than r, this is said, since split still bridges those edges.")
    L.append("")
    L.append("## Table 1: lifts, bounds and validation (one row per run)")
    L.append("")
    L.append("| run | samples, dim, stride | boxsize, sb_radius, C | beta_1(Y) | h | jump | seam arc to bridge | seam bridge to arc | flow | cylinder (bridge) | corner fill | smallest stored radius above h | stored grid radii in (h, boxsize]: number, and number with rank one in every window trial (stored; split; cloud; corrected split; corrected cloud) | curve vs stored births | first stored-grid radius where curve and stored ranks differ (segments); segments differing at the reported radii | curve vs stored heatmap files | package rerun | independent check | edges, literal vs corrected annotation | consecutive edges with endpoint boxes two or more apart: n in that branch, n with a literal chain that is not a path, n unmapped by the corrected map |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in res:
        pc = s["t1"]["per_class"]
        v = s["validation"]
        cv = v.get("curve_vs_stored_births")
        cvs = f"{cv['n_identical_births']} of {cv['n_segments']}" if cv else ""
        hf = v.get("curve_vs_stored_heatmap_files")
        hfs = "; ".join(f"{k}: {x['cells_differing']} of {x['cells_compared']} differ" for k, x in sorted(hf.items())) if hf else ""
        pk = v.get("package_direct")
        pks = f"{pk['n_package_equals_stored']} and {pk['n_package_equals_curve_mode']} of {pk['n_checked']}" if pk else ""
        ind = s["indep"]
        inds = (f"{sum(ind['comparisons'].values())} comparisons, {sum(ind['differing'].values())} differ" if ind else "")
        ad = f"{s['annot_differs']} of {s['n_edges']} differ" if s["annot_differs"] is not None else ""
        beta = s["beta_t3"] if s["beta_t3"] is not None else f"{s['e2']['beta1_Y_stored']} (stored)"
        fa_ = s["full_above"]
        abv = "0" if not s["n_above"] else f"{s['n_above']}: " + "; ".join(str(fa_.get(k, "n/a")) for k in ("stored", "split_literal", "cloud_literal", "split_corrected", "cloud_corrected"))
        fd = s["first_diff"]
        fdiff = ("none" if fd is None else f"{fd[0]:.4g} ({fd[1]})") + "; " + ", ".join(f"r = {r:.4g}: {n}" for r, n in sorted(s["diff_at_report"].items()))
        npl = s["nonpath"].get("literal", {}); npc = s["nonpath"].get("corrected", {})
        npth = "; ".join(f"{c} {npl[c][2]}, {npl[c][0]}, {npc.get(c, (0, 0, 0, 0))[1]}" for c in sorted(npl) if npl[c][2] or npl[c][0] or npc.get(c, (0, 0, 0, 0))[1]) or "none"
        L.append(f"| `{s['run']}` | {s['t1']['n_samples']}, {s['e2']['dimension']}, 1 | {s['D']['boxsize']}, {s['D']['sb_radius']}, {s['t1']['C']:.3g} | {beta} | {s['h']:.4g} | "
                 + " | ".join(class_cell(pc, c) for c in ("jump", "seam_arc_to_cyl", "seam_cyl_to_arc", "flow", "cylinder", "corner_fill"))
                 + f" | {s['smallest_grid_above'] if s['smallest_grid_above'] is not None else 'none'} | {abv} | {cvs} | {fdiff} | {hfs} | {pks} | {inds} | {ad} | {npth} |")
    L.append("")
    L.append("Each class entry is the largest consecutive d_C of the class, with the largest position part p = |p - q| and the largest direction part u = C |u - w| over the class (T1, `per_class`). Package rerun: number of segments on which the package's `cycling_signature` equals the stored births and mode curve. Independent check: `independent_checks.jl`, ranks from breadth-first forests against T3 (all modes) and the package (mode curve).")
    L.append("")
    L.append("## Table 2: ranks at each reported radius (one row per run and reported radius)")
    L.append("")
    L.append("| run | r | violations at r | below bound | stored segments with a violating pair (all, window) | stored F / O | curve F / O | split F / O | cloud F / O | first radius above h | there: stored | there: split | there: cloud | class |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in res:
        for row in s["rows"]:
            rs = s["r_star"]
            rs_s = "none" if rs is None else (f"{rs:.4g}" + ("" if s["r_star_in_stored_grid"] else " (extended grid, not stored)"))
            fa = fnum(row["frac_segments_with_violation_all"], 3); fw = fnum(row["frac_segments_with_violation_window"], 3)
            pcv = row["violations_per_class"] or {}
            pcs = ", ".join(f"{k} {v}" for k, v in sorted(pcv.items()) if v)
            L.append(f"| `{s['run']}` | {row['r']:.4g} | {row['package_violations']} of {row['n_pairs']}" + (f" ({pcs})" if pcs else "") + f" | {'yes' if row['below_bound'] else 'no'} | {fa}, {fw} | "
                     f"{fmt_FO(row['stored'])} | {fmt_FO(row['curve_literal'])} | {fmt_FO(row['split_literal'])} | {fmt_FO(row['cloud_literal'])} | {rs_s} | "
                     f"{fmt_FO(s['star'].get('stored'))} | {fmt_FO(s['star'].get('split_literal'))} | {fmt_FO(s['star'].get('cloud_literal'))} | {row['class']} |")
    L.append("")
    L.append("Window: the E2 longest lengths of the cell. When a trial of the window has rank above one, the entry adds the minimum over the window of the fraction of trials with rank >= 1 and the largest rank in the window; a result counts as reproduced only when F, O and these two numbers are equal. Mode corrected (edge map with the positions divided by boxsize in the branch of box distance >= 2) is in `summary_rows.csv` where it was run; Table 1 gives the number of edges whose annotation differs between the two maps, and where that number is 0 the corrected ranks equal the literal ones.")
    L.append("")
    # raw arms side by side
    raws = [s for s in res if s["e2"]["arm"] == "raw"]
    if raws:
        L.append("## Raw arms side by side")
        L.append("")
        L.append("Three arms per raw cell, in the same Y (same cover, same cells, same stored starts): chord-filled by the curve hypothesis (the stored E2 run; mode curve reimplements it, and Table 1 gives its agreement with the stored births), split at resets (mode split with the jump edges of the fixed-threshold detection), point cloud (mode cloud). Each entry: the largest number of trials with rank >= 1 over all radii and lengths of the stored grid and of the extended grid where there is one, with the first radius and length where that number occurs; the literal edge map unless marked corrected. The full tables are in `<run>/rank_by_mode.csv`.")
        L.append("")
        L.append("| run | beta_1(Y) | detection (status; tau; 2 V dt + 4 sigma; J_min; vs truth) | largest-gap rule vs truth | chord-filled | split at resets | point cloud | corrected map: curve; split; cloud |")
        L.append("|---|---|---|---|---|---|---|---|")
        for s in raws:
            rd = out_root / s["run"]
            mx = {}
            with open(rd / "rank_by_mode.csv") as fh:
                for row in csv.DictReader(fh):
                    for nm, key in (("stored", "stored"), ("curve_literal", "curve_literal"), ("split_literal", "split_literal"), ("cloud_literal", "cloud_literal"),
                                    ("curve_corrected", "curve_corrected"), ("split_corrected", "split_corrected"), ("cloud_corrected", "cloud_corrected")):
                        if row.get(f"{key}_rank1", "") == "":
                            continue
                        n1 = int(row[f"{key}_rank1"]) + int(row[f"{key}_rank_ge2"])
                        cur = mx.get(nm, (-1, None, None))
                        if n1 > cur[0]:
                            mx[nm] = (n1, float(row["radius"]), int(row["segment_length"]))
            def mfmt(nm):
                if nm not in mx:
                    return "n/a"
                n1, r, Ls = mx[nm]
                return f"{n1}" + (f" (first at r = {r:.4g}, length {Ls})" if n1 > 0 else "")
            d = s["det"] or {}
            vt = d.get("vs_truth") or {}
            lg = d.get("largest_gap_vs_truth") or {}
            ds = f"{d.get('status')}; {d.get('tau', float('nan')):.4g}; {d.get('bound', float('nan')):.4g}; {d.get('J_min', float('nan')):.4g}; {vt.get('true_positive')} of {vt.get('n_true_resets')} found, {vt.get('n_false_positive')} false" if d else ""
            lgs = f"{lg.get('true_positive')} of {lg.get('n_true_resets')} found, {lg.get('n_false_positive')} false" if lg else ""
            L.append(f"| `{s['run']}` | {s['beta_t3'] if s['beta_t3'] is not None else s['e2']['beta1_Y_stored']} | {ds} | {lgs} | stored {mfmt('stored')}; curve {mfmt('curve_literal')} | {mfmt('split_literal')} | {mfmt('cloud_literal')} | {mfmt('curve_corrected')}; {mfmt('split_corrected')}; {mfmt('cloud_corrected')} |")
        L.append("")
        # excerpt of the rank tables for raw cells with beta_1(Y) > 0
        for s in raws:
            if not s["beta_t3"]:
                continue
            rd = out_root / s["run"]
            rows = list(csv.DictReader(open(rd / "rank_by_mode.csv")))
            radii = sorted({float(r["radius"]) for r in rows})
            pick_r = [r for r in radii if any(abs(r - x) < 1e-9 for x in (0.02, 0.05, 0.08, 0.1, 0.12, 0.135, 0.15))]
            pick_L = [L for L in (100, 200, 300, 400, 500, 600)]
            names = [n for n in ("stored", "curve_literal", "split_literal", "cloud_literal", "curve_corrected", "split_corrected", "cloud_corrected") if f"{n}_rank1" in rows[0]]
            L.append(f"Excerpt for `{s['run']}`: number of trials (of {rows[0]['n_trials']}) with rank >= 1, by radius (rows) and length; one entry per arm in the order " + ", ".join(names) + " (blank: not computed, radius above the stored r_max).")
            L.append("")
            L.append("| radius | grid | " + " | ".join(f"length {x}" for x in pick_L) + " |")
            L.append("|---|---|" + "---|" * len(pick_L))
            for r in pick_r:
                for g in ("stored", "extended"):
                    if g == "extended" and r <= s["grid_max"] + 1e-12:
                        continue
                    sel = {int(x["segment_length"]): x for x in rows if x["grid"] == g and abs(float(x["radius"]) - r) < 1e-9}
                    if not sel:
                        continue
                    cells = []
                    for Lx in pick_L:
                        x = sel.get(Lx)
                        if x is None:
                            cells.append(""); continue
                        cells.append(", ".join((str(int(x[f"{n}_rank1"]) + int(x[f"{n}_rank_ge2"])) if x[f"{n}_rank1"] != "" else "") for n in names))
                    L.append(f"| {r:.4g} | {g} | " + " | ".join(cells) + " |")
            L.append("")
    if no_t3:
        L.append("Runs with T1 only (no T3 output): " + ", ".join(f"`{r}`" for r in no_t3) + ".")
        L.append("")
    # keep a hand-written findings block (between the markers) of an earlier SUMMARY.md, placed after the introduction
    prev = (out_root / "SUMMARY.md").read_text() if (out_root / "SUMMARY.md").exists() else ""
    a0, a1 = "<!-- findings start -->", "<!-- findings end -->"
    if a0 in prev and a1 in prev:
        block = prev[prev.index(a0): prev.index(a1) + len(a1)]
        k = next(i for i, ln in enumerate(L) if ln.startswith("## Table 1"))
        L = L[:k] + [block, ""] + L[k:]
    (out_root / "SUMMARY.md").write_text("\n".join(L) + "\n")
    print(f"wrote {out_root / 'SUMMARY.md'} ({len(res)} runs, {len(missing)} missing)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
