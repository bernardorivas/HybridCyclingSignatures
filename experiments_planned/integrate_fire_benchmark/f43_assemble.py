#!/usr/bin/env python
"""F_43 recomputation (2026-11-19), part 3: validation and tables.

Reads only. Inputs under <dest> = <E1 output dir>/f43_2026-11-19: package_tube_F2/, package_tube_F43/ (run_cycling_signatures.jl, all 1140 tube segments), modes_F2/<run>/ and modes_F43/<run>/ (E1_modes.jl and, inside them, the audit_rows.csv written by E1_assemble.py), cech_homology/, tube_betti_F2_F3_F43.json. Stored references: <E1>/signatures/{tube_main,tube_noise,tube_raw}/ (package, F_2), <E1>/review/signatures_rerun/tube_all_F3/ (package, F_3), <audit>/E1/<run>/ (modes over F_2).

Conventions. A package or mode birth b is a threshold t on the distance of the closing pair, and its offset radius is r = t/2 (decision 3 of 2026-11-18). The curve-resolution bound h of a segment is its largest consecutive d_C, with offset bound h/2. A rank at threshold t counts the births <= t (with the tolerance 1e-12 max(t, 1e-6) of E1_assemble.py at reported radii). Categories (a), (b-cloud), (b-split), (c), (x) are those of E1_assemble.py, recomputed per field with the package rank of that field as the stored rank.

Usage (from code/): .venv/bin/python experiments_planned/integrate_fire_benchmark/f43_assemble.py --e1-out <E1 output dir> --audit-e1 <audit>/E1
Writes <dest>/summary/ (refuses an existing non-empty folder).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

RUNS = ("tube_main", "tube_noise", "tube_raw")
ARM = {"0": "a0 dense reference", "1": "a1 raw", "2": "a2 exact dirs", "3": "a3 event-localized", "4": "a4 noise", "5": "a5 learned", "6": "a6 fd dirs"}


def read_csv(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def births(s):
    s = (s or "").strip()
    return [float(x) for x in s.split(";")] if s else []


def tol(r):
    return 1e-12 * max(abs(r), 1e-6)


def rank_at(bl, r):
    return sum(1 for b in bl if b <= r + tol(r))


def g(x, d=4):
    if x is None or x == "":
        return ""
    x = float(x)
    if math.isinf(x):
        return "none"
    if x == 0:
        return "0"
    return f"{x:.{d}g}"


def rng(vals, d=4):
    vals = [float(v) for v in vals if v != "" and not (isinstance(v, float) and math.isnan(v))]
    if not vals:
        return "-"
    a, b = min(vals), max(vals)
    return g(a, d) if a == b else f"{g(a, d)}-{g(b, d)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-out", required=True)
    ap.add_argument("--audit-e1", required=True)
    args = ap.parse_args()
    e1 = Path(args.e1_out)
    aud = Path(args.audit_e1)
    dest = e1 / "f43_2026-11-19"
    sm = dest / "summary"
    if sm.exists() and any(sm.iterdir()):
        raise SystemExit(f"{sm} exists and is not empty")
    sm.mkdir(parents=True, exist_ok=True)
    cases = {c["case"]: c for c in read_csv(e1 / "cases.csv")}
    res = {}
    md = []

    # ------------------------------------------------------------------ package
    stored2 = {}
    grid2 = {}
    for run in RUNS:
        for r in read_csv(e1 / "signatures" / run / "signatures.csv"):
            stored2[(r["case"], r["segment_id"])] = r
        rows = (e1 / "signatures" / run / "rank_grid.csv").read_text().splitlines()
        for ln in rows[1:]:
            grid2[tuple(ln.split(",")[:2])] = ln
    stored3 = {(r["case"], r["segment_id"]): r for r in read_csv(e1 / "review" / "signatures_rerun" / "tube_all_F3" / "signatures.csv")}
    pk = {}
    pgrid = {}
    for p in (2, 43):
        d = dest / f"package_tube_F{p}"
        pk[p] = {(r["case"], r["segment_id"]): r for r in read_csv(d / "signatures.csv")}
        lines = (d / "rank_grid.csv").read_text().splitlines()
        pgrid[p] = {tuple(ln.split(",")[:2]): ln for ln in lines[1:]}
        pgrid[p]["header"] = lines[0]
    hdr2 = (e1 / "signatures" / "tube_main" / "rank_grid.csv").read_text().splitlines()[0]
    keys = sorted(stored2)
    val = {
        "segments": len(keys), "package_F2_segments": len(pk[2]), "package_F43_segments": len(pk[43]),
        "F2_births_string_identical_to_stored": sum(pk[2][k]["births"] == stored2[k]["births"] for k in keys),
        "F2_n_bars_identical": sum(pk[2][k]["n_bars"] == stored2[k]["n_bars"] for k in keys),
        "F2_points_outside_Y_identical": sum(pk[2][k]["n_points_outside_Y"] == stored2[k]["n_points_outside_Y"] for k in keys),
        "F2_errors": sum(pk[2][k]["error"] != "" for k in keys),
        "F2_rank_grid_rows_identical": sum(pgrid[2][k] == grid2[k] for k in keys),
        "F2_rank_grid_header_identical": pgrid[2]["header"] == hdr2,
        "F43_errors": sum(pk[43][k]["error"] != "" for k in keys),
        "F43_births_string_identical_to_F2": sum(pk[43][k]["births"] == stored2[k]["births"] for k in keys),
        "F43_births_string_identical_to_F3": sum(pk[43][k]["births"] == stored3[k]["births"] for k in keys),
        "F3_births_string_identical_to_F2": sum(stored3[k]["births"] == stored2[k]["births"] for k in keys),
        "F43_rank_grid_rows_identical_to_F2": sum(pgrid[43][k].split(",")[2:] == grid2[k].split(",")[2:] for k in keys),
        "segments_with_a_bar_F2": sum(stored2[k]["n_bars"] != "0" for k in keys),
        "segments_with_a_bar_F43": sum(pk[43][k]["n_bars"] != "0" for k in keys),
        "max_bars_F43": max(int(pk[43][k]["n_bars"]) for k in keys),
    }
    val["F43_differs_from_F2"] = [{"case": k[0], "segment": k[1], "F2": stored2[k]["births"], "F43": pk[43][k]["births"]} for k in keys if pk[43][k]["births"] != stored2[k]["births"]][:50]
    res["package"] = val

    # ------------------------------------------------------------------ modes
    modes = {}
    for run in RUNS:
        a = {(r["case"], r["segment_id"]): r for r in read_csv(aud / run / "segment_audit.csv")}
        m2 = {(r["case"], r["segment_id"]): r for r in read_csv(dest / "modes_F2" / run / "segment_audit.csv")}
        m43 = {(r["case"], r["segment_id"]): r for r in read_csv(dest / "modes_F43" / run / "segment_audit.csv")}
        cols = [c for c in next(iter(a.values())).keys()]
        bcols = [c for c in cols if c.startswith("births_")]
        same_file = (aud / run / "segment_audit.csv").read_bytes() == (dest / "modes_F2" / run / "segment_audit.csv").read_bytes()
        rad_same = (aud / run / "radius_audit.csv").read_bytes() == (dest / "modes_F2" / run / "radius_audit.csv").read_bytes()
        grids_same = {f.name: (aud / run / f.name).read_bytes() == (dest / "modes_F2" / run / f.name).read_bytes() for f in sorted((aud / run).glob("rank_grid_*.csv"))}
        s2 = json.loads((dest / "modes_F2" / run / "run_summary.json").read_text())
        s43 = json.loads((dest / "modes_F43" / run / "run_summary.json").read_text())
        modes[run] = {
            "segments": len(a), "F2_segment_audit_byte_identical": same_file, "F2_radius_audit_byte_identical": rad_same, "F2_rank_grids_byte_identical": grids_same,
            "F2_birth_columns_identical": {c: sum(m2[k][c] == a[k][c] for k in a) for c in bcols},
            "F43_birth_columns_identical_to_F2": {c: sum(m43[k][c] == a[k][c] for k in a) for c in bcols},
            "F43_validation_curve_literal_equals_package_F43": s43["validation"]["curve_literal_equals_stored_births"],
            "F43_package_check": {k: s43["validation"][k] for k in ("package_checked", "package_equals_stored", "package_equals_curve_literal")},
            "F2_package_check": {k: s2["validation"][k] for k in ("package_checked", "package_equals_stored", "package_equals_curve_literal")},
            "F2_validation_curve_literal_equals_stored": s2["validation"]["curve_literal_equals_stored_births"],
            "fields": [s2["field"], s43["field"]], "seconds": [s2["seconds_total"], s43["seconds_total"]],
            "F43_differs": [{"case": k[0], "segment": k[1], "col": c, "F2": a[k][c], "F43": m43[k][c]} for k in a for c in bcols if m43[k][c] != a[k][c]][:40],
        }
    res["modes"] = modes

    # ------------------------------------------------------------------ reported radii (audit_rows of E1_assemble.py)
    rows2, rows43, rowsA = {}, {}, {}
    for run in RUNS:
        for r in read_csv(aud / run / "audit_rows.csv"):
            rowsA[(run, r["case"], r["segment_id"], r["label"])] = r
        for r in read_csv(dest / "modes_F2" / run / "audit_rows.csv"):
            rows2[(run, r["case"], r["segment_id"], r["label"])] = r
        for r in read_csv(dest / "modes_F43" / run / "audit_rows.csv"):
            rows43[(run, r["case"], r["segment_id"], r["label"])] = r
    cmpcols = ["radius", "bound_segment", "flag_below_bound", "stored_rank", "rank_curve_literal", "rank_split_literal", "rank_cloud_literal",
               "rank_first_above_curve_literal", "rank_first_above_split_literal", "rank_first_above_cloud_literal", "category_literal"]
    res["reported_radii"] = {
        "rows_audit": len(rowsA), "rows_F2": len(rows2), "rows_F43": len(rows43),
        "F2_rows_identical_to_audit_on_columns": {c: sum(rows2[k][c] == rowsA[k][c] for k in rowsA) for c in cmpcols},
        "F43_rows_identical_to_F2_on_columns": {c: sum(rows43[k][c] == rows2[k][c] for k in rows2) for c in cmpcols},
    }
    # per run, label and arm: categories and rank-one counts, F_2 against F_43, with offset radii and offset bounds
    md += ["## Reported radii, tube, per run, radius kind and arm", "",
           "Offset radius r = t/2 of the reported threshold t, offset bound h/2 with h the largest consecutive d_C of the segment. Counts of segments with rank one at t: package (P), mode split (S), mode cloud (Cl), over F_2 / F_43. Categories over F_2 / F_43.", "",
           "| run | radius kind | arm | rows | offset radius r = t/2 | offset bound h/2 | (a) F2 / F43 | (b-cloud) | (b-split) | (c) | (x) | P rank 1 F2 / F43 | S rank 1 | Cl rank 1 | Cl rank 1 in (a) rows F2 / F43 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = defaultdict(list)
    for k in rows2:
        groups[(k[0], k[3], rows2[k]["arm"])].append(k)
    agg = []
    for (run, label, arm), ks in sorted(groups.items()):
        c2 = Counter(rows2[k]["category_literal"] for k in ks)
        c43 = Counter(rows43[k]["category_literal"] for k in ks)

        def n1(rows, col, sel=ks):
            return sum(int(rows[k][col] or 0) >= 1 for k in sel)
        a2 = [k for k in ks if rows2[k]["category_literal"] == "a"]
        a43 = [k for k in ks if rows43[k]["category_literal"] == "a"]
        e = dict(run=run, label=label, arm=arm, rows=len(ks), r_range=rng([float(rows2[k]["radius"]) / 2 for k in ks]), hb_range=rng([float(rows2[k]["bound_segment"]) / 2 for k in ks]),
                 cats_F2=dict(c2), cats_F43=dict(c43), P1=(n1(rows2, "stored_rank"), n1(rows43, "stored_rank")), S1=(n1(rows2, "rank_split_literal"), n1(rows43, "rank_split_literal")),
                 Cl1=(n1(rows2, "rank_cloud_literal"), n1(rows43, "rank_cloud_literal")), Cl1_a=(n1(rows2, "rank_cloud_literal", a2), n1(rows43, "rank_cloud_literal", a43)))
        agg.append(e)
        cc = lambda c: f"{c2.get(c, 0)} / {c43.get(c, 0)}"
        md.append(f"| {run} | {label} | {ARM[arm]} | {len(ks)} | {e['r_range']} | {e['hb_range']} | {cc('a')} | {cc('b-cloud')} | {cc('b-split')} | {cc('c')} | {cc('x')} | {e['P1'][0]} / {e['P1'][1]} | {e['S1'][0]} / {e['S1'][1]} | {e['Cl1'][0]} / {e['Cl1'][1]} | {e['Cl1_a'][0]} / {e['Cl1_a'][1]} |")
    res["reported_radii"]["aggregate"] = agg

    # stable-window rows (window_lo_pkg2r): package and cloud over both fields, restricted to (a)
    sw = [k for k in rows2 if k[3] == "window_lo_pkg2r"]
    def wcount(rows, sel, col):
        return sum(int(rows[k][col] or 0) >= 1 for k in sel)
    sw_a2 = [k for k in sw if rows2[k]["category_literal"] == "a"]
    sw_a43 = [k for k in sw if rows43[k]["category_literal"] == "a"]
    res["stable_window_pkg2r"] = {
        "rows": len(sw), "a_F2": len(sw_a2), "a_F43": len(sw_a43), "categories_F2": dict(Counter(rows2[k]["category_literal"] for k in sw)),
        "categories_F43": dict(Counter(rows43[k]["category_literal"] for k in sw)),
        "package_rank1_F2": wcount(rows2, sw, "stored_rank"), "package_rank1_F43": wcount(rows43, sw, "stored_rank"),
        "cloud_rank1_F2": wcount(rows2, sw, "rank_cloud_literal"), "cloud_rank1_F43": wcount(rows43, sw, "rank_cloud_literal"),
        "package_rank1_in_a_F43": wcount(rows43, sw_a43, "stored_rank"), "cloud_rank1_in_a_F43": wcount(rows43, sw_a43, "rank_cloud_literal"),
        "offset_radius_range_a": rng([float(rows43[k]["radius"]) / 2 for k in sw_a43]), "offset_bound_range_a": rng([float(rows43[k]["bound_segment"]) / 2 for k in sw_a43]),
        "min_margin_offset_a": min((float(rows43[k]["radius"]) - float(rows43[k]["bound_segment"])) / 2 for k in sw_a43) if sw_a43 else None,
    }

    # ------------------------------------------------------------------ every segment at its first radius above the bound
    fa = {}
    md += ["", "## Every tube segment at the first threshold above its bound", "",
           "t_ext = first multiple of 0.001 above h (extended grid of E1_modes.jl), offset r = t_ext/2 against h/2. Rank one counts in modes curve (the package's cycles), split and cloud, over F_2 / F_43, and the package itself where t_ext <= r_max = 0.3. Every row is category (a) by construction.", "",
           "| run | arm | segments | offset bound h/2 | offset radius t_ext/2 | curve rank 1 F2 / F43 | split | cloud | package rank 1 (t_ext <= 0.3) F2 / F43 | segments with t_ext <= 0.3 | admissible: t_ext/2 < r_0(Y;P) | curve rank 1 there F2 / F43 | cloud rank 1 there F2 / F43 |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    swt = {(r["case"], r["segment_id"]): r for r in read_csv(e1 / "analysis_reviewed" / "stable_window_tube.csv")}
    for run in RUNS:
        m2 = {(r["case"], r["segment_id"]): r for r in read_csv(dest / "modes_F2" / run / "segment_audit.csv")}
        m43 = {(r["case"], r["segment_id"]): r for r in read_csv(dest / "modes_F43" / run / "segment_audit.csv")}
        by_arm = defaultdict(list)
        for k in m2:
            by_arm[cases[k[0]]["arm"]].append(k)
        for arm, ks in sorted(by_arm.items()):
            e = {"run": run, "arm": arm, "segments": len(ks)}
            for mode in ("curve", "split", "cloud"):
                e[mode] = tuple(sum(rank_at(births(m[k][f"births_{mode}_literal"]), float(m[k]["first_ext_radius_above_bound"])) >= 1 for k in ks) for m in (m2, m43))
            inr = [k for k in ks if float(m2[k]["first_ext_radius_above_bound"]) <= 0.3]
            e["package"] = tuple(sum(rank_at(births(P[k]["births"]), float(m2[k]["first_ext_radius_above_bound"])) >= 1 for k in inr) for P in (pk[2], pk[43]))
            e["in_range"] = len(inr)
            adm = [k for k in ks if float(m2[k]["first_ext_radius_above_bound"]) / 2 < float(swt[k]["r0_P"])]
            e["admissible"] = len(adm)
            for mode in ("curve", "cloud"):
                e[f"{mode}_admissible"] = tuple(sum(rank_at(births(m[k][f"births_{mode}_literal"]), float(m[k]["first_ext_radius_above_bound"])) >= 1 for k in adm) for m in (m2, m43))
            e["hb"] = rng([float(m2[k]["bound_segment"]) / 2 for k in ks])
            e["rx"] = rng([float(m2[k]["first_ext_radius_above_bound"]) / 2 for k in ks])
            fa[f"{run}|{arm}"] = e
            md.append(f"| {run} | {ARM[arm]} | {len(ks)} | {e['hb']} | {e['rx']} | {e['curve'][0]} / {e['curve'][1]} | {e['split'][0]} / {e['split'][1]} | {e['cloud'][0]} / {e['cloud'][1]} | {e['package'][0]} / {e['package'][1]} | {e['in_range']} | {e['admissible']} | {e['curve_admissible'][0]} / {e['curve_admissible'][1]} | {e['cloud_admissible'][0]} / {e['cloud_admissible'][1]} |")
    res["first_above_bound"] = fa

    # ------------------------------------------------------------------ Cech and homology
    res["cech"] = json.loads((dest / "cech_homology" / "cech_summary.json").read_text())
    res["homology_python"] = json.loads((dest / "cech_homology" / "homology_F2_F3_F43.json").read_text())
    res["homology_package_complex_julia"] = json.loads((dest / "tube_betti_F2_F3_F43.json").read_text())
    cech = read_csv(dest / "cech_homology" / "cech_onsets_F43.csv")
    md += ["", "## Exact Cech onsets of the stable-window test, tube", "",
           "Offset radii throughout (the Cech radius is an offset radius). Window rows: corollary applies. above h/2: lower end eps_upper of the window above half the largest consecutive d_C of the segment.", "",
           "| arm | segments | onset Q = F2 = F3 = F43 | windows nonempty | yes F2 / F43 | windows with eps_upper > h/2 | yes F43 there | eps_upper in those rows | h/2 in those rows |",
           "|---|---|---|---|---|---|---|---|---|"]
    by_arm = defaultdict(list)
    for r in cech:
        by_arm[cases[r["case"]]["arm"]].append(r)
    for arm, rr in sorted(by_arm.items()):
        allsame = sum(r["onset_Q"] == r["onset_F2"] == r["onset_F3"] == r["onset_F43"] for r in rr)
        win = [r for r in rr if r["tube_applies"] == "True"]
        ab = [r for r in win if r["tube_offset_above_bound_half"] == "True"]
        md.append(f"| {ARM[arm]} | {len(rr)} | {allsame} | {len(win)} | {sum(r['tube_verdict_F2'] == 'yes' for r in win)} / {sum(r['tube_verdict_F43'] == 'yes' for r in win)} | {len(ab)} | {sum(r['tube_verdict_F43'] == 'yes' for r in ab)} | {rng([r['tube_window_lo'] for r in ab])} | {rng([r['bound_half'] for r in ab])} |")
    # bound computed here against the audit's bound
    segA = {}
    for run in RUNS:
        for r in read_csv(aud / run / "segment_audit.csv"):
            segA[(r["case"], r["segment_id"])] = float(r["bound_segment"])
    dif = [abs(float(r["bound_h"]) - segA[(r["case"], r["segment_id"])]) for r in cech if (r["case"], r["segment_id"]) in segA]
    res["cech"]["bound_vs_audit_max_abs_difference"] = max(dif) if dif else None
    res["cech"]["bound_rows_compared"] = len(dif)

    (sm / "f43_summary.json").write_text(json.dumps(res, indent=1, default=str))
    (sm / "f43_tables.md").write_text("\n".join(md) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k in ("package", "stable_window_pkg2r", "cech")}, indent=1, default=str)[:8000])
    for run, v in modes.items():
        print(run, {k: v[k] for k in v if k != "F43_differs"})
    print(json.dumps(res["reported_radii"], indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()
