"""Tables of the curve hypothesis audit of the archived family, read from the audit outputs only.

    python archived_summary.py --out-root <.../curve_hypothesis_audit_2026-11-18/archived>

Run archived_segment_crosstab.py first (it writes segment_crosstab_totals.csv). Writes into --out-root:
    summary_table.csv      one row per run and reported radius: T1 quantities, flags, per-segment
                           cross-tabulation, rank totals of the headline runs, category
    headline_ranks.csv     headline runs: segments with rank >= 1 per variant, radius and stored length
    headline_onsets.csv    headline runs: first radius with any rank >= 1 per variant, stored and extended grid
    tables.md              the Markdown tables included in SUMMARY.md
Every number comes from the files written by run_audit.py (T1/, T3/), archived_segment_crosstab.py, the
stored run files, or the descriptors; nothing is recomputed from the lifts here.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HEADLINE = ["archived_rimless_phaseB_diff", "archived_rimless_phaseB_vfield",
            "archived_compass_phi007_diff", "archived_compass_phi007_vfield"]
GROUP_ORDER = ["archived_rimless", "archived_compass", "archived_bb", "archived_pd_raw", "archived_pd_latent_compass",
               "archived_pd_latent_untrained", "archived_pd_fine", "archived_pd_roessler"]
SHOW_LENGTHS = {"rimless": [190, 200, 250, 270, 300], "compass": [130, 200, 300, 460, 470, 600]}
VARIANTS = ["curve_literal", "curve_corrected", "split_literal", "split_corrected", "cloud_literal", "cloud_corrected"]
REGIME_ORDER = ["period1", "period2", "period4", "period8", "chaos"]


def g(x, n=4):
    if x is None or x == "":
        return "n/a"
    if isinstance(x, str):
        return x
    return f"{x:.{n}g}"


def read_heatmap(path: Path):
    """radius -> {length: count}"""
    out = {}
    with open(path) as fh:
        r = csv.reader(fh)
        hdr = next(r)
        lens = [int(h) for h in hdr[1:]]
        for row in r:
            if row:
                out[float(row[0])] = dict(zip(lens, (int(float(v)) for v in row[1:])))
    return out


def at_radius(hm, r):
    for k, v in hm.items():
        if abs(k - r) < 1e-9:
            return v
    return None


def stored_rank_ge1_at(D, r):
    """Stored number of segments with rank >= 1 per length at a stored grid radius (rank1..rank3 heatmaps)."""
    d = Path(D["stored_dir"]); p = D["stored_prefix"]
    tot = None
    for k in range(1, 4):
        f = d / f"{p}_rank_heatmap_rank{k}.csv"
        if not f.exists():
            continue
        v = at_radius(read_heatmap(f), r)
        if v is None:
            return None
        tot = dict(v) if tot is None else {L: tot[L] + v[L] for L in tot}
    return tot


def t3_rank_ge1_at(t3: Path, variant: str, r: float, max_rank: int):
    for grid in ("grid", "ext"):
        tot = None
        ok = True
        for k in range(1, max_rank + 1):
            f = t3 / f"rank_heatmap_{variant}_{grid}_rank{k}.csv"
            if not f.exists():
                ok = False; break
            v = at_radius(read_heatmap(f), r)
            if v is None:
                ok = False; break
            tot = dict(v) if tot is None else {L: tot[L] + v[L] for L in tot}
        if ok and tot is not None:
            return tot, grid
    return None, None


def births(t3: Path, variant: str):
    out = []
    with open(t3 / f"births_{variant}.csv") as fh:
        for row in csv.DictReader(fh):
            b = row["births"].strip('"')
            out.append((int(row["segment_length"]), int(row["run_index"]), [float(x) for x in b.split(";")] if b else []))
    return out


def find_key(dct, r):
    for k in dct:
        try:
            if abs(float(k) - r) < 1e-12:
                return k
        except ValueError:
            pass
    return None


def order_key(lab):
    gi = next((i for i, p in enumerate(GROUP_ORDER) if lab.startswith(p)), len(GROUP_ORDER))
    ri = next((i for i, p in enumerate(REGIME_ORDER) if lab.endswith(p)), -1)
    hi = HEADLINE.index(lab) if lab in HEADLINE else -1
    return (gi, hi, lab.rsplit("_", 1)[0] if ri >= 0 else lab, ri)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()
    root = Path(a.out_root)
    labels = sorted([p.name for p in root.iterdir() if p.is_dir() and (p / "T1" / "consecutive_summary.json").exists()], key=order_key)
    xt = {}
    if (root / "segment_crosstab_totals.csv").exists():
        with open(root / "segment_crosstab_totals.csv") as fh:
            for row in csv.DictReader(fh):
                xt[(row["run"], float(row["radius"]))] = row
    rows, hrows, onsets = [], [], []
    for lab in labels:
        rd = root / lab
        D = json.loads((rd / "descriptor.json").read_text())
        s1 = json.loads((rd / "T1" / "consecutive_summary.json").read_text())
        s3 = json.loads((rd / "T3" / "modes_summary.json").read_text()) if (rd / "T3" / "modes_summary.json").exists() else None
        pc = s1["per_class"]

        def cls(c, key="d_C_max"):
            return pc[c][key] if c in pc else None
        beta = s3["beta1_Y"] if s3 else D.get("metadata_beta1_Y")
        bound = s1["max_consecutive_distance_package"]
        # headline: first radius above the bound on the stored grid, else on the extended grid
        first_above, ext_grid = None, []
        if s3 is not None:
            t3 = rd / "T3"
            grid = sorted(read_heatmap(t3 / "rank_heatmap_curve_literal_grid_rank0.csv"))
            if (t3 / "rank_heatmap_curve_literal_ext_rank0.csv").exists():
                ext_grid = sorted(read_heatmap(t3 / "rank_heatmap_curve_literal_ext_rank0.csv"))
            above = [x for x in grid if x > bound] or [x for x in ext_grid if x > bound]
            first_above = min(above) if above else None
            max_rank = max(int(s3["beta1_Y"]), 1)
        for r in D["report_radii"]:
            rep = s1["reported_radii"][find_key(s1["reported_radii"], r)]
            fr = rep.get("fraction_segments_affected_by_length") or {}
            fv = [fr[L] for L in sorted(fr, key=int)]
            x = xt.get((lab, float(r)), {})
            row = {
                "run": lab, "samples_post_stride": s1["n_samples"], "dim": s1["dim"], "stride": s1["stride"],
                "boxsize": D["boxsize"], "sb_radius": D["sb_radius"], "C": s1["C"], "beta1_Y": beta,
                "beta1_Y_source": "T3" if s3 else "metadata",
                "radius": r, "package_violations": rep["package_violations"], "n_consecutive_pairs": rep["n_consecutive_pairs"],
                "violations_per_class": json.dumps(rep["per_class"], sort_keys=True),
                "max_consecutive_d_C": bound, "min_consecutive_d_C": s1["consecutive_d_C_min"], "median_consecutive_d_C": s1["consecutive_d_C_median"],
                "max_jump": cls("jump"), "n_jump": cls("jump", "n_edges"),
                "max_seam": cls("seam"), "n_seam": cls("seam", "n_edges"),
                "max_seam_arc_to_cyl": cls("seam_arc_to_cyl"), "max_seam_cyl_to_arc": cls("seam_cyl_to_arc"),
                "max_cylinder": cls("cylinder"), "max_cylinder_position_part": cls("cylinder", "position_part_max"),
                "max_cylinder_direction_part": cls("cylinder", "direction_part_max"),
                "max_flow": cls("flow"), "max_flow_position_part": cls("flow", "position_part_max"),
                "max_flow_direction_part": cls("flow", "direction_part_max"), "n_flow": cls("flow", "n_edges"),
                "min_jump": cls("jump", "d_C_min"), "min_seam": cls("seam", "d_C_min"),
                "min_seam_cyl_to_arc": cls("seam_cyl_to_arc", "d_C_min"),
                "max_flow_or_cylinder": max([v for v in (cls("flow"), cls("cylinder")) if v is not None], default=None),
                "below_bound": rep["below_bound"],
                "frac_segments_affected_min": min(fv) if fv else None, "frac_segments_affected_max": max(fv) if fv else None,
                "n_lengths": len(fv),
                "smallest_grid_radius_above_bound": s1["smallest_grid_radius_above_bound"], "grid_max": s1["grid_max"],
                "n_segments": x.get("n_segments"), "stored_rank_ge1": x.get("rank_ge1"),
                "stored_rank_ge1_with_violating_pair": x.get("rank_ge1_with_violation"),
                "stored_rank_ge1_with_jump_or_seam_violating_pair": x.get("rank_ge1_with_jump_or_seam_violation"),
            }
            # reset steps against flow and cylinder steps (raw jumps, lift seams): separable by size, and the
            # fixed threshold condition with sigma = 0 and V dt = largest flow or cylinder step
            # (J_min >= min reset step - V dt > 2 V dt, that is min reset step > 3 V dt)
            mr = row["min_jump"] if row["min_jump"] is not None else row["min_seam"]
            mf = row["max_flow_or_cylinder"]
            row["reset_class_for_size_test"] = "jump" if row["min_jump"] is not None else ("seam" if row["min_seam"] is not None else "none")
            row["reset_steps_separable_by_size"] = None if (mr is None or mf is None) else bool(mr > mf)
            row["fixed_threshold_condition_sigma0"] = None if (mr is None or mf is None) else bool(mr > 3 * mf)
            # rank totals (summed over the stored lengths) and category
            if s3 is not None:
                st = stored_rank_ge1_at(D, r)
                row["total_rank_ge1_stored_at_r"] = sum(st.values()) if st else None
                same = {}
                for v in VARIANTS:
                    c, _ = t3_rank_ge1_at(rd / "T3", v, r, max_rank)
                    row[f"total_rank_ge1_{v}_at_r"] = sum(c.values()) if c else None
                    same[v] = (c == st) if (c is not None and st is not None) else None
                    ca, _ = t3_rank_ge1_at(rd / "T3", v, first_above, max_rank) if first_above is not None else (None, None)
                    row[f"total_rank_ge1_{v}_at_first_above"] = sum(ca.values()) if ca else None
                sa = stored_rank_ge1_at(D, first_above) if first_above is not None else None
                row["first_radius_above_bound"] = first_above
                row["total_rank_ge1_stored_at_first_above"] = sum(sa.values()) if sa else None
                row["split_equals_stored_every_length_at_r"] = same["split_literal"] and same["split_corrected"]
                row["cloud_equals_stored_every_length_at_r"] = same["cloud_literal"] and same["cloud_corrected"]
                if not row["below_bound"]:
                    cat = "(a)"
                elif row["cloud_equals_stored_every_length_at_r"]:
                    cat = "(b) flagged: reproduced in cloud"
                elif row["split_equals_stored_every_length_at_r"]:
                    cat = "(b) flagged: reproduced in split only, cloud " + str(row["total_rank_ge1_cloud_literal_at_r"])
                else:
                    cat = (f"(c) flagged: split {row['total_rank_ge1_split_literal_at_r']}, cloud {row['total_rank_ge1_cloud_literal_at_r']} "
                           f"of {row['total_rank_ge1_stored_at_r']} stored rank >= 1 segments")
            else:
                n1 = x.get("rank_ge1")
                if not row["below_bound"]:
                    cat = "(a)"
                elif n1 is None:
                    cat = "flagged (T1 only)"
                elif int(n1) == 0:
                    cat = "flagged; stored rank 0 everywhere (nothing to test)"
                elif int(x["rank_ge1_with_violation"]) == 0:
                    cat = "flagged on the lift; every stored rank >= 1 segment has no violating pair"
                else:
                    cat = (f"flagged; (b) or (c) not tested (T1 only): {x['rank_ge1_with_violation']} of {n1} rank >= 1 segments "
                           f"contain a violating pair ({x['rank_ge1_with_jump_or_seam_violation']} a jump or seam pair)")
            row["category"] = cat
            rows.append(row)
        if s3 is None:
            continue
        # ---------------- headline: ranks per length ----------------
        t3 = rd / "T3"
        radii = sorted(set(list(D["report_radii"]) + [D["boxsize"]] + ([first_above] if first_above is not None else [])))
        for r in radii:
            st = stored_rank_ge1_at(D, r)
            h = {"run": lab, "radius": r, "variant": "stored", "source": "stored heatmap" if st else "not stored"}
            if st:
                h.update({str(L): st[L] for L in sorted(st)})
            hrows.append(h)
            for v in VARIANTS:
                cnt, which = t3_rank_ge1_at(t3, v, r, max_rank)
                h = {"run": lab, "radius": r, "variant": v, "source": f"T3 {which}" if cnt else "missing"}
                if cnt:
                    h.update({str(L): cnt[L] for L in sorted(cnt)})
                hrows.append(h)
        for v in VARIANTS:
            for gname in ("grid", "ext"):
                if not (t3 / f"rank_heatmap_{v}_{gname}_rank1.csv").exists():
                    continue
                hms = [read_heatmap(t3 / f"rank_heatmap_{v}_{gname}_rank{k}.csv") for k in range(1, max_rank + 1)]
                h0 = read_heatmap(t3 / f"rank_heatmap_{v}_{gname}_rank0.csv")
                rs = sorted(hms[0])
                tot = {r: sum(sum(h[r].values()) for h in hms) for r in rs}
                first = next((r for r in rs if tot[r] > 0), None)
                above = [r for r in rs if r > bound]
                B = births(t3, v)
                fb = [b[0] for (_, _, b) in B if b]
                onsets.append({"run": lab, "variant": v, "grid": gname, "grid_min": rs[0], "grid_max": rs[-1],
                               "first_radius_with_any_rank_ge1": first,
                               "segments_rank_ge1_at_first": tot[first] if first is not None else 0,
                               "segments_rank_ge1_at_grid_max": tot[rs[-1]],
                               "first_grid_radius_above_bound": above[0] if above else None,
                               "segments_rank_ge1_at_first_above_bound": tot[above[0]] if above else None,
                               "n_segments_per_radius": sum(hms[0][rs[0]].values()) + sum(h0[rs[0]].values()),
                               "smallest_first_birth_any_segment": min(fb) if fb else None, "bound": bound})
    # ---------------- CSVs ----------------
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(root / "summary_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    with open(root / "headline_onsets.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(onsets[0].keys()))
        w.writeheader()
        w.writerows(onsets)
    allL = sorted({k for h in hrows for k in h if k.isdigit()}, key=int)
    with open(root / "headline_ranks.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "radius", "variant", "source"] + allL)
        w.writeheader()
        w.writerows(hrows)
    # ---------------- Markdown ----------------
    md = []
    md.append("| run | lift N, dim, stride | boxsize, sb_radius, C | beta1(Y) | r | violations (d_C >= r) | max consecutive d_C | jump max | seam max (arc to cyl; cyl to arc) | cylinder max | flow max (position part; direction part) | flag | segments with a violating pair | smallest stored radius above the bound | stored rank >= 1 segments (with a violating pair; with a jump or seam one) | split, cloud at r (stored) | at the first radius above the bound: stored, split, cloud | category |")
    md.append("|" + "---|" * 18)
    for r in rows:
        seam = "n/a" if r["max_seam"] is None else f"{g(r['max_seam'])} ({g(r['max_seam_arc_to_cyl'])}; {g(r['max_seam_cyl_to_arc'])})"
        flow = "n/a" if r["max_flow"] is None else f"{g(r['max_flow'])} ({g(r['max_flow_position_part'])}; {g(r['max_flow_direction_part'])})"
        flag = "flagged: below the bound" if r["below_bound"] else "above the bound"
        if r["frac_segments_affected_min"] is None:
            fr = "n/a"
        elif abs(r["frac_segments_affected_min"] - r["frac_segments_affected_max"]) < 1e-12:
            fr = f"{g(r['frac_segments_affected_min'], 3)} at all {r['n_lengths']} lengths"
        else:
            fr = f"{g(r['frac_segments_affected_min'], 3)} to {g(r['frac_segments_affected_max'], 3)} over {r['n_lengths']} lengths"
        sab = r["smallest_grid_radius_above_bound"]
        sab = g(sab) if sab is not None else f"none (grid ends at {g(r['grid_max'])})"
        beta = f"{r['beta1_Y']}" + (" (metadata)" if r["beta1_Y_source"] == "metadata" else "")
        seg = "n/a" if r["stored_rank_ge1"] is None else f"{r['stored_rank_ge1']} of {r['n_segments']} ({r['stored_rank_ge1_with_violating_pair']}; {r['stored_rank_ge1_with_jump_or_seam_violating_pair']})"
        if "total_rank_ge1_split_literal_at_r" in r:
            sc = f"{r['total_rank_ge1_split_literal_at_r']}, {r['total_rank_ge1_cloud_literal_at_r']} ({r['total_rank_ge1_stored_at_r']})"
            fa = r["first_radius_above_bound"]
            st_fa = r["total_rank_ge1_stored_at_first_above"]
            above = (f"r = {g(fa)}: {st_fa if st_fa is not None else 'not stored (curve ' + str(r['total_rank_ge1_curve_literal_at_first_above']) + ')'}, "
                     f"{r['total_rank_ge1_split_literal_at_first_above']}, {r['total_rank_ge1_cloud_literal_at_first_above']}") if fa is not None else "none"
        else:
            sc, above = "not run (T1 only)", "not run (T1 only)"
        md.append(f"| {r['run'].replace('archived_', '')} | {r['samples_post_stride']}, {r['dim']}, {r['stride']} | {g(r['boxsize'])}, {r['sb_radius']}, {g(r['C'])} | {beta} | {g(r['radius'])} | "
                  f"{r['package_violations']} of {r['n_consecutive_pairs']} | {g(r['max_consecutive_d_C'])} | {g(r['max_jump'])} | {seam} | {g(r['max_cylinder'])} | {flow} | {flag} | {fr} | {sab} | {seg} | {sc} | {above} | {r['category']} |")
    md.append("")
    md.append("<!-- per-length tables -->")
    by_run = {}
    for h in hrows:
        by_run.setdefault(h["run"], []).append(h)
    for lab, hs in by_run.items():
        sysname = "rimless" if "rimless" in lab else "compass"
        Ls = SHOW_LENGTHS[sysname]
        md.append(f"Segments with rank >= 1, {lab.replace('archived_', '')} (out of {'100' if sysname == 'rimless' else '200'} per length):")
        md.append("")
        md.append("| r | variant | " + " | ".join(f"L = {L}" for L in Ls) + " |")
        md.append("|---|---|" + "---|" * len(Ls))
        for h in hs:
            vals = [str(h[str(L)]) if str(L) in h else "not stored" for L in Ls]
            md.append(f"| {g(h['radius'])} | {h['variant']} | " + " | ".join(vals) + " |")
        md.append("")
    md.append("<!-- onsets -->")
    md.append("| run | variant | grid | grid range | first grid radius with any segment of rank >= 1 (segments) | smallest first birth over all segments | segments of rank >= 1 at the grid maximum | first grid radius above the bound (segments of rank >= 1) | segments per radius |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for o in onsets:
        fa = "none" if o["first_grid_radius_above_bound"] is None else f"{g(o['first_grid_radius_above_bound'])} ({o['segments_rank_ge1_at_first_above_bound']})"
        fr = "none" if o["first_radius_with_any_rank_ge1"] is None else f"{g(o['first_radius_with_any_rank_ge1'])} ({o['segments_rank_ge1_at_first']})"
        md.append(f"| {o['run'].replace('archived_', '')} | {o['variant']} | {o['grid']} | [{g(o['grid_min'])}, {g(o['grid_max'])}] | {fr} | {g(o['smallest_first_birth_any_segment'], 5)} | {o['segments_rank_ge1_at_grid_max']} | {fa} | {o['n_segments_per_radius']} |")
    md.append("")
    (root / "tables.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
