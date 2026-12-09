"""Summary tables for the rimless above-bound package runs (follow-up 2026-11-18). Reads the run folders and the T1/T3 outputs, writes
category_by_radius_<tag>.csv, onsets_<tag>.csv, old_radii_check.json and tables.md into <root>/summary_tables/."""
import csv
import json
from pathlib import Path

import numpy as np

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
ROOT = CODE / "experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/followup_2026-11-18/rimless_above_bound"
STORED = CODE / "chyll_v2/cycling_signature/data/rimless_wheel"
OUT = ROOT / "summary_tables"
OUT.mkdir(exist_ok=True)
RADII = [0.255, 0.275, 0.3]
VARIANTS = {"diff": "continuous_lift_chyll_v2_phaseB", "vfield": "continuous_lift_chyll_v2_phaseB_vfield"}


def heat(path):
    rows = list(csv.reader(open(path)))
    lens = [int(x) for x in rows[0][1:]]
    rad = np.array([float(r[0]) for r in rows[1:]])
    M = np.array([[int(x) for x in r[1:]] for r in rows[1:]])
    return rad, lens, M


def onset(lens, counts, thr=95):
    for L, c in zip(lens, counts):
        if c >= thr:
            return L
    return None


md = []
for tag, base in VARIANTS.items():
    run = ROOT / base
    aud = ROOT / "audit" / f"followup_rimless_phaseB_{tag}_above_bound"
    s1 = json.loads((aud / "T1/consecutive_summary.json").read_text())
    h = s1["max_consecutive_distance_package"]
    pkg_rad, lens, pkg = heat(run / f"subsegments_{base}_rank_heatmap_rank1.csv")
    modes = {}
    for m in ("curve", "split", "cloud"):
        for mp in ("literal", "corrected"):
            r2, l2, M = heat(aud / f"T3/rank_heatmap_{m}_{mp}_grid_rank1.csv")
            assert np.allclose(r2, pkg_rad) and l2 == lens
            modes[(m, mp)] = M
    assert (modes[("curve", "literal")] == pkg).all()
    rows = []
    for i, r in enumerate(pkg_rad):
        above = r > h
        row = {"radius": r, "above_bound": above, "n_viol_package": int(s1_v[i]) if False else None}
        cat = {}
        for mp in ("literal", "corrected"):
            cur = modes[("curve", mp)][i]
            if above:
                c = "a"
            elif (modes[("cloud", mp)][i] == cur).all():
                c = "b-cloud"
            elif (modes[("split", mp)][i] == cur).all():
                c = "b-split"
            else:
                c = "c"
            cat[mp] = c
        row.update(category_literal=cat["literal"], category_corrected=cat["corrected"],
                   n_rank1_total_curve=int(modes[("curve", "literal")][i].sum()),
                   n_rank1_total_split=int(modes[("split", "literal")][i].sum()),
                   n_rank1_total_cloud=int(modes[("cloud", "literal")][i].sum()),
                   onset95_curve=onset(lens, modes[("curve", "literal")][i]),
                   onset95_split=onset(lens, modes[("split", "literal")][i]),
                   onset95_cloud=onset(lens, modes[("cloud", "literal")][i]))
        rows.append(row)
    for r in rows:
        r.pop("n_viol_package")
    with open(OUT / f"category_by_radius_{tag}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # violations by radius from T1
    viol = {round(float(r["radius"]), 9): int(r["package_violations"]) for r in csv.DictReader(open(aud / "T1/violations_by_radius.csv"))}
    # smallest grid radius above the bound
    above_rad = [r["radius"] for r in rows if r["above_bound"]]
    md.append(f"## {tag}: bound h = {h:.6f}, smallest grid radius above h = {above_rad[0]}, beta_1(Y) = {json.loads((aud / 'T3/modes_summary.json').read_text())['beta1_Y']}\n")
    # category run-lengths
    cats = [(r["radius"], r["category_literal"]) for r in rows]
    segs = []
    start = cats[0]
    prev = cats[0]
    for c in cats[1:]:
        if c[1] != prev[1]:
            segs.append((start[0], prev[0], prev[1]))
            start = c
        prev = c
    segs.append((start[0], prev[0], prev[1]))
    md.append("Category (literal map) by radius range: " + "; ".join(f"[{a}, {b}] {c}" for a, b, c in segs) + "\n")
    cc = [(r["radius"], r["category_corrected"]) for r in rows]
    md.append(f"Corrected map gives the same category at every grid radius: {all(a['category_literal']==a['category_corrected'] for a in rows)}\n")
    for r in RADII:
        i = int(np.argmin(abs(pkg_rad - r)))
        assert abs(pkg_rad[i] - r) < 1e-9
        md.append(f"### r = {r} (package violations {viol[round(r, 9)]}, category {rows[i]['category_literal']})\n")
        md.append("| length | " + " | ".join(map(str, lens)) + " |")
        md.append("|---|" + "---|" * len(lens))
        for m in ("curve", "split", "cloud"):
            md.append(f"| {m} rank 1 | " + " | ".join(str(c) for c in modes[(m, 'literal')][i]) + " |")
        md.append("")
        md.append(f"95-percent onset length: curve {rows[i]['onset95_curve']}, split {rows[i]['onset95_split']}, cloud {rows[i]['onset95_cloud']}\n")
    # first radius where each mode gives rank one at any length, and at all 100 for length 300
    for m in ("curve", "split", "cloud"):
        first_any = next((r["radius"] for r, Mi in zip(rows, modes[(m, "literal")]) if Mi.sum() > 0), None)
        first_full = next((r["radius"] for r, Mi in zip(rows, modes[(m, "literal")]) if Mi[-1] == 100), None)
        md.append(f"{m}: first grid radius with rank one at some length {first_any}; first with 100 of 100 at length 300 {first_full}\n")

# old radii check: new package heatmaps at 0.001 and 0.002 against the stored heatmaps
chk = {}
for tag, base in VARIANTS.items():
    for k in (0, 1):
        nr, nl, nM = heat(ROOT / base / f"subsegments_{base}_rank_heatmap_rank{k}.csv")
        orad, ol, oM = heat(STORED / f"subsegments_chyll_v2_phaseB_{tag}_rank_heatmap_rank{k}.csv")
        assert nl == ol
        for r in (0.001, 0.002):
            i = int(np.argmin(abs(nr - r)))
            j = int(np.argmin(abs(orad - r)))
            assert abs(nr[i] - r) < 1e-9 and abs(orad[j] - r) < 1e-9
            chk[f"{tag}_rank{k}_r{r}"] = {"equal": bool((nM[i] == oM[j]).all()), "new_total": int(nM[i].sum()), "stored_total": int(oM[j].sum()),
                                           "new_radius": float(nr[i]), "stored_radius": float(orad[j])}
    # segment starts and births
    ns = open(ROOT / base / f"subsegments_{base}_segment_starts.csv").read()
    os_ = open(STORED / f"subsegments_chyll_v2_phaseB_{tag}_segment_starts.csv").read()
    chk[f"{tag}_segment_starts_identical"] = ns == os_
    def births(p):
        out = {}
        for r in csv.DictReader(open(p)):
            out[(int(r["segment_length"]), int(r["run_index"]))] = [float(x) for x in r["births"].split(";") if x]
        return out
    nb = births(ROOT / base / f"subsegments_{base}_birth_summary.csv")
    ob = births(STORED / f"subsegments_chyll_v2_phaseB_{tag}_birth_summary.csv")
    same = sum(1 for k in ob if [b for b in nb[k] if b <= 0.002] == ob[k])
    chk[f"{tag}_births_le_0.002_identical_segments"] = f"{same} of {len(ob)}"
(OUT / "old_radii_check.json").write_text(json.dumps(chk, indent=1))
(OUT / "tables.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
print(json.dumps(chk, indent=1))
