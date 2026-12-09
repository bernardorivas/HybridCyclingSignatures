#!/usr/bin/env python3
"""Independent review (2026-11-19): every number of the new section of E5-multiseed.md, extracted anew from the
worker's per-run files (Y.json, reference_meta.json, barcodes, per_sample.npz, summary.json, counts.csv,
box_comparison_E5.json, gcd_check.json, edge_check.json), without e5_tables.py or summary_e5.json.
Usage (from code/): python e5_review_audit.py   Writes REV/audit_from_worker_files.json (refuses to overwrite).
"""
from __future__ import annotations

import csv
import filecmp
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FX = HERE.parent / "outputs" / "walker_fixed_comparison_E5_2026-11-19"
REV = FX / "review_2026-11-19"
RUNS = [f"{l}_{e}_seed{k}" for l in ("gpu", "cpu") for e in ("rimless", "phi007") for k in range(1, 6)]
CITED = {"rimless": 0.275, "phi007": 0.435}


def onset(cnt, tot):
    for L in sorted(tot):
        if tot[L] > 0 and cnt.get(L, 0) >= 0.95 * tot[L] - 1e-9:
            return L
    return None


def main():
    out = REV / "audit_from_worker_files.json"
    if out.exists():
        raise FileExistsError(out)
    A = {}
    for run in RUNS:
        lane, exp, s = run.split("_")
        d = FX / "runs" / run
        Y = json.load(open(d / "Y.json"))
        rm = json.load(open(d / "reference" / "reference_meta.json"))
        S = json.load(open(d / "analysis" / "summary.json"))
        ps = np.load(d / "analysis" / "per_sample.npz")
        bc = json.load(open(d / "analysis" / "box_comparison_E5.json"))
        t = CITED[exp]
        rows = list(csv.DictReader(open(d / "analysis" / "counts.csv")))
        r = {"kept": rm["thinning"]["kept"], "gap": rm["gluing_gap_position"], "closing": rm["reference_steps"]["closing_edge"],
             "main_bar_F43": Y["cech_bars_longest"]["43"][0], "main_bar_F2": Y["cech_bars_longest"]["2"][0],
             "I": Y["I"], "R1": Y["R_primary"], "R2": Y["R_secondary"], "R_P": Y["R_P"],
             "beta1": [Y["beta1_at_R_primary"], Y["beta1_at_R_secondary"]], "rips_beta1_2R1": Y["rips_beta1_at_2R_primary"],
             "checks_passed": [Y["checks_primary"]["passed"], Y["checks_secondary"]["passed"]],
             "cech_F2_eq_F43_file": filecmp.cmp(d / "barcodes" / "cech_F2_Rcap1.csv", d / "barcodes" / "cech_F43_Rcap1.csv", shallow=False),
             "h": S["bound_h"], "Dmin_max": float(ps["Dmin"].max()), "Dmin_median": float(np.median(ps["Dmin"])), "rules": {}}
        for rule in ("primary", "secondary"):
            R = S["rules"][rule]["R"]
            pt = S["rules"][rule]["per_t"]
            c = pt[str(t)]
            byl = {int(x["length"]): x for x in rows if x["rule"] == rule and abs(float(x["t"]) - t) < 1e-12}
            fin = np.flatnonzero(~(ps["Dmin"] + t / 2 < R))
            fed = np.flatnonzero(~(R + t <= ps["dstar"]))
            grid = sorted(float(k) for k in pt)
            t1 = grid[0]
            c1 = pt[str(t1)] if str(t1) in pt else None
            full_adm_ts = [tt for tt in grid if pt[str(tt)]["admissible"] == pt[str(tt)]["segments"]]
            f2_ne_f43 = [tt for tt in grid if pt[str(tt)]["F43_rank_one"] != pt[str(tt)]["F2_rank_one"]]
            idx_vals = sorted({k for tt in grid for k in pt[str(tt)]["index_histogram_admissible"]})
            box = bc["rules"][rule]["per_t"]
            boxsum = {}
            for key in ("E5_box_F43_cloud", "E5_box_F2_cloud", "E5_package_F2_stored"):
                adm = dis = 0
                o1b0 = o0b1 = 0
                for tt, cell in box.items():
                    cc = cell.get(key)
                    if isinstance(cc, dict):
                        adm += cc["admissible"]
                        dis += cc["admissible"] - cc["agree_F43"]
                        o1b0 += cc["ours1_box0_F43"]
                        o0b1 += cc["ours0_box1_F43"]
                        if cc["agree_F2"] != cc["agree_F43"]:
                            boxsum.setdefault("F2_F43_agreement_differs", []).append(tt)
                boxsum[key] = {"admissible_cells": adm, "disagreements": dis, "ours1_box0": o1b0, "ours0_box1": o0b1}
            cb = box[str(t)]["E5_box_F43_cloud"]
            boxtot = {"box_rank_one_all": cb["box_rank_one_all"], "agree_on_adm": cb["agree_F43"], "adm": cb["admissible"]}
            gc = json.load(open(d / "analysis" / rule / "gcd_check.json"))
            ec = json.load(open(d / "analysis" / rule / "edge_check.json"))
            r["rules"][rule] = {
                "R": R, "admissible": c["admissible"], "fraction": c["fraction_admissible"], "F43": c["F43_rank_one"],
                "F2": c["F2_rank_one"], "onset_all": c["F43_onset_all"], "onset_adm": c["F43_onset_among_admissible"],
                "onset_all_F2": c["F2_onset_all"], "onset_adm_F2": c["F2_onset_among_admissible"],
                "index_hist": c["index_histogram_admissible"], "full": c["full_trajectory"],
                "by_length": {L: [int(byl[L]["F43_rank_one"]), int(byl[L]["admissible"]), int(byl[L]["F2_rank_one"])] for L in sorted(byl)},
                "inadmissible_per_length": [int(byl[L]["segments"]) - int(byl[L]["admissible"]) for L in sorted(byl)],
                "fail_containment": [int(len(fin)), int(fin.min()) + 1 if len(fin) else None, int(fin.max()) + 1 if len(fin) else None],
                "fail_edge": int(len(fed)), "t1": t1,
                "t1_summary": None if c1 is None else {k: c1[k] for k in ("admissible", "F43_rank_one", "F43_onset_all", "F43_onset_among_admissible")},
                "fully_admissible_t": [min(full_adm_ts), max(full_adm_ts)] if full_adm_ts else None,
                "n_fully_admissible_t": len(full_adm_ts), "grid": [grid[0], grid[-1], len(grid)],
                "thresholds_F2_ne_F43": f2_ne_f43, "index_values_on_grid": idx_vals,
                "box_grid": boxsum, "box_at_cited": boxtot,
                "gcd_check": {k: gc[k] for k in gc if k in ("mismatches", "n", "segments_checked", "checked")} or gc,
                "edge_check": {k: ec[k] for k in ec if "margin" in k or "max" in k or "edges" in k}}
        A[run] = r
    with open(out, "x") as fh:
        json.dump(A, fh, indent=1, default=str)
    print("written", out)


if __name__ == "__main__":
    main()
