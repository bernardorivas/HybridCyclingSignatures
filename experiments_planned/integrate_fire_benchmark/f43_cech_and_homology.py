#!/usr/bin/env python
"""F_43 recomputation (2026-11-19), part 1: exact Cech rank onsets and beta_1 of the comparison spaces over F_43.

1. For every (case, segment) of <out>/analysis_reviewed/hausdorff.csv, the onset of the exact Cech rank with the unchanged function integrate_fire.cech_rank_onset (r_cap 0.16, as compute_errors.py), over Q, F_2, F_3 and F_43. The Q, F_2 and F_3 onsets are compared with the stored ones for exact equality (validation). The stable-window verdict of the stored table (onset <= window_lo) is recomputed with each field. For each row the bound h (largest consecutive d_C inside the segment, computed here from the stored cloud) is written next to the window, so that the offset radius r can be compared with h/2.
2. beta_1 over F_2, F_3, F_43 of the nerve of the cover of Y by its boxes and of the package's flag complex (Chebyshev distance one), for tube and ideal, with the unchanged function independent_recomputation.comparison_space_homology; the list of primes of its flag-complex helper is widened to (2, 3, 43) for this process only.

Usage (from code/):
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python experiments_planned/integrate_fire_benchmark/f43_cech_and_homology.py \
    --out-dir <E1 output dir> --dest <E1 output dir>/f43_2026-11-19/cech_homology

Nothing is written outside --dest, and --dest must not exist or be empty.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import os
import time

import numpy as np

import independent_recomputation as ir
import integrate_fire as ifb

CECH_R_CAP = 0.16   # as compute_errors.py
PRIMES = (2, 3, 43)


def read_table(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fl(x):
    return float(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dest", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    dest = os.path.abspath(args.dest)
    if os.path.isdir(dest) and os.listdir(dest):
        raise SystemExit(f"{dest} exists and is not empty")
    os.makedirs(dest, exist_ok=True)
    with open(os.path.join(out, "config.json")) as fh:
        config = json.load(fh)
    C = config["C"]
    t0 = time.time()

    # ---- 2. homology of the comparison spaces over F_2, F_3, F_43 ----
    ir.betti_1_of_flag_complex = functools.partial(ir.betti_1_of_flag_complex, primes=PRIMES)
    homology = {}
    for space, sig_dir in (("tube", "tube_main"), ("ideal", "ideal_main")):
        boxes = np.loadtxt(os.path.join(out, "signatures", sig_dir, "boxes.csv"), delimiter=",", dtype=int, ndmin=2)
        homology[space] = dict(n_boxes=int(len(boxes)), **ir.comparison_space_homology(boxes))
        print(space, json.dumps(homology[space]), flush=True)
    stored_rec = json.load(open(os.path.join(out, "review", "independent_recomputation.json")))
    homology["validation_against_review"] = {}
    for space in ("tube", "ideal"):
        for cplx in ("nerve_of_boxes", "nerve_of_package"):
            st = stored_rec[f"comparison_space_{space}"]["homology"][cplx]
            new = homology[space][cplx]
            homology["validation_against_review"][f"{space}|{cplx}"] = all(st[k] == new[k] for k in st)
    with open(os.path.join(dest, "homology_F2_F3_F43.json"), "w") as fh:
        json.dump(homology, fh, indent=2)

    # ---- 1. Cech onsets ----
    haus = read_table(os.path.join(out, "analysis_reviewed", "hausdorff.csv"))
    sw = {}
    for sp in ("tube", "ideal"):
        for r in read_table(os.path.join(out, "analysis_reviewed", f"stable_window_{sp}.csv")):
            sw[(sp, r["case"], r["segment_id"])] = r
    cache_case, cloud = None, None
    rows = []
    n_equal = {"Q": 0, 2: 0, 3: 0}
    for k, h in enumerate(haus):
        case = h["case"]
        if case != cache_case:
            cloud = ifb.read_lift(os.path.join(out, "clouds"), case)
            cache_case = case
        s, L = int(h["start"]), int(h["length"])
        P = cloud[s - 1:s - 1 + L]
        onset = ifb.cech_rank_onset(P, C, CECH_R_CAP, primes=PRIMES)
        U = P[:, 2:] / np.linalg.norm(P[:, 2:], axis=1, keepdims=True)   # unit directions, as the Julia drivers
        consec = np.maximum(np.hypot(*(P[1:, :2] - P[:-1, :2]).T), C * np.hypot(*(U[1:] - U[:-1]).T))
        bound = float(consec.max())
        row = dict(case=case, segment_id=h["segment_id"], start=s, length=L, bound_h=bound, bound_half=bound / 2.0,
                   eps=fl(h["eps"]), eps_upper=fl(h["eps_upper"]),
                   onset_Q=onset["Q"], onset_F2=onset[2], onset_F3=onset[3], onset_F43=onset[43],
                   stored_onset_Q=fl(h["cech_onset_Q"]), stored_onset_F2=fl(h["cech_onset_F2"]), stored_onset_F3=fl(h["cech_onset_F3"]))
        for key, col in (("Q", "Q"), (2, "F2"), (3, "F3")):
            eq = row[f"onset_{col}"] == row[f"stored_onset_{col}"]
            row[f"equal_stored_{col}"] = eq
            n_equal[key] += eq
        row["F43_equals_F2"] = row["onset_F43"] == row["onset_F2"]
        row["F43_equals_Q"] = row["onset_F43"] == row["onset_Q"]
        for sp in ("tube", "ideal"):
            w = sw.get((sp, case, h["segment_id"]))
            if w is None:
                for c in ("applies", "window_lo", "window_hi", "r0_P", "verdict_F2_stored", "verdict_F2", "verdict_F43", "offset_above_bound_half"):
                    row[f"{sp}_{c}"] = ""
                continue
            applies = w["corollary_applies"] == "True"
            lo = fl(w["window_lo"]) if applies else math.nan
            row[f"{sp}_applies"] = applies
            row[f"{sp}_window_lo"] = w["window_lo"]
            row[f"{sp}_window_hi"] = w["window_hi"]
            row[f"{sp}_r0_P"] = w["r0_P"]
            row[f"{sp}_verdict_F2_stored"] = w["agreement_cech"]
            for col in ("F2", "F43"):
                row[f"{sp}_verdict_{col}"] = ("yes" if row[f"onset_{col}"] <= lo else "no") if applies else "window empty"
            # the window's lower end eps_upper is an offset radius; it is above the curve-resolution bound when eps_upper > h/2
            row[f"{sp}_offset_above_bound_half"] = (lo > bound / 2.0) if applies else ""
        rows.append(row)
        if k % 50 == 0:
            print(f"{k}/{len(haus)} {case} {h['segment_id']} onset Q {onset['Q']:.6g} F2 {onset[2]:.6g} F43 {onset[43]:.6g} ({time.time() - t0:.0f} s)", flush=True)
    with open(os.path.join(dest, "cech_onsets_F43.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    summ = {"n_rows": len(rows), "equal_to_stored": {str(k): v for k, v in n_equal.items()},
            "F43_equals_F2": sum(r["F43_equals_F2"] for r in rows), "F43_equals_Q": sum(r["F43_equals_Q"] for r in rows),
            "seconds": time.time() - t0}
    for sp in ("tube", "ideal"):
        sel = [r for r in rows if r[f"{sp}_applies"] is True]
        summ[sp] = {"window_nonempty": len(sel),
                    "verdict_F2_recomputed_equals_stored": sum(r[f"{sp}_verdict_F2"] == r[f"{sp}_verdict_F2_stored"] for r in rows if r[f"{sp}_applies"] != ""),
                    "yes_F2": sum(r[f"{sp}_verdict_F2"] == "yes" for r in sel), "yes_F43": sum(r[f"{sp}_verdict_F43"] == "yes" for r in sel),
                    "window_lo_above_bound_half": sum(r[f"{sp}_offset_above_bound_half"] is True for r in sel),
                    "yes_F43_and_above_bound_half": sum(r[f"{sp}_verdict_F43"] == "yes" and r[f"{sp}_offset_above_bound_half"] is True for r in sel)}
    with open(os.path.join(dest, "cech_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
