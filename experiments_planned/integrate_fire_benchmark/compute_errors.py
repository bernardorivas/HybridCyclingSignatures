#!/usr/bin/env python
"""Hausdorff errors and exact Cech rank onsets of every (case, segment).

For each segment P of each cloud: the d_C Hausdorff distance to the ideal trace A (with the discretization bound), and the smallest offset radius at which im[H_1(O_r(P)) -> H_1(Y)] is nonzero over Q, F_2, and F_3. For the learned arm, also the Hausdorff distance to the ideal trace of the learned map itself.

Usage (from code/):
  .venv/bin/python experiments_planned/integrate_fire_benchmark/compute_errors.py --out-dir <dir> [--learned-dir <dir>/learned] [--workers 3]

Outputs: <dir>/<analysis-dir>/hausdorff.csv, <dir>/<analysis-dir>/hausdorff_secondary_C.csv, <dir>/<analysis-dir>/learned_trace.json. The default of --analysis-dir is analysis.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from multiprocessing import Pool

import numpy as np

import integrate_fire as ifb

CECH_R_CAP = 0.16
SECONDARY_C = 0.1
_STATE = {}


def read_table(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def learned_reference(learned_dir, checkpoint):
    import learned_representation as lr

    model, _ = lr.load_model(os.path.join(learned_dir, checkpoint))
    metrics_name = "metrics.json" if checkpoint == "model.pt" else checkpoint.replace("model_", "metrics_").replace(".pt", ".json")
    with open(os.path.join(learned_dir, metrics_name)) as fh:
        metrics = json.load(fh)
    Q, b = np.array(metrics["alignment_Q"]), np.array(metrics["alignment_b"])
    filled, counts, seam = lr.learned_ideal_trace(model, Q, b, corner_filled=True)
    plain = filled[: counts[0] + counts[1]]
    return filled, plain, counts, seam


def process_case(job):
    case, checkpoint, segments = job
    C = _STATE["C"]
    cloud = ifb.read_lift(_STATE["clouds"], case)
    rows = []
    for seg in segments:
        start, length = int(seg["start"]), int(seg["length"])
        P = cloud[start - 1:start - 1 + length]
        H = ifb.hausdorff_to_ideal_trace(P, C, n_dense=_STATE["n_dense"])
        onset = ifb.cech_rank_onset(P, C, CECH_R_CAP)
        row = dict(case=case, segment_id=seg["segment_id"], start=start, length=length, fraction=seg["fraction"], n_distinct=len(np.unique(P, axis=0)), **H)
        row.update(cech_onset_Q=onset["Q"], cech_onset_F2=onset[2], cech_onset_F3=onset[3])
        if checkpoint:
            filled, plain = _STATE["learned"][checkpoint]
            row["eps_learned_trace_filled"] = ifb.hausdorff_finite(filled, P, C)[0]
            row["eps_learned_trace_plain"] = ifb.hausdorff_finite(plain, P, C)[0]
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--learned-dir", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--analysis-dir", default="analysis", help="subdirectory of --out-dir that receives the outputs")
    ap.add_argument("--n-dense", type=int, default=2**15, help="number of points of A used for the distance from A to a cloud")
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    analysis = os.path.join(out, args.analysis_dir)
    os.makedirs(analysis, exist_ok=True)
    with open(os.path.join(out, "config.json")) as fh:
        config = json.load(fh)
    C = config["C"]
    cases = read_table(os.path.join(out, "cases.csv"))
    segments = read_table(os.path.join(out, "segments.csv"))
    by_case = {}
    for seg in segments:
        by_case.setdefault(seg["case"], []).append(seg)

    _STATE.update(C=C, clouds=os.path.join(out, "clouds"), learned={}, n_dense=args.n_dense)
    learned_summary = {}
    checkpoints = sorted({c["variant"] for c in cases if c["arm"] == "5"})
    for checkpoint in checkpoints:
        filled, plain, counts, seam = learned_reference(args.learned_dir, checkpoint)
        _STATE["learned"][checkpoint] = (filled, plain)
        n_plain = counts[0] + counts[1]
        n_arc = (len(filled) - n_plain) // 2
        # consecutive d_C gaps of the two pieces and of the two direction arcs
        gaps = [float(np.max(np.maximum(np.linalg.norm(np.diff(piece[:, :2], axis=0), axis=1), C * np.linalg.norm(np.diff(piece[:, 2:], axis=0), axis=1)))) for piece in (plain[:counts[0]], plain[counts[0]:], filled[n_plain:n_plain + n_arc], filled[n_plain + n_arc:])]
        # Both sets are dense curves, so a coarser sampling of A keeps the brute-force fallback small.
        H = ifb.hausdorff_to_ideal_trace(filled, C, n_dense=20000)
        H_plain = ifb.hausdorff_to_ideal_trace(plain, C, n_dense=20000)
        learned_summary[checkpoint] = dict(seam, dense_points_per_piece=counts[0], dense_max_consecutive_gap=max(gaps), model_error_filled=H["eps"], model_error_filled_upper=H["eps_upper"] + max(gaps), model_error_plain=H_plain["eps"], d_trace_to_learned=H["d_trace_to_cloud"], d_learned_to_trace=H["d_cloud_to_trace"])
        print(checkpoint, learned_summary[checkpoint], flush=True)
    with open(os.path.join(analysis, "learned_trace.json"), "w") as fh:
        json.dump(learned_summary, fh, indent=2)

    jobs = [(c["case"], c["variant"] if c["arm"] == "5" else "", by_case[c["case"]]) for c in cases]
    rows = []
    with Pool(args.workers) as pool:
        for k, chunk in enumerate(pool.imap(process_case, jobs, chunksize=1)):
            rows.extend(chunk)
            print(f"{k + 1}/{len(jobs)} {jobs[k][0]}", flush=True)
    fields = ["case", "segment_id", "start", "length", "fraction", "n_distinct", "eps", "eps_upper", "d_trace_to_cloud", "d_cloud_to_trace", "discretization_error", "t_worst_trace_point", "cech_onset_Q", "cech_onset_F2", "cech_onset_F3", "eps_learned_trace_filled", "eps_learned_trace_plain"]
    with open(os.path.join(analysis, "hausdorff.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(rows)

    # Error curves of the suspended samples at a second tangent weight, full-cycle segment only.
    with open(os.path.join(analysis, "hausdorff_secondary_C.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["case", "segment_id", "C", "eps", "eps_upper"])
        for c in cases:
            if c["arm"] in ("2", "6"):
                seg = next(s for s in by_case[c["case"]] if s["segment_id"] == "a1.00")
                cloud = ifb.read_lift(_STATE["clouds"], c["case"])
                P = cloud[int(seg["start"]) - 1:int(seg["start"]) - 1 + int(seg["length"])]
                H = ifb.hausdorff_to_ideal_trace(P, SECONDARY_C, n_dense=args.n_dense)
                writer.writerow([c["case"], "a1.00", SECONDARY_C, H["eps"], H["eps_upper"]])
    print(f"wrote {len(rows)} rows to {analysis}/hausdorff.csv")


if __name__ == "__main__":
    main()
