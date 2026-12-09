#!/usr/bin/env python3
"""Cocycle births against CyclingSignatures.jl on the E2 corner-filled rimless lift, boxsize 0.3 (experiment E2c).

The E2 cell ``rimless/exact_suspension_corner_filled/boxsize_0p3`` (read-only) ran ``run_subsegments.jl`` with boxsize 0.3, sb-radius 1, C = 0.3, r_max = 0.3, and its comparison space has beta_1 = 1. The cocycle births of the same segments on the same lift, d_C with C = 0.3, up to edge length 0.3, are in ``validation_cyclingsignatures/births_e2_rimless_corner_filled_boxsize0p3.csv``. CyclingSignatures' radius r is the edge-length threshold of the distance complex, so both births are edge lengths. The rank at r is one when the birth is at most r. Writes ``validation_cyclingsignatures/comparison.json``.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "embedding_independence_2026-11-18" / "validation_cyclingsignatures"
E2 = HERE.parent / "outputs" / "exact_suspension_control_2026-11-17" / "rimless" / "exact_suspension_corner_filled" / "boxsize_0p3"


def main() -> int:
    mine = list(csv.DictReader(open(OUT / "births_e2_rimless_corner_filled_boxsize0p3.csv")))
    theirs = list(csv.DictReader(open(E2 / "subsegments_rimless_exact_suspension_corner_filled_birth_summary.csv")))
    starts = list(csv.DictReader(open(E2 / "subsegments_rimless_exact_suspension_corner_filled_segment_starts.csv")))
    assert len(mine) == len(theirs) == len(starts)
    h = json.loads((E2 / "cell.json").read_text())["parameters"]["h"]
    radii = np.linspace(0.0, 0.3, 101)
    b_mine = np.array([float(r["birth_F2"]) for r in mine])
    b_cs = []
    ranks_cs_max = 0
    for r in theirs:
        births = sorted(float(v) for v in r["births"].split(";") if v)
        b_cs.append(births[0] if births else np.inf)
        ranks_cs_max = max(ranks_cs_max, len(births))
    b_cs = np.array(b_cs)
    for row_m, row_s in zip(mine, starts):
        assert int(row_m["start"]) == int(row_s["start_index"]) and int(row_m["length"]) == int(row_s["segment_length"])
    out = {"segments": len(mine), "curve_resolution_h": h, "max_rank_cyclingsignatures": ranks_cs_max}
    for label, sel_r in (("all grid radii", radii > 0), ("grid radii above h", radii > h)):
        rr = radii[sel_r]
        rm = (b_mine[:, None] <= rr[None, :]).astype(int)
        rc = (b_cs[:, None] <= rr[None, :]).astype(int)
        diff = rm != rc
        out[label] = {
            "grid_radii": int(len(rr)),
            "segment_radius_cells": int(diff.size),
            "disagreements": int(diff.sum()),
            "segments_with_disagreement": int(diff.any(axis=1).sum()),
            "cocycle_rank1_cs_rank0": int((rm > rc).sum()),
            "cocycle_rank0_cs_rank1": int((rm < rc).sum()),
        }
    both = np.isfinite(b_mine) & np.isfinite(b_cs)
    out["births_both_finite"] = int(both.sum())
    out["births_equal"] = int(np.sum(np.isclose(b_mine[both], b_cs[both], rtol=1e-9, atol=1e-12)))
    out["birth_cocycle_minus_cs_min_max"] = [float((b_mine[both] - b_cs[both]).min()), float((b_mine[both] - b_cs[both]).max())] if both.any() else None
    out["finite_only_cocycle"] = int(np.sum(np.isfinite(b_mine) & ~np.isfinite(b_cs)))
    out["finite_only_cs"] = int(np.sum(~np.isfinite(b_mine) & np.isfinite(b_cs)))
    bars = list(csv.DictReader(open(OUT / "bars_e2_rimless_corner_filled_boxsize0p3_F2.csv")))
    out["full_trajectory_bars_F2_T0p3"] = [(float(b["birth"]), float(b["death"])) for b in bars if float(b["death"]) - float(b["birth"]) > 1e-3]
    (OUT / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
