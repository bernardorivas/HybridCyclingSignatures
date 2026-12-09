#!/usr/bin/env python3
"""Regenerate the inputs of experiment E2c that the first worker wrote without a script, and compare them with the files in use (review, 2026-11-18).

Files covered:
- ``validation_cyclingsignatures/e2_rimless_corner_filled_boxsize0p3_{points,phase,segments}.csv`` and ``validation_cyclingsignatures/jobs.tsv``: the E2 corner-filled rimless lift (positions and tangents side by side), the phase (index within the piece divided by the piece size, the convention of ``prepare_jobs.py``), and the E2 segment starts (1-based start, length).
- ``<system>/julia/jobs_barcode_T0p2.tsv`` and ``compass_phi007/julia/jobs_births_T0p2.tsv``: the lines of ``jobs.tsv`` with the threshold replaced by 0.2 times the diameter (barcodes) and the births threshold of the compass replaced in the same way.

Run from ``code/``: ``.venv/bin/python experiments_planned/embedding_independence/make_validation_inputs.py``. Writes the regenerated files to ``outputs/embedding_independence_2026-11-18/review/regenerated/`` (refuses to overwrite) and prints the comparison; ``review/regenerated/comparison.json`` records it.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE.parent / "outputs" / "embedding_independence_2026-11-18"
E2 = HERE.parent / "outputs" / "exact_suspension_control_2026-11-17" / "rimless" / "exact_suspension_corner_filled" / "boxsize_0p3"
REGEN = OUT_ROOT / "review" / "regenerated"
T_FRACTION = 0.2


def phase_of(piece):
    phase = np.zeros(len(piece))
    for k in np.unique(piece):
        idx = np.flatnonzero(piece == k)
        phase[idx] = np.arange(len(idx)) / len(idx)
    return phase


def main() -> int:
    REGEN.mkdir(parents=True, exist_ok=False)
    cmp = {}
    z = np.load(E2 / "rimless_exact_suspension_corner_filled.npz")
    pts = np.hstack([z["positions"], z["tangents"]])
    ph = phase_of(z["piece"])
    rows = list(csv.DictReader(open(E2 / "subsegments_rimless_exact_suspension_corner_filled_segment_starts.csv")))
    segs = np.array([[int(r["start_index"]), int(r["segment_length"])] for r in rows])
    np.savetxt(REGEN / "e2_rimless_corner_filled_boxsize0p3_points.csv", pts, delimiter=" ", fmt="%.17g")
    np.savetxt(REGEN / "e2_rimless_corner_filled_boxsize0p3_phase.csv", ph, fmt="%.17g")
    np.savetxt(REGEN / "e2_rimless_corner_filled_boxsize0p3_segments.csv", segs, delimiter=",", fmt="%d")
    vdir = OUT_ROOT / "validation_cyclingsignatures"
    cmp["points_max_abs_difference"] = float(np.abs(np.loadtxt(vdir / "e2_rimless_corner_filled_boxsize0p3_points.csv") - pts).max())
    cmp["phase_max_abs_difference"] = float(np.abs(np.loadtxt(vdir / "e2_rimless_corner_filled_boxsize0p3_phase.csv") - ph).max())
    cmp["segments_equal"] = bool(np.array_equal(np.loadtxt(vdir / "e2_rimless_corner_filled_boxsize0p3_segments.csv", delimiter=",", dtype=int), segs))
    used = [line.split("\t") for line in (vdir / "jobs.tsv").read_text().split("\n") if line.strip()]
    cmp["validation_jobs"] = [{"mode": j[0], "points": Path(j[1]).name, "metric": j[2], "threshold": j[5] if j[0] == "births" else j[3]} for j in used]
    # Threshold-0.2 job lists.
    for system in ("rimless", "compass_phi007"):
        jdir = OUT_ROOT / system / "julia"
        meta = json.loads((jdir / "levels.json").read_text())
        base = [line.split("\t") for line in (jdir / "jobs.tsv").read_text().split("\n") if line.strip()]
        bar, births = [], []
        for j in base:
            key = Path(j[1]).stem
            T = repr(T_FRACTION * meta[key]["diameter"])
            if j[0] == "barcode":
                bar.append("\t".join(j[:3] + [T] + j[4:]))
            else:
                births.append("\t".join(j[:5] + [T] + j[6:]))
        (REGEN / f"{system}__jobs_barcode_T0p2.tsv").write_text("\n".join(bar) + "\n")
        (REGEN / f"{system}__jobs_births_T0p2.tsv").write_text("\n".join(births) + "\n")
        for label, mine in (("jobs_barcode_T0p2.tsv", bar), ("jobs_births_T0p2.tsv", births)):
            path = jdir / label
            if path.exists():
                theirs = [line for line in path.read_text().split("\n") if line.strip()]
                cmp[f"{system}/{label}"] = {"lines_in_use": len(theirs), "lines_regenerated": len(mine), "lines_in_use_not_regenerated": len(set(theirs) - set(mine))}
            else:
                cmp[f"{system}/{label}"] = "not present"
    (REGEN / "comparison.json").write_text(json.dumps(cmp, indent=1) + "\n")
    print(json.dumps(cmp, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
