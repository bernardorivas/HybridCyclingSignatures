#!/usr/bin/env python3
"""Point clouds, phases, segments and the Julia job list for experiment E2c.

Reads ``<system>/embeddings.npz`` written by ``build_embeddings.py`` and writes ``<system>/julia/``: one CSV per embedding and level, the phase of every sample, the segments (full trajectory and the stored random subsegments of seed 20260512), and ``jobs.tsv`` for ``rips_h1.jl batch``. Existing files are kept.

Levels (fixed before any rank was computed):
positions    interior sample set, Euclidean distance
directions   interior sample set with the stored or exact unit directions, d_C with C = 0.3 on both sides (the C of the stored learned runs)
corner       corner-filled sample set, d_C with C = 0.3

Barcode threshold: T = 0.4 times the diameter of the sample set in its metric (computational cap, fixed in advance).
Phase: lap k is arc k followed by bridge k (and its corner samples); the phase of a sample is its index within its lap divided by the number of samples of the lap.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE.parent / "outputs" / "embedding_independence_2026-11-18"
CODE_ROOT = HERE.parent.parent
STORED = {
    "rimless": CODE_ROOT / "chyll_v2/cycling_signature/data/rimless_wheel/subsegments_chyll_v2_phaseB_diff_segment_starts.csv",
    "compass_phi007": CODE_ROOT / "chyll_v2/cycling_signature/data/compass_gait_phi007/subsegments_chyll_v2_compass_phaseA_segment_starts.csv",
}
C_PRIMARY = 0.3
T_FRACTION = 0.4
LEVELS = ("positions", "directions", "corner")


def phase_of(kind, piece):
    # Lap index: arcs carry their own index, bridges and corners the index of their jump (the arc before them).
    lap = np.asarray(piece)
    phase = np.zeros(len(lap))
    for k in np.unique(lap):
        idx = np.where(lap == k)[0]
        phase[idx] = np.arange(len(idx)) / len(idx)
    return phase


def metric_name(level, npos):
    return "euclid" if level == "positions" else f"dC,{npos},{C_PRIMARY!r}"


def diameter(points, level, npos):
    if level == "positions":
        return float(pdist(points).max())
    dp = pdist(points[:, :npos])
    du = pdist(points[:, npos:])
    return float(np.maximum(dp, C_PRIMARY * du).max())


def main() -> int:
    for system in STORED:
        root = OUT_ROOT / system
        A = np.load(root / "embeddings.npz")
        report = json.loads((root / "build_report.json").read_text())
        names = report["embedding_names"]
        jdir = root / "julia"
        jdir.mkdir(exist_ok=True)
        # Segments in interior indices (1-based starts), and the corner-set ranges of the same relaxed points.
        rows = list(csv.DictReader(open(STORED[system])))
        n_int = len(A["interior_kind"])
        segs_int = [(1, n_int)] + [(int(r["start_index"]), int(r["segment_length"])) for r in rows]
        # Map interior index -> closed index -> corner index.
        kind_cl, s_cl = A["closed_kind"], A["closed_s"]
        is_int = ~((kind_cl == 1) & ((s_cl == 0.0) | (s_cl == 1.0)))
        int_to_closed = np.where(is_int)[0]
        corner_kind = A["corner_kind"]
        closed_to_corner = np.where(corner_kind != 2)[0]
        assert len(closed_to_corner) == len(kind_cl)
        int_to_corner = closed_to_corner[int_to_closed]
        segs_cor = []
        for s, l in segs_int:
            a = int_to_corner[s - 1]
            b = int_to_corner[s + l - 2]
            if (s, l) == (1, n_int):
                a, b = 0, len(corner_kind) - 1
            segs_cor.append((a + 1, b - a + 1))
        with open(jdir / "segments_interior.csv", "w") as h:
            h.write("\n".join(f"{s},{l}" for s, l in segs_int) + "\n")
        with open(jdir / "segments_corner.csv", "w") as h:
            h.write("\n".join(f"{s},{l}" for s, l in segs_cor) + "\n")
        np.savetxt(jdir / "phase_interior.csv", phase_of(A["interior_kind"], A["interior_piece"]), fmt="%.17g")
        np.savetxt(jdir / "phase_corner.csv", phase_of(A["corner_kind"], A["corner_piece"]), fmt="%.17g")
        np.save(jdir / "int_to_corner.npy", int_to_corner)
        jobs_bar, jobs_bar3, jobs_birth = [], [], []
        meta = {}
        for name in names:
            for level in LEVELS:
                if level == "positions":
                    pts = A[f"interior_{name}_positions"]
                    npos = pts.shape[1]
                elif level == "directions":
                    p = A[f"interior_{name}_positions"]
                    pts = np.hstack([p, A[f"interior_{name}_tangents"]])
                    npos = p.shape[1]
                else:
                    p = A[f"corner_{name}_positions"]
                    pts = np.hstack([p, A[f"corner_{name}_tangents"]])
                    npos = p.shape[1]
                path = jdir / f"{name}__{level}.csv"
                if not path.exists():
                    np.savetxt(path, pts, delimiter=" ", fmt="%.17g")
                diam = diameter(pts, level, npos)
                T = T_FRACTION * diam
                metric = metric_name(level, npos)
                meta[f"{name}__{level}"] = {"npos": npos, "metric": metric, "diameter": diam, "T": T, "samples": int(len(pts))}
                for p_field, bucket in ((2, jobs_bar), (3, jobs_bar3)):
                    bucket.append(["barcode", str(path), metric, repr(T), str(p_field), str(jdir / f"bars_{name}__{level}__F{p_field}.csv")])
                seg_file = jdir / ("segments_corner.csv" if level == "corner" else "segments_interior.csv")
                phase_file = jdir / ("phase_corner.csv" if level == "corner" else "phase_interior.csv")
                jobs_birth.append(["births", str(path), metric, str(phase_file), str(seg_file), repr(T), str(jdir / f"births_{name}__{level}.csv")])
        (jdir / "levels.json").write_text(json.dumps(meta, indent=1) + "\n")
        # Order: births first (needed by every test), then F_2 barcodes, then F_3 barcodes; positions before directions.
        order = sorted(jobs_birth, key=lambda j: LEVELS.index(Path(j[1]).stem.split("__")[1]))
        order += sorted(jobs_bar, key=lambda j: LEVELS.index(Path(j[1]).stem.split("__")[1]))
        order += sorted(jobs_bar3, key=lambda j: LEVELS.index(Path(j[1]).stem.split("__")[1]))
        with open(jdir / "jobs.tsv", "w") as h:
            for j in order:
                h.write("\t".join(j) + "\n")
        print(system, len(order), "jobs", json.dumps(meta)[:1500])
    return 0


if __name__ == "__main__":
    sys.exit(main())
