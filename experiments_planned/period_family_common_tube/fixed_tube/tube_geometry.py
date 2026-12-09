#!/usr/bin/env python3
"""Period-1 geometry of the tube sample set Q (no daughter sample is read).

Q is the union of the five period-1 lifts in psi coordinates (4.00, 4.75, 5.00, 5.02, 5.20 degrees) from ``build_psi_lifts.py``. Writes ``Q_points.csv`` (10 columns), ``Q_phase.csv``, ``Q_lift_index.csv`` and ``tube_geometry.json`` with: the diameter of Q in d_C, the Hausdorff distances between the lifts, the largest consecutive d_C step, the smallest edge length at which the phase cocycle condition max |theta| < 1/3 fails (theta the lift of the phase difference to (-1/2, 1/2]), and for each lift the smallest d_C distance between samples whose phases differ by at least 1/4 (mod 1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SLOPES = ("4p00", "4p75", "5p00", "5p02", "5p20")


def dmat(X: np.ndarray, Y: np.ndarray, C: float) -> np.ndarray:
    dp = np.sqrt(((X[:, None, :5] - Y[None, :, :5]) ** 2).sum(-1))
    du = np.sqrt(((X[:, None, 5:] - Y[None, :, 5:]) ** 2).sum(-1))
    return np.maximum(dp, C * du)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lift-dir", type=Path, required=True)
    ap.add_argument("--spacing-tag", default="0p05")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--C", type=float, default=1.0)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pts, phase, which = [], [], []
    for k, s in enumerate(SLOPES):
        base = args.lift_dir / f"psi_compass_slope{s}_period1_spacing{args.spacing_tag}"
        p = np.loadtxt(f"{base}_points.csv")
        pts.append(p)
        phase.append(np.loadtxt(f"{base}_phase.csv"))
        which.append(np.full(len(p), k))
    P = np.vstack(pts); ph = np.concatenate(phase); w = np.concatenate(which)
    tag = "" if args.C == 1.0 else f"_C{args.C:g}".replace(".", "p")
    for name, arr, fmt in (("Q_points", P, "%.17g"), ("Q_phase", ph, "%.17g"), ("Q_lift_index", w, "%d")):
        f = args.out_dir / f"{name}.csv"
        if not f.exists():
            np.savetxt(f, arr, fmt=fmt, delimiter=" ")
    D = dmat(P, P, args.C)
    delta = ph[None, :] - ph[:, None]
    theta = np.abs(delta - np.round(delta))
    iu = np.triu_indices(len(P), 1)
    bad = theta[iu] >= 1 / 3
    out = {
        "C": args.C, "n_samples": int(len(P)), "per_lift": [int(len(x)) for x in pts],
        "diameter": float(D[iu].max()),
        "cocycle_condition_fails_from_edge_length": float(D[iu][bad].min()) if bad.any() else None,
        "max_consecutive_step_per_lift": [],
        "far_phase_min_distance_per_lift": [],
        "hausdorff": {},
        "nearest_other_lift_max": {},
    }
    for k in range(len(SLOPES)):
        sel = np.flatnonzero(w == k)
        Dk = D[np.ix_(sel, sel)]
        n = len(sel)
        out["max_consecutive_step_per_lift"].append(float(max(Dk[i, (i + 1) % n] for i in range(n))))
        dk = ph[sel][None, :] - ph[sel][:, None]
        far = np.abs(dk - np.round(dk)) >= 0.25
        out["far_phase_min_distance_per_lift"].append(float(Dk[far].min()))
        for l in range(len(SLOPES)):
            if l <= k:
                continue
            sl = np.flatnonzero(w == l)
            Dkl = D[np.ix_(sel, sl)]
            out["hausdorff"][f"{SLOPES[k]}-{SLOPES[l]}"] = float(max(Dkl.min(1).max(), Dkl.min(0).max()))
        others = np.flatnonzero(w != k)
        out["nearest_other_lift_max"][SLOPES[k]] = float(D[np.ix_(sel, others)].min(1).max())
    f = args.out_dir / f"tube_geometry{tag}.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
