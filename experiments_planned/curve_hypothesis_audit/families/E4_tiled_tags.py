#!/usr/bin/env python3
"""Per-sample tags (T2 format) for a tiled periodic lift of experiment E4.

The tiled lifts of E4 (tiled_periodic_lift.py) repeat one closed period K times and store positions, tangents, physical times and the kind of every sample, but not the piece index. This script rebuilds the tags from the one-period npz that was tiled: piece_kind from its kind array (0 arc, 1 bridge, 2 corner fill) and piece_id = piece + k * (max piece + 1) in copy k, so that pieces of different copies are distinct. It checks that the tiled CSVs are exactly the npz arrays repeated K times (positions, tangents, kind) before writing anything.

Output: sample_index,piece_kind,piece_id (1-based), the tags format of edge_classes.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

KIND_NAMES = {0: "arc", 1: "cylinder", 2: "corner_fill"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lift-npz", type=Path, required=True)
    ap.add_argument("--tiled-dir", type=Path, required=True)
    ap.add_argument("--tiled-base", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")

    with np.load(args.lift_npz, allow_pickle=False) as z:
        pos, tan, kind, piece = z["positions"], z["tangents"], z["kind"], z["piece"]
    tp = np.loadtxt(args.tiled_dir / f"{args.tiled_base}_positions.csv")
    tt = np.loadtxt(args.tiled_dir / f"{args.tiled_base}_tangents.csv")
    tk = np.loadtxt(args.tiled_dir / f"{args.tiled_base}_kind.csv").astype(int)
    n = len(kind)
    if len(tk) % n != 0:
        raise ValueError(f"tiled length {len(tk)} is not a multiple of the period length {n}")
    K = len(tk) // n
    checks = {
        "n_period": n, "n_copies": K, "n_tiled": int(len(tk)),
        "kind_equal": bool(np.array_equal(tk, np.tile(kind.astype(int), K))),
        "positions_max_abs_diff": float(np.max(np.abs(tp - np.tile(pos, (K, 1))))),
        "tangents_max_abs_diff": float(np.max(np.abs(tt - np.tile(tan, (K, 1))))),
    }
    print(json.dumps(checks))
    if not checks["kind_equal"] or checks["positions_max_abs_diff"] > 1e-12 or checks["tangents_max_abs_diff"] > 1e-12:
        raise ValueError("the tiled CSVs are not the npz arrays repeated")
    offset = int(piece.max()) + 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_index", "piece_kind", "piece_id"])
        idx = 1
        for k in range(K):
            for a in range(n):
                w.writerow([idx, KIND_NAMES[int(kind[a])], int(piece[a]) + k * offset])
                idx += 1
    args.out.with_suffix(".json").write_text(json.dumps(checks, indent=2))
    print(f"wrote {args.out} ({idx - 1} samples)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
