#!/usr/bin/env python3
"""Gap obstruction on the closed sample sets (experiment E2c).

The closed set contains both bridge ends. In the explicit embeddings the bridge end s = 1 of jump k and the first arc sample of arc k + 1 are the same point (r(g), 0), and the bridge end s = 0 is the last arc sample (g, 0). For every pair (explicit_H1, E') this script counts the pairs with d = 0 in explicit_H1 and d' > 0 in E' (Euclidean positions), lists d' there, and reports the seam direction jumps (angle between the one-sided directions of consecutive samples at every piece boundary of the closed set) of every embedding. Writes ``<system>/seam_gap.json``.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

OUT_ROOT = Path(__file__).resolve().parent.parent / "outputs" / "embedding_independence_2026-11-18"


def main() -> int:
    for system in ("rimless", "compass_phi007"):
        A = np.load(OUT_ROOT / system / "embeddings.npz")
        names = json.loads((OUT_ROOT / system / "build_report.json").read_text())["embedding_names"]
        kind, piece = A["closed_kind"], A["closed_piece"]
        D0 = squareform(pdist(A["closed_explicit_H1_positions"]))
        iu = np.triu_indices(len(D0), 1)
        zero = D0[iu] == 0
        out = {"pairs_with_d0_in_explicit_H1": int(zero.sum()), "embeddings": {}}
        boundaries = [i for i in range(len(kind) - 1) if (kind[i], piece[i]) != (kind[i + 1], piece[i + 1])]
        for name in names:
            Dp = squareform(pdist(A[f"closed_{name}_positions"]))[iu][zero]
            pos = Dp > 0
            tan = A[f"closed_{name}_tangents"]
            angles = {"guard": [], "reset": []}
            for b in boundaries:
                side = "guard" if kind[b] == 0 else "reset"
                c = np.clip(np.dot(tan[b], tan[b + 1]), -1, 1)
                angles[side].append(float(np.arccos(c)))
            out["embeddings"][name] = {
                "pairs_d0_dprime_positive": int(pos.sum()),
                "dprime_at_d0_min_median_max": [float(Dp[pos].min()), float(np.median(Dp[pos])), float(Dp[pos].max())] if pos.any() else None,
                "seam_direction_angle_rad": {k: [float(min(v)), float(np.mean(v)), float(max(v))] for k, v in angles.items()},
            }
        (OUT_ROOT / system / "seam_gap.json").write_text(json.dumps(out, indent=1) + "\n")
        print(system, json.dumps(out)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
