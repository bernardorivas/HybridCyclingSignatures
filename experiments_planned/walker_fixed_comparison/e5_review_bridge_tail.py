#!/usr/bin/env python3
"""Independent review (2026-11-19): geometry of the encoded bridge at the periodic orbit, on the reviewer's dense
samples (arc time step 1e-3, s step 1e-3, tag-aware finite-difference directions, my_reference.npz).
For each run: the bridge point closest to E(x*, 0) in position and in d_C, the gap at s = 1, the largest d_C from a
bridge point after that closest point (the tail) to the rest of the encoded loop (the arc and the bridge before it),
and the arc point closest to E(g*, 1).
Usage (from code/): python e5_review_bridge_tail.py <run> [...]   Writes REV/bridge_tail.json (refuses to overwrite).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REV = HERE.parent / "outputs" / "walker_fixed_comparison_E5_2026-11-19" / "review_2026-11-19"
C = 0.3


def main(argv):
    out = REV / "bridge_tail.json"
    if out.exists():
        raise FileExistsError(out)
    res = {}
    for run in argv[1:]:
        z = np.load(REV / run / "my_reference.npz")
        Z, U, pc = z["Zdense"], z["Udense"], z["piece_dense"]
        arc, br = np.flatnonzero(pc == 0), np.flatnonzero(pc == 1)
        s = np.arange(len(br)) / (len(br) - 1)
        dpos = np.linalg.norm(Z[br] - Z[arc[0]], axis=1)
        ddc = np.maximum(dpos, C * np.linalg.norm(U[br] - U[arc[0]], axis=1))
        i = int(dpos.argmin())
        rest = np.r_[arc, br[:i + 1]]

        def dc_to(idx, q):
            return np.maximum(np.linalg.norm(Z[idx] - Z[q], axis=1), C * np.linalg.norm(U[idx] - U[q], axis=1))

        tail = br[i:]
        tail_dc = np.array([dc_to(rest, q).min() for q in tail])
        tail_pos = np.array([np.linalg.norm(Z[rest] - Z[q], axis=1).min() for q in tail])
        da = dc_to(arc, br[-1])
        k = int(da.argmin())
        res[run] = {"gap_s1_position": float(dpos[-1]), "closest_position": float(dpos[i]), "s_closest_position": float(s[i]),
                    "closest_dC": float(ddc.min()), "s_closest_dC": float(s[ddc.argmin()]),
                    "tail_max_dC_to_rest_of_loop": float(tail_dc.max()), "tail_max_position_to_rest_of_loop": float(tail_pos.max()),
                    "E_g1_nearest_arc_dC": float(da[k]), "E_g1_nearest_arc_position": float(np.linalg.norm(Z[arc[k]] - Z[br[-1]])),
                    "E_g1_nearest_arc_time": float(k * 1e-3), "arc_period": float((len(arc) - 1) * 1e-3)}
        print(run, json.dumps({a: round(b, 4) for a, b in res[run].items()}), flush=True)
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
