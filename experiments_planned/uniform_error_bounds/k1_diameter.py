"""Diameter of the declared set K1 in the relaxed coordinates, from a net of stated mesh.

The largest pairwise Euclidean distance D_net of a net of mesh m satisfies D_net <= diam(K1) <= D_net + 2 m. The largest distance between an identified pair (g_j, 1), (r(g_j), 0) is reported as well.

Usage (from code/):
    .venv/bin/python experiments_planned/uniform_error_bounds/k1_diameter.py --system rimless --out-dir <abs path>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uniform_error_bounds as ueb  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=sorted(ueb.SYSTEMS), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mesh", type=float, default=2e-3)
    args = parser.parse_args()

    spec = ueb.SYSTEMS[args.system]
    exact = ueb.Exact(args.system)
    n_impacts = spec["n_impacts"]
    arcs = ueb.simulate_reference(exact, n_impacts, spec["max_time"], 1e-12, 1e-13)
    points = []
    for j in range(n_impacts):
        times, _, _ = ueb.arc_time_net(exact, arcs[j], args.mesh)
        base = arcs[j]["sol"](times).T
        points.append(np.hstack([base, np.zeros((len(times), 1))]))
        s = np.linspace(0.0, 1.0, int(np.ceil(1.0 / (2.0 * args.mesh))) + 1)
        points.append(np.hstack([np.tile(arcs[j]["g"], (len(s), 1)), s[:, None]]))
    x = np.vstack(points)
    best = 0.0
    for start in range(0, len(x), 2000):
        best = max(best, float(cdist(x[start : start + 2000], x).max()))
    pair = [float(np.linalg.norm(np.concatenate([a["g"], [1.0]]) - np.concatenate([a["r"], [0.0]]))) for a in arcs]
    out = dict(
        system=args.system,
        mesh=args.mesh,
        n_points=int(len(x)),
        diameter_of_net=best,
        diameter_upper_bound=best + 2.0 * args.mesh,
        coordinate_min=[float(v) for v in x.min(0)],
        coordinate_max=[float(v) for v in x.max(0)],
        distance_between_identified_pairs=pair,
    )
    path = args.out_dir / args.system / "k1_diameter.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
