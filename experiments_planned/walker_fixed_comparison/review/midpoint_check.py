#!/usr/bin/env python3
"""Review r2-rev: E of the periodic orbit between the dense reference samples. Samples the arc at the midpoints of the
1e-3 time grid and on a 1e-4 grid, and the bridge at s = (k + 1/2)/1000 and on a 1e-4 grid, encodes them with the
checkpoint, and reports the largest distance to the reference set Q of each run: positional distance always, full d_C with
V(z)/|V(z)| directions for the vector-field runs, and full d_C with forward differences for the finite-difference runs on
the midpoint grid only (at 1e-4 the float32 encoder makes finite differences noise). Compared with R_primary, the
smallest R used. Writes review_r2-rev/midpoint_check.json (refuses to overwrite)."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indep_orbits as O  # noqa: E402

out = O.REV / "midpoint_check.json"
if out.exists():
    raise FileExistsError(out)
res = {}
for system, runs, model in (("rimless", ("rimless_diff", "rimless_vfield"), "rimless_wheel_phaseB_finetune"),
                            ("compass", ("compass_vfield", "compass_diff"), "compass_gait_phi007")):
    info, sysobj, xs, g, tau, sol = O.rimless() if system == "rimless" else O.compass()
    nets = O.nets_for(O.CODE / "chyll_v2/runs" / model)
    for label, dt in (("midpoints_1e-3", None), ("grid_1e-4", 1e-4)):
        if dt is None:
            ts = np.arange(0.0, tau, 1e-3)[:-1] + 5e-4
            s = (np.arange(1000) + 0.5) / 1000
        else:
            ts = np.arange(0.0, tau, dt)
            s = np.arange(10001) / 10000
        xa = np.hstack([sol.sol(ts).T, np.zeros((len(ts), 1))])
        xb = np.hstack([np.tile(g, (len(s), 1)), s[:, None]])
        za = O.ex.model_call(nets.encoder, xa).astype(np.float64)
        zb = O.ex.model_call(nets.encoder, xb).astype(np.float64)
        Z = np.vstack([za, zb])
        for run in runs:
            Q = np.loadtxt(O.OUT / run / "reference/reference_points.csv")
            k = Q.shape[1] // 2
            Dp = cdist(Z, Q[:, :k])
            r = {"samples": len(Z), "max_positional_dist_to_Q": float(Dp.min(1).max()),
                 "R_primary": json.load(open(O.OUT / run / "Y.json"))["R_primary"]}
            if run.endswith("vfield") or dt is None:
                if run.endswith("vfield"):
                    U = O.unit(O.ex.model_call(nets.vfield, Z.astype(np.float32)).astype(np.float64))
                else:
                    da, db = np.diff(za, axis=0), np.diff(zb, axis=0)
                    U = np.vstack([O.unit(np.vstack([da, da[-1:]])), O.unit(np.vstack([db, db[-1:]]))])
                D = np.maximum(Dp, O.C * cdist(U, Q[:, k:]))
                r["max_dC_dist_to_Q"] = float(D.min(1).max())
            res[f"{run}:{label}"] = r
            print(run, label, r, flush=True)
with open(out, "x") as fh:
    json.dump(res, fh, indent=1)
