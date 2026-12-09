#!/usr/bin/env python3
"""Review r2-rev: per-step maxima, along the stored compass trajectory, of the physical distance to the periodic orbit
(from indep_orbits.py) and of the latent distance D(x) to each reference set, and the samples that fail the containment
D(x) + t/2 < R at the cited thresholds. Writes outputs/.../review_r2-rev/compass_transient_steps.json (no overwrite)."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indep_segments as M  # noqa: E402

out = M.REV / "compass_transient_steps.json"
if out.exists():
    raise FileExistsError(out)
phys = np.load(M.REV / "compass_transient_physical_distance.npy")
arcs = json.load(open(M.REV / "indep_orbits.json"))["compass_transient"]["arc_lengths"]
bounds, i = [], 0
for a in arcs:
    bounds.append((i, i + a + 50))       # arc then 50 bridge samples
    i += a + 50
res = {"steps_1based_sample_ranges": [[b0 + 1, b1] for b0, b1 in bounds],
       "physical_max_by_step": [float(phys[b0:b1].max()) for b0, b1 in bounds]}
for run in ("compass_vfield", "compass_diff"):
    d, base, _, t, _ = M.RUNS[run]
    X = np.hstack([np.loadtxt(d / f"{base}_positions.csv"), np.loadtxt(d / f"{base}_tangents.csv")])
    Q = np.loadtxt(M.OUT / run / "reference/reference_points.csv")
    D = M.dmat(X, Q).min(1)
    mine = json.load(open(M.REV / f"indep_{run}.json"))
    res[run] = {"latent_D_max_by_step": [float(D[b0:b1].max()) for b0, b1 in bounds]}
    for rule in ("primary", "secondary"):
        R = mine["rules"][rule]["R"]
        bad = np.flatnonzero(D + t / 2 >= R) + 1
        res[run][rule] = {"R": R, "t": t, "failing_samples": int(len(bad)),
                          "first": int(bad.min()) if len(bad) else None, "last": int(bad.max()) if len(bad) else None}
with open(out, "x") as fh:
    json.dump(res, fh, indent=1)
print(json.dumps(res, indent=1))
