#!/usr/bin/env python3
"""Numerical check of the edge argument of Step 3 (not a proof): on random edges of length <= t between samples of
admissible segments at the cited threshold, subdivide the straight edge in Z_C into K pieces, check that every
subdivision point lies in Y_R (distance to the reference set < R), and compare the sum of the principal increments of
f along the subdivided edge with the principal increment between its endpoints, which segment_gcd.jl uses.

Run from ``code/``: ``.venv/bin/python experiments_planned/walker_fixed_comparison/check_edges.py [runs]``.
Writes <run>/analysis/<rule>/edge_check.json.
"""
from __future__ import annotations

import csv
import json
import sys

import numpy as np

from analyze_segments import CITED, load_lift
from common import OUT_ROOT, RUNS, dC_matrix, load_reference, phase_function, principal

K = 32
N_EDGES = 4000
SEED = 20261118


def check(run, rule):
    base = OUT_ROOT / run / "analysis"
    meta = json.load(open(base / "prepare_meta.json"))
    if rule not in meta["rules"] or "tmax" not in meta["rules"][rule]:
        return None
    R = meta["rules"][rule]["R"]
    t = CITED[run]
    P, U, segs = load_lift(run)
    ref = load_reference(run)
    ps = np.load(base / "per_sample.npz")
    Dmin, dst = ps["Dmin"], ps["dstar"]
    f = np.loadtxt(base / rule / "f.csv")
    rng = np.random.default_rng(SEED)
    adm = [(s, l) for s, l, _, _ in segs if 2 * (R - Dmin[s - 1:s - 1 + l].max()) > t and dst[s - 1:s - 1 + l].min() - R >= t]
    if not adm:
        return {"run": run, "rule": rule, "t": t, "admissible_segments": 0}
    pairs = set()
    tries = 0
    while len(pairs) < N_EDGES and tries < 50 * N_EDGES:
        tries += 1
        s, l = adm[rng.integers(len(adm))]
        a, b = sorted(rng.integers(s - 1, s - 1 + l, size=2))
        if a == b:
            continue
        d = max(np.linalg.norm(P[a] - P[b]), 0.3 * np.linalg.norm(U[a] - U[b]))
        if d <= t:
            pairs.add((int(a), int(b)))
    pairs = sorted(pairs)
    lam = np.linspace(0, 1, K + 1)
    max_err, worst_inside, n_bad = 0.0, -np.inf, 0
    for a, b in pairs:
        Pl = (1 - lam)[:, None] * P[a] + lam[:, None] * P[b]
        Ul = (1 - lam)[:, None] * U[a] + lam[:, None] * U[b]
        D = dC_matrix(Pl, Ul, ref["Q"], ref["U"])
        worst_inside = max(worst_inside, float((D.min(axis=1) - R).max()))
        fl, _ = phase_function(D, ref["phase"], R)
        fl[0], fl[-1] = f[a], f[b]
        path = principal(np.diff(fl)).sum()
        direct = principal(f[b] - f[a])
        err = abs(path - direct)
        max_err = max(max_err, float(err))
        n_bad += err > 1e-9
    out = {"run": run, "rule": rule, "R": R, "t": t, "admissible_segments": len(adm), "edges_checked": len(pairs),
           "subdivisions": K, "max_abs_difference_path_vs_endpoint_increment": max_err, "edges_with_difference_gt_1e-9": int(n_bad),
           "max_over_points_of_distance_to_reference_minus_R (must be < 0)": worst_inside}
    with open(base / rule / "edge_check.json", "w") as fh:
        json.dump(out, fh, indent=1)
    return out


def main(argv):
    for run in (argv[1:] or RUNS):
        for rule in ("primary", "secondary"):
            print(json.dumps(check(run, rule)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
