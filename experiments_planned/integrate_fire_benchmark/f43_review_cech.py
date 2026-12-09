#!/usr/bin/env python
"""Independent review of the F_43 recomputation of E1 (2026-11-19), part 1: exact Cech onsets, windows, bounds and categories.

Shares no code with integrate_fire.py, f43_cech_and_homology.py or f43_winding_check.py. For each (case, segment) of segments.csv:
- d_C = max(|x - y|, C |u - w|) with the directions normalized to unit length;
- the 1-skeleton of the Cech complex at offset radius r has the edges with d_C <= 2 r; an edge goes to the straight segment, and the class of a cycle in H_1(Y) = Z is its winding number about x = 0;
- for a threshold, a breadth-first spanning forest (scipy.sparse.csgraph) with real-valued angle potentials; each non-tree edge closes a fundamental cycle whose winding number is (phi(a) + wrap(theta_b - theta_a) - phi(b)) / (2 pi), rounded (the rounding residual is recorded);
- over a field F the rank of the image is one iff some fundamental cycle has winding number nonzero in F; the onset is found by bisection over the sorted distinct edge lengths up to 2 r_cap (the rank is nondecreasing in r), and the onset radius is half that length;
- the curve-resolution bound h of the segment is its largest consecutive d_C, with offset bound h/2.
Then the stable-window verdicts over F_43 (onset <= window_lo) and the categories of the window rows at t = 2 eps_upper: (a) when t > h, otherwise below the bound.

Usage (from code/): .venv/bin/python experiments_planned/integrate_fire_benchmark/f43_review_cech.py --e1-out <E1 output dir> --dest <new dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

R_CAP = 0.16
FIELDS = ("Q", 2, 3, 43)


def load(cdir, case):
    X = np.loadtxt(os.path.join(cdir, case + "_positions.csv"), ndmin=2)
    U = np.loadtxt(os.path.join(cdir, case + "_tangents.csv"), ndmin=2)
    nrm = np.linalg.norm(U, axis=1)
    return X, U / nrm[:, None], float(np.max(np.abs(nrm - 1.0)))


def dC(X, U, C):
    dx = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    du = np.sqrt(((U[:, None, :] - U[None, :, :]) ** 2).sum(-1))
    return np.maximum(dx, C * du)


def wrap(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def windings(n, a, b, theta):
    """Winding numbers of the fundamental cycles of a BFS spanning forest of the graph (a, b)."""
    if len(a) == 0:
        return np.zeros(0, dtype=np.int64), 0.0
    G = coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)).tocsr()
    G = G + G.T
    phi = np.full(n, np.nan)
    _, labels = connected_components(G, directed=False)
    for comp in np.unique(labels):
        root = int(np.flatnonzero(labels == comp)[0])
        order, pred = breadth_first_order(G, root, directed=False, return_predecessors=True)
        phi[root] = 0.0
        for v in order[1:]:
            p = pred[v]
            phi[v] = phi[p] + wrap(theta[v] - theta[p])
    w = (phi[a] + wrap(theta[b] - theta[a]) - phi[b]) / (2.0 * np.pi)
    wi = np.rint(w).astype(np.int64)
    return wi, float(np.max(np.abs(w - wi)))


def has_class(wi, field):
    if field == "Q":
        return bool(np.any(wi != 0))
    return bool(np.any(wi % field != 0))


def onsets(X, U, C):
    D = dC(X, U, C)
    n = len(X)
    iu, ju = np.triu_indices(n, k=1)
    d = D[iu, ju]
    keep = d <= 2.0 * R_CAP
    iu, ju, d = iu[keep], ju[keep], d[keep]
    theta = np.arctan2(X[:, 1], X[:, 0])
    vals = np.unique(d)
    out, resid = {}, 0.0
    lo_Q = 0
    for F in FIELDS:
        # the rank over F_p is at most the rank over Q at every r, so the F_p onset is >= the Q onset: start the bisection there
        lo, hi = (0 if F == "Q" else lo_Q), len(vals) - 1
        if len(vals) == 0 or (F != "Q" and math.isinf(out["Q"])):
            out[F] = math.inf
            continue
        sel = d <= vals[hi]
        wi, rs = windings(n, iu[sel], ju[sel], theta)
        resid = max(resid, rs)
        if not has_class(wi, F):
            out[F] = math.inf
            continue
        if F != "Q":
            sel = d <= vals[lo]
            wi, rs = windings(n, iu[sel], ju[sel], theta)
            if has_class(wi, F):
                out[F] = 0.5 * float(vals[lo])
                continue
        while lo < hi:
            mid = (lo + hi) // 2
            sel = d <= vals[mid]
            wi, rs = windings(n, iu[sel], ju[sel], theta)
            resid = max(resid, rs)
            if has_class(wi, F):
                hi = mid
            else:
                lo = mid + 1
        out[F] = 0.5 * float(vals[lo])
        if F == "Q":
            lo_Q = lo
    consec = np.maximum(np.linalg.norm(X[1:] - X[:-1], axis=1), C * np.linalg.norm(U[1:] - U[:-1], axis=1))
    return out, float(consec.max()), resid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-out", required=True)
    ap.add_argument("--dest", required=True)
    args = ap.parse_args()
    e1 = os.path.abspath(args.e1_out)
    dest = os.path.abspath(args.dest)
    if os.path.isdir(dest) and os.listdir(dest):
        raise SystemExit(f"{dest} exists and is not empty")
    os.makedirs(dest, exist_ok=True)
    C = json.load(open(os.path.join(e1, "config.json")))["C"]
    haus = {(r["case"], r["segment_id"]): r for r in csv.DictReader(open(os.path.join(e1, "analysis_reviewed", "hausdorff.csv")))}
    sw = {(r["case"], r["segment_id"]): r for r in csv.DictReader(open(os.path.join(e1, "analysis_reviewed", "stable_window_tube.csv")))}
    worker = {(r["case"], r["segment_id"]): r for r in csv.DictReader(open(os.path.join(e1, "f43_2026-11-19", "cech_homology", "cech_onsets_F43.csv")))}
    segs = list(csv.DictReader(open(os.path.join(e1, "segments.csv"))))
    t0 = time.time()
    rows, cache = [], (None, None)
    max_dev_norm, max_resid = 0.0, 0.0
    for k, s in enumerate(segs):
        case = s["case"]
        if cache[0] != case:
            X, U, dev = load(os.path.join(e1, "clouds"), case)
            max_dev_norm = max(max_dev_norm, dev)
            cache = (case, (X, U))
        X, U = cache[1]
        a, L = int(s["start"]) - 1, int(s["length"])
        o, h, rs = onsets(X[a:a + L], U[a:a + L], C)
        max_resid = max(max_resid, rs)
        key = (case, s["segment_id"])
        st = haus[key]
        w = sw[key]
        applies = w["corollary_applies"] == "True"
        lo = float(w["window_lo"]) if applies else math.nan
        row = dict(case=case, segment_id=s["segment_id"], arm=w["arm"], length=L, fraction=s["fraction"], h=h, h_half=h / 2,
                   onset_Q=o["Q"], onset_F2=o[2], onset_F3=o[3], onset_F43=o[43],
                   stored_Q=float(st["cech_onset_Q"]), stored_F2=float(st["cech_onset_F2"]), stored_F3=float(st["cech_onset_F3"]),
                   worker_F43=float(worker[key]["onset_F43"]), worker_bound=float(worker[key]["bound_h"]),
                   applies=applies, window_lo=lo, r0_P=float(w["r0_P"]),
                   verdict_F43=("yes" if o[43] <= lo else "no") if applies else "window empty",
                   window_category=(("a" if 2.0 * lo > h else "below") if applies else ""))
        rows.append(row)
        if k % 100 == 0:
            print(f"{k}/{len(segs)} {case} {s['segment_id']} F43 {o[43]:.6g} h {h:.6g} ({time.time() - t0:.0f} s)", flush=True)
    with open(os.path.join(dest, "review_cech_onsets.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    def same(x, y):
        return (math.isinf(x) and math.isinf(y)) or x == y

    def close(x, y):
        return (math.isinf(x) and math.isinf(y)) or abs(x - y) <= 1e-14 * max(1.0, abs(y))

    win = [r for r in rows if r["applies"]]
    a_rows = [r for r in win if r["window_category"] == "a"]
    below = [r for r in win if r["window_category"] == "below"]
    summ = {
        "segments": len(rows), "seconds": time.time() - t0,
        "max_deviation_of_stored_tangent_norm_from_1": max_dev_norm, "max_winding_rounding_residual": max_resid,
        "own_onset_exactly_equal": {f: sum(same(r[f"onset_{f}"], r[k]) for r in rows) for f, k in (("Q", "stored_Q"), ("F2", "stored_F2"), ("F3", "stored_F3"), ("F43", "worker_F43"))},
        "own_onset_equal_within_1e-14": {f: sum(close(r[f"onset_{f}"], r[k]) for r in rows) for f, k in (("Q", "stored_Q"), ("F2", "stored_F2"), ("F3", "stored_F3"), ("F43", "worker_F43"))},
        "own_F43_equal_own_Q": sum(same(r["onset_F43"], r["onset_Q"]) for r in rows),
        "own_F43_equal_own_F2": sum(same(r["onset_F43"], r["onset_F2"]) for r in rows),
        "bound_max_abs_difference_to_worker": max(abs(r["h"] - r["worker_bound"]) for r in rows),
        "tube_window_nonempty": len(win), "tube_yes_F43": sum(r["verdict_F43"] == "yes" for r in win),
        "window_rows_t_2eps_upper_category_a": len(a_rows), "window_rows_below_bound": len(below),
        "below_bound_arms": sorted({r["arm"] for r in below}),
        "a_rows_offset_radius_range": [min(r["window_lo"] for r in a_rows), max(r["window_lo"] for r in a_rows)] if a_rows else None,
        "a_rows_offset_bound_range": [min(r["h_half"] for r in a_rows), max(r["h_half"] for r in a_rows)] if a_rows else None,
        "a_rows_min_offset_margin": min(r["window_lo"] - r["h_half"] for r in a_rows) if a_rows else None,
        "window_rows_offset_bound_range_all": [min(r["h_half"] for r in win), max(r["h_half"] for r in win)] if win else None,
        "winding_onset_segments_Q": sum(not math.isinf(r["onset_Q"]) for r in rows),
    }
    json.dump(summ, open(os.path.join(dest, "review_cech_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
