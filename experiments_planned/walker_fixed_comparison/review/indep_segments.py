#!/usr/bin/env python3
"""Independent recomputation (review r2-rev) of the walker fixed-comparison results.

Written from scratch by the reviewer. It shares no code with the worker's scripts: it reads only the stored lifts and
segment starts (chyll_v2/cycling_signature/data), the stored box-cover birth summaries, and, from the worker's output
folder, the reference set (reference_points.csv, reference_phase.csv, reference.npz steps) and the Cech barcode CSVs.
Everything else (bound h, R_P and the rule for R, d*, the phase map f, admissibility, the cycle-degree gcd by a
breadth-first spanning forest, counts and onsets) is recomputed here.

Usage: .venv/bin/python -I experiments_planned/walker_fixed_comparison/review/indep_segments.py [runs]
Writes outputs/walker_fixed_comparison_2026-11-18/review_r2-rev/indep_<run>.json (refuses to overwrite).
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.spatial.distance import cdist

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
OUT = CODE / "experiments_planned/outputs/walker_fixed_comparison_2026-11-18"
REV = OUT / "review_r2-rev"
DATA = CODE / "chyll_v2/cycling_signature/data"
AUD = CODE / "experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/followup_2026-11-18/rimless_above_bound"
C = 0.3
RUNS = {
    "rimless_diff": (DATA / "rimless_wheel", "continuous_lift_chyll_v2_phaseB", "subsegments_chyll_v2_phaseB_diff", 0.275,
                     AUD / "continuous_lift_chyll_v2_phaseB/subsegments_continuous_lift_chyll_v2_phaseB_birth_summary.csv"),
    "rimless_vfield": (DATA / "rimless_wheel", "continuous_lift_chyll_v2_phaseB_vfield", "subsegments_chyll_v2_phaseB_vfield", 0.275,
                       AUD / "continuous_lift_chyll_v2_phaseB_vfield/subsegments_continuous_lift_chyll_v2_phaseB_vfield_birth_summary.csv"),
    "compass_vfield": (DATA / "compass_gait_phi007", "continuous_lift_chyll_v2_compass_vfield", "subsegments_chyll_v2_compass_phaseA_vfield", 0.28,
                       DATA / "compass_gait_phi007/subsegments_chyll_v2_compass_phaseA_vfield_birth_summary.csv"),
    "compass_diff": (DATA / "compass_gait_phi007", "continuous_lift_chyll_v2_compass", "subsegments_chyll_v2_compass_phaseA", 0.435,
                     DATA / "compass_gait_phi007/subsegments_chyll_v2_compass_phaseA_birth_summary.csv"),
}


def dmat(A, B):
    """d_C(a, b) = max(|a_p - b_p|, C |a_u - b_u|); rows are (position, direction) of equal halves."""
    k = A.shape[1] // 2
    return np.maximum(cdist(A[:, :k], B[:, :k]), C * cdist(A[:, k:], B[:, k:]))


def in_open_half_circle(ph):
    """True iff the phases (in R/Z) lie in an open arc of length 1/2, i.e. the largest circular gap exceeds 1/2."""
    if len(ph) < 2:
        return True
    s = np.sort(ph % 1.0)
    gaps = np.append(s[1:] - s[:-1], s[0] + 1.0 - s[-1])
    return bool(gaps.max() > 0.5)


def dstar_row(drow, phase):
    """Largest rho such that {q : d(q, x) < rho} has phases in an open half circle (inf if all of them do)."""
    order = np.argsort(drow, kind="mergesort")
    ph = phase[order]
    if in_open_half_circle(ph):
        return math.inf
    lo, hi = 1, len(ph)            # invariant: prefix of length lo is fine, prefix of length hi is not
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if in_open_half_circle(ph[:mid]):
            lo = mid
        else:
            hi = mid
    # prefix of length hi fails, so including the hi-th nearest point breaks the half circle
    return float(drow[order[hi - 1]])


def phase_map(drows, phase, R):
    w = np.clip(R - drows, 0.0, None)
    z = (w * np.cos(2 * np.pi * phase)).sum(1) + 1j * (w * np.sin(2 * np.pi * phase)).sum(1)
    f = (np.angle(z) / (2 * np.pi)) % 1.0
    f[w.sum(1) == 0] = np.nan
    return f


def cochain(fa, fb):
    d = fb - fa
    th = d - np.floor(d + 0.5)      # in [-1/2, 1/2)
    th = np.where(th == -0.5, 0.5, th)
    return np.rint(th - d).astype(np.int64)


def segment_gcd(Dfull, f, s0, l, t):
    """gcd of the degrees of f on the cycles of the graph on samples s0..s0+l-1 (0-based) with edges d <= t."""
    D = Dfull[s0:s0 + l, s0:s0 + l]
    a, b = np.nonzero(np.triu(D <= t, k=1))
    if len(a) == 0:
        return 0
    fs = f[s0:s0 + l]
    n = cochain(fs[a], fs[b])                     # cochain on the oriented edge a -> b (a < b)
    G = csr_matrix((np.ones(len(a)), (a, b)), shape=(l, l))
    ncomp, lab = connected_components(G, directed=False)
    pot = np.zeros(l, dtype=np.int64)
    seen = np.zeros(l, dtype=bool)
    Nd = np.zeros((l, l), dtype=np.int64)          # antisymmetric lookup of n on oriented edges
    Nd[a, b] = n
    Nd[b, a] = -n
    for c in range(ncomp):
        root = int(np.flatnonzero(lab == c)[0])
        order, pred = breadth_first_order(G, root, directed=False, return_predecessors=True)
        seen[root] = True
        for v in order[1:].tolist():
            p = int(pred[v])
            assert seen[p]
            pot[v] = pot[p] + Nd[p, v]
            seen[v] = True
    assert seen.all()
    disc = pot[a] + n - pot[b]
    disc = np.abs(disc[disc != 0])
    return int(np.gcd.reduce(disc)) if len(disc) else 0


def onset(count, total):
    for L in sorted(total):
        if total[L] > 0 and count.get(L, 0) >= 0.95 * total[L]:
            return L
    return None


def box_counts(path, t):
    out = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            L = int(r["segment_length"])
            births = [float(x) for x in r["births"].split(",") if x.strip()]
            out[L] = out.get(L, 0) + int(any(b <= t for b in births))
    return out


def beta1_at(bars, R):
    return int(np.sum((bars[:, 0] < R) & (R <= bars[:, 1])))


def choose_R(bars2, bars43, R_P):
    """Longest interval (lo, hi] of R in (0, min(1, R_P)] with beta_1 = 1 over both fields, then midpoint and 7/8 point."""
    top = min(1.0, R_P)
    cuts = sorted({0.0, top} | {float(v) for v in np.concatenate([bars2.ravel(), bars43.ravel()]) if 0 < v < top})
    good = []
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        m = 0.5 * (lo + hi)
        ok = beta1_at(bars2, m) == 1 and beta1_at(bars43, m) == 1
        if ok and good and abs(good[-1][1] - lo) == 0:
            good[-1][1] = hi
        elif ok:
            good.append([lo, hi])
    best = max(good, key=lambda iv: (iv[1] - iv[0], -iv[0]))
    lo, hi = best
    return lo, hi, 0.5 * (lo + hi), hi - (hi - lo) / 8


def run(name):
    out = REV / f"indep_{name}.json"
    if out.exists():
        raise FileExistsError(out)
    t0 = time.time()
    d, base, prefix, t_cited, box_path = RUNS[name]
    X = np.hstack([np.loadtxt(d / f"{base}_positions.csv"), np.loadtxt(d / f"{base}_tangents.csv")])
    with open(d / f"{prefix}_segment_starts.csv") as fh:
        segs = [(int(r["start_index"]), int(r["segment_length"])) for r in csv.DictReader(fh)]
    k = X.shape[1] // 2
    cons = np.maximum(np.linalg.norm(np.diff(X[:, :k], axis=0), axis=1), C * np.linalg.norm(np.diff(X[:, k:], axis=0), axis=1))
    h = float(cons.max())
    unit_dev = float(np.abs(np.linalg.norm(X[:, k:], axis=1) - 1).max())

    Q = np.loadtxt(OUT / name / "reference/reference_points.csv")
    phase = np.loadtxt(OUT / name / "reference/reference_phase.csv")
    steps = np.load(OUT / name / "reference/reference.npz")["steps"]
    # phase recomputed from the reference polyline itself
    my_steps = np.array([dmat(Q[i:i + 1], Q[(i + 1) % len(Q):(i + 1) % len(Q) + 1])[0, 0] for i in range(len(Q))])
    my_phase = np.concatenate([[0.0], np.cumsum(my_steps[:-1])]) / my_steps.sum()
    DQQ = dmat(Q, Q)
    dstar_Q = np.array([dstar_row(DQQ[i], phase) for i in range(len(Q))])
    R_P = float(dstar_Q.min() / 2)
    bars = {p: np.loadtxt(OUT / name / f"barcodes/cech_F{p}_Rcap1.csv", delimiter=",", skiprows=1, ndmin=2) for p in (2, 43)}
    lo, hi, R1, R2 = choose_R(bars[2], bars[43], R_P)
    Yj = json.load(open(OUT / name / "Y.json"))

    DXQ = dmat(X, Q)
    Dmin = DXQ.min(1)
    dstar_X = np.array([dstar_row(DXQ[i], phase) for i in range(len(X))])
    Dfull = dmat(X, X)
    res = {"run": name, "samples": len(X), "segments": len(segs), "h": h, "h_argmax_pair_0based": int(cons.argmax()),
           "max_unit_deviation_of_stored_directions": unit_dev,
           "reference_points": len(Q), "max_abs_phase_diff_vs_worker": float(np.abs(my_phase - phase).max()),
           "max_abs_step_diff_vs_worker": float(np.abs(my_steps - steps).max()),
           "R_P": R_P, "I": [lo, hi], "R_primary": R1, "R_secondary": R2,
           "worker_R_primary": Yj.get("R_primary"), "worker_R_secondary": Yj.get("R_secondary"), "worker_R_P": Yj.get("R_P"),
           "Dmin": {"min": float(Dmin.min()), "median": float(np.median(Dmin)), "max": float(Dmin.max()),
                    "argmax_1based": int(Dmin.argmax()) + 1},
           "dstar_min_over_samples": float(dstar_X.min()), "rules": {}}
    totals = {}
    for s, l in segs:
        totals[l] = totals.get(l, 0) + 1
    box = box_counts(box_path, t_cited)
    res["box_cover_rank_one_at_cited_t"] = sum(box.values())
    res["box_cover_onset_at_cited_t"] = onset(box, totals)
    for rule, R in (("primary", R1), ("secondary", R2)):
        f_Q = phase_map(DQQ, phase, R)
        incr = (np.roll(f_Q, -1) - f_Q)
        incr = incr - np.floor(incr + 0.5)
        ref_edge_ok = bool(np.all(R + steps <= dstar_Q))
        f = phase_map(DXQ, phase, R)
        t = t_cited
        adm_n = {}
        rk43 = {}
        rk2 = {}
        idx_hist = {}
        bad_box = 0
        for (s, l) in segs:
            sl = slice(s - 1, s - 1 + l)
            adm = (Dmin[sl].max() + t / 2 < R) and (R + t <= dstar_X[sl].min())
            if not adm:
                continue
            adm_n[l] = adm_n.get(l, 0) + 1
            g = segment_gcd(Dfull, f, s - 1, l, t)
            idx_hist[g] = idx_hist.get(g, 0) + 1
            rk43[l] = rk43.get(l, 0) + int(g != 0 and g % 43 != 0)
            rk2[l] = rk2.get(l, 0) + int(g != 0 and g % 2 != 0)
        full_adm = bool((Dmin.max() + t / 2 < R) and (R + t <= dstar_X.min()))
        full_g = segment_gcd(Dfull, f, 0, len(X), t) if full_adm else None
        res["rules"][rule] = {
            "R": R, "P_R": bool(2 * R <= dstar_Q.min()), "reference_edges_exact_condition": ref_edge_ok,
            "reference_edges_lt_2R": bool(np.all(steps < 2 * R)),
            "degree_reference_loop": float(incr.sum()), "t": t, "offset_radius": t / 2,
            "admissible": sum(adm_n.values()), "F43_rank_one": sum(rk43.values()), "F2_rank_one": sum(rk2.values()),
            "index_histogram": {str(k2): v for k2, v in sorted(idx_hist.items())},
            "F43_onset_all": onset(rk43, totals), "F43_onset_admissible": onset(rk43, adm_n),
            "F2_onset_all": onset(rk2, totals),
            "rank_one_by_length": {str(L): [rk43.get(L, 0), adm_n.get(L, 0), totals[L]] for L in sorted(totals)},
            "full_trajectory": {"admissible": full_adm, "g": full_g},
        }
    res["seconds"] = time.time() - t0
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1)
    return res


if __name__ == "__main__":
    for nm in (sys.argv[1:] or list(RUNS)):
        r = run(nm)
        print(json.dumps({k: r[k] for k in ("run", "h", "R_P", "I", "R_primary", "R_secondary", "worker_R_primary",
                                             "worker_R_secondary", "Dmin", "box_cover_rank_one_at_cited_t", "seconds")}))
        for rule, v in r["rules"].items():
            print(" ", rule, json.dumps({k: v[k] for k in v if k != "rank_one_by_length"}))
