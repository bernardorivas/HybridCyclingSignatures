#!/usr/bin/env python3
"""Steps 2 and 3 of the fixed-tube E4 rerun: containment and integer index of a lift in the fixed tube.

Rules: ``outputs/.../fixed_tube_2026-11-18/PREREGISTRATION_rule.md`` (items 11 to 18). The tube radii are read from ``R_record.json``, which was written before this script read any daughter sample.

For a lift D (closed loop of samples in R^5 x R^5) and an arm (C, R):
- rho(a) = d_C(a, Q) with q(a) the nearest point of Q (ties to the lowest index), rho(D) = max rho(a), t_adm = 2 (R - rho(D));
- h = largest consecutive d_C distance of the closed lift;
- phase(a) = phase of q(a); theta(a, b) = lift of phase(b) - phase(a) to (-1/2, 1/2]; integer cochain n(a, b) = theta - (phase(b) - phase(a));
- the Rips graph of D at threshold t (pairs with d_C <= t), edges added in increasing d_C (ties by index) to a union-find with integer potentials; g(t) = gcd of the cycle sums; the events (t, g) where g changes are recorded together with the number of components and the running max |theta|;
- the class of the closed loop = theta-sum along consecutive samples, closing pair included;
- strand separations: the smallest d_C distance between samples whose stride phases differ by k + e (mod m), |e| <= 1/4, for each lag k != 0 (mod m).
Edges are enumerated with a k-d tree on the positions (d_C <= t implies |p - q| <= t) and filtered by the direction part.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def nearest_in_Q(P: np.ndarray, Q: np.ndarray, C: float, chunk: int = 2000):
    rho = np.empty(len(P)); idx = np.empty(len(P), dtype=np.int64)
    for s in range(0, len(P), chunk):
        X = P[s : s + chunk]
        dp = np.sqrt(((X[:, None, :5] - Q[None, :, :5]) ** 2).sum(-1))
        du = np.sqrt(((X[:, None, 5:] - Q[None, :, 5:]) ** 2).sum(-1))
        D = np.maximum(dp, C * du)
        k = np.argmin(D, axis=1)
        idx[s : s + chunk] = k
        rho[s : s + chunk] = D[np.arange(len(X)), k]
    return rho, idx


def dC(P: np.ndarray, i: np.ndarray, j: np.ndarray, C: float) -> np.ndarray:
    dp = np.linalg.norm(P[i, :5] - P[j, :5], axis=1)
    du = np.linalg.norm(P[i, 5:] - P[j, 5:], axis=1)
    return np.maximum(dp, C * du)


def theta_n(phase: np.ndarray, i: np.ndarray, j: np.ndarray):
    delta = phase[j] - phase[i]
    theta = delta - np.round(delta)
    theta = np.where(theta == -0.5, 0.5, theta)
    n = np.rint(theta - delta).astype(np.int64)
    return theta, n


def edges_up_to(P: np.ndarray, t: float, C: float):
    tree = cKDTree(P[:, :5])
    pairs = tree.query_pairs(r=t, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
    i, j = pairs[:, 0].astype(np.int64), pairs[:, 1].astype(np.int64)
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    d = dC(P, lo, hi, C)
    keep = d <= t
    return lo[keep], hi[keep], d[keep]


def index_events(n_vertices: int, I, J, L, N_int, absTheta):
    order = np.lexsort((J, I, L))
    parent = np.arange(n_vertices)
    pot = np.zeros(n_vertices, dtype=np.int64)
    components = n_vertices

    def find(x):
        path = []
        while parent[x] != x:
            path.append(x)
            x = parent[x]
        acc = 0
        for y in reversed(path):
            acc += pot[y]
            pot[y] = acc
            parent[y] = x
        return x

    g = 0
    max_theta = 0.0
    events = []
    connected_at = math.inf
    for e in order:
        a, b = int(I[e]), int(J[e])
        n = int(N_int[e])
        th = float(absTheta[e])
        if th > max_theta:
            max_theta = th
        ra, rb = find(a), find(b)
        pa = 0 if ra == a else int(pot[a])
        pb = 0 if rb == b else int(pot[b])
        if ra != rb:
            parent[rb] = ra
            pot[rb] = pa + n - pb
            components -= 1
            if components == 1:
                connected_at = float(L[e])
        else:
            s = pa + n - pb
            if s != 0:
                g_new = math.gcd(g, abs(s))
                if g_new != g:
                    g = g_new
                    events.append({"t": float(L[e]), "r": float(L[e]) / 2, "g": int(g), "edge": [a, b], "cycle_sum": int(s), "components": int(components), "max_abs_theta_so_far": max_theta})
                    if g == 1:
                        break
    return events, connected_at, max_theta, components


def rank_from_events(events, p):
    for ev in events:
        if ev["g"] % p != 0:
            return ev["t"]
    return math.inf


def lag_separations(P, stride, m, I, J, L):
    out = {}
    if m == 1:
        return out
    delta = np.mod(stride[J] - stride[I], m)
    k = np.rint(delta).astype(np.int64) % m
    eps = np.abs(delta - np.rint(delta))
    ok = (eps <= 0.25) & (k != 0)
    for lag in range(1, m):
        sel = ok & (k == lag)
        if sel.any():
            e = np.flatnonzero(sel)[np.argmin(L[sel])]
            out[str(lag)] = {"min": float(L[e]), "pair": [int(I[e]), int(J[e])]}
    odd = [out[str(l)]["min"] for l in range(1, m, 2) if str(l) in out]
    out["odd_min"] = min(odd) if odd else None
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--Q-points", type=Path, required=True)
    ap.add_argument("--Q-phase", type=Path, required=True)
    ap.add_argument("--lift-base", type=Path, required=True, help="path prefix of <base>_points.csv, <base>_stride.csv, <base>.npz")
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--C", type=float, required=True)
    ap.add_argument("--R", type=str, required=True, help="comma list of label=value tube radii")
    ap.add_argument("--t-steps", default="0.08,0.2", help="increasing thresholds at which the edge set is enlarged; the last one is the cap")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)

    Q = np.loadtxt(args.Q_points)
    phQ = np.loadtxt(args.Q_phase)
    P = np.loadtxt(f"{args.lift_base}_points.csv")
    stride = np.loadtxt(f"{args.lift_base}_stride.csv")
    with np.load(f"{args.lift_base}.npz") as z:
        kind = z["kind"]
    N = len(P)
    C = args.C

    rho, q = nearest_in_Q(P, Q, C)
    a_max = int(np.argmax(rho))
    phase = phQ[q]
    nxt = np.roll(np.arange(N), -1)
    cons = dC(P, np.arange(N), nxt, C)
    h = float(cons.max())
    th_c, n_c = theta_n(phase, np.arange(N), nxt)
    loop_class = int(n_c.sum())  # theta-sum = sum of n, the phase differences telescope on a closed loop
    loop_max_theta = float(np.abs(th_c).max())

    radii = {}
    for item in args.R.split(","):
        lab, val = item.split("=")
        R = float(val)
        radii[lab] = {"R": R, "inside": bool(rho.max() <= R), "t_adm": 2 * (R - float(rho.max())), "h_below_t_adm": bool(h <= 2 * (R - float(rho.max()))), "fraction_of_samples_within_R": float(np.mean(rho <= R))}

    steps = [float(x) for x in args.t_steps.split(",")]
    result = None
    for t in steps:
        I, J, L = edges_up_to(P, t, C)
        th, n = theta_n(phase, I, J)
        events, connected_at, max_theta, comps = index_events(N, I, J, L, n, np.abs(th))
        result = {"t_scanned": t, "n_edges": int(len(L)), "events": events, "connected_at": connected_at, "max_abs_theta_over_scanned_edges": max_theta, "components_at_end": int(comps)}
        if events and events[-1]["g"] == 1:
            break
    seps = lag_separations(P, stride, args.m, I, J, L)

    fields = {}
    for p in (3, 43, 2):
        b = rank_from_events(result["events"], p)
        fields[f"F{p}"] = {"rank_one_from_t": b, "rank_one_from_r": b / 2}

    out = {
        "lift": str(args.lift_base), "m": args.m, "C": C, "n_samples": N,
        "h": h, "h_over_2": h / 2,
        "rho_max": float(rho.max()), "rho_max_sample": a_max, "rho_max_kind": int(kind[a_max]), "rho_max_stride_phase": float(stride[a_max]),
        "rho_quantiles": {q_: float(np.quantile(rho, q_)) for q_ in (0.5, 0.9, 0.99)},
        "radii": radii,
        "loop_class_relative_to_period1": loop_class, "loop_max_abs_theta_consecutive": loop_max_theta,
        "graph": result, "fields": fields, "lag_separations": seps,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ("lift", "C", "h", "rho_max", "rho_max_kind", "radii", "loop_class_relative_to_period1", "fields")}, indent=1))
    print("events:", json.dumps([(e["t"], e["g"], e["components"], round(e["max_abs_theta_so_far"], 4)) for e in result["events"]]))
    print("lags:", json.dumps({k: (v["min"] if isinstance(v, dict) else v) for k, v in seps.items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
