#!/usr/bin/env python3
"""Independent recomputation for the review of the fixed-tube E4 rerun (C = 0.2 arm).

Written from scratch for the review. It does not import the worker's code. Inputs:
- the tube sample set Q (``tube_C1/Q_points.csv``) and the worker's five period-1 lift files at spacing 0.05, only to split Q into lifts;
- E4's stored theta-coordinate lifts (``lifts_spacing0p005*``), translated here by (phi, phi, 0, 0, 0) to psi coordinates, for the daughters and for a check of Q;
- the F_2 and F_3 Rips barcode files of Q at C = 0.2 (the barcode itself is not recomputed).
Recomputed: the phase of Q, the cocycle caps T_C at C = 0.2 and C = 1, the smallest diameter of a Rips triangle of Q whose theta-sum is nonzero (C = 0.2), the radius rule R_mid and R_hi, the Q-graph gcd and max |theta| at 2R, the Hausdorff distance between the 4.00 and 4.75 lifts, and for the period-2 and period-4 daughters: rho(D), h, the loop class, g(t) and its change points, F_2, F_3 and F_43 onsets, t_adm, and the strand separations by lag.
The gcd uses a breadth-first spanning forest with integer potentials and the gcd of all edge discrepancies, evaluated by binary search over the sorted edge lengths (the worker used an incremental union-find).
No C = 1 daughter quantity is computed.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures")
E4 = ROOT / "code/experiments_planned/outputs/period_family_common_tube_2026-11-17"
FT = E4 / "fixed_tube_2026-11-18"
SLOPES = ["4p00", "4p75", "5p00", "5p02", "5p20"]


def dc(X, Y, C):
    return np.maximum(np.linalg.norm(X[..., :5] - Y[..., :5], axis=-1), C * np.linalg.norm(X[..., 5:] - Y[..., 5:], axis=-1))


def dc_matrix(X, Y, C):
    dp = np.sqrt(np.maximum(((X[:, None, :5] - Y[None, :, :5]) ** 2).sum(-1), 0))
    du = np.sqrt(np.maximum(((X[:, None, 5:] - Y[None, :, 5:]) ** 2).sum(-1), 0))
    return np.maximum(dp, C * du)


def arclength_phase(P):
    steps = dc(P, np.roll(P, -1, axis=0), 1.0)
    cum = np.concatenate([[0.0], np.cumsum(steps[:-1])])
    return cum / steps.sum()


def wrap(d):
    """lift to (-1/2, 1/2]"""
    w = d - np.round(d)
    return np.where(w <= -0.5, w + 1.0, w)


def e4_lift(name, phi):
    z = np.load(name)
    pos = z["positions"].copy()
    pos[:, 0] += phi
    pos[:, 1] += phi
    return np.hstack([pos, z["tangents"]]), z["kind"], z["piece"]


def nearest(P, Q, C, chunk=1500):
    rho = np.empty(len(P)); idx = np.empty(len(P), dtype=np.int64)
    for s in range(0, len(P), chunk):
        D = dc_matrix(P[s:s + chunk], Q, C)
        k = np.argmin(D, axis=1)
        idx[s:s + chunk] = k
        rho[s:s + chunk] = D[np.arange(len(k)), k]
    return rho, idx


def edges(P, tmax, C):
    pr = cKDTree(P[:, :5]).query_pairs(r=tmax, output_type="ndarray")
    a, b = pr[:, 0].astype(np.int64), pr[:, 1].astype(np.int64)
    L = dc(P[a], P[b], C)
    k = L <= tmax
    a, b, L = a[k], b[k], L[k]
    o = np.argsort(L, kind="stable")
    return a[o], b[o], L[o]


def gcd_index(n_vert, a, b, nint):
    """gcd of the cycle sums of the integer cochain nint on the graph (a, b): BFS spanning forest, potentials, discrepancies."""
    adj = [[] for _ in range(n_vert)]
    for e in range(len(a)):
        adj[a[e]].append((b[e], nint[e]))
        adj[b[e]].append((a[e], -nint[e]))
    pot = np.zeros(n_vert, dtype=np.int64)
    seen = np.zeros(n_vert, dtype=bool)
    for r in range(n_vert):
        if seen[r]:
            continue
        seen[r] = True
        dq = deque([r])
        while dq:
            x = dq.popleft()
            for y, n in adj[x]:
                if not seen[y]:
                    seen[y] = True
                    pot[y] = pot[x] + n
                    dq.append(y)
    disc = np.abs(nint - (pot[b] - pot[a]))
    disc = disc[disc != 0]
    return int(np.gcd.reduce(disc)) if len(disc) else 0


def change_points(n_vert, a, b, L, nint, tmin):
    """Change points of g(t) for t >= tmin, by binary search on the sorted edge list (g(t') divides g(t) for t' >= t)."""
    def g_at(k):  # g with the first k edges
        return gcd_index(n_vert, a[:k], b[:k], nint[:k])
    out = []
    lo_k = int(np.searchsorted(L, tmin, side="right"))
    g = g_at(lo_k)
    out.append({"t": float(L[lo_k - 1]) if lo_k > 0 else 0.0, "g": g, "note": "g at t = tmin"})
    k_cur = lo_k
    while g != 1:
        if g_at(len(L)) == g:
            break
        lo, hi = k_cur, len(L)  # g_at(lo) == g, g_at(hi) != g
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if g_at(mid) == g:
                lo = mid
            else:
                hi = mid
        g = g_at(hi)
        out.append({"t": float(L[hi - 1]), "g": g, "edge": [int(a[hi - 1]), int(b[hi - 1])]})
        k_cur = hi
    return out


def birth_of_first_cycle(n_vert, a, b, L, nint):
    lo, hi = 0, len(L)
    if gcd_index(n_vert, a, b, nint) == 0:
        return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if gcd_index(n_vert, a[:mid], b[:mid], nint[:mid]) == 0:
            lo = mid
        else:
            hi = mid
    return float(L[hi - 1]), gcd_index(n_vert, a[:hi], b[:hi], nint[:hi])


def read_bars(p):
    rows = list(csv.DictReader(open(p)))
    return [(float(r["birth"]), float(r["death"])) for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    res = {}
    orbits = json.loads((E4 / "orbits/orbits.json").read_text())["regimes"]
    phi = {orbits[r]["phi_deg"]: orbits[r]["phi"] for r in orbits}

    # ---- Q and its phase
    Q = np.loadtxt(FT / "tube_C1/Q_points.csv")
    parts = [np.loadtxt(FT / f"lifts_tube_spacing0p05/psi_compass_slope{s}_period1_spacing0p05_points.csv") for s in SLOPES]
    res["Q_equals_concatenated_lifts"] = bool(np.array_equal(np.vstack(parts), Q))
    sizes = [len(p) for p in parts]
    lift_of = np.concatenate([np.full(n, k) for k, n in enumerate(sizes)])
    phQ = np.concatenate([arclength_phase(p) for p in parts])
    res["phase_max_abs_diff_vs_worker"] = float(np.max(np.abs(phQ - np.loadtxt(FT / "tube_C1/Q_phase.csv"))))
    # Q points on E4's 0.005 lifts translated by phi (four slopes stored by E4)
    e4p1 = {"4p00": E4 / "lifts_spacing0p005/compass_slope4p00_period1_orbit_corner_filled.npz",
            "4p75": E4 / "lifts_spacing0p005/compass_slope4p75_period1_orbit_corner_filled.npz",
            "5p00": E4 / "lifts_spacing0p005/compass_slope5p00_period1_orbit_corner_filled.npz",
            "5p02": E4 / "lifts_spacing0p005_period8/compass_slope5p02_period1_orbit_corner_filled.npz"}
    degs = {"4p00": 4.0, "4p75": 4.75, "5p00": 5.0, "5p02": 5.02, "5p20": 5.2}
    res["Q_to_E4_fine_lift_max_dC1"] = {}
    for k, s in enumerate(SLOPES):
        if s in e4p1:
            F, _, _ = e4_lift(e4p1[s], phi[degs[s]])
            r, _ = nearest(parts[k], F, 1.0)
            res["Q_to_E4_fine_lift_max_dC1"][s] = float(r.max())
    # guard condition on Q lifts: psi_ns + psi_s at bridge ends (s_bridge 0 and 1)
    gsum = []
    for s in SLOPES:
        z = np.load(FT / f"lifts_tube_spacing0p05/psi_compass_slope{s}_period1_spacing0p05.npz")
        kb = z["kind"] == 1
        sb = z["s_bridge"]
        sel = kb & ((np.abs(sb) < 1e-12) | (np.abs(sb - 1) < 1e-12))
        gsum.append(float(np.max(np.abs(z["positions"][sel, 0] + z["positions"][sel, 1]))) if sel.any() else None)
    res["Q_bridge_end_psi_sum_max"] = gsum

    # ---- caps and Q geometry at C = 0.2 and C = 1
    iu = np.triu_indices(len(Q), 1)
    TH = wrap(phQ[None, :] - phQ[:, None])
    res["caps"] = {}
    for C in (0.2, 1.0):
        D = dc_matrix(Q, Q, C)
        bad = np.abs(TH[iu]) >= 1 / 3
        res["caps"][str(C)] = {"T_first_edge_abs_theta_ge_third": float(D[iu][bad].min()), "diameter": float(D[iu].max())}
    D = dc_matrix(Q, Q, 0.2)
    # smallest diameter of a triangle with nonzero theta-sum (C = 0.2)
    ia, ib = iu
    Lb = D[iu]
    bad = np.flatnonzero(np.abs(TH[iu]) >= 1 / 3)
    bad = bad[np.argsort(Lb[bad])]
    best = math.inf; best_tri = None; n_checked = 0
    for e in bad:
        x, y, L = ia[e], ib[e], Lb[e]
        if L >= best:
            break
        n_checked += 1
        s = TH[x, y] + TH[y, :] + TH[:, x]
        fail = np.abs(np.round(s)) > 0
        fail[x] = False; fail[y] = False  # degenerate triangles
        if fail.any():
            diam = np.maximum(L, np.maximum(D[x, :], D[y, :]))
            diam = np.where(fail, diam, np.inf)
            z_ = int(np.argmin(diam))
            if diam[z_] < best:
                best = float(diam[z_]); best_tri = [int(x), int(y), z_]
    res["C0p2_smallest_triangle_with_nonzero_theta_sum"] = {"diameter": best, "triangle": best_tri, "bad_edges_checked": n_checked}
    # Hausdorff 4.00 vs 4.75 (C = 0.2)
    A = np.flatnonzero(lift_of == 0); B = np.flatnonzero(lift_of == 1)
    DAB = D[np.ix_(A, B)]
    res["hausdorff_4p00_4p75_C0p2"] = float(max(DAB.min(1).max(), DAB.min(0).max()))

    # ---- radius rule from the barcode files (C = 0.2)
    T = res["caps"]["0.2"]["T_first_edge_abs_theta_ge_third"]
    b2 = read_bars(FT / "tube_C0p2/bars_Q_C0p2_F2.csv"); b3 = read_bars(FT / "tube_C0p2/bars_Q_C0p2_F3.csv")
    res["bars_F2_equal_F3"] = b2 == b3
    ends = sorted(set([x for bd in b2 + b3 for x in bd if 0 < x < T] + [T]))
    b1 = lambda bars, t: sum(1 for b, d in bars if b <= t < d)
    runs = []
    prev = 0.0
    for x in ends:
        m = 0.5 * (prev + x)
        if b1(b2, m) == 1 and b1(b3, m) == 1:
            if runs and abs(runs[-1][1] - prev) == 0:
                runs[-1][1] = x
            else:
                runs.append([prev, x])
        prev = x
    a_, b_ = max(runs, key=lambda r: math.log(r[1] / r[0]))
    Rmid = math.floor(math.sqrt(a_ * b_) / 2 / 0.005 + 1e-9) * 0.005
    Rhi = math.floor(0.9 * b_ / 2 / 0.005 + 1e-9) * 0.005
    res["rule_C0p2"] = {"T": T, "runs": runs, "interval": [a_, b_], "R_mid": Rmid, "R_hi": Rhi, "2R_hi_ge_a": 2 * Rhi >= a_}
    for lab, R in (("R_mid", Rmid), ("R_hi", Rhi)):
        k = Lb <= 2 * R
        aa, bb = ia[k], ib[k]
        nint = np.rint(TH[aa, bb] - (phQ[bb] - phQ[aa])).astype(np.int64)
        res["rule_C0p2"][lab + "_checks"] = {"b1_F2": b1(b2, 2 * R), "b1_F3": b1(b3, 2 * R), "n_edges": int(k.sum()),
                                           "max_abs_theta": float(np.abs(TH[aa, bb]).max()), "gcd": gcd_index(len(Q), aa, bb, nint)}
    del D, TH

    # ---- daughters at C = 0.2
    C = 0.2
    dau = {"period2": (E4 / "lifts_spacing0p005/compass_slope4p75_period2_orbit_corner_filled.npz", 4.75, 2, "psi_compass_slope4p75_period2_spacing0p005"),
           "period4": (E4 / "lifts_spacing0p005/compass_slope5p00_period4_orbit_corner_filled.npz", 5.0, 4, "psi_compass_slope5p00_period4_spacing0p005")}
    res["daughters_C0p2"] = {}
    for name, (f, deg, m, base) in dau.items():
        P, kind, piece = e4_lift(f, phi[deg])
        W = np.loadtxt(FT / f"lifts_spacing0p005/{base}_points.csv")
        out = {"n": len(P), "max_abs_diff_vs_worker_psi_lift": float(np.max(np.abs(W - P))) if W.shape == P.shape else "shape mismatch"}
        rho, q = nearest(P, Q, C)
        out["rho"] = float(rho.max()); out["rho_kind"] = int(kind[np.argmax(rho)])
        for lab, R in (("R_mid", Rmid), ("R_hi", Rhi)):
            out[f"inside_{lab}"] = bool(rho.max() <= R); out[f"t_adm_{lab}"] = 2 * (R - float(rho.max()))
        cons = dc(P, np.roll(P, -1, axis=0), C)
        h = float(cons.max()); out["h"] = h
        ph = phQ[q]
        th_c = wrap(np.roll(ph, -1) - ph)
        out["loop_theta_sum"] = float(th_c.sum())
        a, b, L = edges(P, 0.08, C)
        th = wrap(ph[b] - ph[a])
        nint = np.rint(th - (ph[b] - ph[a])).astype(np.int64)
        out["max_abs_theta_edges_t_le_0p08"] = float(np.abs(th).max())
        out["first_cycle"] = birth_of_first_cycle(len(P), a, b, L, nint)
        out["g_change_points"] = change_points(len(P), a, b, L, nint, h)
        # onsets by field from the change points (first t >= h with p not dividing g)
        for p in (3, 43, 2):
            t_on = next((c["t"] for c in out["g_change_points"] if c["g"] != 0 and c["g"] % p != 0), None)
            out[f"F{p}_onset_t"] = t_on
        # strand separations: stride = piece, fraction = C = 1 arclength within the stride
        steps1 = dc(P, np.roll(P, -1, axis=0), 1.0)
        cum = np.concatenate([[0.0], np.cumsum(steps1[:-1])])
        stride = np.zeros(len(P))
        for j in range(m):
            idx = np.flatnonzero(piece == j)
            assert np.all(np.diff(idx) == 1)
            c = cum[idx] - cum[idx[0]]
            stride[idx] = j + c / (c[-1] + steps1[idx[-1]])
        dl = np.mod(stride[b] - stride[a], m)
        k = np.rint(dl).astype(np.int64) % m
        ok = (np.abs(dl - np.rint(dl)) <= 0.25) & (k != 0)
        seps = {}
        for lag in range(1, m):
            sel = ok & (k == lag)
            if sel.any():
                seps[str(lag)] = float(L[sel].min())
        # unordered lag classes {k, m - k}
        seps["odd_min"] = min(v for kk, v in seps.items() if int(kk) % 2 == 1)
        out["lag_separations_t_le_0p08"] = seps
        res["daughters_C0p2"][name] = out
        print(name, json.dumps(out), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
