#!/usr/bin/env python3
"""Distortion, tubes, cocycle ranks and the embedding-independence test (experiment E2c).

Reads ``<system>/embeddings.npz``, ``<system>/julia/levels.json``, the births and barcode files of ``rips_h1.jl`` and writes ``<system>/results_reviewed.json``, ``<system>/disagreements_reviewed.csv`` and figures under ``figures_reviewed/``.

Rules fixed before any rank was read (see the note E2c-embedding-independence.md):
- Radius axis: edge length t of the Rips graph (CyclingSignatures' r is also an edge length). The tube of radius R is the Rips complex of the whole sample set at edge length 2R.
- Moduli on a logarithmic grid of 80 values from 1e-4 to the diameter of the domain embedding.
- Linear constants: rho* = 3 times the median consecutive distance of the domain embedding.
- Seam-straddling pairs: one sample among the last 3 samples before a piece boundary (arc -> bridge or bridge -> arc), the other among the first 3 samples after a boundary of the same type, any laps.
- Tube: the longest interval of t (logarithmic length) on which b1 of the Rips complex is one over the field, capped at the barcode threshold T; 2R = geometric mean of its ends; F_2 decides R, F_3 is reported.
- Rank grid: 200 logarithmic values of t from 1e-4 to the largest T of the system and level; the rank of E at t is defined for t <= 2R_E.
- Windows: maximal grid intervals [a, b] of constant rank; wide (linear) if b / a >= c^2, variant (2c)^2; wide (modulus) if omega'(omega(a)) <= b. Corresponding radius: s sqrt(a b) (linear), omega(a) (modulus).
- Fixed-radius onset: t0 = 2R of explicit_H1 at the level; shortest length at which at least 95 percent of the segments have rank one at t0.

Review repairs (2026-11-18; the original script is kept in ``pre_review/analyze.py`` and its outputs ``results.json``, ``disagreements.csv`` and ``figures/`` are left untouched):
- Tube: the longest interval of t with b1 exactly one, computed from the bar ends (the 400-point grid missed short bars, so the old interval of the learned positions contained t with b1 = 2), restricted to t at or above the full-trajectory cocycle birth (the orbit class), capped at T; 2R = geometric mean of its ends. The grid rule is still reported (``tube_F2_grid_rule``).
- Moduli are evaluated exactly at every radius where they are used (max d' over pairs with d <= t), instead of at the next grid point above t.
- Windows: rank-one and rank-zero windows are counted separately (rank-zero windows start at the grid floor 1e-4 and are wide by construction); the linear rule is reported with c at rho* (the rule fixed in advance) and with c over all pairs (the global constant of the linear corollary).
- Outputs: ``results_reviewed.json``, ``disagreements_reviewed.csv`` and ``figures_reviewed/``.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist, squareform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE.parent / "outputs" / "embedding_independence_2026-11-18"
SYSTEMS = ("rimless", "compass_phi007")
LEVELS = ("positions", "directions", "corner")
REFERENCE = "explicit_H1"
C_PRIMARY = 0.3
W_SEAM = 3
RHO_FACTOR = 3.0
N_MOD = 80
N_GRID = 200
T_MIN = 1e-4
# Barcode threshold (computational cap): 0.2 times the diameter of the sample set in its metric.
T_BAR_FRACTION = 0.2


def dist_matrix(points, npos, C):
    if npos is None:
        return squareform(pdist(points))
    dp = squareform(pdist(points[:, :npos]))
    du = squareform(pdist(points[:, npos:]))
    return np.maximum(dp, C * du)


def level_points(A, name, level):
    if level == "positions":
        return A[f"interior_{name}_positions"], None
    prefix = "interior" if level == "directions" else "corner"
    p = A[f"{prefix}_{name}_positions"]
    return np.hstack([p, A[f"{prefix}_{name}_tangents"]]), p.shape[1]


def straddle_mask(kind, piece):
    """Upper-triangle pair mask of seam-straddling pairs."""
    n = len(kind)
    boundaries = [i for i in range(n - 1) if (kind[i], piece[i]) != (kind[i + 1], piece[i + 1]) and not (kind[i] == 2 or kind[i + 1] == 2)]
    # With corner samples the boundary is between the last sample of a piece and the first corner sample; treat runs of corners as part of the seam.
    pre = {"guard": set(), "reset": set()}
    post = {"guard": set(), "reset": set()}
    i = 0
    seams = []
    while i < n - 1:
        if (kind[i], piece[i]) != (kind[i + 1], piece[i + 1]):
            j = i + 1
            while j < n and kind[j] == 2:
                j += 1
            if j < n:
                side = "guard" if kind[i] == 0 else "reset"
                seams.append((i, j, side))
            i = j
        else:
            i += 1
    for i, j, side in seams:
        pre[side].update(range(max(0, i - W_SEAM + 1), i + 1))
        post[side].update(range(j, min(n, j + W_SEAM)))
        post[side].update(range(i + 1, j))  # corner samples count as after the seam
    mask = np.zeros((n, n), dtype=bool)
    for side in ("guard", "reset"):
        a = np.array(sorted(pre[side]))
        b = np.array(sorted(post[side]))
        mask[np.ix_(a, b)] = True
        mask[np.ix_(b, a)] = True
    del boundaries
    return mask


class ExactModulus:
    """omega(t) = max d' over the pairs with d <= t, exactly (sorted d, running maximum of d')."""

    def __init__(self, d, dp):
        order = np.argsort(d, kind="stable")
        self.ds = d[order]
        self.cm = np.maximum.accumulate(dp[order])

    def __call__(self, t):
        t = np.asarray(t, dtype=float)
        idx = np.searchsorted(self.ds, t, side="right") - 1
        return np.where(idx >= 0, self.cm[np.clip(idx, 0, None)], 0.0)


def moduli(D, Dp, mask_pairs, grid):
    iu = np.triu_indices(len(D), 1)
    d = D[iu]; dp = Dp[iu]
    keep = mask_pairs[iu]
    d = d[keep]; dp = dp[keep]
    mod = ExactModulus(d, dp)
    return mod(grid), d, dp, mod


def linear_constants(d, dp, rhos):
    pos = d > 0
    d = d[pos]; dp = dp[pos]
    order = np.argsort(d, kind="stable")
    ds = d[order]; ratio = dp[order] / ds
    cmax = np.maximum.accumulate(ratio); cmin = np.minimum.accumulate(ratio)
    out = []
    for rho in rhos:
        k = np.searchsorted(ds, rho, side="right") - 1
        if k < 0:
            out.append((rho, np.nan, np.nan, np.nan, np.nan, 0)); continue
        L, l = cmax[k], cmin[k]
        out.append((float(rho), float(L), float(l), float(np.sqrt(L * l)), float(np.sqrt(L / l)) if l > 0 else np.inf, int(k + 1)))
    return out


def eval_modulus(grid, omega, t):
    """omega at t by the step function on the grid (the largest grid point <= t; omega(t) <= omega(next grid point))."""
    k = np.searchsorted(grid, t, side="right")
    k = np.clip(k, 0, len(grid) - 1)  # upper grid point: conservative upper bound of omega(t)
    return omega[k]


def betti_curve(bars, ts):
    b = np.array([x[0] for x in bars]); d = np.array([x[1] for x in bars])
    return np.array([int(np.sum((b <= t) & (d > t))) for t in ts])


def read_bars(path):
    if not path.exists():
        return None
    rows = list(csv.DictReader(open(path)))
    return [(float(r["birth"]), float(r["death"])) for r in rows]


def tube_interval(bars, T):
    ts = np.geomspace(T_MIN, T, 400)
    b1 = betti_curve(bars, ts)
    best = None
    i = 0
    while i < len(ts):
        if b1[i] == 1:
            j = i
            while j + 1 < len(ts) and b1[j + 1] == 1:
                j += 1
            # exact ends from the bars: lowest t with b1 = 1 in the run and the first t above it where b1 != 1
            lo, hi = ts[i], (ts[j + 1] if j + 1 < len(ts) else T)
            if best is None or np.log(hi / lo) > np.log(best[1] / best[0]):
                best = (float(lo), float(hi), j + 1 >= len(ts))
            i = j + 1
        else:
            i += 1
    return best, ts, b1


def tube_interval_exact(bars, T, orbit_birth):
    """Longest interval (logarithmic length) of t in [orbit_birth, T] on which b1 is exactly one, with breakpoints at the bar ends."""
    if not np.isfinite(orbit_birth) or orbit_birth > T:
        return None, []
    pts = sorted({orbit_birth, T} | {b for b, d in bars if orbit_birth < b < T} | {d for b, d in bars if orbit_birth < d < T})
    runs = []
    for lo, hi in zip(pts[:-1], pts[1:]):
        mid = 0.5 * (lo + hi)
        if int(np.sum([(b <= mid < d) for b, d in bars])) == 1:
            if runs and runs[-1][1] == lo:
                runs[-1][1] = hi
            else:
                runs.append([lo, hi])
    if not runs:
        return None, []
    best = max(runs, key=lambda r: np.log(r[1] / r[0]))
    return (float(best[0]), float(best[1]), bool(best[1] >= T)), [(float(a), float(b)) for a, b in runs]


def read_births(path):
    rows = list(csv.DictReader(open(path)))
    return {
        "start": np.array([int(r["start"]) for r in rows]),
        "length": np.array([int(r["length"]) for r in rows]),
        "F2": np.array([float(r["birth_F2"]) for r in rows]),
        "F3": np.array([float(r["birth_F3"]) for r in rows]),
        "gcd": np.array([int(r["gcd"]) for r in rows]),
    }


def theta_matrix(phase):
    delta = phase[None, :] - phase[:, None]
    theta = delta - np.round(delta)
    return np.abs(theta)


def full_trajectory_rank_curve(D, phase, ts, p):
    """Cocycle rank of the full sample set at each t (union-find with potentials over the sorted edges)."""
    n = len(D)
    iu = np.triu_indices(n, 1)
    L = D[iu]
    keep = L <= ts[-1]
    I, J, L = iu[0][keep], iu[1][keep], L[keep]
    order = np.argsort(L, kind="stable")
    parent = list(range(n)); pot = [0] * n

    def find(x):
        path = []
        while parent[x] != x:
            path.append(x); x = parent[x]
        acc = 0
        for y in reversed(path):
            acc += pot[y]; pot[y] = acc; parent[y] = x
        return x

    g = 0
    born_t = np.inf
    gcd_one_t = np.inf
    for e in order:
        a, b = int(I[e]), int(J[e])
        delta = phase[b] - phase[a]
        theta = delta - np.round(delta)
        nab = int(round(theta - delta))
        ra, rb = find(a), find(b)
        pa = 0 if ra == a else pot[a]; pb = 0 if rb == b else pot[b]
        if ra != rb:
            parent[rb] = ra; pot[rb] = pa + nab - pb
        else:
            s = pa + nab - pb
            if s != 0:
                g = int(np.gcd(g, s))
                if born_t == np.inf and g % p != 0:
                    born_t = float(L[e])
                if g == 1:
                    gcd_one_t = float(L[e]); break
    return born_t, gcd_one_t


def onset_length(births_b, lengths, t0):
    out = None
    for L in sorted(set(lengths.tolist())):
        sel = lengths == L
        if np.mean(births_b[sel] <= t0) >= 0.95:
            out = int(L); break
    return out


def analyze_system(system):
    root = OUT_ROOT / system
    A = np.load(root / "embeddings.npz")
    report = json.loads((root / "build_report.json").read_text())
    levels_meta = json.loads((root / "julia" / "levels.json").read_text())
    names = report["embedding_names"]
    jdir = root / "julia"
    figs = OUT_ROOT / "figures_reviewed"; figs.mkdir(exist_ok=True)
    results = {"system": system, "levels": {}}
    disagreements = []
    for level in LEVELS:
        kind = A["corner_kind"] if level == "corner" else A["interior_kind"]
        piece = A["corner_piece"] if level == "corner" else A["interior_piece"]
        phase = np.loadtxt(jdir / ("phase_corner.csv" if level == "corner" else "phase_interior.csv"))
        mask_straddle = straddle_mask(kind, piece)
        not_straddle = ~mask_straddle
        np.fill_diagonal(not_straddle, False)
        D = {}
        for name in names:
            pts, npos = level_points(A, name, level)
            D[name] = dist_matrix(pts, npos, C_PRIMARY)
        lev = {"embeddings": {}, "pairs": {}}
        # Tubes, cocycle checks, full-trajectory validation.
        Tmax = max(levels_meta[f"{n}__{level}"]["T"] for n in names)
        grid = np.geomspace(T_MIN, Tmax, N_GRID)
        births = {}
        for name in names:
            meta = levels_meta[f"{name}__{level}"]
            entry = {"T": meta["T"], "T_barcode": T_BAR_FRACTION * meta["diameter"], "samples": meta["samples"], "metric": meta["metric"]}
            cons = np.array([D[name][i, i + 1] for i in range(len(D[name]) - 1)])
            entry["median_consecutive"] = float(np.median(cons)); entry["max_consecutive"] = float(cons.max())
            bfile = jdir / f"births_{name}__{level}.csv"
            births[name] = read_births(bfile) if bfile.exists() else None
            for p in (2, 3):
                bars = read_bars(jdir / f"bars_{name}__{level}__F{p}.csv")
                if bars is None:
                    entry[f"tube_F{p}"] = None; continue
                best_grid, ts, b1 = tube_interval(bars, entry["T_barcode"])
                orbit_birth = float(births[name][f"F{p}"][0]) if births[name] is not None else np.inf
                best, runs = tube_interval_exact(bars, entry["T_barcode"], orbit_birth)
                long_bars = sorted([b for b in bars if b[1] - b[0] > 0], key=lambda b: -(min(b[1], entry["T_barcode"]) - b[0]))[:5]
                entry[f"tube_F{p}"] = {"interval": best, "rule": "exact b1 = 1 runs at or above the full-trajectory cocycle birth",
                                       "orbit_birth": orbit_birth, "b1_one_runs": runs[:20], "n_bars": len(bars), "longest_bars": long_bars,
                                       "b1_at": {f"{t:.4g}": int(v) for t, v in zip(ts[::40], b1[::40])}}
                entry[f"tube_F{p}_grid_rule"] = {"interval": best_grid, "two_R": float(np.sqrt(best_grid[0] * best_grid[1])) if best_grid else None}
                entry[f"_bars_F{p}"] = bars
            tube = entry.get("tube_F2")
            if tube and tube["interval"]:
                lo, hi, capped = tube["interval"]
                two_r = float(np.sqrt(lo * hi))
                entry["two_R"] = two_r; entry["R"] = two_r / 2; entry["tube_capped"] = bool(capped)
                b3 = entry.get("_bars_F3")
                entry["b1_F3_at_2R"] = int(betti_curve(b3, [two_r])[0]) if b3 is not None else None
                entry["b1_F2_at_2R"] = int(betti_curve(entry["_bars_F2"], [two_r])[0])
                th = theta_matrix(phase)
                edges = D[name] <= two_r
                np.fill_diagonal(edges, False)
                entry["cocycle_max_abs_theta_at_2R"] = float(th[edges].max())
                entry["cocycle_condition_holds"] = bool(th[edges].max() < 1 / 3)
                # Largest 2R' at which the cocycle condition holds (edge lengths sorted).
                iu = np.triu_indices(len(D[name]), 1)
                bad = th[iu] >= 1 / 3
                entry["cocycle_condition_max_t"] = float(D[name][iu][bad].min()) if bad.any() else np.inf
                for p in (2, 3):
                    born, g1 = full_trajectory_rank_curve(D[name], phase, np.array([two_r]), p)
                    entry[f"full_birth_F{p}_python"] = born
                    entry["full_gcd_one_at"] = g1
                # Validation against the barcode: image rank of H1(Rips_t) in H1(Rips_2R) = bars with b <= t < 2R < d.
                val = {}
                for p in (2, 3):
                    bars = entry.get(f"_bars_F{p}")
                    if bars is None:
                        continue
                    bb = np.array([b[0] for b in bars]); dd = np.array([b[1] for b in bars])
                    tv = grid[grid <= two_r]
                    rank_bar = np.array([int(np.sum((bb <= t) & (dd > two_r))) for t in tv])
                    born = entry[f"full_birth_F{p}_python"]
                    rank_coc = (tv >= born).astype(int)
                    val[f"F{p}"] = {"grid_points": int(len(tv)), "disagreements": int(np.sum(rank_bar != rank_coc)),
                                    "max_rank_from_bars": int(rank_bar.max()) if len(rank_bar) else None,
                                    "first_t_rank1_bars": float(tv[np.argmax(rank_bar >= 1)]) if (rank_bar >= 1).any() else None,
                                    "cocycle_birth": born}
                entry["validation_vs_barcode"] = val
            if births[name] is not None:
                entry["full_birth_F2_julia"] = float(births[name]["F2"][0]); entry["full_birth_F3_julia"] = float(births[name]["F3"][0])
            lev["embeddings"][name] = entry
        # Fixed-radius onset and first-rank radius (non-invariants).
        ref = lev["embeddings"][REFERENCE]
        t0 = ref.get("two_R")
        for name in names:
            e = lev["embeddings"][name]
            b = births[name]
            if b is None:
                continue
            e["onset95_length_at_t0_F2"] = onset_length(b["F2"][1:], b["length"][1:], t0) if t0 else None
            e["t0"] = t0
            e["t0_above_own_2R"] = bool(t0 is not None and e.get("two_R") is not None and t0 > e["two_R"])
            if e.get("two_R"):
                e["onset95_length_at_own_2R_F2"] = onset_length(b["F2"][1:], b["length"][1:], e["two_R"])
        # Pairs.
        for other in names:
            if other == REFERENCE:
                continue
            for direction in ((REFERENCE, other), (other, REFERENCE)):
                E, Ep = direction
                key = f"{E}->{Ep}"
                pe = {}
                diam = float(D[E].max())
                mgrid = np.geomspace(T_MIN, diam, N_MOD)
                allpairs = np.ones_like(D[E], dtype=bool); np.fill_diagonal(allpairs, False)
                om_all, d_all, dp_all, mod_all = moduli(D[E], D[Ep], allpairs, mgrid)
                om_ns, d_ns, dp_ns, _ = moduli(D[E], D[Ep], not_straddle, mgrid)
                omr_all, _, _, mod_rev_all = moduli(D[Ep], D[E], allpairs, np.geomspace(T_MIN, float(D[Ep].max()), N_MOD))
                omr_ns, _, _, _ = moduli(D[Ep], D[E], not_straddle, np.geomspace(T_MIN, float(D[Ep].max()), N_MOD))
                rgrid_rev = np.geomspace(T_MIN, float(D[Ep].max()), N_MOD)
                rho_star = RHO_FACTOR * lev["embeddings"][E]["median_consecutive"]
                rhos = np.concatenate([rho_star * np.array([0.5, 1, 2, 4, 8, 16]), [np.inf]])
                lin_all = linear_constants(d_all, dp_all, rhos)
                lin_ns = linear_constants(d_ns, dp_ns, rhos)
                pe["rho_star"] = rho_star
                pe["linear_all"] = lin_all; pe["linear_no_straddle"] = lin_ns
                pe["omega_exact_at"] = {f"{r:g}": float(mod_all(r)) for r in (0.001, 0.01, 0.03, 0.1)}
                pe["omega_rev_exact_at"] = {f"{r:g}": float(mod_rev_all(r)) for r in (0.001, 0.01, 0.03, 0.1)}
                s_glob, c_glob = lin_all[-1][3], lin_all[-1][4]
                pe["s_global"], pe["c_global"] = s_glob, c_glob
                pe["modulus_grid"] = mgrid.tolist(); pe["omega_all"] = om_all.tolist(); pe["omega_no_straddle"] = om_ns.tolist()
                pe["omega_rev_grid"] = rgrid_rev.tolist(); pe["omega_rev_all"] = omr_all.tolist(); pe["omega_rev_no_straddle"] = omr_ns.tolist()
                zero = (d_all == 0) & (dp_all > 0)
                pe["pairs_d0_dprime_pos"] = int(zero.sum())
                pe["dprime_at_d0"] = [float(dp_all[zero].min()), float(np.median(dp_all[zero])), float(dp_all[zero].max())] if zero.any() else None
                # Straddling pairs: smallest d among them and their d'/d.
                sm = mask_straddle & np.triu(np.ones_like(mask_straddle), 1).astype(bool)
                dd, ddp = D[E][sm], D[Ep][sm]
                pos = dd > 0
                pe["straddle_pairs"] = int(sm.sum())
                pe["straddle_max_ratio"] = float((ddp[pos] / dd[pos]).max()) if pos.any() else None
                pe["straddle_min_ratio"] = float((ddp[pos] / dd[pos]).min()) if pos.any() else None
                k_star = 1  # rho = rho_star
                s_lin, c_lin = lin_ns[k_star][3], lin_ns[k_star][4]
                pe["s_star_no_straddle"], pe["c_star_no_straddle"] = s_lin, c_lin
                pe["s_star_all"], pe["c_star_all"] = lin_all[k_star][3], lin_all[k_star][4]
                # Corresponding tubes.
                eE, eEp = lev["embeddings"][E], lev["embeddings"][Ep]
                if eE.get("two_R") and eEp.get("_bars_F2") is not None:
                    tR = eE["two_R"]
                    w = float(mod_all(tR))
                    tlin = s_lin * tR
                    corr = {}
                    for label, tt in (("modulus", w), ("linear", tlin)):
                        ok = tt <= eEp["T_barcode"]
                        corr[label] = {"two_R_prime": tt, "within_threshold": bool(ok),
                                       "b1_F2": int(betti_curve(eEp["_bars_F2"], [tt])[0]) if ok else None,
                                       "b1_F3": int(betti_curve(eEp["_bars_F3"], [tt])[0]) if ok and eEp.get("_bars_F3") is not None else None}
                    pe["corresponding_tubes"] = corr
                # Rank tests on segments (F2 and F3).
                if eE.get("two_R") and eEp.get("two_R") and births[E] is not None and births[Ep] is not None:
                    tests = {}
                    for p in ("F2", "F3"):
                        bE, bEp = births[E][p], births[Ep][p]
                        lengths = births[E]["length"]
                        tE, tEp = eE["two_R"], eEp["two_R"]
                        gE = grid[grid <= tE]
                        om_g = mod_all(gE)
                        om_rev_g = mod_rev_all(om_g)
                        viol1 = viol2 = checked = 0
                        for si in range(len(bE)):
                            rE = gE >= bE[si]
                            valid = om_g <= tEp
                            rEp = om_g >= bEp[si]
                            viol1 += int(np.sum(rE & ~rEp & valid))
                            valid2 = valid & (om_rev_g <= tE)
                            rE2 = om_rev_g >= bE[si]
                            viol2 += int(np.sum(rEp & ~rE2 & valid2))
                            checked += int(np.sum(valid))
                        # Windows.
                        c2 = c_lin ** 2 if np.isfinite(c_lin) else np.inf
                        c2g = c_glob ** 2 if np.isfinite(c_glob) else np.inf
                        linear_rules = (("lin", s_lin, c2), ("lin2c", s_lin, 4 * c2), ("lin_global", s_glob, c2g), ("lin2c_global", s_glob, 4 * c2g))
                        by_len = {}
                        # Counts [agree, tested] per rule, separately for rank-one and rank-zero windows.
                        totals = {lab: {"rank1": [0, 0], "rank0": [0, 0]} for lab in [r[0] for r in linear_rules] + ["mod"]}
                        for si in range(len(bE)):
                            L = int(lengths[si]); rec = by_len.setdefault(L, {lab: {"rank1": [0, 0], "rank0": [0, 0]} for lab in totals})
                            r = (gE >= bE[si]).astype(int)
                            # maximal constant runs on gE
                            cuts = np.flatnonzero(np.diff(r)) + 1
                            starts = np.concatenate([[0], cuts]); ends = np.concatenate([cuts - 1, [len(gE) - 1]])
                            for a_i, b_i in zip(starts, ends):
                                a, b = gE[a_i], gE[b_i]; val = r[a_i]
                                rk = "rank1" if val == 1 else "rank0"
                                for lab, s_rule, c2_rule in linear_rules:
                                    if b / a >= c2_rule:
                                        tt = s_rule * np.sqrt(a * b)
                                        if tt <= tEp:
                                            agree = int(tt >= bEp[si]) == val
                                            for bucket in (rec, totals):
                                                bucket[lab][rk][0] += int(agree); bucket[lab][rk][1] += 1
                                            if not agree and lab in ("lin", "lin_global"):
                                                disagreements.append([system, level, key, p, lab, si, L, int(births[E]["start"][si]), a, b, val, tt, bE[si], bEp[si]])
                                wa = float(mod_all(a))
                                if wa <= tEp and float(mod_rev_all(wa)) <= b:
                                    agree = int(wa >= bEp[si]) == val
                                    for bucket in (rec, totals):
                                        bucket["mod"][rk][0] += int(agree); bucket["mod"][rk][1] += 1
                                    if not agree:
                                        disagreements.append([system, level, key, p, "modulus", si, L, int(births[E]["start"][si]), a, b, val, wa, bE[si], bEp[si]])
                        tests[p] = {"modulus_violations_E_to_Eprime": viol1, "modulus_violations_back": viol2, "grid_checks": checked,
                                    "window_totals_agree_tested": totals, "windows_by_length": by_len,
                                    "full_trajectory_windows": None}
                        # Full trajectory windows.
                        r = (gE >= bE[0]).astype(int)
                        cuts = np.flatnonzero(np.diff(r)) + 1
                        starts = np.concatenate([[0], cuts]); ends = np.concatenate([cuts - 1, [len(gE) - 1]])
                        tests[p]["full_trajectory_windows"] = [(float(gE[a]), float(gE[b]), int(r[a]), float(gE[b] / gE[a])) for a, b in zip(starts, ends)]
                        tests[p]["full_birth_E"], tests[p]["full_birth_Eprime"] = float(bE[0]), float(bEp[0])
                    pe["tests"] = tests
                lev["pairs"][key] = pe
        # Figures: moduli and rank fractions.
        for other in names:
            if other == REFERENCE:
                continue
            pe = lev["pairs"][f"{REFERENCE}->{other}"]
            fig, ax = plt.subplots(figsize=(4.2, 3.2))
            g = np.array(pe["modulus_grid"])
            ax.loglog(g, np.maximum(pe["omega_all"], 1e-6), label="omega, all pairs")
            ax.loglog(g, np.maximum(pe["omega_no_straddle"], 1e-6), "--", label="omega, no seam pairs")
            gr = np.array(pe["omega_rev_grid"])
            pr = lev["pairs"][f"{other}->{REFERENCE}"]
            ax.loglog(gr, np.maximum(pr["omega_all"], 1e-6), label="omega', all pairs")
            ax.loglog(g, g, ":", color="gray", label="identity")
            ax.set_xlabel("r"); ax.set_ylabel("modulus")
            ax.legend(fontsize=6)
            fig.tight_layout(); fig.savefig(figs / f"{system}__{level}__moduli__{other}.png", dpi=150); plt.close(fig)
        if births[REFERENCE] is None:
            results["levels"][level] = lev
            continue
        fig, ax = plt.subplots(figsize=(4.6, 3.2))
        lengths = births[REFERENCE]["length"][1:]
        Ls = sorted(set(lengths.tolist()))
        pick = [Ls[len(Ls) // 4], Ls[len(Ls) // 2], Ls[-1]]
        for name in [n for n in names if births[n] is not None]:
            sc = 1.0 if name == REFERENCE else lev["pairs"][f"{REFERENCE}->{name}"]["s_star_no_straddle"]
            tR = lev["embeddings"][name].get("two_R") or np.inf
            for L, ls in zip(pick, ("-", "--", ":")):
                sel = births[name]["length"][1:] == L
                tv = grid[grid <= tR]
                frac = [np.mean(births[name]["F2"][1:][sel] <= t) for t in tv]
                ax.semilogx(tv / sc, frac, ls, label=f"{name}, length {L}", lw=1)
        ax.set_xlabel("t (explicit_H1 units: t / s)"); ax.set_ylabel("fraction with rank one")
        ax.legend(fontsize=5)
        fig.tight_layout(); fig.savefig(figs / f"{system}__{level}__rank_fraction.png", dpi=150); plt.close(fig)
        for name in names:
            for p in (2, 3):
                lev["embeddings"][name].pop(f"_bars_F{p}", None)
        results["levels"][level] = lev
    with open(root / "results_reviewed.json", "w") as h:
        json.dump(results, h, indent=1, default=lambda v: v.item() if isinstance(v, np.generic) else str(v))
    with open(root / "disagreements_reviewed.csv", "w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["system", "level", "pair", "field", "rule", "segment_row", "length", "start", "window_a", "window_b", "rank_E", "t_prime", "birth_E", "birth_Eprime"])
        w.writerows(disagreements)
    return results


def main() -> int:
    systems = sys.argv[1:] or SYSTEMS
    for system in systems:
        analyze_system(system)
        print("done", system)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
