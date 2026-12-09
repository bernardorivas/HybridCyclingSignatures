#!/usr/bin/env python3
"""Independent checks for the review of experiment E2c (embedding independence), written without reusing the E2c analysis code.

Run from ``code/``:
  .venv/bin/python experiments_planned/embedding_independence/review_checks.py distortion [system]
  .venv/bin/python experiments_planned/embedding_independence/review_checks.py births [system] [embedding ...]
  .venv/bin/python experiments_planned/embedding_independence/review_checks.py subsample
  .venv/bin/python experiments_planned/embedding_independence/review_checks.py linalg
  .venv/bin/python experiments_planned/embedding_independence/review_checks.py windows [system]

Everything is written to ``outputs/embedding_independence_2026-11-18/review/``; existing files there are never overwritten.

distortion  rho* (3 times the median consecutive distance), Lambda, lambda, s = sqrt(Lambda lambda), c = sqrt(Lambda / lambda) at rho* and over all pairs, the exact moduli omega(r) = max d' over pairs with d <= r at fixed r (no grid), the pairs with d = 0 on the closed sets, and the near-collision counts (explicit distance above 0.1, learned distance below 0.05) with the samples involved.
births      the cocycle births of every segment by a different algorithm (spanning forest by breadth-first search, potentials along the forest, gcd of the discrepancies of all edges, binary search over the sorted edge lengths of the segment), with a different phase (normalized explicit_H1 arc length within each lap), compared with the births files of rips_h1.jl up to 2R; also the integer index (gcd) at 2R.
subsample   a subsample of the rimless explicit_H1 positions (all bridge samples, every third arc sample and the last sample of every arc), with phase and segment files for rips_h1.jl.
linalg      on that subsample: b1 of the Rips complex over F_2 and F_3 by elimination, and the birth of the image of H_1 of the segment complex in H_1 of the tube complex by elimination (first fundamental cycle of the segment graph that is not a boundary in the tube complex), against the cocycle births of this script and of rips_h1.jl on the same subsample.
windows     the window agreement counts recomputed from the births files of rips_h1.jl (rank-one windows separately), with c at rho* and c over all pairs.
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE.parent / "outputs" / "embedding_independence_2026-11-18"
REVIEW = OUT_ROOT / "review"
C_DIR = 0.3


def write_new(path: Path, text: str) -> None:
    with open(path, "x") as handle:
        handle.write(text)


def pairwise(X: np.ndarray, npos: int | None = None) -> np.ndarray:
    """Distance matrix by broadcasting (Euclidean, or d_C = max(|dp|, C |du|) when npos is given)."""
    X = np.asarray(X, dtype=np.float64)
    if npos is None:
        G = X @ X.T
        sq = np.diag(G)
        D2 = sq[:, None] + sq[None, :] - 2 * G
        D = np.sqrt(np.clip(D2, 0, None))
        # Exact recomputation for small entries, where cancellation matters.
        small = D < 1e-3
        ii, jj = np.nonzero(small)
        D[ii, jj] = np.linalg.norm(X[ii] - X[jj], axis=1)
        np.fill_diagonal(D, 0.0)
        return D
    P, U = X[:, :npos], X[:, npos:]
    return np.maximum(pairwise(P), C_DIR * pairwise(U))


# ---------------------------------------------------------------------------
# distortion
# ---------------------------------------------------------------------------

def ratio_constants(D, Dp, rho):
    iu = np.triu_indices(len(D), 1)
    d, dp = D[iu], Dp[iu]
    sel = (d > 0) & (d <= rho)
    r = dp[sel] / d[sel]
    L, l = float(r.max()), float(r.min())
    return {"rho": float(rho), "pairs": int(sel.sum()), "Lambda": L, "lambda": l, "s": math.sqrt(L * l), "c": math.sqrt(L / l)}


def exact_modulus(D, Dp, r):
    iu = np.triu_indices(len(D), 1)
    d, dp = D[iu], Dp[iu]
    sel = d <= r
    return float(dp[sel].max()) if sel.any() else 0.0


def part_distortion(system: str) -> dict:
    A = np.load(OUT_ROOT / system / "embeddings.npz")
    out = {"system": system, "pairs": {}}
    names = ["explicit_H1", "explicit_H0p25", "explicit_H1_diffeo", "learned"]
    D = {n: pairwise(A[f"interior_{n}_positions"]) for n in names}
    for E, Ep in (("explicit_H1", "learned"), ("learned", "explicit_H1"), ("explicit_H1", "explicit_H1_diffeo"), ("explicit_H1_diffeo", "explicit_H1"), ("explicit_H1", "explicit_H0p25")):
        cons = np.array([D[E][i, i + 1] for i in range(len(D[E]) - 1)])
        rho_star = 3 * float(np.median(cons))
        entry = {"median_consecutive": float(np.median(cons)), "rho_star": rho_star,
                 "at_rho_star": ratio_constants(D[E], D[Ep], rho_star),
                 "all_pairs": ratio_constants(D[E], D[Ep], np.inf),
                 "omega_exact": {f"{r:g}": exact_modulus(D[E], D[Ep], r) for r in (0.001, 0.01, 0.03, 0.1)}}
        out["pairs"][f"{E}->{Ep}"] = entry
    # Near collisions in the learned embedding, interior positions.
    De, Dl = D["explicit_H1"], D["learned"]
    iu = np.triu_indices(len(De), 1)
    sel = (De[iu] > 0.1) & (Dl[iu] < 0.05)
    I, J = iu[0][sel], iu[1][sel]
    kind, s = A["interior_kind"], A["interior_s"]
    sv = []
    pair_kinds = {}
    for i, j in zip(I, J):
        key = f"{int(kind[i])}-{int(kind[j])}"
        pair_kinds[key] = pair_kinds.get(key, 0) + 1
        for x in (i, j):
            if kind[x] == 1:
                sv.append(float(s[x]))
    out["near_collisions_interior"] = {"rule": "explicit_H1 distance > 0.1 and learned distance < 0.05, interior positions",
                                       "pairs": int(sel.sum()), "pair_kinds (0 arc, 1 bridge)": pair_kinds,
                                       "bridge_s_min_max": [min(sv), max(sv)] if sv else None,
                                       "pairs_with_a_bridge_sample_s_ge_0.9": int(sum(1 for i, j in zip(I, J) if (kind[i] == 1 and s[i] >= 0.9) or (kind[j] == 1 and s[j] >= 0.9))),
                                       "pairs_bridge_s_ge_0.9_with_arc_sample": int(sum(1 for i, j in zip(I, J) if ((kind[i] == 1 and s[i] >= 0.9 and kind[j] == 0) or (kind[j] == 1 and s[j] >= 0.9 and kind[i] == 0))))}
    # The arc samples in those pairs: position within their arc (0 = first sample after the reset).
    piece = A["interior_piece"]
    arc_pos = []
    for i, j in zip(I, J):
        for x in (i, j):
            if kind[x] == 0:
                first = np.flatnonzero((piece == piece[x]) & (kind == 0))[0]
                arc_pos.append(int(x - first))
    out["near_collisions_interior"]["arc_sample_index_within_arc_min_max"] = [min(arc_pos), max(arc_pos)] if arc_pos else None
    # Gap pairs on the closed sets.
    Dc = pairwise(A["closed_explicit_H1_positions"])
    Dlc = pairwise(A["closed_learned_positions"])
    iu = np.triu_indices(len(Dc), 1)
    zero = Dc[iu] == 0
    out["closed_d0_pairs"] = {"count": int(zero.sum()), "learned_dprime": sorted(float(v) for v in Dlc[iu][zero])}
    REVIEW.mkdir(exist_ok=True)
    write_new(REVIEW / f"{system}__distortion.json", json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return out


# ---------------------------------------------------------------------------
# births by a different algorithm
# ---------------------------------------------------------------------------

def arclength_phase(P: np.ndarray, piece: np.ndarray) -> np.ndarray:
    """Normalized arc length within each lap (lap = piece), closing step to the first sample of the next lap (lap 0 for the last)."""
    phase = np.zeros(len(P))
    laps = list(np.unique(piece))
    for k in laps:
        idx = np.flatnonzero(piece == k)
        steps = np.linalg.norm(np.diff(P[idx], axis=0), axis=1)
        nxt = np.flatnonzero(piece == laps[(laps.index(k) + 1) % len(laps)])[0]
        close = np.linalg.norm(P[nxt] - P[idx[-1]])
        cum = np.concatenate([[0.0], np.cumsum(steps)])
        phase[idx] = cum / (cum[-1] + close)
    return phase


class SegmentGraph:
    """Graph of a segment with edges of length <= tmax and the integer cochain n(a, b) = theta(a, b) - (phase(b) - phase(a)) = -round(phase(b) - phase(a))."""

    def __init__(self, Dseg: np.ndarray, phase_seg: np.ndarray, tmax: float):
        n = len(Dseg)
        iu = np.triu_indices(n, 1)
        d = Dseg[iu]
        keep = d <= tmax
        a, b, d = iu[0][keep], iu[1][keep], d[keep]
        order = np.argsort(d, kind="stable")
        self.a, self.b, self.d = a[order], b[order], d[order]
        self.phase = [float(x) for x in phase_seg] + [0.0]
        self.nab = -np.rint(np.asarray(phase_seg)[self.b] - np.asarray(phase_seg)[self.a]).astype(np.int64)
        self.n = n
        self.lengths = np.unique(self.d)

    def gcd_at(self, t: float) -> int:
        """gcd of the cochain sums over the cycles of the graph at t: spanning forest by breadth-first search from a virtual root joined to one vertex per component, potentials along the forest, gcd of the discrepancies of all edges."""
        m = int(np.searchsorted(self.d, t, side="right"))
        if m == 0:
            return 0
        a, b, nab = self.a[:m], self.b[:m], self.nab[:m]
        n = self.n
        G = csr_matrix((np.ones(2 * m), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n))
        _, labels = connected_components(G, directed=False)
        reps = np.unique(labels, return_index=True)[1]
        rows = np.concatenate([a, b, np.full(len(reps), n)])
        cols = np.concatenate([b, a, reps])
        G2 = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n + 1, n + 1))
        order, pred = breadth_first_order(G2, n, directed=False, return_predecessors=True)
        assert len(order) == n + 1
        pot = [0] * (n + 1)
        ph = self.phase
        for v in order[1:].tolist():
            u = int(pred[v])
            pot[v] = 0 if u == n else pot[u] - round(ph[v] - ph[u])
        pot = np.array(pot[:n], dtype=np.int64)
        disc = pot[a] + nab - pot[b]
        return int(np.gcd.reduce(np.abs(disc)))

    def birth(self, p: int) -> float:
        def ok(t):
            g = self.gcd_at(t)
            return g != 0 and g % p != 0
        L = self.lengths
        if len(L) == 0 or not ok(L[-1]):
            return np.inf
        lo, hi = 0, len(L) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if ok(L[mid]):
                hi = mid
            else:
                lo = mid + 1
        return float(L[lo])


def read_julia_births(path: Path):
    rows = list(csv.DictReader(open(path)))
    return [(int(r["start"]), int(r["length"]), float(r["birth_F2"]), float(r["birth_F3"]), int(r["gcd"])) for r in rows]


def part_births(system: str, names: list[str]) -> dict:
    A = np.load(OUT_ROOT / system / "embeddings.npz")
    res = json.loads((OUT_ROOT / system / "results.json").read_text())
    piece = A["interior_piece"]
    phase_arc = arclength_phase(A["interior_explicit_H1_positions"], piece)
    phase_index = np.zeros(len(piece))
    for k in np.unique(piece):
        idx = np.flatnonzero(piece == k)
        phase_index[idx] = np.arange(len(idx)) / len(idx)
    out = {"system": system, "level": "positions", "comparison": "births equal up to 1e-12 relative (the two codes round distances differently in the last digits)", "embeddings": {}}
    for name in names:
        D = pairwise(A[f"interior_{name}_positions"])
        two_r = res["levels"]["positions"]["embeddings"][name]["two_R"]
        iu = np.triu_indices(len(D), 1)
        tube = D[iu] <= two_r
        # Phase: normalized explicit_H1 arc length within each lap when it satisfies the cocycle condition on this tube, else the index phase of prepare_jobs.py.
        for phase_name, phase in (("explicit_H1 arc length within each lap", phase_arc), ("index within the lap divided by the lap size", phase_index)):
            th = np.abs(phase[iu[1]] - phase[iu[0]] - np.round(phase[iu[1]] - phase[iu[0]]))
            max_theta = float(th[tube].max())
            if max_theta < 1 / 3:
                break
        julia = read_julia_births(OUT_ROOT / system / "julia" / f"births_{name}__positions.csv")
        mism = {"F2": 0, "F3": 0}
        examples = []
        gcd_at_2r = []
        lap = 192 if system == "rimless" else None
        long_rank1 = {"F2": 0, "F3": 0, "segments": 0, "gcd1": 0}
        for (start, length, jb2, jb3, _g) in julia:
            s0 = start - 1
            Dseg = D[s0:s0 + length, s0:s0 + length]
            sg = SegmentGraph(Dseg, phase[s0:s0 + length], two_r)
            b2 = sg.birth(2)
            b3 = sg.birth(3)
            for label, mine, theirs in (("F2", b2, jb2), ("F3", b3, jb3)):
                theirs_c = theirs if theirs <= two_r * (1 + 1e-12) else np.inf
                if not ((np.isinf(mine) and np.isinf(theirs_c)) or (np.isfinite(mine) and np.isfinite(theirs_c) and abs(mine - theirs_c) <= 1e-12 * max(1.0, theirs_c))):
                    mism[label] += 1
                    if len(examples) < 10:
                        examples.append([start, length, label, mine, theirs])
            g2 = sg.gcd_at(two_r)
            gcd_at_2r.append(g2)
            if lap and length >= lap:
                long_rank1["segments"] += 1
                long_rank1["F2"] += int(np.isfinite(b2))
                long_rank1["F3"] += int(np.isfinite(b3))
                long_rank1["gcd1"] += int(g2 == 1)
        vals, counts = np.unique(gcd_at_2r, return_counts=True)
        out["embeddings"][name] = {"two_R": two_r, "phase": phase_name, "max_abs_theta_on_tube_edges": max_theta, "cocycle_condition": bool(max_theta < 1 / 3),
                                   "segments": len(julia), "mismatches_vs_rips_h1_up_to_2R": mism, "examples": examples,
                                   "full_trajectory_birth_F2": float(SegmentGraph(D, phase, two_r).birth(2)),
                                   "gcd_at_2R_histogram": {int(v): int(c) for v, c in zip(vals, counts)},
                                   "segments_of_at_least_one_lap": long_rank1}
        print(name, json.dumps(out["embeddings"][name]))
    REVIEW.mkdir(exist_ok=True)
    tag = "_".join(names)
    # v2: tolerance comparison and phase fallback (the first run, rimless__births_check__explicit_H1_learned.json, compared exactly and used the arc-length phase for every embedding).
    write_new(REVIEW / f"{system}__births_check_v2__{tag}.json", json.dumps(out, indent=1) + "\n")
    return out


# ---------------------------------------------------------------------------
# subsample and explicit linear algebra
# ---------------------------------------------------------------------------

SUB_DIR = REVIEW / "subsample_rimless_explicit_H1"


def part_subsample() -> None:
    A = np.load(OUT_ROOT / "rimless" / "embeddings.npz")
    P = A["interior_explicit_H1_positions"]
    kind, piece = A["interior_kind"], A["interior_piece"]
    keep = []
    for k in np.unique(piece):
        arc = np.flatnonzero((piece == k) & (kind == 0))
        br = np.flatnonzero((piece == k) & (kind == 1))
        sel = list(arc[::3])
        if arc[-1] not in sel:
            sel.append(arc[-1])
        keep += sel + list(br)
    keep = np.array(sorted(keep))
    SUB_DIR.mkdir(parents=True, exist_ok=False)
    np.savetxt(SUB_DIR / "points.csv", P[keep], delimiter=" ", fmt="%.17g")
    # Phase in the convention of rips_h1.jl / prepare_jobs.py: index within the lap divided by the lap size.
    ph = np.zeros(len(keep))
    for k in np.unique(piece[keep]):
        idx = np.flatnonzero(piece[keep] == k)
        ph[idx] = np.arange(len(idx)) / len(idx)
    np.savetxt(SUB_DIR / "phase.csv", ph, fmt="%.17g")
    np.save(SUB_DIR / "keep.npy", keep)
    n = len(keep)
    # Segments: the full subsample and two subsegments (about one lap and about 2.5 laps), 1-based start, length.
    lap = int(np.sum(piece[keep] == 0))
    segs = [(1, n), (40, lap + 10), (100, int(2.5 * lap))]
    write_new(SUB_DIR / "segments.csv", "\n".join(f"{s},{l}" for s, l in segs) + "\n")
    D = pairwise(P[keep])
    two_r = 0.11760629807005926  # the 2R of explicit_H1 positions in results.json; b1 is checked below
    jobs = [
        ["births", str(SUB_DIR / "points.csv"), "euclid", str(SUB_DIR / "phase.csv"), str(SUB_DIR / "segments.csv"), repr(two_r), str(SUB_DIR / "births_rips_h1.csv")],
        ["barcode", str(SUB_DIR / "points.csv"), "euclid", repr(0.2), "2", str(SUB_DIR / "bars_rips_h1_F2.csv")],
        ["barcode", str(SUB_DIR / "points.csv"), "euclid", repr(0.2), "3", str(SUB_DIR / "bars_rips_h1_F3.csv")],
    ]
    write_new(SUB_DIR / "jobs.tsv", "\n".join("\t".join(j) for j in jobs) + "\n")
    meta = {"samples": n, "lap_samples": lap, "segments": segs, "two_R": two_r, "max_consecutive": float(max(D[i, i + 1] for i in range(n - 1)))}
    write_new(SUB_DIR / "subsample.json", json.dumps(meta, indent=1) + "\n")
    print(meta)


def flag_triangles(adj: np.ndarray):
    n = len(adj)
    tris = []
    for i in range(n):
        nb = np.flatnonzero(adj[i, i + 1:]) + i + 1
        for jj, j in enumerate(nb):
            ks = nb[jj + 1:]
            ks = ks[adj[j, ks]]
            for k in ks:
                tris.append((i, j, int(k)))
    return tris


def boundary_basis_f2(tris, eid):
    piv = {}
    for (i, j, k) in tris:
        col = (1 << eid[(i, j)]) | (1 << eid[(i, k)]) | (1 << eid[(j, k)])
        while col:
            p = col.bit_length() - 1
            if p in piv:
                col ^= piv[p]
            else:
                piv[p] = col
                break
    return piv


def reduce_f2(col, piv):
    while col:
        p = col.bit_length() - 1
        if p in piv:
            col ^= piv[p]
        else:
            return col
    return 0


def boundary_basis_fp(tris, eid, p):
    piv = {}
    for (i, j, k) in tris:
        col = {}
        for (e, c) in ((eid[(j, k)], 1), (eid[(i, k)], -1), (eid[(i, j)], 1)):
            col[e] = (col.get(e, 0) + c) % p
        col = {e: c for e, c in col.items() if c}
        col = _reduce_fp(col, piv, p)
        if col:
            top = max(col)
            inv = pow(col[top], -1, p)
            piv[top] = {e: (c * inv) % p for e, c in col.items()}
    return piv


def _reduce_fp(col, piv, p):
    while col:
        top = max(col)
        if top not in piv:
            return col
        f = col[top]
        for e, c in piv[top].items():
            v = (col.get(e, 0) - f * c) % p
            if v:
                col[e] = v
            else:
                col.pop(e, None)
    return col


def tree_path(adj_tree, u, v):
    """Vertices of the path from u to v in a forest given as adjacency lists (BFS)."""
    prev = {u: None}
    queue = [u]
    for x in queue:
        if x == v:
            break
        for y in adj_tree[x]:
            if y not in prev:
                prev[y] = x
                queue.append(y)
    path = [v]
    while path[-1] != u:
        path.append(prev[path[-1]])
    return path[::-1]


def image_birth(D, idx, two_r, eid, piv, p):
    """Smallest edge length t <= 2R at which some cycle of the graph of the segment idx at t is not a boundary of the tube complex, over F_p."""
    sub = D[np.ix_(idx, idx)]
    iu = np.triu_indices(len(idx), 1)
    d = sub[iu]
    keep = d <= two_r
    a, b, d = iu[0][keep], iu[1][keep], d[keep]
    order = np.argsort(d, kind="stable")
    parent = list(range(len(idx)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj_tree = {x: [] for x in range(len(idx))}
    for e in order:
        u, v = int(a[e]), int(b[e])
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            adj_tree[u].append(v); adj_tree[v].append(u)
            continue
        path = tree_path(adj_tree, v, u)  # v -> ... -> u, then the edge u -> v closes the cycle
        verts = [idx[x] for x in path] + [idx[v]]
        if p == 2:
            col = 0
            for x, y in zip(verts[:-1], verts[1:]):
                col ^= 1 << eid[(min(x, y), max(x, y))]
            if reduce_f2(col, piv):
                return float(d[e])
        else:
            col = {}
            for x, y in zip(verts[:-1], verts[1:]):
                key = eid[(min(x, y), max(x, y))]
                c = 1 if x < y else -1
                col[key] = (col.get(key, 0) + c) % p
            col = {k: c for k, c in col.items() if c}
            if _reduce_fp(dict(col), piv, p):
                return float(d[e])
    return np.inf


def part_gcd_reviewed(system: str) -> None:
    """Integer index (gcd) and ranks at the tube radius of results_reviewed.json for every segment of at least one lap, by SegmentGraph (index phase)."""
    A = np.load(OUT_ROOT / system / "embeddings.npz")
    res = json.loads((OUT_ROOT / system / "results_reviewed.json").read_text())
    piece = A["interior_piece"]
    lap = int(np.min([np.sum(piece == k) for k in np.unique(piece)]))
    phase = np.zeros(len(piece))
    for k in np.unique(piece):
        idx = np.flatnonzero(piece == k)
        phase[idx] = np.arange(len(idx)) / len(idx)
    segs = np.loadtxt(OUT_ROOT / system / "julia" / "segments_interior.csv", delimiter=",", dtype=int)
    out = {"system": system, "level": "positions", "min_lap_samples": lap, "embeddings": {}}
    for name in ["explicit_H1", "explicit_H0p25", "explicit_H1_diffeo", "learned"]:
        two_r = res["levels"]["positions"]["embeddings"][name]["two_R"]
        D = pairwise(A[f"interior_{name}_positions"])
        hist = {}
        for start, length in segs:
            if length < lap:
                continue
            s0 = start - 1
            g = SegmentGraph(D[s0:s0 + length, s0:s0 + length], phase[s0:s0 + length], two_r).gcd_at(two_r)
            hist[g] = hist.get(g, 0) + 1
        out["embeddings"][name] = {"two_R_reviewed": two_r, "gcd_histogram_segments_of_at_least_one_lap": {int(k): v for k, v in hist.items()}}
        print(name, out["embeddings"][name], flush=True)
    write_new(REVIEW / f"{system}__gcd_at_reviewed_2R.json", json.dumps(out, indent=1) + "\n")


def part_collisions(system: str) -> None:
    """The near-collision pairs (explicit_H1 distance > 0.1, learned distance < 0.05, interior positions) by category."""
    A = np.load(OUT_ROOT / system / "embeddings.npz")
    kind, piece, s = A["interior_kind"], A["interior_piece"], A["interior_s"]
    De = pairwise(A["interior_explicit_H1_positions"])
    Dl = pairwise(A["interior_learned_positions"])
    iu = np.triu_indices(len(De), 1)
    sel = (De[iu] > 0.1) & (Dl[iu] < 0.05)
    first_arc = {int(k): int(np.flatnonzero((piece == k) & (kind == 0))[0]) for k in np.unique(piece)}
    cats = {"bridge s >= 0.9 with an arc sample among the first 10 of its arc": 0, "two samples of the same bridge": 0, "two samples of different bridges": 0, "other": 0}
    same_bridge_gaps, same_bridge_s = [], []
    for i, j in zip(iu[0][sel], iu[1][sel]):
        ki, kj = int(kind[i]), int(kind[j])
        if ki == 1 and kj == 1:
            if piece[i] == piece[j]:
                cats["two samples of the same bridge"] += 1
                same_bridge_gaps.append(int(j - i)); same_bridge_s += [float(s[i]), float(s[j])]
            else:
                cats["two samples of different bridges"] += 1
            continue
        b, a = (i, j) if ki == 1 else (j, i)
        if ki != kj and s[b] >= 0.9 and a - first_arc[int(piece[a])] < 10:
            cats["bridge s >= 0.9 with an arc sample among the first 10 of its arc"] += 1
        else:
            cats["other"] += 1
    out = {"system": system, "pairs": int(sel.sum()), "categories": cats,
           "same_bridge_index_gap_min_max": [min(same_bridge_gaps), max(same_bridge_gaps)] if same_bridge_gaps else None,
           "same_bridge_s_min_max": [min(same_bridge_s), max(same_bridge_s)] if same_bridge_s else None}
    REVIEW.mkdir(exist_ok=True)
    write_new(REVIEW / f"{system}__near_collisions.json", json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


def part_linalg_extra() -> None:
    """Image births by elimination for segments around one lap of the subsample, against rips_h1.jl births of the same segments (run separately)."""
    meta = json.loads((SUB_DIR / "subsample.json").read_text())
    P = np.loadtxt(SUB_DIR / "points.csv")
    ph_index = np.loadtxt(SUB_DIR / "phase.csv")
    D = pairwise(P)
    n = len(P)
    two_r = meta["two_R"]
    adj = D <= two_r
    np.fill_diagonal(adj, False)
    edges = [(i, int(j)) for i in range(n) for j in np.flatnonzero(adj[i, i + 1:]) + i + 1]
    eid = {e: k for k, e in enumerate(edges)}
    tris = flag_triangles(adj)
    piv = {2: boundary_basis_f2(tris, eid), 3: boundary_basis_fp(tris, eid, 3)}
    segs = [tuple(map(int, line.split(","))) for line in open(SUB_DIR / "segments_extra.csv").read().split()]
    julia = {}
    jpath = SUB_DIR / "births_rips_h1_extra.csv"
    if jpath.exists():
        for r in csv.DictReader(open(jpath)):
            julia[(int(r["start"]), int(r["length"]))] = (float(r["birth_F2"]), float(r["birth_F3"]))
    rows = []
    for (s0, l) in segs:
        idx = list(range(s0 - 1, s0 - 1 + l))
        rec = {"start": s0, "length": l}
        for p in (2, 3):
            rec[f"linalg_birth_F{p}"] = image_birth(D, idx, two_r, eid, piv[p], p)
            rec[f"cocycle_birth_F{p}"] = SegmentGraph(D[np.ix_(idx, idx)], ph_index[idx], two_r).birth(p)
            if (s0, l) in julia:
                jb = julia[(s0, l)][p - 2]
                rec[f"rips_h1_birth_F{p}"] = jb if jb <= two_r * (1 + 1e-12) else np.inf
        rows.append(rec)
        print(rec, flush=True)
    write_new(SUB_DIR / "linalg_check_extra.json", json.dumps({"two_R": two_r, "segments": rows}, indent=1, default=float) + "\n")


def part_linalg() -> None:
    import time
    meta = json.loads((SUB_DIR / "subsample.json").read_text())
    P = np.loadtxt(SUB_DIR / "points.csv")
    ph_index = np.loadtxt(SUB_DIR / "phase.csv")
    D = pairwise(P)
    n = len(P)
    out = {"subsample": meta, "b1": {}, "segments": []}
    t_values = [meta["two_R"], 0.08, 0.15]
    bases = {}
    for t in t_values:
        adj = D <= t
        np.fill_diagonal(adj, False)
        edges = [(i, j) for i in range(n) for j in np.flatnonzero(adj[i, i + 1:]) + i + 1]
        eid = {(i, int(j)): k for k, (i, j) in enumerate(edges)}
        tris = flag_triangles(adj)
        # components
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for (i, j) in edges:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[ri] = rj
        comps = len({find(x) for x in range(n)})
        t0 = time.time()
        piv2 = boundary_basis_f2(tris, eid)
        t2 = time.time() - t0
        t0 = time.time()
        piv3 = boundary_basis_fp(tris, eid, 3) if t == meta["two_R"] else None  # F_3 only at 2R (run time)
        t3 = time.time() - t0
        b1_2 = len(edges) - n + comps - len(piv2)
        b1_3 = len(edges) - n + comps - len(piv3) if piv3 is not None else None
        out["b1"][f"{t:.6g}"] = {"edges": len(edges), "triangles": len(tris), "components": comps, "b1_F2": b1_2, "b1_F3": b1_3, "seconds": [round(t2, 1), round(t3, 1)]}
        print("t", t, out["b1"][f"{t:.6g}"], flush=True)
        if t == meta["two_R"]:
            bases = {"eid": eid, 2: piv2, 3: piv3}
    two_r = meta["two_R"]
    # Cocycle births of this script on the subsample (index phase of rips_h1.jl, and the arc-length phase).
    piece_sub = np.load(OUT_ROOT / "rimless" / "embeddings.npz")["interior_piece"][np.load(SUB_DIR / "keep.npy")]
    ph_arc = arclength_phase(P, piece_sub)
    julia = {}
    jpath = SUB_DIR / "births_rips_h1.csv"
    if jpath.exists():
        for r in csv.DictReader(open(jpath)):
            julia[(int(r["start"]), int(r["length"]))] = (float(r["birth_F2"]), float(r["birth_F3"]))
    for (s, l) in meta["segments"]:
        idx = list(range(s - 1, s - 1 + l))
        rec = {"start": s, "length": l}
        for p in (2, 3):
            rec[f"linalg_birth_F{p}"] = image_birth(D, idx, two_r, bases["eid"], bases[p], p)
            for label, ph in (("index_phase", ph_index), ("arclength_phase", ph_arc)):
                sg = SegmentGraph(D[np.ix_(idx, idx)], ph[idx], two_r)
                rec[f"cocycle_birth_F{p}_{label}"] = sg.birth(p)
            if (s, l) in julia:
                jb = julia[(s, l)][p - 2]
                rec[f"rips_h1_birth_F{p}"] = jb if jb <= two_r else np.inf
        out["segments"].append(rec)
        print(rec, flush=True)
    for label, ph in (("index_phase", ph_index), ("arclength_phase", ph_arc)):
        iu = np.triu_indices(n, 1)
        th = np.abs(ph[iu[1]] - ph[iu[0]] - np.round(ph[iu[1]] - ph[iu[0]]))
        out[f"max_abs_theta_on_tube_edges_{label}"] = float(th[D[iu] <= two_r].max())
    for p in (2, 3):
        bpath = SUB_DIR / f"bars_rips_h1_F{p}.csv"
        if bpath.exists():
            bars = [(float(r["birth"]), float(r["death"])) for r in csv.DictReader(open(bpath))]
            out[f"rips_h1_bars_F{p}"] = bars
            out[f"rips_h1_b1_F{p}_at"] = {k: int(sum(1 for b, d in bars if b <= float(k) < d)) for k in out["b1"]}
    write_new(SUB_DIR / "linalg_check.json", json.dumps(out, indent=1, default=float) + "\n")


# ---------------------------------------------------------------------------
# windows recomputed
# ---------------------------------------------------------------------------

def part_windows(system: str) -> None:
    res = json.loads((OUT_ROOT / system / "results.json").read_text())
    lev = res["levels"]["positions"]
    levels_meta = json.loads((OUT_ROOT / system / "julia" / "levels.json").read_text())
    names = ["explicit_H1", "explicit_H0p25", "explicit_H1_diffeo", "learned"]
    Tmax = max(levels_meta[f"{n}__positions"]["T"] for n in names)
    grid = np.geomspace(1e-4, Tmax, 200)
    births = {n: read_julia_births(OUT_ROOT / system / "julia" / f"births_{n}__positions.csv") for n in names}
    A = np.load(OUT_ROOT / system / "embeddings.npz")
    D = {n: pairwise(A[f"interior_{n}_positions"]) for n in names}
    out = {}
    for E, Ep in (("explicit_H1_diffeo", "explicit_H1"), ("explicit_H1", "explicit_H1_diffeo"), ("explicit_H1", "learned"), ("explicit_H1", "explicit_H0p25"), ("explicit_H0p25", "explicit_H1")):
        cons = np.array([D[E][i, i + 1] for i in range(len(D[E]) - 1)])
        consts = {"rho_star": ratio_constants(D[E], D[Ep], 3 * float(np.median(cons))), "all_pairs": ratio_constants(D[E], D[Ep], np.inf)}
        tE = lev["embeddings"][E]["two_R"]; tEp = lev["embeddings"][Ep]["two_R"]
        gE = grid[grid <= tE]
        rec = {}
        for label, k in consts.items():
            s, c = k["s"], k["c"]
            for field in (0, 1):
                tested1 = agree1 = tested0 = agree0 = 0
                for (start, length, b2, b3, _g), (_s2, _l2, b2p, b3p, _gp) in zip(births[E], births[Ep]):
                    bE = (b2, b3)[field]; bEp = (b2p, b3p)[field]
                    r = (gE >= bE).astype(int)
                    cuts = np.flatnonzero(np.diff(r)) + 1
                    starts = np.concatenate([[0], cuts]); ends = np.concatenate([cuts - 1, [len(gE) - 1]])
                    for ai, bi in zip(starts, ends):
                        a, b = gE[ai], gE[bi]
                        if b / a < c * c:
                            continue
                        tt = s * math.sqrt(a * b)
                        if tt > tEp:
                            continue
                        ag = int(tt >= bEp) == r[ai]
                        if r[ai] == 1:
                            tested1 += 1; agree1 += int(ag)
                        else:
                            tested0 += 1; agree0 += int(ag)
                rec[f"{label}_F{field + 2}"] = {"s": s, "c": c, "c2": c * c, "rank1_windows_tested": tested1, "rank1_agree": agree1, "rank0_windows_tested": tested0, "rank0_agree": agree0}
        full = births[E][0]
        r = (gE >= full[2]).astype(int)
        rec["full_trajectory_rank1_window"] = [float(gE[r == 1][0]), float(gE[r == 1][-1]), float(gE[r == 1][-1] / gE[r == 1][0])] if r.any() else None
        rec["max_rank1_window_ratio_over_segments"] = float(max((gE[-1] / gE[gE >= b[2]][0]) for b in births[E] if (gE >= b[2]).any()))
        out[f"{E}->{Ep}"] = rec
        print(E, Ep, json.dumps(rec))
    write_new(REVIEW / f"{system}__windows_check.json", json.dumps(out, indent=1) + "\n")


def main() -> int:
    part = sys.argv[1]
    if part == "distortion":
        part_distortion(sys.argv[2] if len(sys.argv) > 2 else "rimless")
    elif part == "births":
        system = sys.argv[2] if len(sys.argv) > 2 else "rimless"
        part_births(system, sys.argv[3:] or ["explicit_H1", "learned"])
    elif part == "subsample":
        part_subsample()
    elif part == "linalg":
        part_linalg()
    elif part == "linalg_extra":
        part_linalg_extra()
    elif part == "gcd_reviewed":
        part_gcd_reviewed(sys.argv[2] if len(sys.argv) > 2 else "rimless")
    elif part == "collisions":
        part_collisions(sys.argv[2] if len(sys.argv) > 2 else "rimless")
    elif part == "windows":
        part_windows(sys.argv[2] if len(sys.argv) > 2 else "rimless")
    else:
        raise SystemExit(f"unknown part {part}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
