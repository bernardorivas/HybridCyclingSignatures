"""Independent review of the F_43 step of E2c (2026-11-19). Written from scratch; shares no code with
f43_rips_h1.jl, f43_analyze.py or f43_independent_check.py. Reads only. Writes into
outputs/embedding_independence_2026-11-18/f43_2026-11-19/review/ and refuses to overwrite.

  python f43_review_independent.py tubes [system/level/embedding ...]
      For each tube (2R from results_reviewed.json): the bound h (largest consecutive distance in the level's
      metric), the category of 2R, the number of edges at 2R, max |theta| over the edges at 2R, the triangles at 2R
      on which the integer cochain n is not a cocycle (enumerated through the edges with |theta| >= 1/3, the only
      ones that can carry such a triangle), g of the full trajectory at 2R, and b1 of the Rips complex at 2R over
      F_2, F_3 and F_43. b1 is computed by strong collapses (repeated removal of a vertex v whose closed
      neighborhood lies in the closed neighborhood of another vertex; this preserves the homotopy type of the flag
      complex) followed by Gaussian elimination mod p on the core: b1 = E - V + c - rank_p(boundary_2).
  python f43_review_independent.py births <system> <level> <embedding> [sample_size]
      For each segment (all, or the full trajectory and a seeded random sample): column-wise comparison of the
      f43 births file with the stored births file, then g of the segment graph at three thresholds, from a
      breadth-first forest with integer potentials and the gcd of the edge discrepancies: g(<= b), g(< b) for
      b = the reported F_43 birth (or g(<= tmax) when it is Inf), and g(<= 2R). The F_p birth is correct iff
      g(<= b) != 0, p does not divide g(<= b), and g(< b) is 0 or divisible by p (the gcd only loses factors as
      edges are added). Checked for p = 2, 3, 43 with the births of the f43 file.
"""
import csv
import json
import math
import os
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "outputs", "embedding_independence_2026-11-18"))
F43 = os.path.join(ROOT, "f43_2026-11-19")
OUT = os.path.join(F43, "review")
PRIMES = (2, 3, 43)


def levels_meta(system):
    return json.load(open(os.path.join(ROOT, system, "julia", "levels.json")))


def load(system, level, emb):
    meta = levels_meta(system)[f"{emb}__{level}"]
    X = np.loadtxt(os.path.join(ROOT, system, "julia", f"{emb}__{level}.csv"))
    ph = np.loadtxt(os.path.join(ROOT, system, "julia", "phase_corner.csv" if level == "corner" else "phase_interior.csv"))
    return X, ph, meta


def dmat(X, metric):
    """Pairwise distances, coordinates summed in order (the same rounding as a sequential loop)."""
    n, m = X.shape
    if metric == "euclid":
        npos, C = m, None
    else:
        _, a, b = metric.split(",")
        npos, C = int(a), float(b)
    sp = np.zeros((n, n))
    for k in range(npos):
        d = X[:, k][:, None] - X[:, k][None, :]
        sp += d * d
    D = np.sqrt(sp)
    if C is not None:
        su = np.zeros((n, n))
        for k in range(npos, m):
            d = X[:, k][:, None] - X[:, k][None, :]
            su += d * d
        D = np.maximum(D, C * np.sqrt(su))
    return D


def cochain(ph):
    """n(i, j) = theta(i, j) - (ph[j] - ph[i]), theta the lift to (-1/2, 1/2]; integer matrix, and theta."""
    delta = ph[None, :] - ph[:, None]
    theta = delta - np.floor(delta + 0.5)          # in [-1/2, 1/2)
    theta = np.where(theta == -0.5, 0.5, theta)     # -> (-1/2, 1/2]
    n = np.rint(theta - delta).astype(np.int64)
    return n, theta


def gcd_index(Dsub, nsub, thr, strict=False):
    A = (Dsub < thr) if strict else (Dsub <= thr)
    np.fill_diagonal(A, False)
    G = csr_matrix(A)
    L = A.shape[0]
    P = np.zeros(L, dtype=np.int64)
    seen = np.zeros(L, dtype=bool)
    for s in range(L):
        if seen[s]:
            continue
        order, pred = breadth_first_order(G, s, directed=False, return_predecessors=True)
        seen[order] = True
        for v in order[1:]:
            u = pred[v]
            P[v] = P[u] + nsub[u, v]
    a, b = np.nonzero(np.triu(A, 1))
    disc = P[a] + nsub[a, b] - P[b]
    return int(np.gcd.reduce(np.abs(disc))) if disc.size else 0


# ---------------------------------------------------------------- b1 by strong collapse and elimination mod p

def strong_collapse_core(A):
    """A: boolean adjacency without diagonal. Returns the indices of a core after removing dominated vertices."""
    n = A.shape[0]
    N = A | np.eye(n, dtype=bool)
    alive = np.ones(n, dtype=bool)
    changed = True
    while changed:
        changed = False
        for v in range(n):
            if not alive[v]:
                continue
            Nv = N[v] & alive
            nb = np.nonzero(Nv)[0]
            nb = nb[nb != v]
            if nb.size == 0:
                continue
            # v is dominated by u if Nv is contained in N[u]
            sub = N[np.ix_(nb, np.nonzero(Nv)[0])]
            if np.any(sub.all(axis=1)):
                alive[v] = False
                changed = True
    return np.nonzero(alive)[0]


def rank_mod_p(rows, ncols, p):
    """rows: list of dicts {col: coeff}. Rank over F_p by elimination with a pivot table."""
    piv = {}
    rank = 0
    for r in rows:
        r = {c: v % p for c, v in r.items() if v % p}
        while r:
            c = max(r)
            if c in piv:
                prow = piv[c]
                f = (r[c] * pow(prow[c], -1, p)) % p
                for cc, vv in prow.items():
                    x = (r.get(cc, 0) - f * vv) % p
                    if x:
                        r[cc] = x
                    else:
                        r.pop(cc, None)
            else:
                piv[c] = r
                rank += 1
                break
    return rank


def b1_flag(A, primes):
    core = strong_collapse_core(A)
    B = A[np.ix_(core, core)]
    V = len(core)
    a, b = np.nonzero(np.triu(B, 1))
    E = len(a)
    eid = {(int(x), int(y)): k for k, (x, y) in enumerate(zip(a, b))}
    tris = []
    for (x, y), k in eid.items():
        common = np.nonzero(B[x] & B[y])[0]
        for z in common[common > y]:
            tris.append((k, eid[(x, int(z))], eid[(y, int(z))]))   # boundary of [x,y,z] = [y,z] - [x,z] + [x,y]
    c = connected_components(csr_matrix(B), directed=False)[0]
    out = {"core_vertices": V, "core_edges": E, "core_triangles": len(tris), "components": int(c)}
    for p in primes:
        rows = [{exy: 1, exz: -1, eyz: 1} for exy, exz, eyz in tris]
        r = rank_mod_p(rows, E, p)
        out[f"b1_F{p}"] = E - V + int(c) - r
    return out


# ---------------------------------------------------------------- tubes

def tubes(selected):
    os.makedirs(OUT, exist_ok=True)
    tag = "all" if not selected else "_".join(s.replace("/", "-") for s in selected)
    dst = os.path.join(OUT, f"review_tubes__{tag}.json")
    if os.path.exists(dst):
        sys.exit(f"refusing to overwrite {dst}")
    out = {"doc": __doc__, "tubes": {}}
    for system in ("rimless", "compass_phi007"):
        res = json.load(open(os.path.join(ROOT, system, "results_reviewed.json")))
        for level, L in res["levels"].items():
            for emb, E in L["embeddings"].items():
                key = f"{system}/{level}/{emb}"
                if E.get("two_R") is None or (selected and key not in selected):
                    continue
                t2 = float(E["two_R"])
                X, ph, meta = load(system, level, emb)
                metric = meta["metric"]
                D = dmat(X, metric)
                n, theta = cochain(ph)
                h = float(max(D[i, i + 1] for i in range(len(X) - 1)))
                iu = np.triu_indices(len(X), 1)
                m = D[iu] <= t2
                th = np.abs(theta[iu])[m]
                ent = {"two_R": t2, "R": t2 / 2, "h": h, "h_half": h / 2,
                       "category": "(a)" if t2 > h else "(b-cloud)", "edges_at_2R": int(m.sum()),
                       "max_abs_theta_at_2R": float(th.max()),
                       "stored_max_consecutive": E.get("max_consecutive"),
                       "stored_max_abs_theta": E.get("cocycle_max_abs_theta_at_2R")}
                # triangles at 2R with nonzero integer coboundary: such a triangle has an edge with |theta| >= 1/3
                A = D <= t2
                np.fill_diagonal(A, False)
                bi, bj = np.nonzero(np.triu(A & (np.abs(theta) >= 1.0 / 3.0), 1))
                bad = set()
                for i, j in zip(bi, bj):
                    for k in np.nonzero(A[i] & A[j])[0]:
                        if n[i, j] + n[j, k] + n[k, i] != 0:
                            bad.add(tuple(sorted((int(i), int(j), int(k)))))
                ent["edges_abs_theta_ge_1_3_at_2R"] = int(len(bi))
                ent["triangles_with_nonzero_coboundary_at_2R"] = len(bad)
                ent["g_full_at_2R"] = gcd_index(D, n, t2)
                ent.update(b1_flag(A, PRIMES))
                out["tubes"][key] = ent
                print(key, ent, flush=True)
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", dst)


# ---------------------------------------------------------------- births

def fl(s):
    return math.inf if s == "Inf" else float(s)


def births(system, level, emb, sample=None):
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, f"review_births__{system}__{emb}__{level}.json")
    if os.path.exists(dst):
        sys.exit(f"refusing to overwrite {dst}")
    stored = list(csv.reader(open(os.path.join(ROOT, system, "julia", f"births_{emb}__{level}.csv"))))
    new = list(csv.reader(open(os.path.join(F43, "births", f"{system}__births_{emb}__{level}.csv"))))
    assert stored[0] == ["start", "length", "birth_F2", "birth_F3", "gcd", "edges_scanned"]
    assert new[0][:7] == ["start", "length", "birth_F2", "birth_F3", "birth_F43", "gcd", "edges_scanned"]
    stored, new = stored[1:], new[1:]
    colmap = {0: 0, 1: 1, 2: 2, 3: 3, 4: 5, 5: 6}
    repro = {"rows_stored": len(stored), "rows_new": len(new),
             "mismatch_by_column": {h: sum(1 for a, b in zip(stored, new) if a[i] != b[colmap[i]])
                                    for i, h in enumerate(["start", "length", "birth_F2", "birth_F3", "gcd", "edges_scanned"])}}
    res = json.load(open(os.path.join(ROOT, system, "results_reviewed.json")))
    t2 = res["levels"][level]["embeddings"][emb].get("two_R")
    tmax = None
    for line in open(os.path.join(F43, "jobs_A.tsv")):
        f = line.rstrip("\n").split("\t")
        if f[0] == "births" and f[-1].endswith(f"{system}__births_{emb}__{level}.csv"):
            tmax = float(f[-2])
    X, ph, meta = load(system, level, emb)
    D = dmat(X, meta["metric"])
    n, _ = cochain(ph)
    idx = list(range(len(new)))
    if sample is not None and sample < len(new) - 1:
        rng = np.random.default_rng(1119)
        idx = [0] + sorted(rng.choice(np.arange(1, len(new)), size=sample, replace=False).tolist())
    bad = {p: 0 for p in PRIMES}
    birth_not_an_edge = 0
    g_at_2R = {}
    g_at_b = {}
    ne = {"F43_ne_F2": 0, "F43_ne_F3": 0}
    for k in idx:
        r = new[k]
        s, l = int(r[0]), int(r[1])
        sl = slice(s - 1, s - 1 + l)
        Ds, ns = D[sl, sl], n[sl, sl]
        b = {2: fl(r[2]), 3: fl(r[3]), 43: fl(r[4])}
        ne["F43_ne_F2"] += b[43] != b[2]
        ne["F43_ne_F3"] += b[43] != b[3]
        cache = {}
        for p in PRIMES:
            bp = b[p]
            if math.isinf(bp):
                key = ("le", tmax)
                if key not in cache:
                    cache[key] = gcd_index(Ds, ns, tmax)
                gl = cache[key]
                if gl != 0 and gl % p != 0:
                    bad[p] += 1
                continue
            if not np.any(Ds[np.triu_indices(l, 1)] == bp):
                birth_not_an_edge += 1
            for key in (("le", bp), ("lt", bp)):
                if key not in cache:
                    cache[key] = gcd_index(Ds, ns, bp, strict=(key[0] == "lt"))
            gle, glt = cache[("le", bp)], cache[("lt", bp)]
            if not (gle != 0 and gle % p != 0 and (glt == 0 or glt % p == 0)):
                bad[p] += 1
            if p == 43:
                g_at_b[f"{glt}->{gle}"] = g_at_b.get(f"{glt}->{gle}", 0) + 1
        if t2 is not None:
            g = gcd_index(Ds, ns, t2)
            g_at_2R[str(g)] = g_at_2R.get(str(g), 0) + 1
    out = {"system": system, "level": level, "embedding": emb, "tmax": tmax, "two_R": t2,
           "segments_checked": len(idx), "sampled": sample is not None, "reproduction_vs_stored": repro,
           "wrong_birth_F2": bad[2], "wrong_birth_F3": bad[3], "wrong_birth_F43": bad[43],
           "birth_not_an_edge_length": birth_not_an_edge, "segments_birth_ne": ne,
           "g_below_to_at_F43_birth": g_at_b, "g_at_2R_counts": g_at_2R}
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "tubes":
        tubes(sys.argv[2:])
    elif sys.argv[1] == "births":
        births(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else None)
