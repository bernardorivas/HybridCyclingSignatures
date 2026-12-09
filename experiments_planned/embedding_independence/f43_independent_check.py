"""Second algorithm for the integer index g of E2c segments (2026-11-19). Reads only; writes
f43_2026-11-19/f43_independent_check.json (refuses to overwrite).

For a segment and an edge length t: the graph on the segment's samples with the edges of length <= t, a
breadth-first spanning forest with integer potentials of the cochain n(i, j) = theta(i, j) - (phase(j) - phase(i)),
and g = gcd of the discrepancies P(i) + n(i, j) - P(j) over all edges. No union-find and no code shared with
f43_rips_h1.jl. Compared with g(t) read from the g_history of the f43 births files, for the full trajectory and
150 random segments (seed 20261119) per cell, at t = 2R and at the F_43 birth of the segment (and just below it).
"""
import csv
import json
import math
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "outputs", "embedding_independence_2026-11-18"))
OUT = os.path.join(ROOT, "f43_2026-11-19")


def dist_matrix(X, metric):
    if metric == "euclid":
        npos, C = X.shape[1], None
    else:
        _, a, b = metric.split(",")
        npos, C = int(a), float(b)
    D = np.sqrt(((X[:, None, :npos] - X[None, :, :npos]) ** 2).sum(-1))
    if C is not None:
        D = np.maximum(D, C * np.sqrt(((X[:, None, npos:] - X[None, :, npos:]) ** 2).sum(-1)))
    return D


def g_bfs(D, phase, start, length, t):
    idx = np.arange(start - 1, start - 1 + length)
    sub = D[np.ix_(idx, idx)]
    ph = phase[idx]
    delta = ph[None, :] - ph[:, None]
    theta = delta - np.round(delta)
    theta[theta == -0.5] = 0.5
    ncoch = np.rint(theta - delta).astype(np.int64)  # n(i, j), antisymmetric
    adj = sub <= t
    np.fill_diagonal(adj, False)
    P = np.full(length, np.iinfo(np.int64).min, dtype=np.int64)
    for s in range(length):
        if P[s] != np.iinfo(np.int64).min:
            continue
        P[s] = 0
        q = deque([s])
        while q:
            u = q.popleft()
            for v in np.nonzero(adj[u])[0]:
                if P[v] == np.iinfo(np.int64).min:
                    P[v] = P[u] + ncoch[u, v]
                    q.append(v)
    a, b = np.nonzero(np.triu(adj, 1))
    disc = P[a] + ncoch[a, b] - P[b]
    g = 0
    for x in np.unique(np.abs(disc)):
        g = math.gcd(g, int(x))
    return g


def g_from_hist(s, t):
    g = 0
    if s:
        for item in s.split(";"):
            tt, gg = item.rsplit(":", 1)
            if float(tt) <= t:
                g = int(gg)
    return g


def main():
    dst = sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, "f43_independent_check.json")
    if os.path.exists(dst):
        sys.exit(f"refusing to overwrite {dst}")
    meta = json.load(open(os.path.join(OUT, "tubes.json")))
    rng = np.random.default_rng(20261119)
    out = {"rule": __doc__, "cells": {}}
    total = mism = 0
    for t in meta["tubes"]:
        system, level, emb, two_R = t["system"], t["level"], t["embedding"], t["two_R"]
        bpath = os.path.join(OUT, "births", f"{system}__births_{emb}__{level}.csv")
        rows = list(csv.reader(open(bpath)))[1:]
        X = np.loadtxt(t["points"])
        phase = np.loadtxt(os.path.join(ROOT, system, "julia", "phase_corner.csv" if level == "corner" else "phase_interior.csv"))
        D = dist_matrix(X, t["metric"])
        pick = [0] + sorted(rng.choice(np.arange(1, len(rows)), size=150, replace=False).tolist())
        cell = {"checked": 0, "mismatches": 0, "g_values": {}}
        for k in pick:
            r = rows[k]
            start, length = int(r[0]), int(r[1])
            b43 = float(r[4].replace("Inf", "inf"))
            hist = r[7] if len(r) > 7 else ""
            radii = [two_R]
            if math.isfinite(b43) and b43 <= two_R:
                radii += [b43, np.nextafter(b43, 0.0)]
            for rad in radii:
                g1 = g_bfs(D, phase, start, length, rad)
                g2 = g_from_hist(hist, rad)
                # the births stop at g = 1, so g2 = 1 also stands for "1 from here on"; g1 must equal it exactly
                cell["checked"] += 1
                cell["g_values"][str(g1)] = cell["g_values"].get(str(g1), 0) + 1
                if g1 != g2:
                    cell["mismatches"] += 1
        total += cell["checked"]; mism += cell["mismatches"]
        out["cells"][f"{system}/{emb}/{level}"] = cell
        print(system, emb, level, cell, flush=True)
    out["total_checked"] = total
    out["total_mismatches"] = mism
    with open(dst, "w") as f:
        json.dump(out, f, indent=1)
    print("wrote", dst, total, mism)


if __name__ == "__main__":
    main()
