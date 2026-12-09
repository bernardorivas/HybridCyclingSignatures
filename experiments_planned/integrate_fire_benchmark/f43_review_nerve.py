#!/usr/bin/env python
"""Independent review of the F_43 recomputation of E1 (2026-11-19), part 3: beta_1 of the tube over F_2, F_3, F_43.

Shares no code with independent_recomputation.py or f43_tube_betti.jl. Reads the stored box list (columns: position labels px, py, direction labels ux, uy). The nerve of the cover of Y by its boxes: two boxes meet when their position squares meet (Chebyshev distance of the position labels <= 1) and their direction cones meet away from u = 0 (equal direction cells or cells next to each other in the circular order of the eight cells). Axis-parallel squares that meet pairwise have a common point, and three of the eight arcs that meet pairwise have a common point, so the nerve is the flag complex of this graph. beta_1 = dim Z_1 - rank(d_2) over F_p, with rank(d_2) by column reduction mod p written here.

Usage: .venv/bin/python f43_review_nerve.py --boxes <E1>/signatures/tube_main/boxes.csv --out <file.json>
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import time

import numpy as np

RING = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]


def rank_mod_p(cols, p):
    pivots = {}
    rk = 0
    for col in cols:
        c = {}
        for r, v in col:
            c[r] = (c.get(r, 0) + v) % p
            if c[r] == 0:
                del c[r]
        while c:
            low = max(c)
            if low not in pivots:
                inv = pow(c[low], p - 2, p)
                pivots[low] = {k: (v * inv) % p for k, v in c.items()}
                rk += 1
                break
            b = pivots[low]
            f = c[low]
            for k, v in b.items():
                nv = (c.get(k, 0) - f * v) % p
                if nv:
                    c[k] = nv
                else:
                    c.pop(k, None)
    return rk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists")
    t0 = time.time()
    B = np.loadtxt(args.boxes, delimiter=",", dtype=int, ndmin=2)
    V = len(B)
    ring = {d: i for i, d in enumerate(RING)}
    di = np.array([ring[(int(u), int(w))] for u, w in B[:, 2:4]])
    nbr = [set() for _ in range(V)]
    edges = []
    for i in range(V):
        for j in range(i + 1, V):
            if max(abs(B[i, 0] - B[j, 0]), abs(B[i, 1] - B[j, 1])) <= 1 and (di[i] - di[j]) % 8 in (0, 1, 7):
                edges.append((i, j))
                nbr[i].add(j)
                nbr[j].add(i)
    eidx = {e: k for k, e in enumerate(edges)}
    tris = [(i, j, k) for (i, j) in edges for k in nbr[i] & nbr[j] if k > j]
    # components
    parent = list(range(V))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in edges:
        parent[find(i)] = find(j)
    ncomp = len({find(x) for x in range(V)})
    dimZ1 = len(edges) - V + ncomp
    cols = [[(eidx[(j, k)], 1), (eidx[(i, k)], -1), (eidx[(i, j)], 1)] for (i, j, k) in tris]
    res = {"n_boxes": V, "n_edges": len(edges), "n_triangles": len(tris), "n_components": ncomp, "dim_Z1": dimZ1, "fields": {}}
    for p in (2, 3, 43):
        rk = rank_mod_p(cols, p)
        res["fields"][f"F_{p}"] = {"rank_d2": rk, "beta_1": dimZ1 - rk}
        print(p, rk, dimZ1 - rk, f"{time.time() - t0:.0f} s", flush=True)
    res["seconds"] = time.time() - t0
    json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
