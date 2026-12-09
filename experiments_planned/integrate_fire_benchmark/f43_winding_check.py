#!/usr/bin/env python
"""F_43 recomputation (2026-11-19), part 4: the winding numbers behind the Cech onsets.

The exact Cech rank over a field F is nonzero at r exactly when the subgroup g Z of winding numbers of the cycles of the 1-skeleton (edges d_C <= 2 r) is not contained in char(F) Z. Q, F_2, F_3 and F_43 can therefore differ only when the first nonzero generator g is a multiple of 2, 3 or 43. This script records, for every (case, segment), the generator g at the first radius where it is nonzero and the generator at r_cap = 0.16, with a union-find that follows integrate_fire.cech_rank_onset (same edges, same order, same integer potentials) but does not stop at the onset.

Usage (from code/): .venv/bin/python experiments_planned/integrate_fire_benchmark/f43_winding_check.py --out-dir <E1 output dir> --dest <E1 output dir>/f43_2026-11-19/winding
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter

import numpy as np

import integrate_fire as ifb

R_CAP = 0.16


def generators(P, C, r_cap):
    P = np.unique(np.asarray(P, dtype=float), axis=0)
    n = len(P)
    angle = np.arctan2(P[:, 1], P[:, 0])
    D = ifb.pairwise_d_C(P, P, C)
    a, b = np.nonzero(np.triu(D <= 2.0 * r_cap, k=1))
    d = D[a, b]
    o = np.argsort(d, kind="stable")
    a, b, d = a[o], b[o], d[o]
    raw = angle[b] - angle[a]
    k = np.rint((np.angle(np.exp(1j * raw)) - raw) / (2.0 * np.pi)).astype(int)
    parent = list(range(n)); weight = [0] * n; group = [0] * n

    def find(i):
        path = []
        while parent[i] != i:
            path.append(i); i = parent[i]
        root = i; tot = 0
        for node in reversed(path):
            tot += weight[node]; weight[node] = tot; parent[node] = root
        return root
    g_first, r_first = 0, math.inf
    for i, j, dd, kk in zip(a.tolist(), b.tolist(), d.tolist(), k.tolist()):
        ri, rj = find(i), find(j)
        wi = weight[i] if parent[i] != i else 0
        wj = weight[j] if parent[j] != j else 0
        if ri != rj:
            parent[ri] = rj; weight[ri] = kk + wj - wi
            group[rj] = math.gcd(group[ri], group[rj])
        else:
            group[ri] = math.gcd(group[ri], abs(wi - wj - kk))
        if g_first == 0:
            g_now = group[find(i)]
            if g_now != 0:
                g_first, r_first = g_now, 0.5 * dd
    roots = {find(i) for i in range(n)}
    g_cap = 0
    for rt in roots:
        g_cap = math.gcd(g_cap, group[rt])
    return g_first, r_first, g_cap, len(roots)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dest", required=True)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir); dest = os.path.abspath(args.dest)
    if os.path.isdir(dest) and os.listdir(dest):
        raise SystemExit(f"{dest} exists and is not empty")
    os.makedirs(dest, exist_ok=True)
    C = json.load(open(os.path.join(out, "config.json")))["C"]
    rows = []
    cache, cloud = None, None
    for h in csv.DictReader(open(os.path.join(out, "analysis_reviewed", "hausdorff.csv"))):
        if h["case"] != cache:
            cloud = ifb.read_lift(os.path.join(out, "clouds"), h["case"]); cache = h["case"]
        s, L = int(h["start"]), int(h["length"])
        g1, r1, gc, ncomp = generators(cloud[s - 1:s - 1 + L], C, R_CAP)
        stored = float(h["cech_onset_Q"])
        rows.append(dict(case=h["case"], segment_id=h["segment_id"], g_at_onset=g1, onset=r1, stored_onset_Q=stored, onset_equal=(r1 == stored),
                         g_at_r_cap=gc, components_at_r_cap=ncomp))
    with open(os.path.join(dest, "winding_generators.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    summ = {"rows": len(rows), "onset_equal_stored_Q": sum(r["onset_equal"] for r in rows),
            "g_at_onset_counts": dict(Counter(str(r["g_at_onset"]) for r in rows)),
            "g_at_r_cap_counts": dict(Counter(str(r["g_at_r_cap"]) for r in rows)), "r_cap": R_CAP}
    json.dump(summ, open(os.path.join(dest, "winding_summary.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
