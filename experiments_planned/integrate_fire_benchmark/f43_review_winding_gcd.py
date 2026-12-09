#!/usr/bin/env python
"""Independent review of the F_43 recomputation of E1 (2026-11-19), part 4: the winding generator g.

Uses the review functions of f43_review_cech.py (BFS spanning forest, real-valued angle potentials), not f43_winding_check.py. For every (case, segment): g at the own Q onset (gcd of the winding numbers of the fundamental cycles of the graph with d_C <= 2 onset) and g at r_cap = 0.16. Since g at a larger radius divides g at a smaller one, g in {0, 1} at both radii gives g in {0, 1} at every radius up to 0.16.

Usage (from code/): .venv/bin/python experiments_planned/integrate_fire_benchmark/f43_review_winding_gcd.py --e1-out <E1 output dir> --dest <new dir>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter
from functools import reduce

import numpy as np

import f43_review_cech as R


def g_at(X, U, C, r):
    D = R.dC(X, U, C)
    iu, ju = np.triu_indices(len(X), k=1)
    d = D[iu, ju]
    sel = d <= 2.0 * r
    wi, _ = R.windings(len(X), iu[sel], ju[sel], np.arctan2(X[:, 1], X[:, 0]))
    return int(reduce(math.gcd, np.abs(wi).tolist(), 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-out", required=True)
    ap.add_argument("--dest", required=True)
    a = ap.parse_args()
    e1, dest = os.path.abspath(a.e1_out), os.path.abspath(a.dest)
    if os.path.isdir(dest) and os.listdir(dest):
        raise SystemExit(f"{dest} exists and is not empty")
    os.makedirs(dest, exist_ok=True)
    C = json.load(open(os.path.join(e1, "config.json")))["C"]
    own = {(r["case"], r["segment_id"]): r for r in csv.DictReader(open(os.path.join(e1, "f43_2026-11-19", "review", "cech", "review_cech_onsets.csv")))}
    rows, cache = [], (None, None)
    for s in csv.DictReader(open(os.path.join(e1, "segments.csv"))):
        if cache[0] != s["case"]:
            X, U, _ = R.load(os.path.join(e1, "clouds"), s["case"])
            cache = (s["case"], (X, U))
        X, U = cache[1]
        b, L = int(s["start"]) - 1, int(s["length"])
        on = float(own[(s["case"], s["segment_id"])]["onset_Q"])
        g_on = g_at(X[b:b + L], U[b:b + L], C, on) if math.isfinite(on) else 0
        g_cap = g_at(X[b:b + L], U[b:b + L], C, R.R_CAP)
        rows.append(dict(case=s["case"], segment_id=s["segment_id"], onset_Q=on, g_at_onset=g_on, g_at_r_cap=g_cap))
    with open(os.path.join(dest, "review_winding_gcd.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = {"rows": len(rows), "g_at_onset": dict(Counter(str(r["g_at_onset"]) for r in rows)), "g_at_r_cap": dict(Counter(str(r["g_at_r_cap"]) for r in rows))}
    json.dump(summ, open(os.path.join(dest, "review_winding_gcd.json"), "w"), indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
