#!/usr/bin/env python3
"""Independent review (2026-11-19): do the two rules give the same rank on segments admissible under both?
From the worker's per_sample.npz, Y.json, summary.json and gcd.csv of every E5 run, at every threshold of both grids.
The rank-one indicator over F_p is monotone in t (g only moves to divisors of itself), so each segment has a first
threshold tau_p from which it has rank one. Usage (from code/): python e5_review_rules_agree.py
Writes REV/rules_agree.json (refuses to overwrite).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FX = HERE.parent / "outputs" / "walker_fixed_comparison_E5_2026-11-19"
REV = FX / "review_2026-11-19"
RUNS = [f"{l}_{e}_seed{k}" for l in ("gpu", "cpu") for e in ("rimless", "phi007") for k in range(1, 6)]


def first_rank_one(changes, p):
    if not changes:
        return np.inf
    for item in changes.split(";"):
        t, g = item.split(":")
        g = int(g)
        if g != 0 and g % p != 0:
            return float(t)
    return np.inf


def main():
    out = REV / "rules_agree.json"
    if out.exists():
        raise FileExistsError(out)
    res = {}
    for run in RUNS:
        d = FX / "runs" / run / "analysis"
        ps = np.load(d / "per_sample.npz")
        S = json.load(open(d / "summary.json"))
        segs = [tuple(map(int, line.split(","))) for line in open(d / "segments.csv")][1:]
        info = {}
        for rule in ("primary", "secondary"):
            R = S["rules"][rule]["R"]
            rows = list(csv.DictReader(open(d / rule / "gcd.csv")))[1:]
            tin = np.array([2 * (R - ps["Dmin"][s - 1:s - 1 + l].max()) for s, l in segs])
            ted = np.array([ps["dstar"][s - 1:s - 1 + l].min() - R for s, l in segs])
            tau = {p: np.array([first_rank_one(r["changes"], p) for r in rows]) for p in (43, 2)}
            info[rule] = (tin, ted, tau, set(float(x) for x in S["rules"][rule]["per_t"]), 2 * R)
        common = sorted(info["primary"][3] & info["secondary"][3])
        cells = dis = {43: 0, 2: 0}
        cells, dis = {43: 0, 2: 0}, {43: 0, 2: 0}
        for t in common:
            a1 = (t < info["primary"][0]) & (t <= info["primary"][1]) & (t <= info["primary"][4])
            a2 = (t < info["secondary"][0]) & (t <= info["secondary"][1]) & (t <= info["secondary"][4])
            both = a1 & a2
            for p in (43, 2):
                r1 = t >= info["primary"][2][p]
                r2 = t >= info["secondary"][2][p]
                cells[p] += int(both.sum())
                dis[p] += int((both & (r1 != r2)).sum())
        res[run] = {"common_thresholds": len(common), "t_range": [common[0], common[-1]] if common else None,
                    "cells_admissible_under_both": cells[43], "disagreements_F43": dis[43], "disagreements_F2": dis[2]}
        print(run, json.dumps(res[run]), flush=True)
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
