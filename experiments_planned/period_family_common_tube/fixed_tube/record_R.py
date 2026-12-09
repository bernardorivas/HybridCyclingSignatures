#!/usr/bin/env python3
"""Step 2 of the fixed-tube E4 rerun: the tube radius by the preregistered rule (items 5 to 10 of PREREGISTRATION_rule.md).

Reads only the period-1 tube sample set Q, its phase and the F_2 and F_3 Rips barcodes of Q. Writes ``R_record.json`` (refuses to overwrite) with a timestamp, the b_1 = 1 runs, the chosen interval, R_mid and R_hi, and the checks of item 9.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np

GRID = 0.005


def read_bars(path: Path):
    return [(float(r["birth"]), float(r["death"])) for r in csv.DictReader(open(path))]


def b1(bars, t):
    return sum(1 for b, d in bars if b <= t < d)


def joint_runs(bars2, bars3, T):
    pts = sorted({0.0, T} | {x for bars in (bars2, bars3) for bd in bars for x in bd if 0.0 < x < T})
    runs = []
    for lo, hi in zip(pts[:-1], pts[1:]):
        mid = 0.5 * (lo + hi)
        if b1(bars2, mid) == 1 and b1(bars3, mid) == 1:
            if runs and runs[-1][1] == lo:
                runs[-1][1] = hi
            else:
                runs.append([lo, hi])
    return runs


def q_graph_checks(Q, phase, C, t):
    n = len(Q)
    dp = np.sqrt(((Q[:, None, :5] - Q[None, :, :5]) ** 2).sum(-1))
    du = np.sqrt(((Q[:, None, 5:] - Q[None, :, 5:]) ** 2).sum(-1))
    D = np.maximum(dp, C * du)
    iu = np.triu_indices(n, 1)
    keep = D[iu] <= t
    I, J, L = iu[0][keep], iu[1][keep], D[iu][keep]
    delta = phase[J] - phase[I]
    theta = delta - np.round(delta)
    nint = np.rint(theta - delta).astype(np.int64)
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
    for e in np.argsort(L, kind="stable"):
        a, b = int(I[e]), int(J[e])
        ra, rb = find(a), find(b)
        pa = 0 if ra == a else pot[a]; pb = 0 if rb == b else pot[b]
        if ra != rb:
            parent[rb] = ra; pot[rb] = pa + int(nint[e]) - pb
        else:
            s = pa + int(nint[e]) - pb
            if s:
                g = math.gcd(g, abs(s))
    return {"n_edges": int(keep.sum()), "max_abs_theta": float(np.abs(theta).max()), "cocycle_condition_holds": bool(np.abs(theta).max() < 1 / 3), "gcd_of_cycle_sums": int(g)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--Q-points", type=Path, required=True)
    ap.add_argument("--Q-phase", type=Path, required=True)
    ap.add_argument("--bars-F2", type=Path, required=True)
    ap.add_argument("--bars-F3", type=Path, required=True)
    ap.add_argument("--C", type=float, required=True)
    ap.add_argument("--T", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    bars2, bars3 = read_bars(args.bars_F2), read_bars(args.bars_F3)
    runs = joint_runs(bars2, bars3, args.T)
    rec = {"written": dt.datetime.now().astimezone().isoformat(timespec="seconds"), "C": args.C, "T_cap": args.T, "grid_step_R": GRID,
           "n_bars_F2": len(bars2), "n_bars_F3": len(bars3), "b1_one_runs_F2_and_F3": runs}
    long_bars = lambda bars: sorted(bars, key=lambda bd: -(min(bd[1], args.T) - bd[0]))[:8]
    rec["longest_bars_F2"], rec["longest_bars_F3"] = long_bars(bars2), long_bars(bars3)
    if not runs:
        rec["interval"] = None
    else:
        a, b = max(runs, key=lambda r: math.log(r[1] / r[0]) if r[0] > 0 else -math.inf)
        rec["interval"] = [a, b]
        rec["interval_capped_by_T"] = bool(b >= args.T)
        r_mid_exact = math.sqrt(a * b) / 2
        R_mid = math.floor(r_mid_exact / GRID + 1e-9) * GRID
        k_hi = math.floor(0.9 * b / 2 / GRID + 1e-9)
        R_hi = k_hi * GRID
        rec["R_mid_exact"] = r_mid_exact
        Q = np.loadtxt(args.Q_points); ph = np.loadtxt(args.Q_phase)
        rec["radii"] = {}
        for lab, R in (("R_mid", R_mid), ("R_hi", R_hi)):
            ok = a <= 2 * R < b
            entry = {"R": R, "two_R": 2 * R, "two_R_inside_interval": bool(ok), "b1_F2_at_2R": b1(bars2, 2 * R), "b1_F3_at_2R": b1(bars3, 2 * R)}
            entry.update(q_graph_checks(Q, ph, args.C, 2 * R))
            rec["radii"][lab] = entry
    args.out.write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
