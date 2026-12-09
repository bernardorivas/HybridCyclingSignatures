#!/usr/bin/env python3
"""Second implementation of the gcd of segment_gcd.jl, at the cited threshold, on random segments: a breadth-first
spanning forest of G_t(P) with potentials of the integer cochain, and the gcd of the discrepancies of all non-tree edges.
Shares no code with segment_gcd.jl. Run from ``code/``. Writes <run>/analysis/<rule>/gcd_check.json."""
from __future__ import annotations

import csv
import json
import math
import sys
from collections import deque

import numpy as np

from analyze_segments import CITED, g_at, load_lift, parse_changes
from common import OUT_ROOT, RUNS

N_SEG = 300
SEED = 7


def gcd_at(P, U, f, s, l, t):
    idx = np.arange(s - 1, s - 1 + l)
    p, u, ff = P[idx], U[idx], f[idx]
    dp = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    du = np.sqrt(((u[:, None, :] - u[None, :, :]) ** 2).sum(-1))
    D = np.maximum(dp, 0.3 * du)
    A = D <= t
    np.fill_diagonal(A, False)
    delta = ff[None, :] - ff[:, None]
    theta = delta - np.round(delta)
    theta[theta == -0.5] = 0.5
    n = np.rint(theta - delta).astype(int)
    pot = np.full(l, np.iinfo(np.int64).min, dtype=np.int64)
    g = 0
    for root in range(l):
        if pot[root] != np.iinfo(np.int64).min:
            continue
        pot[root] = 0
        dq = deque([root])
        while dq:
            a = dq.popleft()
            for b in np.nonzero(A[a])[0]:
                if pot[b] == np.iinfo(np.int64).min:
                    pot[b] = pot[a] + n[a, b]
                    dq.append(b)
    ii, jj = np.nonzero(np.triu(A, 1))
    disc = pot[ii] + n[ii, jj] - pot[jj]
    for v in np.unique(np.abs(disc)):
        g = math.gcd(g, int(v))
    return g


def main(argv):
    rng = np.random.default_rng(SEED)
    for run in (argv[1:] or RUNS):
        P, U, segs = load_lift(run)
        base = OUT_ROOT / run / "analysis"
        meta = json.load(open(base / "prepare_meta.json"))
        for rule in ("primary", "secondary"):
            if "tmax" not in meta["rules"][rule]:
                continue
            f = np.loadtxt(base / rule / "f.csv")
            rows = list(csv.DictReader(open(base / rule / "gcd.csv")))
            pick = rng.choice(len(segs), size=min(N_SEG, len(segs)), replace=False)
            t = CITED[run]
            if t > meta["rules"][rule]["tmax"]:
                out = {"run": run, "rule": rule, "t": t, "skipped": "t above tmax = 2R of segment_gcd.jl; no segment is admissible there"}
                with open(base / rule / "gcd_check.json", "w") as fh:
                    json.dump(out, fh, indent=1)
                print(json.dumps(out))
                continue
            mism = 0
            vals = {}
            for k in pick:
                s, l = segs[k][0], segs[k][1]
                g1 = g_at(parse_changes(rows[k]["changes"]), t)
                g2 = gcd_at(P, U, f, s, l, t)
                # segment_gcd.jl stops at g = 1; the forest gcd is the full gcd, equal when g1 is 1 or g1 is final
                mism += int(g1 != g2)
                vals[f"{g1},{g2}"] = vals.get(f"{g1},{g2}", 0) + 1
            out = {"run": run, "rule": rule, "t": t, "segments_checked": int(len(pick)), "mismatches": mism, "pairs_jl_py": vals}
            with open(base / rule / "gcd_check.json", "w") as fh:
                json.dump(out, fh, indent=1)
            print(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
