#!/usr/bin/env python3
"""Independent review (2026-11-19), step 2: the interval I, R by the primary and secondary rule, beta_1(Y_R) over
F_2 and F_43 and the checks of PROTOCOL.md (P(R), the exact reference-edge condition of Amendment 1, reference edges
below 2R, degree 1 of the phase map on the closed reference polyline), from the reviewer's own reference set and
barcodes (e5_review_reference.py, e5_review_cech.jl). Written from scratch, no protocol script imported.

Usage (from code/): python e5_review_rule.py <run> [<run> ...]
Writes REV/<run>/my_rule.json (refuses to overwrite).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FX = HERE.parent / "outputs" / "walker_fixed_comparison_E5_2026-11-19"
REV = FX / "review_2026-11-19"
C = 0.3
RCAP = 1.0


def bars(path):
    a = np.genfromtxt(path, delimiter=",", skip_header=1)
    return a.reshape(-1, 2)


def beta1(B, R):
    return int(np.sum((B[:, 0] < R) & (R <= B[:, 1])))


def interval(Bs, upper):
    pts = sorted({0.0, upper} | {float(x) for B in Bs for x in B.ravel() if 0 < x < upper})
    runs = []
    for a, b in zip(pts[:-1], pts[1:]):
        good = all(beta1(B, b) == 1 for B in Bs)   # beta_1 is constant on (a, b]
        if good and runs and runs[-1][1] == a:
            runs[-1][1] = b
        elif good:
            runs.append([a, b])
    if not runs:
        return None, runs
    best = max(runs, key=lambda r: (r[1] - r[0], -r[0]))
    return best, runs


def pair_dC(P, U, Q, W):
    a = np.sqrt(((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1))
    b = np.sqrt(((U[:, None, :] - W[None, :, :]) ** 2).sum(-1))
    return np.maximum(a, C * b)


def fmap(D, phase, R):
    w = np.clip(R - D, 0, None)
    z = w @ np.exp(2j * np.pi * phase)
    return np.angle(z) / (2 * np.pi) % 1.0, w.sum(1)


def princ(x):
    y = x - np.floor(x + 0.5)          # in [-1/2, 1/2)
    return np.where(y == -0.5, 0.5, y)  # (-1/2, 1/2]


def main(argv):
    for run in argv[1:]:
        d = REV / run
        out = d / "my_rule.json"
        if out.exists():
            raise FileExistsError(out)
        ref = np.load(d / "my_reference.npz")
        mr = json.load(open(d / "my_reference.json"))
        Q, W, phase, steps, dst = ref["Q"], ref["W"], ref["phase"], ref["steps"], ref["dstar"]
        R_P = float(dst.min() / 2)
        upper = min(RCAP, R_P)
        B = {p: bars(d / f"my_cech_F{p}.csv") for p in (2, 43)}
        I, runs = interval([B[2], B[43]], upper)
        res = {"run": run, "R_P": R_P, "upper": upper, "intervals_beta1_eq_1": runs, "I": I,
               "bars_longest": {str(p): sorted(B[p].tolist(), key=lambda b: -(min(b[1], upper) - b[0]))[:4] for p in B},
               "n_bars": {str(p): int(len(B[p])) for p in B}}
        if I is not None:
            R1 = 0.5 * (I[0] + I[1])
            R2 = I[1] - (I[1] - I[0]) / 8
            D = pair_dC(Q, W, Q, W)
            n = len(Q)
            for name, R in (("primary", R1), ("secondary", R2)):
                f, wsum = fmap(D, phase, R)
                deg = float(princ(f[(np.arange(n) + 1) % n] - f).sum())
                res[name] = {"R": R, "beta1_F2": beta1(B[2], R), "beta1_F43": beta1(B[43], R),
                             "P_R": bool(2 * R <= dst.min()),
                             "edge_condition_failures": int(np.sum(R + steps > dst)),
                             "edges_below_2R": bool(np.all(steps < 2 * R)), "degree": deg}
        Yw = json.load(open(FX / "runs" / run / "Y.json"))
        res["worker"] = {"R_P": Yw["R_P"], "I": Yw.get("I"), "R_primary": Yw.get("R_primary"),
                         "R_secondary": Yw.get("R_secondary")}
        if I is not None and Yw.get("I"):
            res["abs_diff"] = {"R_P": abs(R_P - Yw["R_P"]), "R_lo": abs(I[0] - Yw["I"][0]), "R_hi": abs(I[1] - Yw["I"][1]),
                               "R_primary": abs(res["primary"]["R"] - Yw["R_primary"]),
                               "R_secondary": abs(res["secondary"]["R"] - Yw["R_secondary"])}
        # worker bars, for the comparison of the barcodes below the upper end
        WB = {p: bars(FX / "runs" / run / "barcodes" / f"cech_F{p}_Rcap1.csv") for p in (2, 43)}
        cmpb = {}
        for p in (2, 43):
            mine = np.array(sorted([(b, min(e, upper)) for b, e in B[p] if b < upper]))
            theirs = np.array(sorted([(b, min(e, upper)) for b, e in WB[p] if b < upper]))
            same_n = len(mine) == len(theirs)
            cmpb[str(p)] = {"n_mine": int(len(mine)), "n_worker": int(len(theirs)),
                            "max_abs_diff": float(np.abs(mine - theirs).max()) if same_n and len(mine) else None}
        res["barcode_comparison_below_upper"] = cmpb
        res["reference_comparison"] = mr["comparison_with_worker"]
        with open(out, "x") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
