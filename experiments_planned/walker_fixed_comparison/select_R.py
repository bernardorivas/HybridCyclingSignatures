#!/usr/bin/env python3
"""Step 2: the comparison space Y_R from the reference set alone (PROTOCOL.md, Step 2 and Amendment 1).

Reads only `<run>/reference/` and `<run>/barcodes/`; reads no stored lift. Writes `<run>/Y.json` (refuses to overwrite).
Run from ``code/``: ``.venv/bin/python experiments_planned/walker_fixed_comparison/select_R.py [runs]``.
"""
from __future__ import annotations

import datetime as _dt
import json
import sys

import numpy as np

from common import OUT_ROOT, RUNS, covering_arc, dC_matrix, dstar, load_reference, phase_function, principal  # noqa: F401

R_CAP = 1.0
FIELDS = (2, 43)


def now():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def read_bars(path):
    rows = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return rows if rows.size else np.zeros((0, 2))


def beta1(bars, R):
    """beta_1 of the nerve {value < R}: bars (b, d) with b < R <= d (d = inf alive at the cap)."""
    if len(bars) == 0:
        return 0
    return int(np.sum((bars[:, 0] < R) & (R <= bars[:, 1])))


def intervals_beta_one(bars_by_field, R_P):
    upper = min(R_CAP, R_P)
    pts = {0.0, upper}
    for bars in bars_by_field.values():
        for b, d in bars:
            if 0 < b < upper:
                pts.add(float(b))
            if 0 < d < upper:
                pts.add(float(d))
    pts = sorted(pts)
    elementary = []
    for a, b in zip(pts[:-1], pts[1:]):
        if b <= a:
            continue
        mid = 0.5 * (a + b)
        vals = {p: beta1(bars_by_field[p], mid) for p in bars_by_field}
        elementary.append((a, b, vals))
    merged = []
    for a, b, vals in elementary:
        ok = all(v == 1 for v in vals.values())
        if ok and merged and merged[-1][1] == a:
            merged[-1][1] = b
        elif ok:
            merged.append([a, b])
    return merged, elementary


def summary_bars(bars, top=5):
    if len(bars) == 0:
        return []
    life = np.where(np.isinf(bars[:, 1]), R_CAP, bars[:, 1]) - bars[:, 0]
    idx = np.argsort(-life)[:top]
    return [[float(bars[i, 0]), float(bars[i, 1]) if np.isfinite(bars[i, 1]) else "inf"] for i in idx]


def checks_at(R, ref, Dqq, dstar_q, steps):
    phase = ref["phase"]
    f_q, mod_q = phase_function(Dqq, phase, R)
    n = len(phase)
    nxt = np.r_[np.arange(1, n), 0]
    incr = principal(f_q[nxt] - f_q)
    degree = float(incr.sum())
    edge_exact = R + steps <= dstar_q
    return {
        "R": R,
        "P_R_holds": bool(2 * R <= dstar_q.min()),
        "reference_edges_dC_le_R (old sufficient check)": bool(np.all(steps <= R)),
        "reference_edges_exact_condition R + d <= dstar(q_i) (Amendment 1)": bool(np.all(edge_exact)),
        "reference_edges_failing_exact_condition": int(np.sum(~edge_exact)),
        "reference_edges_lt_2R": bool(np.all(steps < 2 * R)),
        "max_reference_step": float(steps.max()),
        "degree_of_f_on_reference_loop": degree,
        "degree_rounded": int(np.round(degree)),
        "min_mean_resultant_on_reference": float(np.nanmin(mod_q)),
    }


def select(run: str) -> dict:
    out = OUT_ROOT / run / "Y.json"
    if out.exists():
        raise FileExistsError(out)
    ref = load_reference(run)
    Q, U, phase, steps = ref["Q"], ref["U"], ref["phase"], ref["steps"]
    Dqq = dC_matrix(Q, U, Q, U)
    dstar_q = np.array([dstar(Dqq[i], phase) for i in range(len(Q))])
    R_P = float(dstar_q.min() / 2)
    bars = {p: read_bars(OUT_ROOT / run / "barcodes" / f"cech_F{p}_Rcap1.csv") for p in FIELDS}
    rips = {p: read_bars(OUT_ROOT / run / "barcodes" / f"rips_F{p}_Rcap1.csv") for p in FIELDS}
    merged, elementary = intervals_beta_one(bars, R_P)
    result = {"run": run, "written": now(), "R_cap": R_CAP, "R_P": R_P, "argmin_dstar": int(dstar_q.argmin()),
              "cech_bars_longest": {str(p): summary_bars(bars[p]) for p in FIELDS},
              "cech_bar_counts": {str(p): int(len(bars[p])) for p in FIELDS},
              "rips_bars_longest_in_R_units": {str(p): summary_bars(rips[p]) for p in FIELDS},
              "intervals_beta1_eq_1_both_fields": merged}
    if not merged:
        result["status"] = "no interval with beta_1 = 1 over both fields below min(R_cap, R_P)"
    else:
        lengths = [b - a for a, b in merged]
        best = int(np.argmax(lengths))  # first maximum = smaller lower end on ties
        R_lo, R_hi = merged[best]
        R1 = 0.5 * (R_lo + R_hi)
        R2 = R_hi - (R_hi - R_lo) / 8.0
        result.update({"I": [R_lo, R_hi], "R_primary": R1, "R_secondary": R2,
                       "beta1_at_R_primary": {str(p): beta1(bars[p], R1) for p in FIELDS},
                       "beta1_at_R_secondary": {str(p): beta1(bars[p], R2) for p in FIELDS},
                       "rips_beta1_at_2R_primary": {str(p): beta1(rips[p], R1) for p in FIELDS},
                       "checks_primary": checks_at(R1, ref, Dqq, dstar_q, steps),
                       "checks_secondary": checks_at(R2, ref, Dqq, dstar_q, steps)})
        for key in ("checks_primary", "checks_secondary"):
            c = result[key]
            c["passed"] = bool(c["P_R_holds"] and c["reference_edges_exact_condition R + d <= dstar(q_i) (Amendment 1)"]
                               and c["reference_edges_lt_2R"] and c["degree_rounded"] == 1)
        result["status"] = "ok"
    np.save(OUT_ROOT / run / "reference" / "dstar_reference.npy", dstar_q)
    with open(out, "x") as fh:
        json.dump(result, fh, indent=1)
    return result


def main(argv):
    for run in (argv[1:] or RUNS):
        r = select(run)
        print(json.dumps({k: r.get(k) for k in ("run", "R_P", "I", "R_primary", "R_secondary", "status")}))
        for key in ("checks_primary", "checks_secondary"):
            if key in r:
                print(key, json.dumps(r[key]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
