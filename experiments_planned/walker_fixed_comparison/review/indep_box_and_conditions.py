#!/usr/bin/env python3
"""Review r2-rev, second check (reviewer's own code, functions from indep_segments.py in this folder).

(1) Per-segment comparison at the cited threshold of the fixed-space rank (my phase-map gcd) with the stored box-cover
    rank (birth <= t in the stored birth summary), on admissible segments, for every run and rule.
(2) On the worker's threshold grid (h_up + 0.005 k up to 2R), the number of segments that fail each admissibility
    condition separately: containment (max D + t/2 >= R) and the edge condition (R + t > min d*).
Writes outputs/walker_fixed_comparison_2026-11-18/review_r2-rev/indep_box_and_conditions.json (refuses to overwrite).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import indep_segments as M  # noqa: E402


def main():
    out = M.REV / "indep_box_and_conditions.json"
    if out.exists():
        raise FileExistsError(out)
    res = {}
    for name, (d, base, prefix, t_cited, box_path) in M.RUNS.items():
        mine = json.load(open(M.REV / f"indep_{name}.json"))
        X = np.hstack([np.loadtxt(d / f"{base}_positions.csv"), np.loadtxt(d / f"{base}_tangents.csv")])
        with open(d / f"{prefix}_segment_starts.csv") as fh:
            segs = [(int(r["start_index"]), int(r["segment_length"]), int(r["run_index"])) for r in csv.DictReader(fh)]
        birth = {}
        with open(box_path) as fh:
            for r in csv.DictReader(fh):
                b = [float(x) for x in r["births"].split(",") if x.strip()]
                birth[(int(r["segment_length"]), int(r["run_index"]))] = min(b) if b else np.inf
        Q = np.loadtxt(M.OUT / name / "reference/reference_points.csv")
        phase = np.loadtxt(M.OUT / name / "reference/reference_phase.csv")
        DXQ = M.dmat(X, Q)
        Dmin = DXQ.min(1)
        dst = np.array([M.dstar_row(DXQ[i], phase) for i in range(len(X))])
        Dfull = M.dmat(X, X)
        h = mine["h"]
        h_up = (np.floor(h / 0.005) + 1) * 0.005
        res[name] = {}
        for rule in ("primary", "secondary"):
            R = mine["rules"][rule]["R"]
            f = M.phase_map(DXQ, phase, R)
            segD = np.array([Dmin[s - 1:s - 1 + l].max() for s, l, _ in segs])
            segS = np.array([dst[s - 1:s - 1 + l].min() for s, l, _ in segs])
            grid = np.round(np.arange(h_up, 2 * R + 1e-12, 0.005), 6)
            cond = {}
            for t in grid:
                fail_in = segD + t / 2 >= R
                fail_edge = R + t > segS
                if fail_in.any() or fail_edge.any():
                    cond[str(t)] = {"fail_containment": int(fail_in.sum()), "fail_edge": int(fail_edge.sum()),
                                    "fail_edge_only": int((fail_edge & ~fail_in).sum())}
            first_edge_fail = next((float(t) for t in grid if cond.get(str(t), {}).get("fail_edge", 0) > 0), None)
            t = t_cited
            agree = n_adm = o1b0 = o0b1 = 0
            for (s, l, ri), dmax, smin in zip(segs, segD, segS):
                if not (dmax + t / 2 < R and R + t <= smin):
                    continue
                n_adm += 1
                g = M.segment_gcd(Dfull, f, s - 1, l, t)
                ours = g != 0 and g % 43 != 0
                box = birth[(l, ri)] <= t + 1e-12
                agree += ours == box
                o1b0 += ours and not box
                o0b1 += box and not ours
            res[name][rule] = {"R": R, "cited_t": t, "admissible": n_adm, "agree_with_box": agree, "ours1_box0": o1b0,
                               "ours0_box1": o0b1, "grid_first": float(grid[0]) if len(grid) else None,
                               "grid_last": float(grid[-1]) if len(grid) else None,
                               "first_grid_t_with_edge_failure": first_edge_fail,
                               "edge_only_failures_total_over_grid": int(sum(v["fail_edge_only"] for v in cond.values())),
                               "conditions_on_grid": cond}
            print(name, rule, {k: v for k, v in res[name][rule].items() if k != "conditions_on_grid"}, flush=True)
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
