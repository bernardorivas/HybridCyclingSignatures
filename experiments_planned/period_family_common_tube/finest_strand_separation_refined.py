#!/usr/bin/env python3
"""Minimum separation of selected lag classes of a period-m lift at a finer sampling, without writing the lift.

The sample-based minimum distance between two strands overestimates the distance between the curves by an amount comparable to the sample spacing when the strands are closer than the spacing. This script rebuilds the corner-filled lift of one regime in memory at a small spacing and repeats the banded search of ``strand_separation.py`` for the requested lags only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import compass_model as cm
import exact_suspension_lib as lib
import exact_suspension_lifts as esl
import strand_separation as ss


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orbits-json", type=Path, default=esl.DEFAULT_ROOT / "orbits" / "orbits.json")
    parser.add_argument("--regime", required=True)
    parser.add_argument("--lags", required=True, help="comma-separated lags")
    parser.add_argument("--target-spacing", type=float, required=True)
    parser.add_argument("--band", type=float, default=0.05)
    parser.add_argument("--n-fine", type=int, default=120001)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")

    entry = json.loads(args.orbits_json.read_text())["regimes"][args.regime]
    record = entry["daughter_orbit"]
    m = record["m"]
    lags = [int(k) for k in args.lags.split(",")]
    orbit = esl.build_orbit(np.array(record["y_star"]), entry["phi"], m, args.target_spacing, args.n_fine, {})
    n_bridge = esl.bridge_sample_count(orbit, 1.0, args.target_spacing)
    lift = lib.assemble_lift(orbit, n_bridge=n_bridge, bridge_height=1.0, corner_max_chord=args.target_spacing)
    n = len(lift["positions"])
    h = lib.consecutive_bound(lift["positions"], lift["tangents"], 1.0, closed=True)["max"]
    print(f"{args.regime}: N = {n}, h(C=1) = {h:.6g}", flush=True)
    phase = ss.phase_coordinate(lift, m)
    c_values = (1.0, 0.2, 0.0)
    dist, arg = ss.lag_distances_banded(lift, phase, m, c_values, args.band, 500, lags=lags)
    result = {"regime": args.regime, "m": m, "target_spacing": args.target_spacing, "h_C1": h, "n_samples": n, "band": args.band, "lags": {}}
    for c in c_values:
        for k in lags:
            column = dist[c][:, k]
            i = int(np.argmin(column))
            result["lags"][f"C{c}_lag{k}"] = {
                **ss.quantile_row(column),
                "argmin_phase": float(phase[i]),
                "argmin_kind": lib.KIND_NAMES[int(lift["kind"][i])],
                "argmin_partner_phase": float(phase[arg[c][i, k]]),
            }
            print(f"  C = {c}, lag {k}: min = {column.min():.9f} at phase {phase[i]:.5f} ({result['lags'][f'C{c}_lag{k}']['argmin_kind']})", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x") as handle:
        json.dump(result, handle, indent=1)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
