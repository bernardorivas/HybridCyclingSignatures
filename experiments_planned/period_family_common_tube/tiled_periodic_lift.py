#!/usr/bin/env python3
"""Repeat a closed periodic lift K times and write it as one trajectory with physical times.

Input: an npz written by ``exact_suspension_lib.write_lift`` for a closed orbit (one period). Output, in a new directory: ``<base>_positions.csv``, ``<base>_tangents.csv``, ``<base>_t_phys.csv`` (physical time of every sample; bridge and corner samples carry the impact time) and ``<base>_kind.csv`` (0 arc, 1 bridge, 2 corner). The physical time of copy k is shifted by k times the period.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lift-npz", type=Path, required=True)
    parser.add_argument("--n-periods", type=int, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base", required=True)
    args = parser.parse_args()

    with np.load(args.lift_npz, allow_pickle=False) as z:
        positions, tangents, kind, t_phys = z["positions"], z["tangents"], z["kind"], z["t_phys"]
        meta = json.loads(str(z["meta_json"]))
    if not meta.get("closed", False):
        raise ValueError("the lift is not a closed orbit")
    period = float(meta["period"])
    k = args.n_periods
    paths = {name: args.out_dir / f"{args.base}_{name}.csv" for name in ("positions", "tangents", "t_phys", "kind")}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(paths["positions"], np.tile(positions, (k, 1)), delimiter=" ", fmt="%.17g")
    np.savetxt(paths["tangents"], np.tile(tangents, (k, 1)), delimiter=" ", fmt="%.17g")
    np.savetxt(paths["t_phys"], np.concatenate([t_phys + j * period for j in range(k)]), fmt="%.17g")
    np.savetxt(paths["kind"], np.tile(kind, k), fmt="%d")
    print(f"wrote {args.out_dir}/{args.base}_*: {k} periods of {period:.9f} s, {k * len(positions)} samples", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
