#!/usr/bin/env python3
"""Step C, part 2. Curve-resolution bound h of the stored compass archives lifted to the exact suspension.

h is the maximum d_C distance between consecutive samples of the lifted trajectory (open trajectory, all strides of the archive). Two lifts are measured per archive.

Without corner filling: ``build_analytic_lift`` of ``export_exact_suspension_control.py`` (interior bridge samples s = k / (n + 1), stored unit tangents), with n = 8 for ``period_doubling/data`` (dt = 0.02) and n = 26 for ``period_doubling/data_fine`` (dt = 0.005, the uniform bridge count stated in ``period_doubling/README.md``).

With corner filling: ``exact_suspension_lib.assemble_lift`` with n + 2 bridge samples (the same interior parameters plus both ends) and corner chord at most ``--corner-max-chord``.

Stride 2 keeps every second row, as ``run_signatures.jl --stride 2`` does.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

import compass_model as cm
import exact_suspension_lib as lib
from export_exact_suspension_control import build_analytic_lift, load_hybrid_npz

DEFAULT_OUT = cm.CODE_ROOT / "experiments_planned" / "outputs" / "period_family_common_tube_2026-11-17" / "archive_resolution_bounds"
DATASETS = (
    ("data", cm.CODE_ROOT / "period_doubling" / "data" / "compass_gait", 8),
    ("data_fine", cm.CODE_ROOT / "period_doubling" / "data_fine" / "compass_gait", 26),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--regimes", default="period1,period2,period4,period8,chaos")
    parser.add_argument("--corner-max-chord", type=float, default=0.05)
    parser.add_argument("--bridge-height", type=float, default=1.0)
    args = parser.parse_args()
    out_path = args.out_dir / "archive_resolution_bounds.csv"
    if out_path.exists():
        raise FileExistsError(f"refusing to overwrite {out_path}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for dataset, folder, n_bridge in DATASETS:
        for label in [item.strip() for item in args.regimes.split(",") if item.strip()]:
            path = folder / f"compass_{label}.npz"
            ts = load_hybrid_npz(path)
            phi = float(ts.meta["phi"])
            dt = float(ts.meta["dt"])
            lifts = {}
            positions, tangents, kinds = build_analytic_lift(ts, n_bridge, args.bridge_height)
            lifts["no"] = (positions, tangents, kinds)
            orbit = lib.orbit_from_npz(path, lambda x: cm._vector_field(0.0, x, phi))
            filled = lib.assemble_lift(orbit, n_bridge=n_bridge + 2, bridge_height=args.bridge_height, corner_max_chord=args.corner_max_chord)
            lifts["yes"] = (filled["positions"], filled["tangents"], filled["kind"])
            for fill, (P, U, K) in lifts.items():
                for stride in (1, 2):
                    Ps, Us, Ks = P[::stride], U[::stride], K[::stride]
                    for c in (1.0, 0.2):
                        bound = lib.consecutive_bound(Ps, Us, c, closed=False, kind=Ks)
                        rows.append(
                            {
                                "dataset": dataset,
                                "dt": dt,
                                "regime": label,
                                "n_bridge_interior": n_bridge,
                                "corner_filling": fill,
                                "corner_max_chord": args.corner_max_chord if fill == "yes" else "",
                                "stride": stride,
                                "C": c,
                                "h": repr(bound["max"]),
                                "pair_kinds": "->".join(lib.KIND_NAMES[k] for k in bound["kinds"]),
                                "position_part": repr(bound["position_part"]),
                                "direction_part": repr(bound["direction_part"]),
                                "n_samples": len(Ps),
                            }
                        )
                        print(f"{dataset} {label} fill={fill} stride={stride} C={c}: h = {bound['max']:.6f} ({rows[-1]['pair_kinds']})", flush=True)
    with open(out_path, "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
