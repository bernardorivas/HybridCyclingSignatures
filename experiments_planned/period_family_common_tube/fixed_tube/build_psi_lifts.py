#!/usr/bin/env python3
"""Step 1 of the fixed-tube E4 rerun: exact-suspension lifts in slope-relative angles.

Coordinates. psi_i = theta_i + phi for both leg angles, velocities unchanged. In psi the guard is psi_ns + psi_s = 0 and the reset (swap of the angles, velocity map in cos(psi_s - psi_ns)) does not depend on the slope, so the exact suspension of every slope lives in one space (notes/2026-11-17/Ex3-psi-coordinates-check.md). The lift of a slope is the E4 lift translated by (phi, phi, 0, 0, 0) in position, with unchanged directions, because the bridge is affine in (g, r(g)) and the arc direction is (f(x), 0) / |f(x)|.

Construction. For each orbit the arcs are built with E4's ``build_orbit`` (``exact_suspension_lifts.py``, equal d_C arclength at C = 1, spacing ``s``), the arcs and jumps are translated to psi, and the lift is assembled with ``exact_suspension_lib.assemble_lift`` (bridge height H = 1, both bridge ends, corner filling with chord at most ``s``, bridge sample count from E4's ``bridge_sample_count``). Checks written to ``impact_checks.json``: psi_ns + psi_s at every guard state and reset state, the side condition, and the reset of every guard state under the psi-conjugated reset of each of the five slopes against the stored reset state. Where E4 stored the same lift, its positions translated by phi are compared with the new lift.

Per lift this script writes the library files, ``<base>_points.csv`` (positions and tangents, 10 columns, the input of rips_h1.jl), ``<base>_phase.csv`` (d_C arclength fraction at C = 1 along the closed loop, 0 at the first sample, the post-impact state of arc 0) and ``<base>_stride.csv`` (stride index plus the d_C arclength fraction within the stride; stride j is arc j with bridge j and its two corners).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import compass_model as cm  # noqa: E402
import exact_suspension_lib as lib  # noqa: E402
from exact_suspension_lifts import bridge_sample_count, build_orbit  # noqa: E402

E4_OUT = cm.CODE_ROOT / "experiments_planned" / "outputs" / "period_family_common_tube_2026-11-17"
SLOPE_REGIMES = ("period1", "period2", "period4", "period8", "chaos")  # 4.00, 4.75, 5.00, 5.02, 5.20 degrees


def to_psi(x: np.ndarray, phi: float) -> np.ndarray:
    y = np.array(x, dtype=np.float64, copy=True)
    y[..., 0] += phi
    y[..., 1] += phi
    return y


def from_psi(y: np.ndarray, phi: float) -> np.ndarray:
    x = np.array(y, dtype=np.float64, copy=True)
    x[..., 0] -= phi
    x[..., 1] -= phi
    return x


def reset_psi(y: np.ndarray, phi: float) -> np.ndarray:
    """Reset in psi coordinates for slope phi: S_phi o R o S_phi^{-1}."""
    return to_psi(cm._reset_map(from_psi(y, phi), phi), phi)


def psi_orbit(orbit: lib.HybridOrbit, phi: float) -> lib.HybridOrbit:
    arcs = [{"t": a["t"].copy(), "x": to_psi(a["x"], phi), "v": a["v"].copy()} for a in orbit.arcs]
    jumps = [(to_psi(g, phi), to_psi(rg, phi)) for g, rg in orbit.jumps]
    out = lib.HybridOrbit(arcs=arcs, jumps=jumps, closed=orbit.closed, meta={**orbit.meta, "coordinates": "psi = theta + phi"})
    lib.check_orbit(out)
    return out


def closed_steps(pos: np.ndarray, tan: np.ndarray, C: float) -> np.ndarray:
    q, w = np.roll(pos, -1, axis=0), np.roll(tan, -1, axis=0)
    return lib.dynamic_distance(pos, tan, q, w, C)


def phases(lift: dict, m: int) -> tuple[np.ndarray, np.ndarray]:
    pos, tan = lift["positions"], lift["tangents"]
    steps = closed_steps(pos, tan, 1.0)
    cum = np.concatenate([[0.0], np.cumsum(steps[:-1])])
    phase = cum / float(np.sum(steps))
    # stride index: arcs carry piece = arc index, bridges and corners piece = jump index (jump j follows arc j)
    piece = lift["piece"]
    stride = np.zeros(len(pos))
    for j in range(m):
        idx = np.flatnonzero(piece == j)
        lo, hi = idx.min(), idx.max()
        assert np.all(np.diff(idx) == 1), "stride samples are not contiguous"
        c = cum[lo : hi + 1] - cum[lo]
        length = c[-1] + steps[hi]
        stride[lo : hi + 1] = j + c / length
    return phase, stride


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--jobs", required=True, help="comma list of regime:orbit:spacing, orbit in {period1, daughter}")
    ap.add_argument("--n-fine", type=int, default=20001)
    ap.add_argument("--bridge-height", type=float, default=1.0)
    args = ap.parse_args()

    data = json.loads((E4_OUT / "orbits" / "orbits.json").read_text())
    phis = {r: data["regimes"][r]["phi"] for r in SLOPE_REGIMES}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    checks_path = args.out_dir / "impact_checks.json"
    checks = json.loads(checks_path.read_text()) if checks_path.exists() else {}
    summary_path = args.out_dir / "lift_summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else []

    for job in [j.strip() for j in args.jobs.split(",") if j.strip()]:
        regime, which, spacing_s = job.split(":")
        spacing = float(spacing_s)
        entry = data["regimes"][regime]
        phi = entry["phi"]
        record = entry["period1_orbit"] if which == "period1" else entry["daughter_orbit"]
        m = int(record["m"])
        name = f"period{m}"
        slope_tag = f"slope{entry['phi_deg']:.2f}".replace(".", "p")
        sp_tag = f"{spacing:g}".replace(".", "p")
        base = f"psi_compass_{slope_tag}_{name}_spacing{sp_tag}"
        if (args.out_dir / f"{base}.npz").exists():
            print(f"exists, skipped: {base}", flush=True)
            continue
        meta = {"system": "compass_gait", "regime": regime, "phi_deg": entry["phi_deg"], "phi": phi, "orbit": name, "m": m, "C_values": [1.0, 0.2]}
        orbit_theta = build_orbit(np.array(record["y_star"]), phi, m, spacing, args.n_fine, meta)
        orbit = psi_orbit(orbit_theta, phi)
        n_bridge = bridge_sample_count(orbit, args.bridge_height, spacing)
        lift = lib.assemble_lift(orbit, n_bridge=n_bridge, bridge_height=args.bridge_height, corner_max_chord=spacing)

        # impact checks
        rows = []
        for j, (g, rg) in enumerate(orbit.jumps):
            resets = {r: float(np.max(np.abs(reset_psi(g, phis[r]) - rg))) for r in SLOPE_REGIMES}
            rows.append({
                "jump": j,
                "guard_psi_sum": float(g[0] + g[1]),
                "reset_psi_sum": float(rg[0] + rg[1]),
                "guard_side_psi_ns_minus_psi_s": float(g[0] - g[1]),
                "reset_side_psi_ns_minus_psi_s": float(rg[0] - rg[1]),
                "max_abs_reset_difference_by_slope": resets,
            })
        spread = max(max(r["max_abs_reset_difference_by_slope"].values()) - min(r["max_abs_reset_difference_by_slope"].values()) for r in rows)
        checks[base] = {
            "jumps": rows,
            "max_abs_guard_psi_sum": max(abs(r["guard_psi_sum"]) for r in rows),
            "max_abs_reset_psi_sum": max(abs(r["reset_psi_sum"]) for r in rows),
            "min_guard_side": min(r["guard_side_psi_ns_minus_psi_s"] for r in rows),
            "max_reset_side": max(r["reset_side_psi_ns_minus_psi_s"] for r in rows),
            "max_abs_reset_difference_any_slope": max(max(r["max_abs_reset_difference_by_slope"].values()) for r in rows),
            "spread_of_reset_difference_across_slopes": spread,
            "closure_defect": orbit.meta["closure_defect"],
        }

        # comparison with the stored E4 lift, if any
        e4_dirs = {0.005: ["lifts_spacing0p005", "lifts_spacing0p005_period8"], 0.01: ["lifts_spacing0p01_period8"], 0.001: ["lifts_spacing0p001"], 0.02: ["lifts_spacing0p02"]}
        e4_cmp = None
        for d in e4_dirs.get(spacing, []):
            f = E4_OUT / d / f"compass_{slope_tag}_{name}_orbit_corner_filled.npz"
            if f.exists():
                with np.load(f) as z:
                    p4, t4 = z["positions"], z["tangents"]
                if p4.shape == lift["positions"].shape:
                    shifted = p4.copy()
                    shifted[:, :2] += phi
                    e4_cmp = {"file": str(f), "max_abs_position_difference": float(np.max(np.abs(shifted - lift["positions"]))), "max_abs_tangent_difference": float(np.max(np.abs(t4 - lift["tangents"])))}
                else:
                    e4_cmp = {"file": str(f), "shape_mismatch": [list(p4.shape), list(lift["positions"].shape)]}
                break

        phase, stride = phases(lift, m)
        paths = lib.write_lift(args.out_dir, base, lift, {**orbit.meta, "variant": "corner_filled", "coordinates": "psi"})
        pts = np.hstack([lift["positions"], lift["tangents"]])
        with open(args.out_dir / f"{base}_points.csv", "x") as fh:
            np.savetxt(fh, pts, delimiter=" ", fmt="%.17g")
        with open(args.out_dir / f"{base}_phase.csv", "x") as fh:
            np.savetxt(fh, phase, fmt="%.17g")
        with open(args.out_dir / f"{base}_stride.csv", "x") as fh:
            np.savetxt(fh, stride, fmt="%.17g")
        bounds = {c: lib.consecutive_bound(lift["positions"], lift["tangents"], c, closed=True, kind=lift["kind"]) for c in (1.0, 0.2)}
        row = {
            "base": base, "regime": regime, "phi_deg": entry["phi_deg"], "phi": phi, "orbit": name, "m": m, "spacing": spacing,
            "n_samples": int(len(lift["positions"])), "n_bridge_per_jump": int(n_bridge),
            "n_arc": int(np.sum(lift["kind"] == lib.ARC)), "n_bridge": int(np.sum(lift["kind"] == lib.BRIDGE)), "n_corner": int(np.sum(lift["kind"] == lib.CORNER)),
            "h_C1": bounds[1.0]["max"], "h_C0p2": bounds[0.2]["max"],
            "loop_length_dC_C1": float(np.sum(closed_steps(lift["positions"], lift["tangents"], 1.0))),
            "e4_comparison": e4_cmp, "npz": paths["npz"],
        }
        summary.append(row)
        print(json.dumps({k: row[k] for k in ("base", "n_samples", "h_C1", "loop_length_dC_C1")}), "e4:", e4_cmp, "impacts:", {k: v for k, v in checks[base].items() if k != "jumps"}, flush=True)
        checks_path.write_text(json.dumps(checks, indent=1))
        summary_path.write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
