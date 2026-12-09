#!/usr/bin/env python3
"""Step B. Dense exact-suspension unit-direction lifts of the periodic orbits of step A.

For each regime and each orbit (the stable period-m orbit and the period-1 orbit at the same slope) the arcs are integrated again with dense output from the stored post-impact states and resampled at equal d_C arclength (C = 1) so that consecutive arc samples are at most ``--target-spacing`` apart. Bridges use the bridge b(s) = ((1 - s) g + s r(g), H sin(pi s)) of ``exact_suspension_lib`` with H = 1, sampled uniformly in s with enough points for the same spacing. Two lifts are written per orbit: corner-filled (corner chord at most the target spacing) and without corner filling (interior bridge samples, the convention of ``export_exact_suspension_control.py``).

The spacing is measured with C = 1. For C <= 1 the consecutive d_C distance can only be smaller.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import compass_model as cm
import exact_suspension_lib as lib

DEFAULT_ROOT = cm.CODE_ROOT / "experiments_planned" / "outputs" / "period_family_common_tube_2026-11-17"


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=1)[:, None]


def resampled_arc(arc: dict, phi: float, t_offset: float, spacing: float, n_fine: int) -> dict:
    """Arc samples at equal d_C arclength (C = 1), exact endpoints included."""
    tau = arc["tau"]
    t_fine = np.linspace(0.0, tau, n_fine)
    x_fine = arc["sol"](t_fine).T
    x_fine[0], x_fine[-1] = arc["x_plus"], arc["x_minus"]
    v_fine = np.array([cm._vector_field(0.0, row, phi) for row in x_fine])
    u_fine = unit(v_fine)
    steps = np.maximum(np.linalg.norm(np.diff(x_fine, axis=0), axis=1), np.linalg.norm(np.diff(u_fine, axis=0), axis=1))
    if steps.max() > 0.5 * spacing:
        raise RuntimeError(f"fine grid too coarse: step {steps.max():.3e} against spacing {spacing:.3e}; raise --n-fine")
    s_fine = np.concatenate([[0.0], np.cumsum(steps)])
    n = int(np.ceil(s_fine[-1] / spacing)) + 1
    while True:
        t = np.interp(np.linspace(0.0, s_fine[-1], n), s_fine, t_fine)
        t[0], t[-1] = 0.0, tau
        x = arc["sol"](t).T
        x[0], x[-1] = arc["x_plus"], arc["x_minus"]
        v = np.array([cm._vector_field(0.0, row, phi) for row in x])
        u = unit(v)
        d = np.maximum(np.linalg.norm(np.diff(x, axis=0), axis=1), np.linalg.norm(np.diff(u, axis=0), axis=1))
        if d.max() <= spacing:
            break
        n = int(np.ceil(n * 1.03)) + 1
    return {"t": t_offset + t, "x": np.ascontiguousarray(x), "v": v, "length_dC": float(s_fine[-1])}


def build_orbit(y_start, phi: float, m: int, spacing: float, n_fine: int, meta: dict) -> lib.HybridOrbit:
    arcs_raw = cm.orbit_arcs(y_start, phi, m)
    closure = float(np.linalg.norm(arcs_raw[-1]["x_reset"] - arcs_raw[0]["x_plus"]))
    arcs, jumps, lengths = [], [], []
    t_offset = 0.0
    for j, raw in enumerate(arcs_raw):
        arc = resampled_arc(raw, phi, t_offset, spacing, n_fine)
        lengths.append(arc.pop("length_dC"))
        arcs.append(arc)
        t_offset += raw["tau"]
        rg = arcs_raw[(j + 1) % m]["x_plus"].copy()  # for the last arc: the first point, which closes the orbit
        jumps.append((raw["x_minus"].copy(), rg))
    meta = {
        **meta,
        "closure_defect": closure,
        "period": t_offset,
        "flight_times": [raw["tau"] for raw in arcs_raw],
        "arc_length_dC_C1": lengths,
        "time_source": "integrator",
        "target_spacing": spacing,
    }
    orbit = lib.HybridOrbit(arcs=arcs, jumps=jumps, closed=True, meta=meta)
    lib.check_orbit(orbit)
    return orbit


def bridge_sample_count(orbit: lib.HybridOrbit, height: float, spacing: float) -> int:
    """Smallest uniform bridge sample count (both ends included) with consecutive d_C distance (C = 1) at most ``spacing`` on every bridge."""
    n = 16
    while True:
        s = np.linspace(0.0, 1.0, n)
        worst = 0.0
        for g, rg in orbit.jumps:
            p, u = lib.bridge_points(g, rg, s, height)
            worst = max(worst, float(np.max(lib.dynamic_distance(p[:-1], u[:-1], p[1:], u[1:], 1.0))))
        if worst <= spacing:
            return n
        n = int(np.ceil(n * max(1.02, worst / spacing))) + 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orbits-json", type=Path, default=DEFAULT_ROOT / "orbits" / "orbits.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory for the lifts of this run")
    parser.add_argument("--regimes", default="period1,period2,period4")
    parser.add_argument("--target-spacing", type=float, required=True)
    parser.add_argument("--bridge-height", type=float, default=1.0)
    parser.add_argument("--n-fine", type=int, default=20001)
    parser.add_argument("--skip-nofill", action="store_true")
    parser.add_argument("--only", choices=("both", "daughter", "period1"), default="both")
    args = parser.parse_args()

    data = json.loads(args.orbits_json.read_text())
    spacing = args.target_spacing
    summary = []
    for label in [item.strip() for item in args.regimes.split(",") if item.strip()]:
        entry = data["regimes"][label]
        phi = entry["phi"]
        jobs = []
        if args.only in ("both", "period1"):
            jobs.append(("period1", entry["period1_orbit"]))
        if "daughter_orbit" in entry and args.only in ("both", "daughter"):
            jobs.append((f"period{entry['daughter_orbit']['m']}", entry["daughter_orbit"]))
        for orbit_name, record in jobs:
            m = record["m"]
            meta = {"system": "compass_gait", "regime": label, "phi_deg": entry["phi_deg"], "phi": phi, "orbit": orbit_name, "m": m, "C_values": [1.0, 0.2]}
            orbit = build_orbit(np.array(record["y_star"]), phi, m, spacing, args.n_fine, meta)
            n_bridge = bridge_sample_count(orbit, args.bridge_height, spacing)
            slope_tag = f"slope{entry['phi_deg']:.2f}".replace(".", "p")
            variants = [("corner_filled", dict(corner_max_chord=spacing))]
            if not args.skip_nofill:
                variants.append(("no_corner_filling", dict(corner_max_chord=None, bridge_ends="interior")))
            for variant, kwargs in variants:
                lift = lib.assemble_lift(orbit, n_bridge=n_bridge, bridge_height=args.bridge_height, **kwargs)
                base = f"compass_{slope_tag}_{orbit_name}_orbit_{variant}"
                paths = lib.write_lift(args.out_dir, base, lift, {**orbit.meta, "variant": variant})
                bounds = {c: lib.consecutive_bound(lift["positions"], lift["tangents"], c, closed=True, kind=lift["kind"]) for c in (1.0, 0.2)}
                row = {
                    "regime": label,
                    "orbit": orbit_name,
                    "variant": variant,
                    "base": base,
                    "n_samples": int(len(lift["positions"])),
                    "n_arc": int(np.sum(lift["kind"] == lib.ARC)),
                    "n_bridge": int(np.sum(lift["kind"] == lib.BRIDGE)),
                    "n_corner": int(np.sum(lift["kind"] == lib.CORNER)),
                    "n_bridge_per_jump": n_bridge,
                    "h_C1": bounds[1.0]["max"],
                    "h_C0p2": bounds[0.2]["max"],
                    "closure_defect": orbit.meta["closure_defect"],
                    "seam_angle_arc_to_bridge": [s["angle"] for s in lift["seam_angles"] if s["side"] == "arc_to_bridge"],
                    "seam_angle_bridge_to_arc": [s["angle"] for s in lift["seam_angles"] if s["side"] == "bridge_to_arc"],
                    "positions_csv": paths["positions"],
                }
                summary.append(row)
                print(
                    f"{base}: N = {row['n_samples']} (arc {row['n_arc']}, bridge {row['n_bridge']}, corner {row['n_corner']}), "
                    f"h(C=1) = {row['h_C1']:.6f}, h(C=0.2) = {row['h_C0p2']:.6f}, closure defect {row['closure_defect']:.3e}",
                    flush=True,
                )
    summary_path = args.out_dir / "lift_summary.json"
    if summary_path.exists():
        raise FileExistsError(f"refusing to overwrite {summary_path}")
    summary_path.write_text(json.dumps(summary, indent=1))
    print(f"wrote {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
