#!/usr/bin/env python3
"""Step A. Stable period-2^k orbits and the period-1 orbit of the compass gait at each slope of the period family.

For every regime of ``period_doubling/compass.py`` this script computes
(i) for the periodic regimes, the stable period-m orbit, refined by Newton on the m-th iterate of the Poincare map of the post-impact section;
(ii) the period-1 orbit at the same slope, by continuation in the slope from 4.00 degrees with Newton at every step, with the eigenvalues of the Jacobian of the Poincare map.

Outputs (new files only, in --out-dir): ``orbit_table.csv``, ``period1_continuation.csv``, ``orbits.json`` (section points, post-impact and pre-impact states, flight times) and ``orbits.npz``.
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

import compass_model as cm

STORED_PERIODS = {"period1": 0.748241, "period2": 1.502140, "period4": 3.001914, "period8": 6.004312}
DEFAULT_OUT = cm.CODE_ROOT / "experiments_planned" / "outputs" / "period_family_common_tube_2026-11-17" / "orbits"


def settle(regime, n_strides: int):
    """Iterate the Poincare map from the regime's stored initial condition."""
    phi = regime.phi
    x = np.array(regime.ic, dtype=np.float64)
    # The stored initial condition is a post-impact state; project it to the section coordinates.
    y = cm.state_to_section(x)
    for _ in range(n_strides):
        y, _ = cm.poincare_map(y, phi)
    return y


def describe_orbit(y_star, phi: float, m: int) -> dict:
    """Closure errors, flight times and states of the period-m orbit through y_star."""
    arcs = cm.orbit_arcs(y_star, phi, m)
    x0 = arcs[0]["x_plus"]
    closure_state = float(np.linalg.norm(arcs[-1]["x_reset"] - x0))
    closure_section = float(np.linalg.norm(cm.state_to_section(arcs[-1]["x_reset"]) - np.asarray(y_star)))
    guard_residual = max(abs(a["x_minus"][0] + a["x_minus"][1] + 2.0 * phi) for a in arcs)
    return {
        "m": m,
        "phi": phi,
        "y_star": np.asarray(y_star).tolist(),
        "x_plus": [a["x_plus"].tolist() for a in arcs],
        "x_minus": [a["x_minus"].tolist() for a in arcs],
        "tau": [a["tau"] for a in arcs],
        "period": float(sum(a["tau"] for a in arcs)),
        "closure_error_state": closure_state,
        "closure_error_section": closure_section,
        "guard_residual_max": float(guard_residual),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--settle-strides", type=int, default=400)
    parser.add_argument("--continuation-step-deg", type=float, default=0.02)
    args = parser.parse_args()

    out_dir = args.out_dir
    targets = [out_dir / name for name in ("orbit_table.csv", "period1_continuation.csv", "orbits.json", "orbits.npz")]
    for path in targets:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")
    out_dir.mkdir(parents=True, exist_ok=True)

    regimes = cm.COMPASS_REGIMES
    results: dict = {"tolerances": {"rtol": cm.RTOL, "atol": cm.ATOL, "max_step": cm.MAX_STEP, "method": cm.METHOD}, "regimes": {}}

    # (ii) Period-1 branch by continuation in the slope, starting at 4.00 degrees.
    t0 = time.time()
    start = regimes["period1"]
    y = settle(start, args.settle_strides)
    y, res, its, _ = cm.newton_periodic(y, start.phi, 1)
    print(f"period-1 orbit at 4.00 deg: residual {res:.3e} after {its} Newton steps", flush=True)
    target_degs = sorted({r.phi_deg for r in regimes.values()})
    step = args.continuation_step_deg
    grid = list(np.round(np.arange(4.00, max(target_degs) + 0.5 * step, step), 10))
    for deg in target_degs:
        if not any(abs(deg - g) < 1e-9 for g in grid):
            grid.append(deg)
    grid = sorted(grid)
    continuation = []
    branch = {}
    for deg in grid:
        phi = float(np.radians(deg))
        y, res, its, _ = cm.newton_periodic(y, phi, 1)
        jac = cm.jacobian_fd(y, phi, 1)
        eig = np.linalg.eigvals(jac)
        order = np.argsort(-np.abs(eig))
        eig = eig[order]
        _, tau = cm.poincare_map(y, phi)
        continuation.append((deg, phi, y.copy(), res, its, tau, eig))
        branch[round(float(deg), 6)] = (y.copy(), res, eig, tau)
        print(f"  slope {deg:.2f} deg: residual {res:.2e}, T = {tau:.9f}, multipliers = {np.array2string(eig, precision=6)}", flush=True)
    print(f"continuation done in {time.time() - t0:.1f} s", flush=True)

    with open(out_dir / "period1_continuation.csv", "x", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["phi_deg", "phi_rad", "y_theta_ns", "y_dtheta_ns", "y_dtheta_s", "newton_residual", "newton_steps", "period", "mult1_re", "mult1_im", "mult2_re", "mult2_im", "mult3_re", "mult3_im"])
        for deg, phi, y_c, res, its, tau, eig in continuation:
            row = [f"{deg:.6f}", repr(phi), *(repr(float(v)) for v in y_c), f"{res:.6e}", its, repr(float(tau))]
            for lam in eig:
                row += [repr(float(np.real(lam))), repr(float(np.imag(lam)))]
            writer.writerow(row)

    # (i) Stable period-m orbits and the period-1 orbit at each regime slope.
    table_rows = []
    arrays = {}
    for label, regime in regimes.items():
        phi = regime.phi
        entry: dict = {"phi_deg": regime.phi_deg, "phi": phi, "expected_period": regime.expected_period}
        y1, res1, eig1, tau1 = branch[round(float(regime.phi_deg), 6)]
        g1 = describe_orbit(y1, phi, 1)
        g1["multipliers"] = [[float(np.real(l)), float(np.imag(l))] for l in eig1]
        g1["newton_residual"] = res1
        entry["period1_orbit"] = g1
        arrays[f"{label}_period1_x_plus"] = np.array(g1["x_plus"])
        arrays[f"{label}_period1_x_minus"] = np.array(g1["x_minus"])
        arrays[f"{label}_period1_tau"] = np.array(g1["tau"])
        row = {
            "regime": label,
            "phi_deg": regime.phi_deg,
            "orbit": "period1",
            "m": 1,
            "period": g1["period"],
            "stored_period": STORED_PERIODS.get(label) if regime.expected_period == 1 else None,
            "closure_error_state": g1["closure_error_state"],
            "closure_error_section": g1["closure_error_section"],
            "guard_residual_max": g1["guard_residual_max"],
            "multipliers": " ".join(f"{np.real(l):.8f}{np.imag(l):+.8f}j" for l in eig1),
        }
        table_rows.append(row)

        m = regime.expected_period
        if m is not None and m > 1:
            t1 = time.time()
            y = settle(regime, args.settle_strides)
            y, res, its, history = cm.newton_periodic(y, phi, m)
            d = describe_orbit(y, phi, m)
            jac = cm.jacobian_fd(y, phi, m)
            eig = np.linalg.eigvals(jac)
            eig = eig[np.argsort(-np.abs(eig))]
            d["multipliers"] = [[float(np.real(l)), float(np.imag(l))] for l in eig]
            d["newton_residual"] = res
            d["newton_history"] = history
            # Minimal period check: distances between the section points of the orbit.
            pts = np.array([cm.state_to_section(x) for x in d["x_plus"]])
            gaps = [float(np.linalg.norm(pts[i] - pts[j])) for i in range(m) for j in range(i + 1, m)]
            d["min_section_point_distance"] = min(gaps)
            d["distance_to_period1_section_point"] = [float(np.linalg.norm(p - y1)) for p in pts]
            entry["daughter_orbit"] = d
            arrays[f"{label}_daughter_x_plus"] = np.array(d["x_plus"])
            arrays[f"{label}_daughter_x_minus"] = np.array(d["x_minus"])
            arrays[f"{label}_daughter_tau"] = np.array(d["tau"])
            table_rows.append(
                {
                    "regime": label,
                    "phi_deg": regime.phi_deg,
                    "orbit": f"period{m}",
                    "m": m,
                    "period": d["period"],
                    "stored_period": STORED_PERIODS.get(label),
                    "closure_error_state": d["closure_error_state"],
                    "closure_error_section": d["closure_error_section"],
                    "guard_residual_max": d["guard_residual_max"],
                    "multipliers": " ".join(f"{np.real(l):.8f}{np.imag(l):+.8f}j" for l in eig),
                }
            )
            print(
                f"{label}: period-{m} orbit, T = {d['period']:.9f} (stored {STORED_PERIODS.get(label)}), closure {d['closure_error_state']:.3e}, "
                f"Newton residual {res:.3e} in {its} steps, min section-point distance {d['min_section_point_distance']:.6e}, "
                f"multipliers {np.array2string(eig, precision=6)} ({time.time() - t1:.1f} s)",
                flush=True,
            )
        print(
            f"{label}: period-1 orbit at {regime.phi_deg} deg, T = {g1['period']:.9f}, closure {g1['closure_error_state']:.3e}, multipliers {np.array2string(eig1, precision=6)}",
            flush=True,
        )
        results["regimes"][label] = entry

    with open(out_dir / "orbit_table.csv", "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        for row in table_rows:
            writer.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in row.items()})
    with open(out_dir / "orbits.json", "x") as handle:
        json.dump(results, handle, indent=1)
    with open(out_dir / "orbits.npz", "xb") as handle:
        np.savez(handle, **arrays)
    print(f"wrote {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
