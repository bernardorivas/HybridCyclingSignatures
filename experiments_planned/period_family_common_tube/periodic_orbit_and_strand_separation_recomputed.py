#!/usr/bin/env python3
"""Independent recomputation of the periodic orbits, of the strand separations and of the directed distances of the period family.

This script shares no code with the other scripts of this folder and does not import ``exact_suspension_lib``. It imports only the model functions ``_vector_field`` and ``_reset_map`` and the regime table of ``period_doubling/compass.py``.

Differences from ``compass_model.py`` and ``strand_separation.py``, chosen so that the two computations are independent:

- Integration with DOP853 at rtol 1e-12, atol 1e-14, without a step bound. The impact time is a Brent root of the guard on the dense interpolant, followed by a second integration that ends at that time, so the pre-impact state is an integrator endpoint and not an interpolated value.
- Periodic points by ``scipy.optimize.root`` (hybrid Powell) on P^m(y) - y, not by the Newton iteration of ``compass_model.py``.
- Arcs sampled uniformly in time, bridges uniformly in s, corners by great-circle interpolation written here.
- Strand separation. Stride j is arc j with its bridge and its two corners. The stride parameter of a sample is 0.8 t / tau_j on the arc and 0.8 + 0.2 s on the bridge. Two samples on strides i < j are compared when their stride parameters differ by at most 0.25, and the pair is filed under j - i. The pair of strides {i, j} has the lags j - i and m - (j - i), which have the same parity and the same 2-adic valuation for m a power of 2. A pair that straddles the end of one stride and the start of another (stride parameters near 1 and near 0) is not compared, so a minimum attained between the start of an arc and the last corner of another stride is found only through the first arc sample, which has the same position. The minimum is then refined by a continuous minimization over the two arc times when both points lie on arcs.

Outputs: one JSON file with the periods, closure errors, multipliers, separations by lag, and directed distances.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, minimize, root
from scipy.spatial.distance import cdist

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "period_doubling"))
from compass import COMPASS_REGIMES, _reset_map, _vector_field  # noqa: E402

RTOL, ATOL = 1e-12, 1e-14
BRIDGE_HEIGHT = 1.0


def swing_arc(x_plus, phi, dense=False):
    """Flow from a post-impact state to the guard theta_ns + theta_s + 2 phi = 0 (downward crossing with theta_ns - theta_s > 0.01)."""
    f = lambda t, s: _vector_field(t, s, phi)
    sol = solve_ivp(f, [0.0, 2.0], x_plus, method="DOP853", rtol=RTOL, atol=ATOL, dense_output=True)
    grid = np.linspace(0.0, 2.0, 4001)
    states = sol.sol(grid)
    g = states[0] + states[1] + 2.0 * phi
    active = states[0] - states[1] > 0.01
    idx = np.flatnonzero(active[:-1] & active[1:] & (g[:-1] > 0.0) & (g[1:] <= 0.0))
    if len(idx) == 0:
        raise RuntimeError("no guard crossing")
    k = int(idx[0])
    guard = lambda t: float(sol.sol(t)[0] + sol.sol(t)[1] + 2.0 * phi)
    tau = brentq(guard, grid[k], grid[k + 1], xtol=1e-15, rtol=8.9e-16)
    # Second integration ending at tau; one secant correction of tau on the endpoint value of the guard.
    for _ in range(3):
        end = solve_ivp(f, [0.0, tau], x_plus, method="DOP853", rtol=RTOL, atol=ATOL, dense_output=dense)
        x_minus = end.y[:, -1]
        residual = x_minus[0] + x_minus[1] + 2.0 * phi
        rate = x_minus[2] + x_minus[3]
        if abs(residual) < 5e-16:
            break
        tau -= residual / rate
    return tau, x_minus, (end.sol if dense else None)


def to_state(y, phi):
    return np.array([y[0], -2.0 * phi - y[0], y[1], y[2]])


def to_section(x):
    return np.array([x[0], x[2], x[3]])


def return_map(y, phi, m=1):
    total = 0.0
    for _ in range(m):
        tau, x_minus, _ = swing_arc(to_state(y, phi), phi)
        y = to_section(_reset_map(x_minus, phi))
        total += tau
    return y, total


def periodic_point(y0, phi, m):
    result = root(lambda y: return_map(y, phi, m)[0] - y, y0, method="hybr", tol=1e-14)
    y = result.x
    image, period = return_map(y, phi, m)
    return y, float(np.linalg.norm(image - y)), period


def multipliers(y, phi, m, step=1e-6):
    jac = np.zeros((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = step
        jac[:, k] = (return_map(y + e, phi, m)[0] - return_map(y - e, phi, m)[0]) / (2.0 * step)
    eig = np.linalg.eigvals(jac)
    return eig[np.argsort(-np.abs(eig))]


def unit_rows(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


def great_circle(u, w, max_chord):
    """Interior points of the minimizing great-circle arc from u to w with consecutive chords at most max_chord."""
    theta = float(np.arccos(np.clip(np.dot(u, w), -1.0, 1.0)))
    n = max(1, int(np.ceil(theta / (2.0 * np.arcsin(max_chord / 2.0)))))
    if n == 1:
        return np.zeros((0, len(u)))
    s = np.arange(1, n) / n
    return (np.sin((1.0 - s) * theta)[:, None] * u + np.sin(s * theta)[:, None] * w) / np.sin(theta)


def lifted_orbit(y_start, phi, m, n_arc, n_bridge, corner_chord):
    """Samples of the corner-filled unit-direction lift of the closed orbit in the exact suspension.

    Returns positions (N, 5), directions (N, 5), stride index, stride parameter, kind (0 arc, 1 bridge, 2 corner), and the list of arcs (tau, dense interpolant, x_plus).
    """
    arcs = []
    x_plus = to_state(y_start, phi)
    for _ in range(m):
        tau, x_minus, sol = swing_arc(x_plus, phi, dense=True)
        arcs.append({"tau": tau, "sol": sol, "x_plus": x_plus.copy(), "x_minus": x_minus.copy()})
        x_plus = _reset_map(x_minus, phi)
    closure = float(np.linalg.norm(x_plus - arcs[0]["x_plus"]))
    P, U, stride, param, kind = [], [], [], [], []

    def add(p, u, j, q, k):
        P.append(p), U.append(u), stride.append(np.full(len(p), j)), param.append(q), kind.append(np.full(len(p), k))

    for j, arc in enumerate(arcs):
        t = np.linspace(0.0, arc["tau"], n_arc)
        x = arc["sol"](t).T
        x[0], x[-1] = arc["x_plus"], arc["x_minus"]
        v = np.array([_vector_field(0.0, row, phi) for row in x])
        arc_p = np.column_stack([x, np.zeros(n_arc)])
        arc_u = unit_rows(np.column_stack([v, np.zeros(n_arc)]))
        add(arc_p, arc_u, j, 0.8 * t / arc["tau"], 0)
        g = arc["x_minus"]
        rg = arcs[(j + 1) % m]["x_plus"]
        s = np.linspace(0.0, 1.0, n_bridge)
        bridge_p = np.column_stack([(1.0 - s)[:, None] * g + s[:, None] * rg, BRIDGE_HEIGHT * np.sin(np.pi * s)])
        bridge_u = unit_rows(np.column_stack([np.repeat((rg - g)[None, :], n_bridge, axis=0), BRIDGE_HEIGHT * np.pi * np.cos(np.pi * s)]))
        fan = great_circle(arc_u[-1], bridge_u[0], corner_chord)
        add(np.repeat(arc_p[-1][None, :], len(fan), axis=0), fan, j, np.full(len(fan), 0.8), 2)
        add(bridge_p, bridge_u, j, 0.8 + 0.2 * s, 1)
        v_next = _vector_field(0.0, rg, phi)
        u_next = np.append(v_next, 0.0) / np.linalg.norm(v_next)
        fan = great_circle(bridge_u[-1], u_next, corner_chord)
        add(np.repeat(bridge_p[-1][None, :], len(fan), axis=0), fan, j, np.full(len(fan), 1.0), 2)
    return np.vstack(P), np.vstack(U), np.concatenate(stride), np.concatenate(param), np.concatenate(kind), arcs, closure


def separation_by_lag(P, U, stride, param, m, c_values, chunk=1500):
    """Minimum d_C over pairs of samples on strides i < j whose stride parameters differ by at most 0.25, grouped by j - i.

    The unordered pair of strides {i, j} has the lags j - i and m - (j - i), which have the same 2-adic valuation when m is a power of 2.
    """
    best = {c: {} for c in c_values}
    for i in range(m):
        ia = np.flatnonzero(stride == i)
        for j in range(i + 1, m):
            lag = j - i
            ib = np.flatnonzero(stride == j)
            for start in range(0, len(ia), chunk):
                rows = ia[start : start + chunk]
                dp = cdist(P[rows], P[ib])
                du = cdist(U[rows], U[ib])
                far = np.abs(param[rows][:, None] - param[ib][None, :]) > 0.25
                for c in c_values:
                    d = np.where(far, np.inf, dp if c == 0 else np.maximum(dp, c * du))
                    k = int(np.argmin(d))
                    r, col = divmod(k, d.shape[1])
                    if d[r, col] < best[c].get(lag, (np.inf,))[0]:
                        best[c][lag] = (float(d[r, col]), int(rows[r]), int(ib[col]))
    return best


def directed_sup(Pa, Ua, Pb, Ub, c, chunk=1500):
    worst = 0.0
    for start in range(0, len(Pa), chunk):
        dp = cdist(Pa[start : start + chunk], Pb)
        d = dp if c == 0 else np.maximum(dp, c * cdist(Ua[start : start + chunk], Ub))
        worst = max(worst, float(d.min(axis=1).max()))
    return worst


def refined_arc_distance(arcs, phi, i, ti, j, tj, c):
    """Continuous minimum of d_C between arc i and arc j near the times (ti, tj), with the times clipped to the arcs."""

    def lifted(a, t):
        t = float(np.clip(t, 0.0, arcs[a]["tau"]))
        x = arcs[a]["sol"](t)
        v = _vector_field(0.0, x, phi)
        return x, v / np.linalg.norm(v)

    def distance(z):
        xa, ua = lifted(i, z[0])
        xb, ub = lifted(j, z[1])
        return max(np.linalg.norm(xa - xb), c * np.linalg.norm(ua - ub))

    res = minimize(distance, [ti, tj], method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 4000, "initial_simplex": [[ti, tj], [ti + 1e-4, tj], [ti, tj + 1e-4]]})
    t_i = float(np.clip(res.x[0], 0.0, arcs[i]["tau"]))
    t_j = float(np.clip(res.x[1], 0.0, arcs[j]["tau"]))
    return float(res.fun), t_i, t_j


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--regimes", default="period1,period2,period4,period8")
    parser.add_argument("--n-arc", type=int, default=6001)
    parser.add_argument("--n-bridge", type=int, default=2501)
    parser.add_argument("--corner-chord", type=float, default=0.002)
    parser.add_argument("--settle-strides", type=int, default=240)
    parser.add_argument("--continuation-step-deg", type=float, default=0.05)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    labels = [s.strip() for s in args.regimes.split(",") if s.strip()]
    result = {"rtol": RTOL, "atol": ATOL, "n_arc": args.n_arc, "n_bridge": args.n_bridge, "corner_chord": args.corner_chord, "regimes": {}}

    # Period-1 branch by continuation in the slope from 4.00 degrees.
    t0 = time.time()
    start = COMPASS_REGIMES["period1"]
    y = to_section(np.array(start.ic, dtype=float))
    for _ in range(args.settle_strides):
        y, _ = return_map(y, start.phi)
    y, res, period = periodic_point(y, start.phi, 1)
    targets = sorted({COMPASS_REGIMES[l].phi_deg for l in labels})
    grid = sorted(set(np.round(np.arange(4.0, max(targets) + 1e-9, args.continuation_step_deg), 8)).union(targets))
    branch = {}
    for deg in grid:
        phi = float(np.radians(deg))
        y, res, period = periodic_point(y, phi, 1)
        if any(abs(deg - t) < 1e-9 for t in targets):
            branch[round(deg, 6)] = (y.copy(), res, period, multipliers(y, phi, 1))
    print(f"period-1 branch on {len(grid)} slopes: {time.time() - t0:.1f} s", flush=True)

    for label in labels:
        regime = COMPASS_REGIMES[label]
        phi, m = regime.phi, regime.expected_period
        y1, res1, period1, eig1 = branch[round(regime.phi_deg, 6)]
        entry = {"phi_deg": regime.phi_deg, "period1": {"period": period1, "residual": res1, "multipliers": [[float(e.real), float(e.imag)] for e in eig1]}}
        P1, U1, _, _, _, _, closure1 = lifted_orbit(y1, phi, 1, args.n_arc, args.n_bridge, args.corner_chord)
        entry["period1"]["closure_state"] = closure1
        print(f"{label}: period-1 orbit T = {period1:.9f}, closure {closure1:.2e}, multipliers {np.array2string(eig1, precision=5)}", flush=True)
        if m is not None and m > 1:
            t1 = time.time()
            y = to_section(np.array(regime.ic, dtype=float))
            for _ in range(args.settle_strides):
                y, _ = return_map(y, phi)
            y, res, period = periodic_point(y, phi, m)
            eig = multipliers(y, phi, m)
            P, U, stride, param, kind, arcs, closure = lifted_orbit(y, phi, m, args.n_arc, args.n_bridge, args.corner_chord)
            daughter = {"m": m, "period": period, "residual": res, "closure_state": closure, "multipliers": [[float(e.real), float(e.imag)] for e in eig], "n_samples": int(len(P))}
            c_values = (1.0, 0.2, 0.0)
            best = separation_by_lag(P, U, stride, param, m, c_values)
            for c in c_values:
                rows = {}
                for lag, (value, a, b) in sorted(best[c].items()):
                    row = {"sample_minimum": value, "kinds": [int(kind[a]), int(kind[b])], "strides": [int(stride[a]), int(stride[b])], "stride_parameters": [float(param[a]), float(param[b])]}
                    if kind[a] == 0 and kind[b] == 0:
                        ta = param[a] / 0.8 * arcs[stride[a]]["tau"]
                        tb = param[b] / 0.8 * arcs[stride[b]]["tau"]
                        refined, ta, tb = refined_arc_distance(arcs, phi, int(stride[a]), ta, int(stride[b]), tb, c)
                        row.update({"continuous_minimum_on_arcs": refined, "arc_times": [ta, tb]})
                    rows[str(lag)] = row
                odd = min(v["sample_minimum"] for k, v in rows.items() if int(k) % 2 == 1)
                daughter[f"separation_C{c}"] = {"by_lag": rows, "min_odd_lag": odd, "min_all": min(v["sample_minimum"] for v in rows.values())}
            for c in (1.0, 0.0):
                daughter[f"sup_daughter_to_period1_C{c}"] = directed_sup(P, U, P1, U1, c)
                daughter[f"sup_period1_to_daughter_C{c}"] = directed_sup(P1, U1, P, U, c)
            entry["daughter"] = daughter
            sep = daughter["separation_C1.0"]
            print(
                f"{label}: period-{m} orbit T = {period:.9f}, closure {closure:.2e}, residual {res:.2e}; separation by lag (C = 1): "
                + ", ".join(f"{k}: {v['sample_minimum']:.7f}" for k, v in sep["by_lag"].items())
                + f"; sup d(a, Gamma_1) = {daughter['sup_daughter_to_period1_C1.0']:.6f}, sup d(y, A) = {daughter['sup_period1_to_daughter_C1.0']:.6f} ({time.time() - t1:.1f} s)",
                flush=True,
            )
        result["regimes"][label] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "x") as handle:
        json.dump(result, handle, indent=1)
    print(f"wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
