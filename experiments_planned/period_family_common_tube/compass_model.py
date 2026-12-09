"""Compass-gait hybrid flow, Poincare map on the post-impact section, and Newton refinement of periodic orbits.

The model functions come from ``period_doubling/compass.py`` (``_vector_field``, ``_reset_map``, ``COMPASS_REGIMES``); nothing is redefined here except the guard event, which is a closure inside ``generate_timeseries`` and cannot be imported. The event below is a copy of it: g(x) = theta_ns + theta_s + 2 phi, active only when theta_ns - theta_s > 0.01, crossed downward.

Section. Post-impact states satisfy theta_ns + theta_s + 2 phi = 0 because the reset swaps the two angles. The section coordinates are y = (theta_ns, dtheta_ns, dtheta_s) and the state is x = (y0, -2 phi - y0, y1, y2).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

CODE_ROOT = Path(__file__).resolve().parents[2]
for extra in (CODE_ROOT / "period_doubling", CODE_ROOT / "experiments_planned"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from compass import COMPASS_REGIMES, _reset_map, _vector_field  # noqa: E402

RTOL = 1e-11
ATOL = 1e-13
MAX_STEP = 0.005
MAX_ARC_TIME = 5.0
METHOD = "DOP853"


def make_guard(phi: float):
    """Guard event of ``generate_timeseries``: terminal, downward crossing."""

    def guard(t, state):
        if state[0] - state[1] > 0.01:
            return (state[0] + state[1]) + 2 * phi
        return 1.0

    guard.terminal = True
    guard.direction = -1
    return guard


def section_to_state(y, phi: float) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    return np.array([y[0], -2.0 * phi - y[0], y[1], y[2]], dtype=np.float64)


def state_to_section(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.array([x[0], x[2], x[3]], dtype=np.float64)


def flow_to_guard(x_plus, phi: float, dense: bool = False):
    """Integrate one swing arc from a post-impact state to the guard.

    Returns ``(tau, x_minus, sol)``. The event time is located by the root finder of ``solve_ivp`` (Brent on the dense interpolant of DOP853, tolerance 4 machine epsilons), and ``x_minus`` is the interpolant at that time. ``sol`` is the OdeSolution when ``dense`` is True, else None.
    """
    result = solve_ivp(
        lambda t, s: _vector_field(t, s, phi),
        [0.0, MAX_ARC_TIME],
        np.asarray(x_plus, dtype=np.float64),
        method=METHOD,
        events=make_guard(phi),
        dense_output=dense,
        rtol=RTOL,
        atol=ATOL,
        max_step=MAX_STEP,
    )
    if result.status != 1:
        raise RuntimeError("no guard event within the maximal arc time")
    tau = float(result.t_events[0][0])
    x_minus = np.array(result.y_events[0][0], dtype=np.float64)
    return tau, x_minus, (result.sol if dense else None)


def poincare_map(y, phi: float):
    """One return of the post-impact section. Returns ``(y_next, tau)``."""
    tau, x_minus, _ = flow_to_guard(section_to_state(y, phi), phi)
    return state_to_section(_reset_map(x_minus, phi)), tau


def poincare_iterate(y, phi: float, m: int):
    """m-th iterate of the Poincare map. Returns ``(y_m, total time)``."""
    total = 0.0
    y = np.asarray(y, dtype=np.float64)
    for _ in range(m):
        y, tau = poincare_map(y, phi)
        total += tau
    return y, total


def jacobian_fd(y, phi: float, m: int, step: float = 1e-6) -> np.ndarray:
    """Central finite-difference Jacobian of the m-th iterate at y."""
    y = np.asarray(y, dtype=np.float64)
    jac = np.zeros((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = step
        forward, _ = poincare_iterate(y + e, phi, m)
        backward, _ = poincare_iterate(y - e, phi, m)
        jac[:, k] = (forward - backward) / (2.0 * step)
    return jac


def newton_periodic(y0, phi: float, m: int, max_iter: int = 15, tol: float = 5e-14, step: float = 1e-6):
    """Newton iteration for P^m(y) = y. Returns ``(y, residual norm, iterations, history)``.

    The iterate with the smallest residual is returned. The Jacobian is recomputed at every step by central differences.
    """
    y = np.asarray(y0, dtype=np.float64).copy()
    best_y, best_res = y.copy(), np.inf
    history = []
    for iteration in range(max_iter + 1):
        image, _ = poincare_iterate(y, phi, m)
        residual = image - y
        norm = float(np.linalg.norm(residual))
        history.append(norm)
        if norm < best_res:
            best_y, best_res = y.copy(), norm
        if norm < tol or iteration == max_iter:
            break
        if len(history) >= 3 and history[-1] >= history[-2] and history[-2] < 1e-10:
            break
        jac = jacobian_fd(y, phi, m, step)
        y = y - np.linalg.solve(jac - np.eye(3), residual)
    return best_y, best_res, len(history) - 1, history


def orbit_arcs(y_start, phi: float, m: int):
    """The m arcs of a period-m orbit that starts at the section point y_start.

    Returns a list of dicts with keys ``x_plus``, ``x_minus``, ``tau``, ``sol`` (dense interpolant on [0, tau]) and ``x_reset`` (the reset of ``x_minus``). Arc j + 1 starts at ``x_reset`` of arc j; the caller closes the orbit by comparing the last ``x_reset`` with the first ``x_plus``.
    """
    arcs = []
    x_plus = section_to_state(y_start, phi)
    for _ in range(m):
        tau, x_minus, sol = flow_to_guard(x_plus, phi, dense=True)
        x_reset = _reset_map(x_minus, phi)
        arcs.append({"x_plus": x_plus.copy(), "x_minus": x_minus, "tau": tau, "sol": sol, "x_reset": x_reset})
        x_plus = x_reset
    return arcs


__all__ = [
    "COMPASS_REGIMES",
    "_reset_map",
    "_vector_field",
    "make_guard",
    "section_to_state",
    "state_to_section",
    "flow_to_guard",
    "poincare_map",
    "poincare_iterate",
    "jacobian_fd",
    "newton_periodic",
    "orbit_arcs",
]
