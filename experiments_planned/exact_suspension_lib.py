"""Exact-suspension unit-direction lifts of hybrid trajectories, with corner filling.

A hybrid trajectory of an n-dimensional system is embedded into R^(n+1). Flow arcs go to (x, 0). Each reset from a guard state g to r(g) is replaced by the bridge b(s) = ((1 - s) g + s r(g), H sin(pi s)), 0 <= s <= 1, with H the bridge height. The embedded curve is continuous and piecewise regular, and its unit direction jumps at both ends of every bridge: from the arc to the bridge at (g, 0) and from the bridge to the arc at (r(g), 0).

The unit-direction lift pairs each position with the unit direction of the curve. Corner filling keeps the position of a seam fixed and inserts unit directions along the minimizing great-circle arc from the incoming one-sided unit direction u_minus to the outgoing one u_plus. This module produces the lift without corner filling and the corner-filled lift, together with the d_C diagnostics d_C((p, u), (q, w)) = max(|p - q|, C |u - w|).

Public API
----------
HybridOrbit                 arcs, jumps, closed, meta
orbit_from_npz              period_doubling archives (t, x, v, impact_times, jump_minus, jump_plus, meta_json)
orbit_from_segments         (segments, jump_pairs) as returned by simulate_limit_cycle
restrict_orbit              consecutive arcs of an orbit, optionally closed into a periodic orbit
check_orbit                 structural checks, exact endpoint equality
seam_angle, slerp           angle and great-circle interpolation of unit vectors
corner_subdivisions         smallest m with 2 sin(theta / (2 m)) <= max_chord
corner_directions           the m - 1 interior great-circle directions of a seam
bridge_points               bridge positions and exact unit tangents
assemble_lift               the sampled lift, with or without corner filling
dynamic_distance            d_C, vectorized over rows
consecutive_bound           maximum consecutive d_C distance (the curve-resolution bound h)
nonlocal_min_distance       minimum d_C distance to samples far along the curve
write_lift                  CSV, npz and report files; never overwrites

Sample kinds: 0 = arc, 1 = bridge, 2 = corner fill.

Example
-------
    from exact_suspension_lib import orbit_from_npz, restrict_orbit, assemble_lift, consecutive_bound, write_lift
    from compass import _vector_field  # period_doubling/compass.py

    phi = 0.06981317007977318
    orbit = orbit_from_npz(path_to_npz, lambda x: _vector_field(0.0, x, phi))
    cycle = restrict_orbit(orbit, first_arc=1, n_arcs=1, closed=True)
    lift = assemble_lift(cycle, n_bridge=50, bridge_height=1.0, corner_max_chord=0.05)
    h = consecutive_bound(lift["positions"], lift["tangents"], C=1.0, closed=lift["closed"], kind=lift["kind"])
    write_lift(new_directory, "compass_period1_exact_suspension", lift, {"C_values": [1.0]})
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np


ARC = 0
BRIDGE = 1
CORNER = 2
KIND_NAMES = {ARC: "arc", BRIDGE: "bridge", CORNER: "corner"}

# A stored sample closer than this (Euclidean norm) to an exact arc endpoint is replaced by the endpoint.
ENDPOINT_TOL = 1e-12
# Great-circle interpolation is refused for angles above this value.
MAX_SEAM_ANGLE = np.pi - 1e-6
# Rows with a smaller norm cannot be normalized to a unit direction.
ZERO_NORM = 1e-12
# Tolerance on |norm - 1| for inputs that must be unit vectors.
UNIT_TOL = 1e-9
# Memory budget in bytes for the three (chunk, N) work arrays of nonlocal_min_distance.
NONLOCAL_WORK_BYTES = 1.5e9


# ---------------------------------------------------------------------------
# Hybrid orbits
# ---------------------------------------------------------------------------


@dataclass
class HybridOrbit:
    """A hybrid trajectory as flow arcs joined by resets.

    Attributes
    ----------
    arcs : list of dict
        Each dict has keys ``t`` (m,), ``x`` (m, n) and ``v`` (m, n): times, states and vector-field values (not normalized). Every arc includes its exact first and last point. For an arc that ends in an impact the last point is the guard state g, and for an arc that starts after a reset the first point is r(g).
    jumps : list of (g, rg)
        ``jumps[i]`` joins ``arcs[i]`` to ``arcs[i + 1]``. An open orbit has ``len(jumps) == len(arcs) - 1``. A closed orbit has ``len(jumps) == len(arcs)`` and the last jump returns to the first point of ``arcs[0]``.
    closed : bool
        True for a closed periodic orbit.
    meta : dict
        Provenance. ``time_source`` says whether the times were stored, supplied or estimated.
    """

    arcs: list
    jumps: list
    closed: bool = False
    meta: dict = field(default_factory=dict)

    @property
    def dim(self) -> int:
        """State dimension n."""
        return int(np.asarray(self.arcs[0]["x"]).shape[1])

    @property
    def n_samples(self) -> int:
        """Total number of arc samples."""
        return int(sum(len(arc["x"]) for arc in self.arcs))


def check_orbit(orbit: HybridOrbit) -> None:
    """Raise ValueError unless the orbit satisfies the HybridOrbit invariants.

    Arc ends must equal the jump states exactly (bitwise), because the lift relies on exact position continuity at the seams.
    """
    if not orbit.arcs:
        raise ValueError("orbit has no arcs")
    n = orbit.dim
    for i, arc in enumerate(orbit.arcs):
        x = np.asarray(arc["x"])
        v = np.asarray(arc["v"])
        t = np.asarray(arc["t"])
        if x.ndim != 2 or x.shape[1] != n or len(x) == 0:
            raise ValueError(f"arc {i}: x must have shape (m, {n}) with m >= 1")
        if v.shape != x.shape or t.shape != (len(x),):
            raise ValueError(f"arc {i}: t, x, v have inconsistent shapes")
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(v))):
            raise ValueError(f"arc {i}: non-finite state or vector-field value")
    expected = len(orbit.arcs) if orbit.closed else len(orbit.arcs) - 1
    if len(orbit.jumps) != expected:
        raise ValueError(
            f"expected {expected} jumps for {len(orbit.arcs)} arcs with closed={orbit.closed}, got {len(orbit.jumps)}"
        )
    for i, (g, rg) in enumerate(orbit.jumps):
        nxt = (i + 1) % len(orbit.arcs)
        if not np.array_equal(np.asarray(orbit.arcs[i]["x"])[-1], np.asarray(g)):
            raise ValueError(f"jump {i}: guard state differs from the last point of arc {i}")
        if not np.array_equal(np.asarray(orbit.arcs[nxt]["x"])[0], np.asarray(rg)):
            raise ValueError(f"jump {i}: reset state differs from the first point of arc {nxt}")


def _evaluate_vector_field(vector_field: Callable, x: np.ndarray) -> np.ndarray:
    """Evaluate ``vector_field`` (signature x -> dx/dt, shape (n,)) on the rows of x."""
    values = np.array([np.asarray(vector_field(row), dtype=np.float64) for row in x])
    if values.shape != x.shape:
        raise ValueError(f"vector_field returned shape {values.shape[1:]}, expected {(x.shape[1],)}")
    return values


def _estimated_times(x: np.ndarray, v: np.ndarray, t0: float) -> np.ndarray:
    """Times from chord length over mean speed: dt_k = 2 |x_{k+1} - x_k| / (|v_k| + |v_{k+1}|)."""
    if len(x) == 1:
        return np.array([t0], dtype=np.float64)
    speed = np.linalg.norm(v, axis=1)
    chord = np.linalg.norm(np.diff(x, axis=0), axis=1)
    mean_speed = 0.5 * (speed[:-1] + speed[1:])
    if np.any(mean_speed < ZERO_NORM):
        raise ValueError("cannot estimate times: the vector field vanishes on two consecutive samples")
    return t0 + np.concatenate([[0.0], np.cumsum(chord / mean_speed)])


def orbit_from_npz(path, vector_field: Callable) -> HybridOrbit:
    """Build an open HybridOrbit from a period_doubling archive.

    The archive has fields ``t``, ``x``, ``v``, ``impact_times``, ``jump_minus``, ``jump_plus`` and ``meta_json`` (see ``period_doubling/compass.py``). The stored samples lie on a uniform time grid and do not contain the exact guard and reset states. This function appends ``jump_minus[i]`` as the last point of arc i and ``jump_plus[i]`` as the first point of arc i + 1, both at time ``impact_times[i]``. A stored sample within 1e-12 (Euclidean norm) of such an endpoint is dropped in favor of the endpoint.

    A stored sample with ``t == impact_times[i]`` is assigned to arc i + 1, as in ``generate_timeseries``. The vector-field values of all points, stored and added, come from ``vector_field(x)`` (signature x -> dx/dt, shape (n,)); the stored unit tangents ``v`` are not used.

    The result has K + 1 arcs for K impacts. Arc 0 starts at the first stored sample; in the archives written by ``generate_timeseries`` this is the reset state after the last burn-in impact, so arc 0 is a full stride. The last arc ends at the last stored sample, without an impact, so it is not a full stride. Use ``restrict_orbit`` to extract full strides or a closed periodic orbit.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as archive:
        required = {"t", "x", "v", "impact_times", "jump_minus", "jump_plus", "meta_json"}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"{path} is missing fields: {sorted(missing)}")
        t = np.asarray(archive["t"], dtype=np.float64)
        x = np.asarray(archive["x"], dtype=np.float64)
        impact_times = np.asarray(archive["impact_times"], dtype=np.float64)
        jump_minus = np.asarray(archive["jump_minus"], dtype=np.float64)
        jump_plus = np.asarray(archive["jump_plus"], dtype=np.float64)
        source_meta = json.loads(str(archive["meta_json"]))

    n_jumps = len(impact_times)
    arc_index = np.searchsorted(impact_times, t, side="right")
    arcs = []
    dropped = 0
    for i in range(n_jumps + 1):
        mask = arc_index == i
        xa = x[mask]
        ta = t[mask]
        if i > 0:
            first = jump_plus[i - 1]
            if len(xa) and np.linalg.norm(xa[0] - first) <= ENDPOINT_TOL:
                xa, ta = xa[1:], ta[1:]
                dropped += 1
            xa = np.vstack([first[None, :], xa])
            ta = np.concatenate([[impact_times[i - 1]], ta])
        if i < n_jumps:
            last = jump_minus[i]
            # Never drop the reset state that was just placed first.
            if len(xa) > (1 if i > 0 else 0) and np.linalg.norm(xa[-1] - last) <= ENDPOINT_TOL:
                xa, ta = xa[:-1], ta[:-1]
                dropped += 1
            xa = np.vstack([xa, last[None, :]])
            ta = np.concatenate([ta, [impact_times[i]]])
        if len(xa) == 0:
            raise ValueError(f"{path}: arc {i} has no samples")
        xa = np.ascontiguousarray(xa)
        arcs.append({"t": np.ascontiguousarray(ta), "x": xa, "v": _evaluate_vector_field(vector_field, xa)})

    jumps = [(jump_minus[i].copy(), jump_plus[i].copy()) for i in range(n_jumps)]
    meta = {
        **source_meta,
        "source": str(path.resolve()),
        "constructor": "orbit_from_npz",
        "time_source": "stored",
        "n_stored_samples": int(len(t)),
        "n_dropped_duplicates": int(dropped),
    }
    orbit = HybridOrbit(arcs=arcs, jumps=jumps, closed=False, meta=meta)
    check_orbit(orbit)
    return orbit


def orbit_from_segments(
    segments: Sequence[np.ndarray],
    jump_pairs: Sequence,
    vector_field: Callable,
    closed: bool = False,
    times: Sequence[np.ndarray] | None = None,
    closure_tol: float = 1e-6,
) -> HybridOrbit:
    """Build a HybridOrbit from the ``(segments, jump_pairs)`` of ``simulate_limit_cycle``.

    ``segments[j]`` is an array (m_j, n) of states of arc j, first and last integrator point included, and ``jump_pairs[j] = (x_minus, x_plus)`` is the reset at the end of arc j (``chyll_v2/cycling_signature/export/prepare_rimless_lift.py``). The last row of segment j must coincide with ``x_minus`` and the first row of segment j + 1 with ``x_plus`` within 1e-12; these rows are replaced by the exact jump states. A ValueError is raised otherwise.

    ``vector_field`` has signature x -> dx/dt, shape (n,), for example ``system.base_vector_field``.

    Times. ``simulate_limit_cycle`` does not return times. With ``times=None`` the times are estimated by dt_k = 2 |x_{k+1} - x_k| / (|v_k| + |v_{k+1}|), which has local error of third order in the step, and ``meta["time_source"] = "estimated"``. Pass ``times`` (one array per segment; only differences within a segment are used) to supply integrator times instead. In both cases arcs are concatenated in time starting at 0.

    Open orbit (``closed=False``). If every segment ends in an impact (``len(jump_pairs) == len(segments)``), a one-point arc at the last reset state is appended so that the last bridge has an outgoing direction.

    Closed orbit (``closed=True``). Requires ``len(jump_pairs) == len(segments)``. The last reset state must lie within ``closure_tol`` of the first point of segment 0 (ValueError otherwise) and is replaced by that point; the distance is recorded in ``meta["closure_defect"]``.
    """
    segments = [np.array(seg, dtype=np.float64, copy=True) for seg in segments]
    jumps = [(np.array(g, dtype=np.float64, copy=True), np.array(rg, dtype=np.float64, copy=True)) for g, rg in jump_pairs]
    n_seg = len(segments)
    if n_seg == 0:
        raise ValueError("no segments")
    if len(jumps) not in (n_seg, n_seg - 1):
        raise ValueError(f"expected {n_seg} or {n_seg - 1} jump pairs for {n_seg} segments, got {len(jumps)}")
    if times is not None and len(times) != n_seg:
        raise ValueError("times must have one array per segment")

    meta: dict = {"constructor": "orbit_from_segments"}
    if closed:
        if len(jumps) != n_seg:
            raise ValueError("a closed orbit needs one jump per segment")
        defect = float(np.linalg.norm(jumps[-1][1] - segments[0][0]))
        if defect > closure_tol:
            raise ValueError(f"orbit does not close: |r(g_last) - x_first| = {defect:.3e} > closure_tol = {closure_tol:.3e}")
        jumps[-1] = (jumps[-1][0], segments[0][0].copy())
        meta["closure_defect"] = defect

    for j in range(len(jumps)):
        g, rg = jumps[j]
        end_error = float(np.linalg.norm(segments[j][-1] - g))
        if end_error > ENDPOINT_TOL:
            raise ValueError(f"segment {j} does not end at its guard state (distance {end_error:.3e})")
        segments[j][-1] = g
        if j + 1 < n_seg:
            start_error = float(np.linalg.norm(segments[j + 1][0] - rg))
            if start_error > ENDPOINT_TOL:
                raise ValueError(f"segment {j + 1} does not start at the reset state (distance {start_error:.3e})")
            segments[j + 1][0] = rg

    appended_terminal_arc = False
    if not closed and len(jumps) == n_seg:
        segments.append(jumps[-1][1][None, :].copy())
        appended_terminal_arc = True
    meta["appended_terminal_arc"] = appended_terminal_arc

    arcs = []
    t0 = 0.0
    for j, seg in enumerate(segments):
        v = _evaluate_vector_field(vector_field, seg)
        if times is not None and j < n_seg:
            local = np.asarray(times[j], dtype=np.float64)
            if local.shape != (len(seg),):
                raise ValueError(f"times[{j}] has shape {local.shape}, expected {(len(seg),)}")
            ta = t0 + (local - local[0])
        elif times is not None:
            ta = np.array([t0], dtype=np.float64)
        else:
            ta = _estimated_times(seg, v, t0)
        arcs.append({"t": ta, "x": seg, "v": v})
        t0 = float(ta[-1])
    meta["time_source"] = "supplied" if times is not None else "estimated"

    orbit = HybridOrbit(arcs=arcs, jumps=jumps, closed=bool(closed), meta=meta)
    check_orbit(orbit)
    return orbit


def restrict_orbit(
    orbit: HybridOrbit,
    first_arc: int,
    n_arcs: int,
    closed: bool = False,
    closure_tol: float = 1e-6,
) -> HybridOrbit:
    """Return arcs ``first_arc, ..., first_arc + n_arcs - 1`` of an open orbit with the jumps between them.

    With ``closed=True`` the jump at the end of the last selected arc is kept as the closing jump. Its reset state must lie within ``closure_tol`` of the first point of ``arcs[first_arc]`` (ValueError otherwise) and is replaced by that point; the distance is recorded in ``meta["closure_defect"]``. The first selected arc must start at a reset state for this to hold, and the last selected arc must end in a jump, which excludes the last arc of an orbit from ``orbit_from_npz``. A period-k orbit of the return map is ``n_arcs = k``.

    Arrays are copied. Times are kept as in the source orbit.
    """
    if orbit.closed:
        raise ValueError("restrict_orbit expects an open orbit")
    last = first_arc + n_arcs - 1
    if n_arcs < 1 or first_arc < 0 or last >= len(orbit.arcs):
        raise ValueError(f"arcs {first_arc}..{last} are out of range for {len(orbit.arcs)} arcs")
    arcs = [{key: np.array(arc[key], copy=True) for key in ("t", "x", "v")} for arc in orbit.arcs[first_arc : last + 1]]
    jumps = [(np.array(g, copy=True), np.array(rg, copy=True)) for g, rg in orbit.jumps[first_arc:last]]
    meta = {**orbit.meta, "restricted_first_arc": int(first_arc), "restricted_n_arcs": int(n_arcs)}
    if closed:
        if last >= len(orbit.jumps):
            raise ValueError(f"arc {last} does not end in a jump, so the orbit cannot be closed")
        g, rg = orbit.jumps[last]
        defect = float(np.linalg.norm(np.asarray(rg) - arcs[0]["x"][0]))
        if defect > closure_tol:
            raise ValueError(f"orbit does not close: |r(g_last) - x_first| = {defect:.3e} > closure_tol = {closure_tol:.3e}")
        jumps.append((np.array(g, copy=True), arcs[0]["x"][0].copy()))
        meta["closure_defect"] = defect
    result = HybridOrbit(arcs=arcs, jumps=jumps, closed=bool(closed), meta=meta)
    check_orbit(result)
    return result


# ---------------------------------------------------------------------------
# Unit vectors and great-circle arcs
# ---------------------------------------------------------------------------


def _require_unit(u: np.ndarray, name: str) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    if u.ndim != 1:
        raise ValueError(f"{name} must be a vector")
    if abs(float(np.linalg.norm(u)) - 1.0) > UNIT_TOL:
        raise ValueError(f"{name} is not a unit vector (norm {np.linalg.norm(u):.17g})")
    return u


def _unit_rows(values: np.ndarray, label: str) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1)
    if np.any(norms < ZERO_NORM):
        raise ValueError(f"{label}: near-zero vector at row {int(np.argmin(norms))}, no unit direction")
    return values / norms[:, None]


def seam_angle(u: np.ndarray, w: np.ndarray) -> float:
    """Angle in [0, pi] between unit vectors u and w.

    Uses theta = 2 atan2(|u - w|, |u + w|), which is accurate for small angles and for angles near pi. This function does not raise for large angles; ``slerp`` does. The chord is |u - w| = 2 sin(theta / 2).
    """
    u = _require_unit(u, "u")
    w = _require_unit(w, "w")
    return float(2.0 * np.arctan2(np.linalg.norm(u - w), np.linalg.norm(u + w)))


def slerp(u: np.ndarray, w: np.ndarray, s):
    """Point at parameter s in [0, 1] on the minimizing great-circle arc from u to w.

    ``s`` is a scalar (result shape (d,)) or an array (k,) (result shape (k, d)). The parametrization has constant speed: the angle from u to ``slerp(u, w, s)`` is s times ``seam_angle(u, w)``. The values at s = 0 and s = 1 are u and w exactly. If the angle is 0 the result is u for every s. Raises ValueError if the angle exceeds pi - 1e-6, where the minimizing arc is not determined numerically.
    """
    u = _require_unit(u, "u")
    w = _require_unit(w, "w")
    theta = seam_angle(u, w)
    if theta > MAX_SEAM_ANGLE:
        raise ValueError(f"seam angle {theta:.9f} exceeds pi - 1e-6; the minimizing great-circle arc is not determined")
    s_arr = np.atleast_1d(np.asarray(s, dtype=np.float64))
    if s_arr.ndim != 1:
        raise ValueError("s must be a scalar or a one-dimensional array")
    if np.any(s_arr < 0.0) or np.any(s_arr > 1.0):
        raise ValueError("s must lie in [0, 1]")
    # Orthonormal frame (u, e) of the plane of the arc.
    e = w - np.dot(u, w) * u
    e_norm = float(np.linalg.norm(e))
    if theta == 0.0:
        # u and w are equal: the arc is the single point u.
        out = np.repeat(u[None, :], len(s_arr), axis=0)
    elif e_norm < ZERO_NORM:
        # The angle is below 1e-12: the chord interpolation is exact to rounding.
        out = (1.0 - s_arr)[:, None] * u[None, :] + s_arr[:, None] * w[None, :]
    else:
        e = e / e_norm
        out = np.cos(s_arr * theta)[:, None] * u[None, :] + np.sin(s_arr * theta)[:, None] * e[None, :]
    out = out / np.linalg.norm(out, axis=1)[:, None]
    out[s_arr == 0.0] = u
    out[s_arr == 1.0] = w
    return out[0] if np.ndim(s) == 0 else out


def corner_subdivisions(theta: float, max_chord: float) -> int:
    """Smallest integer m >= 1 with 2 sin(theta / (2 m)) <= max_chord.

    Splitting a great-circle arc of angle theta into m equal parts gives consecutive direction chords 2 sin(theta / (2 m)). For theta = 0 the result is 1.
    """
    if not max_chord > 0.0:
        raise ValueError("max_chord must be positive")
    if theta < 0.0 or theta > np.pi:
        raise ValueError("theta must lie in [0, pi]")
    if max_chord >= 2.0 or theta == 0.0:
        return 1
    m = max(1, int(np.ceil(theta / (2.0 * np.arcsin(max_chord / 2.0)))))
    while 2.0 * np.sin(theta / (2.0 * m)) > max_chord:
        m += 1
    while m > 1 and 2.0 * np.sin(theta / (2.0 * (m - 1))) <= max_chord:
        m -= 1
    return m


def corner_directions(u_minus: np.ndarray, u_plus: np.ndarray, max_chord: float) -> np.ndarray:
    """Interior directions of the corner fill of one seam, shape (m - 1, d).

    m is ``corner_subdivisions(seam_angle(u_minus, u_plus), max_chord)``. The sequence u_minus, the returned rows, u_plus has consecutive chords 2 sin(theta / (2 m)) <= max_chord. The result is empty when the seam chord is already at most ``max_chord``. Raises ValueError if the seam angle exceeds pi - 1e-6.
    """
    theta = seam_angle(u_minus, u_plus)
    if theta > MAX_SEAM_ANGLE:
        raise ValueError(f"seam angle {theta:.9f} exceeds pi - 1e-6; corner filling is not defined")
    m = corner_subdivisions(theta, max_chord)
    if m == 1:
        return np.zeros((0, len(np.asarray(u_minus))), dtype=np.float64)
    return slerp(u_minus, u_plus, np.arange(1, m) / m)


# ---------------------------------------------------------------------------
# Bridges and lift assembly
# ---------------------------------------------------------------------------


def bridge_points(g: np.ndarray, rg: np.ndarray, s_values, height: float):
    """Positions and unit tangents of the bridge b(s) = ((1 - s) g + s rg, H sin(pi s)).

    Returns ``(positions, tangents)`` of shapes (k, n + 1). The tangent is the exact derivative (rg - g, H pi cos(pi s)), normalized. At s = 0 and s = 1 the positions are (g, 0) and (rg, 0) exactly. Raises ValueError where the derivative vanishes, which happens only if rg = g and s = 1/2, or if rg = g and H = 0.
    """
    g = np.asarray(g, dtype=np.float64)
    rg = np.asarray(rg, dtype=np.float64)
    s = np.atleast_1d(np.asarray(s_values, dtype=np.float64))
    if g.ndim != 1 or rg.shape != g.shape or s.ndim != 1:
        raise ValueError("g and rg must be vectors of equal length and s_values one-dimensional")
    base = (1.0 - s[:, None]) * g + s[:, None] * rg
    lift_height = height * np.sin(np.pi * s)
    lift_height[(s == 0.0) | (s == 1.0)] = 0.0
    slope = height * np.pi * np.cos(np.pi * s)
    slope[s == 0.5] = 0.0
    positions = np.column_stack([base, lift_height])
    derivative = np.column_stack([np.repeat((rg - g)[None, :], len(s), axis=0), slope])
    return positions, _unit_rows(derivative, "bridge derivative")


def assemble_lift(
    orbit: HybridOrbit,
    n_bridge: int,
    bridge_height: float = 1.0,
    corner_max_chord: float | None = None,
    bridge_ends: str = "interior",
) -> dict:
    """Sample the exact-suspension unit-direction lift of an orbit.

    Sample order: arc 0, bridge 0, arc 1, bridge 1, and so on. Arc samples are (x, 0) with direction (f(x), 0) / |f(x)|, where f(x) is the stored vector-field value.

    Without corner filling (``corner_max_chord=None``) no corner samples are inserted and ``bridge_ends`` selects the bridge parameters: ``"interior"`` gives s = k / (n_bridge + 1), k = 1..n_bridge, the convention of ``export_exact_suspension_control.py``; ``"closed"`` gives s = k / (n_bridge - 1), k = 0..n_bridge - 1, both ends included.

    With corner filling (``corner_max_chord = c > 0``) the bridge is sampled ``"closed"`` whatever ``bridge_ends`` says, and at every seam m - 1 corner samples are inserted at the seam position, where m is the smallest integer with 2 sin(theta / (2 m)) <= c. The seam position then appears m + 1 times in a row: with direction u_minus (the last arc sample, or the last bridge sample), with the m - 1 interior great-circle directions (kind 2), and with direction u_plus (the first bridge sample, or the first arc sample). Consecutive direction chords at a seam are at most c. A seam with angle 0 gets no corner sample and its position appears twice with the same direction. Raises ValueError if a seam angle exceeds pi - 1e-6.

    In the ``"closed"`` sampling the seam position also appears twice in a row when corner filling is off, with the directions u_minus and u_plus.

    Returns a dict with

    positions : (N, n + 1) float64
    tangents : (N, n + 1) float64, unit rows
    kind : (N,) uint8, 0 = arc, 1 = bridge, 2 = corner fill
    t_phys : (N,) float64, physical time; all samples of one bridge and its two corners carry the impact time
    piece : (N,) int64, arc index for kind 0 and jump index for kinds 1 and 2
    s_bridge : (N,) float64, bridge parameter for kind 1; 0 or 1 for a corner at the guard or reset end; NaN for arcs
    seam_angles : list of dict with keys ``jump``, ``side`` (``"arc_to_bridge"`` or ``"bridge_to_arc"``), ``angle`` (radians), ``chord`` (|u_plus - u_minus|), ``n_corner`` (corner samples inserted)
    closed : bool, copied from the orbit; if True the last sample is followed by the first
    params : dict with n_bridge, bridge_height, corner_max_chord, bridge_ends (the sampling actually used)
    """
    check_orbit(orbit)
    fill = corner_max_chord is not None
    if fill:
        if not corner_max_chord > 0.0:
            raise ValueError("corner_max_chord must be positive or None")
        ends = "closed"
    else:
        if bridge_ends not in ("interior", "closed"):
            raise ValueError("bridge_ends must be 'interior' or 'closed'")
        ends = bridge_ends
    n_bridge = int(n_bridge)
    if ends == "interior":
        if n_bridge < 1:
            raise ValueError("n_bridge must be at least 1 for bridge_ends='interior'")
        s_values = np.linspace(0.0, 1.0, n_bridge + 2)[1:-1]
    else:
        if n_bridge < 2:
            raise ValueError("n_bridge must be at least 2 when the bridge includes both ends")
        s_values = np.linspace(0.0, 1.0, n_bridge)

    n_arcs = len(orbit.arcs)
    arc_positions = []
    arc_directions = []
    for i, arc in enumerate(orbit.arcs):
        x = np.asarray(arc["x"], dtype=np.float64)
        v = np.asarray(arc["v"], dtype=np.float64)
        zeros = np.zeros(len(x))
        arc_positions.append(np.column_stack([x, zeros]))
        arc_directions.append(_unit_rows(np.column_stack([v, zeros]), f"arc {i} vector field"))

    positions: list = []
    tangents: list = []
    kinds: list = []
    t_phys: list = []
    pieces: list = []
    s_bridge: list = []
    seams: list = []

    def add(pos, tan, kind, time, piece, s_param):
        count = len(pos)
        positions.append(pos)
        tangents.append(tan)
        kinds.append(np.full(count, kind, dtype=np.uint8))
        t_phys.append(np.broadcast_to(np.asarray(time, dtype=np.float64), (count,)).copy())
        pieces.append(np.full(count, piece, dtype=np.int64))
        s_bridge.append(np.broadcast_to(np.asarray(s_param, dtype=np.float64), (count,)).copy())

    def add_corner(position, u_minus, u_plus, time, jump, s_param):
        directions = corner_directions(u_minus, u_plus, corner_max_chord)
        if len(directions):
            add(np.repeat(position[None, :], len(directions), axis=0), directions, CORNER, time, jump, s_param)
        return len(directions)

    for i in range(n_arcs):
        arc = orbit.arcs[i]
        add(arc_positions[i], arc_directions[i], ARC, np.asarray(arc["t"], dtype=np.float64), i, np.nan)
        if i >= len(orbit.jumps):
            continue
        g, rg = orbit.jumps[i]
        nxt = (i + 1) % n_arcs
        t_impact = float(np.asarray(arc["t"])[-1])
        end_positions, end_directions = bridge_points(g, rg, np.array([0.0, 1.0]), bridge_height)
        bridge_positions, bridge_directions = bridge_points(g, rg, s_values, bridge_height)

        u_minus, u_plus = arc_directions[i][-1], end_directions[0]
        n_corner = add_corner(end_positions[0], u_minus, u_plus, t_impact, i, 0.0) if fill else 0
        seams.append(
            {
                "jump": i,
                "side": "arc_to_bridge",
                "angle": seam_angle(u_minus, u_plus),
                "chord": float(np.linalg.norm(u_plus - u_minus)),
                "n_corner": int(n_corner),
            }
        )

        add(bridge_positions, bridge_directions, BRIDGE, t_impact, i, s_values)

        u_minus, u_plus = end_directions[1], arc_directions[nxt][0]
        n_corner = add_corner(end_positions[1], u_minus, u_plus, t_impact, i, 1.0) if fill else 0
        seams.append(
            {
                "jump": i,
                "side": "bridge_to_arc",
                "angle": seam_angle(u_minus, u_plus),
                "chord": float(np.linalg.norm(u_plus - u_minus)),
                "n_corner": int(n_corner),
            }
        )

    return {
        "positions": np.vstack(positions),
        "tangents": np.vstack(tangents),
        "kind": np.concatenate(kinds),
        "t_phys": np.concatenate(t_phys),
        "piece": np.concatenate(pieces),
        "s_bridge": np.concatenate(s_bridge),
        "seam_angles": seams,
        "closed": bool(orbit.closed),
        "params": {
            "n_bridge": n_bridge,
            "bridge_height": float(bridge_height),
            "corner_max_chord": None if corner_max_chord is None else float(corner_max_chord),
            "bridge_ends": ends,
        },
    }


# ---------------------------------------------------------------------------
# d_C diagnostics
# ---------------------------------------------------------------------------


def dynamic_distance(p, u, q, w, C: float):
    """d_C((p, u), (q, w)) = max(|p - q|, C |u - w|), vectorized over rows (the last axis is the vector axis)."""
    dp = np.linalg.norm(np.asarray(p, dtype=np.float64) - np.asarray(q, dtype=np.float64), axis=-1)
    du = np.linalg.norm(np.asarray(u, dtype=np.float64) - np.asarray(w, dtype=np.float64), axis=-1)
    return np.maximum(dp, C * du)


def _consecutive_distances(positions: np.ndarray, tangents: np.ndarray, C: float, closed: bool):
    if closed:
        q, w = np.roll(positions, -1, axis=0), np.roll(tangents, -1, axis=0)
        p, u = positions, tangents
    else:
        p, u, q, w = positions[:-1], tangents[:-1], positions[1:], tangents[1:]
    dp = np.linalg.norm(p - q, axis=1)
    du = C * np.linalg.norm(u - w, axis=1)
    return np.maximum(dp, du), dp, du


def consecutive_bound(positions, tangents, C: float, closed: bool = False, kind=None) -> dict:
    """Maximum d_C distance between consecutive samples, the curve-resolution bound h.

    With ``closed=True`` the pair (last sample, first sample) is included. Returns a dict with ``max``, ``index`` (the pair is ``index`` and ``next_index``), ``next_index``, ``kinds`` (the kinds of the two samples as a tuple of ints if ``kind`` is given, else None), ``position_part`` (|p - q| of that pair) and ``direction_part`` (C |u - w| of that pair).
    """
    positions = np.asarray(positions, dtype=np.float64)
    tangents = np.asarray(tangents, dtype=np.float64)
    if positions.shape != tangents.shape or positions.ndim != 2 or len(positions) < 2:
        raise ValueError("positions and tangents must have the same shape (N, d) with N >= 2")
    distances, dp, du = _consecutive_distances(positions, tangents, C, closed)
    index = int(np.argmax(distances))
    next_index = (index + 1) % len(positions)
    kinds = None
    if kind is not None:
        kind = np.asarray(kind)
        kinds = (int(kind[index]), int(kind[next_index]))
    return {
        "max": float(distances[index]),
        "index": index,
        "next_index": next_index,
        "kinds": kinds,
        "position_part": float(dp[index]),
        "direction_part": float(du[index]),
    }


def nonlocal_min_distance(
    positions,
    tangents,
    C: float,
    window: float,
    closed: bool = True,
    chunk: int = 2000,
    return_index: bool = False,
):
    """For each sample, the minimum d_C distance to the samples farther than ``window`` along the curve.

    The separation of samples i and j is the d_C length of the sampled polygon between them, |L_i - L_j| with L the cumulative sum of consecutive d_C distances. For a closed curve it is the shorter of the two ways around, with the closing pair (last, first) included in the total length. Sample j is admissible for sample i if the separation exceeds ``window``.

    Returns an array (N,), with ``inf`` where no sample is admissible. With ``return_index=True`` returns ``(distances, indices)``, where ``indices`` holds the minimizing sample or -1.

    Brute force over chunks of rows. Three float64 work arrays of shape (chunk, N) are held at once, and ``chunk`` is reduced when they would exceed 1.5 GB, so N = 30000 stays below 2 GB.
    """
    positions = np.asarray(positions, dtype=np.float64)
    tangents = np.asarray(tangents, dtype=np.float64)
    if positions.shape != tangents.shape or positions.ndim != 2:
        raise ValueError("positions and tangents must have the same shape (N, d)")
    n_samples, dim = positions.shape
    if n_samples < 2:
        raise ValueError("at least two samples are needed")
    steps, _, _ = _consecutive_distances(positions, tangents, C, closed)
    if closed:
        cumulative = np.concatenate([[0.0], np.cumsum(steps[:-1])])
        total = float(np.sum(steps))
    else:
        cumulative = np.concatenate([[0.0], np.cumsum(steps)])
        total = None

    chunk = int(max(1, min(chunk, NONLOCAL_WORK_BYTES // (3 * 8 * n_samples))))
    result = np.full(n_samples, np.inf)
    arg = np.full(n_samples, -1, dtype=np.int64)
    for start in range(0, n_samples, chunk):
        stop = min(start + chunk, n_samples)
        rows = stop - start
        dist_p = np.zeros((rows, n_samples))
        dist_u = np.zeros((rows, n_samples))
        work = np.empty((rows, n_samples))
        for k in range(dim):
            np.subtract(positions[start:stop, k, None], positions[None, :, k], out=work)
            work *= work
            dist_p += work
            np.subtract(tangents[start:stop, k, None], tangents[None, :, k], out=work)
            work *= work
            dist_u += work
        np.sqrt(dist_p, out=dist_p)
        np.sqrt(dist_u, out=dist_u)
        dist_u *= C
        np.maximum(dist_p, dist_u, out=dist_p)
        # Separation along the curve, in ``work``.
        np.subtract(cumulative[start:stop, None], cumulative[None, :], out=work)
        np.abs(work, out=work)
        if closed:
            np.subtract(total, work, out=dist_u)
            np.minimum(work, dist_u, out=work)
        dist_p[work <= window] = np.inf
        best = np.argmin(dist_p, axis=1)
        values = dist_p[np.arange(rows), best]
        result[start:stop] = values
        arg[start:stop] = np.where(np.isfinite(values), best, -1)
    if return_index:
        return result, arg
    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _summary(values: np.ndarray) -> str:
    return f"min={values.min():.9g} mean={values.mean():.9g} max={values.max():.9g}"


def write_lift(out_dir, base: str, lift: dict, meta: dict | None = None) -> dict:
    """Write a lift to ``out_dir`` and return the paths written.

    Files: ``<base>_positions.csv`` and ``<base>_tangents.csv`` (space-delimited, one sample per row, 17 significant digits, the format the Julia drivers read), ``<base>.npz`` (positions, tangents, kind, t_phys, piece, s_bridge, the seam arrays seam_jump, seam_side, seam_angle, seam_chord, seam_n_corner, and meta_json) and ``<base>_report.txt`` (sample counts by kind, seam angle and chord summaries per side, and the consecutive bound for each C in ``meta["C_values"]``, or for ``meta["C"]``, if present).

    ``out_dir`` is created if needed. Raises FileExistsError, before writing anything, if one of the four files exists. ``meta`` must be JSON serializable (NumPy scalars and arrays are converted).
    """
    out_dir = Path(out_dir)
    meta = dict(meta or {})
    paths = {
        "positions": out_dir / f"{base}_positions.csv",
        "tangents": out_dir / f"{base}_tangents.csv",
        "npz": out_dir / f"{base}.npz",
        "report": out_dir / f"{base}_report.txt",
    }
    for path in paths.values():
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")

    positions = np.asarray(lift["positions"], dtype=np.float64)
    tangents = np.asarray(lift["tangents"], dtype=np.float64)
    kind = np.asarray(lift["kind"], dtype=np.uint8)
    closed = bool(lift.get("closed", False))
    seams = list(lift.get("seam_angles", []))
    params = dict(lift.get("params", {}))
    counts = {name: int(np.sum(kind == value)) for value, name in KIND_NAMES.items()}

    c_values = meta.get("C_values")
    if c_values is None and "C" in meta:
        c_values = [meta["C"]]
    c_values = [float(c) for c in (c_values or [])]

    report = [
        "Exact-suspension unit-direction lift",
        f"base={base}",
        f"samples={len(positions)}",
        f"dimension={positions.shape[1]}",
        f"closed={closed}",
    ]
    report += [f"{key}={value}" for key, value in params.items()]
    report += [f"samples_{name}={count}" for name, count in counts.items()]
    report.append(f"seams={len(seams)}")
    for side in ("arc_to_bridge", "bridge_to_arc"):
        selected = [seam for seam in seams if seam["side"] == side]
        if not selected:
            continue
        angles = np.array([seam["angle"] for seam in selected])
        chords = np.array([seam["chord"] for seam in selected])
        corners = np.array([seam.get("n_corner", 0) for seam in selected])
        report.append(f"seam_angle_rad {side}: {_summary(angles)}")
        report.append(f"seam_chord {side}: {_summary(chords)}")
        report.append(f"corner_samples_per_seam {side}: min={corners.min()} max={corners.max()}")
    bounds = {}
    for c in c_values:
        bound = consecutive_bound(positions, tangents, c, closed=closed, kind=kind)
        bounds[repr(c)] = bound
        names = "->".join(KIND_NAMES[k] for k in bound["kinds"])
        report.append(
            f"consecutive_bound C={c:.9g}: max={bound['max']:.9g} index={bound['index']} kinds={names} "
            f"position_part={bound['position_part']:.9g} direction_part={bound['direction_part']:.9g}"
        )

    full_meta = {
        **meta,
        "base": base,
        "closed": closed,
        "lift_params": params,
        "sample_counts": counts,
        "n_samples": int(len(positions)),
        "dimension": int(positions.shape[1]),
        "consecutive_bound": bounds,
    }
    meta_json = json.dumps(full_meta, default=_json_default)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(paths["positions"], "x") as handle:
        np.savetxt(handle, positions, delimiter=" ", fmt="%.17g")
    with open(paths["tangents"], "x") as handle:
        np.savetxt(handle, tangents, delimiter=" ", fmt="%.17g")
    with open(paths["npz"], "xb") as handle:
        np.savez_compressed(
            handle,
            positions=positions,
            tangents=tangents,
            kind=kind,
            t_phys=np.asarray(lift["t_phys"], dtype=np.float64),
            piece=np.asarray(lift["piece"], dtype=np.int64),
            s_bridge=np.asarray(lift.get("s_bridge", np.full(len(positions), np.nan)), dtype=np.float64),
            seam_jump=np.array([seam["jump"] for seam in seams], dtype=np.int64),
            seam_side=np.array([seam["side"] for seam in seams], dtype="U13"),
            seam_angle=np.array([seam["angle"] for seam in seams], dtype=np.float64),
            seam_chord=np.array([seam["chord"] for seam in seams], dtype=np.float64),
            seam_n_corner=np.array([seam.get("n_corner", 0) for seam in seams], dtype=np.int64),
            meta_json=meta_json,
        )
    with open(paths["report"], "x") as handle:
        handle.write("\n".join(report) + "\n")
    return {key: str(path) for key, path in paths.items()}
