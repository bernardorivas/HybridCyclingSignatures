#!/usr/bin/env python3
"""Tests for exact_suspension_lib.py. Plain asserts; run as a script with the project Python.

    .venv/bin/python experiments_planned/test_exact_suspension_lib.py

The write_lift test creates a new temporary directory (under TMPDIR if set) and leaves it in place.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
for extra in (HERE, CODE_ROOT / "period_doubling", CODE_ROOT):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import exact_suspension_lib as lib  # noqa: E402
from compass import _vector_field  # noqa: E402
from export_exact_suspension_control import build_analytic_lift, load_hybrid_npz  # noqa: E402

NPZ = CODE_ROOT / "period_doubling" / "data" / "compass_gait" / "compass_period1.npz"


def random_unit(rng, d):
    v = rng.normal(size=d)
    return v / np.linalg.norm(v)


def unit_at_angle(u, e, theta):
    """Unit vector at angle theta from u in the plane of the orthonormal pair (u, e)."""
    return np.cos(theta) * u + np.sin(theta) * e


def orthonormal_pair(rng, d):
    u = random_unit(rng, d)
    e = rng.normal(size=d)
    e -= np.dot(e, u) * u
    return u, e / np.linalg.norm(e)


def compass_orbit():
    meta = json.loads(str(np.load(NPZ, allow_pickle=False)["meta_json"]))
    phi = float(meta["phi"])
    return lib.orbit_from_npz(NPZ, lambda x: _vector_field(0.0, x, phi))


def test_seam_angle_and_slerp():
    rng = np.random.default_rng(0)
    for d in (2, 3, 5):
        for theta in (1e-13, 1e-9, 1e-4, 0.3, 1.0, 2.5, np.pi - 1e-3, np.pi - 2e-6):
            u, e = orthonormal_pair(rng, d)
            w = unit_at_angle(u, e, theta)
            w /= np.linalg.norm(w)
            measured = lib.seam_angle(u, w)
            assert abs(measured - theta) <= 1e-9 * max(theta, 1e-7) + 1e-15, (d, theta, measured)
            s = np.linspace(0.0, 1.0, 13)
            path = lib.slerp(u, w, s)
            assert path.shape == (13, d)
            assert np.array_equal(path[0], u) and np.array_equal(path[-1], w)
            assert np.all(np.isfinite(path))
            assert np.max(np.abs(np.linalg.norm(path, axis=1) - 1.0)) < 1e-14
            steps = np.array([lib.seam_angle(path[k], path[k + 1]) for k in range(12)])
            # Constant speed: every step has angle theta / 12.
            assert np.max(np.abs(steps - measured / 12.0)) <= 1e-9 * measured + 1e-15, (d, theta, steps)
            # Scalar argument.
            mid = lib.slerp(u, w, 0.5)
            assert mid.shape == (d,)
            assert abs(lib.seam_angle(u, mid) - measured / 2.0) <= 1e-9 * measured + 1e-15
    # Angle zero: the arc is the single point u.
    u = random_unit(rng, 4)
    assert lib.seam_angle(u, u) == 0.0
    assert np.array_equal(lib.slerp(u, u.copy(), np.array([0.0, 0.3, 1.0])), np.tile(u, (3, 1)))
    # Angles above pi - 1e-6 are refused by slerp and reported by seam_angle.
    u, e = orthonormal_pair(rng, 3)
    w = unit_at_angle(u, e, np.pi - 1e-8)
    w /= np.linalg.norm(w)
    assert lib.seam_angle(u, w) > np.pi - 1e-6
    for bad in (w, -u):
        try:
            lib.slerp(u, bad, 0.5)
        except ValueError:
            pass
        else:
            raise AssertionError("slerp accepted an angle above pi - 1e-6")
    # Non-unit input is refused.
    try:
        lib.seam_angle(2.0 * u, u)
    except ValueError:
        pass
    else:
        raise AssertionError("seam_angle accepted a non-unit vector")
    print("ok  seam_angle and slerp: endpoints, unit norm, constant speed, small and large angles")


def test_corner_chord_bound():
    rng = np.random.default_rng(1)
    for theta in (0.0, 1e-9, 0.01, 0.1, 0.7, 1.5707, 2.2, 3.0, np.pi - 1e-5):
        for c in (0.01, 0.05, 0.2, 1.0, 1.999, 2.0, 5.0):
            m = lib.corner_subdivisions(theta, c)
            assert m >= 1
            assert 2.0 * np.sin(theta / (2.0 * m)) <= c
            assert m == 1 or 2.0 * np.sin(theta / (2.0 * (m - 1))) > c, (theta, c, m)
            u, e = orthonormal_pair(rng, 5)
            w = unit_at_angle(u, e, theta)
            w /= np.linalg.norm(w)
            interior = lib.corner_directions(u, w, c)
            assert interior.shape == (m - 1, 5)
            chain = np.vstack([u[None, :], interior, w[None, :]])
            chords = np.linalg.norm(np.diff(chain, axis=0), axis=1)
            assert np.max(chords) <= c + 1e-12, (theta, c, np.max(chords))
            assert np.max(np.abs(np.linalg.norm(chain, axis=1) - 1.0)) < 1e-14
    assert lib.corner_subdivisions(0.0, 0.01) == 1
    print("ok  corner filling: m is minimal and consecutive chords are at most max_chord")


def test_bridge_points():
    rng = np.random.default_rng(2)
    g, rg = rng.normal(size=4), rng.normal(size=4)
    height = 0.7
    s = np.linspace(0.0, 1.0, 11)
    positions, tangents = lib.bridge_points(g, rg, s, height)
    assert positions.shape == (11, 5) and tangents.shape == (11, 5)
    assert np.array_equal(positions[0], np.append(g, 0.0))
    assert np.array_equal(positions[-1], np.append(rg, 0.0))
    assert np.max(np.abs(np.linalg.norm(tangents, axis=1) - 1.0)) < 1e-14
    # Tangent against a centered finite difference of the bridge.
    eps = 1e-6
    inner = s[1:-1]
    plus, _ = lib.bridge_points(g, rg, inner + eps, height)
    minus, _ = lib.bridge_points(g, rg, inner - eps, height)
    fd = (plus - minus) / (2 * eps)
    fd /= np.linalg.norm(fd, axis=1)[:, None]
    assert np.max(np.abs(fd - tangents[1:-1])) < 1e-8
    # End directions.
    d0 = np.append(rg - g, height * np.pi)
    d1 = np.append(rg - g, -height * np.pi)
    assert np.allclose(tangents[0], d0 / np.linalg.norm(d0), atol=1e-15)
    assert np.allclose(tangents[-1], d1 / np.linalg.norm(d1), atol=1e-15)
    print("ok  bridge_points: exact ends, unit tangents, derivative")


def check_lift_invariants(orbit, lift, corner_max_chord):
    positions, tangents, kind = lift["positions"], lift["tangents"], lift["kind"]
    n = orbit.dim
    count = len(positions)
    assert positions.shape == (count, n + 1) and tangents.shape == (count, n + 1)
    assert kind.dtype == np.uint8 and kind.shape == (count,)
    assert lift["t_phys"].shape == (count,) and lift["piece"].shape == (count,)
    assert np.max(np.abs(np.linalg.norm(tangents, axis=1) - 1.0)) < 1e-12
    # Arcs lie in the hyperplane of height 0 and their directions have no height component.
    arc = kind == lib.ARC
    assert np.all(positions[arc, n] == 0.0) and np.all(tangents[arc, n] == 0.0)
    assert int(arc.sum()) == orbit.n_samples
    assert len(lift["seam_angles"]) == 2 * len(orbit.jumps)
    if lift["params"]["bridge_ends"] != "closed":
        return
    # Closed bridge sampling: every change of kind and every corner sample sits at a seam, and the position is exactly continuous there.
    pairs = [(k, k + 1) for k in range(count - 1)]
    if lift["closed"]:
        pairs.append((count - 1, 0))
    seam_pairs = 0
    for a, b in pairs:
        if kind[a] != kind[b] or kind[a] == lib.CORNER:
            seam_pairs += 1
            assert np.array_equal(positions[a], positions[b]), (a, b)
            assert lift["t_phys"][a] == lift["t_phys"][b] or kind[b] == lib.ARC
            if corner_max_chord is not None:
                assert np.linalg.norm(tangents[a] - tangents[b]) <= corner_max_chord + 1e-12
    expected = sum(seam["n_corner"] + 1 for seam in lift["seam_angles"])
    assert seam_pairs == expected, (seam_pairs, expected)
    # Bridge ends equal the jump states, bitwise.
    for i, (g, rg) in enumerate(orbit.jumps):
        rows = np.where((kind == lib.BRIDGE) & (lift["piece"] == i))[0]
        assert np.array_equal(positions[rows[0]], np.append(g, 0.0))
        assert np.array_equal(positions[rows[-1]], np.append(rg, 0.0))
        nxt = (i + 1) % len(orbit.arcs)
        assert np.array_equal(orbit.arcs[i]["x"][-1], g) and np.array_equal(orbit.arcs[nxt]["x"][0], rg)
        impact_time = orbit.arcs[i]["t"][-1]
        belongs = (lift["piece"] == i) & (kind != lib.ARC)
        assert np.all(lift["t_phys"][belongs] == impact_time)


def test_reproduces_existing_script(orbit):
    ts = load_hybrid_npz(NPZ)
    n_bridge, height = 8, 1.0
    old_positions, old_tangents, old_kind = build_analytic_lift(ts, n_bridge, height)
    lift = lib.assemble_lift(orbit, n_bridge, height, corner_max_chord=None, bridge_ends="interior")
    check_lift_invariants(orbit, lift, None)
    n_jumps = len(ts.impact_times)
    assert orbit.meta["n_dropped_duplicates"] == 0
    assert not np.any(np.isin(ts.t, ts.impact_times))
    assert len(orbit.arcs) == n_jumps + 1 and len(orbit.jumps) == n_jumps
    # Documented difference 1: the exact guard and reset states are added to the arcs.
    assert len(lift["positions"]) == len(old_positions) + 2 * n_jumps
    added = (lift["kind"] == lib.ARC) & np.isin(lift["t_phys"], ts.impact_times)
    assert int(added.sum()) == 2 * n_jumps
    keep = ~added
    assert np.array_equal(lift["kind"][keep], old_kind)
    # Positions agree bitwise on bridges and on the stored arc samples.
    assert np.array_equal(lift["positions"][keep], old_positions)
    bridge_new, bridge_old = lift["kind"] == lib.BRIDGE, old_kind == 1
    assert np.array_equal(lift["positions"][bridge_new], old_positions[bridge_old])
    assert int(bridge_new.sum()) == n_bridge * n_jumps
    # Documented difference 2: arc directions come from the vector field, not from the stored v.
    tangent_diff = np.abs(lift["tangents"][keep] - old_tangents)
    max_bridge = float(tangent_diff[old_kind == 1].max())
    max_arc = float(tangent_diff[old_kind == 0].max())
    assert max_bridge < 1e-12 and max_arc < 1e-9, (max_bridge, max_arc)
    print(
        "ok  assemble_lift(interior, no corner filling) reproduces build_analytic_lift on compass_period1: "
        f"positions bitwise equal on {len(old_positions)} samples, {2 * n_jumps} exact endpoints added, "
        f"max |tangent difference| bridges {max_bridge:.3e}, arcs {max_arc:.3e}"
    )
    return {"max_bridge_tangent_diff": max_bridge, "max_arc_tangent_diff": max_arc}


def test_corner_filling_on_compass(orbit):
    results = {}
    n_bridge, height, c = 50, 1.0, 0.05
    interior = lib.assemble_lift(orbit, n_bridge, height, None, "interior")
    closed_ends = lib.assemble_lift(orbit, n_bridge, height, None, "closed")
    filled = lib.assemble_lift(orbit, n_bridge, height, corner_max_chord=c)
    assert filled["params"]["bridge_ends"] == "closed"
    for lift, chord in ((interior, None), (closed_ends, None), (filled, c)):
        check_lift_invariants(orbit, lift, chord)
    assert int((interior["kind"] == lib.CORNER).sum()) == 0
    assert int((closed_ends["kind"] == lib.CORNER).sum()) == 0
    n_corner = int((filled["kind"] == lib.CORNER).sum())
    assert n_corner == sum(seam["n_corner"] for seam in filled["seam_angles"]) and n_corner > 0
    assert len(filled["positions"]) == len(closed_ends["positions"]) + n_corner
    # Removing the corner samples gives the lift with closed bridge ends.
    not_corner = filled["kind"] != lib.CORNER
    assert np.array_equal(filled["positions"][not_corner], closed_ends["positions"])
    assert np.array_equal(filled["tangents"][not_corner], closed_ends["tangents"])
    # Seam angles and chords.
    for side in ("arc_to_bridge", "bridge_to_arc"):
        seams = [seam for seam in filled["seam_angles"] if seam["side"] == side]
        angles = np.array([seam["angle"] for seam in seams])
        chords = np.array([seam["chord"] for seam in seams])
        assert np.allclose(chords, 2.0 * np.sin(angles / 2.0), atol=1e-14)
        results[side] = {
            "n": len(seams),
            "angle_min": float(angles.min()),
            "angle_max": float(angles.max()),
            "chord_min": float(chords.min()),
            "chord_max": float(chords.max()),
            "corner_samples": sorted({seam["n_corner"] for seam in seams}),
        }
        print(
            f"    compass_period1 H={height} {side}: {len(seams)} seams, angle in [{angles.min():.9f}, {angles.max():.9f}] rad, "
            f"chord in [{chords.min():.9f}, {chords.max():.9f}], corner samples per seam {results[side]['corner_samples']} at c={c}"
        )
    # The consecutive bound drops when corner filling is on.
    for C in (1.0, 5.0):
        b_interior = lib.consecutive_bound(interior["positions"], interior["tangents"], C, kind=interior["kind"])
        b_closed = lib.consecutive_bound(closed_ends["positions"], closed_ends["tangents"], C, kind=closed_ends["kind"])
        b_filled = lib.consecutive_bound(filled["positions"], filled["tangents"], C, kind=filled["kind"])
        assert b_filled["max"] < b_closed["max"] and b_filled["max"] < b_interior["max"], (C, b_interior, b_closed, b_filled)
        assert b_closed["kinds"] in ((lib.ARC, lib.BRIDGE), (lib.BRIDGE, lib.ARC))
        results[f"consecutive_bound_C{C:g}"] = {
            "interior": b_interior,
            "closed_ends": b_closed,
            "corner_filled": b_filled,
        }
        print(
            f"    consecutive bound C={C:g}, n_bridge={n_bridge}: interior {b_interior['max']:.6f} {b_interior['kinds']}, "
            f"closed ends {b_closed['max']:.6f} {b_closed['kinds']}, corner filled {b_filled['max']:.6f} {b_filled['kinds']} "
            f"(position part {b_filled['position_part']:.6f}, direction part {b_filled['direction_part']:.6f})"
        )
    # Largest consecutive steps of the corner-filled lift by pair of kinds, as |position step| and |direction chord|.
    kind = filled["kind"]
    dp = np.linalg.norm(np.diff(filled["positions"], axis=0), axis=1)
    du = np.linalg.norm(np.diff(filled["tangents"], axis=0), axis=1)
    for name, mask in (
        ("arc-arc", (kind[:-1] == lib.ARC) & (kind[1:] == lib.ARC)),
        ("bridge-bridge", (kind[:-1] == lib.BRIDGE) & (kind[1:] == lib.BRIDGE)),
        ("seam", (kind[:-1] != kind[1:]) | (kind[:-1] == lib.CORNER)),
    ):
        results[f"max_steps_{name}"] = {"position": float(dp[mask].max()), "direction_chord": float(du[mask].max())}
        print(f"    corner-filled lift, {name} pairs: max position step {dp[mask].max():.6f}, max direction chord {du[mask].max():.6f}")
    assert results["max_steps_seam"]["position"] == 0.0 and results["max_steps_seam"]["direction_chord"] <= c + 1e-12
    print("ok  corner filling on compass_period1: unit norms, exact seam positions, chord bound, smaller consecutive bound")
    return results


def test_closed_orbit(orbit):
    cycle = lib.restrict_orbit(orbit, first_arc=1, n_arcs=1, closed=True)
    assert cycle.closed and len(cycle.arcs) == 1 and len(cycle.jumps) == 1
    assert cycle.meta["closure_defect"] <= 1e-6
    lift = lib.assemble_lift(cycle, 40, 1.0, corner_max_chord=0.05)
    check_lift_invariants(cycle, lift, 0.05)
    assert lift["closed"]
    # The last sample is a corner or bridge sample at (r(g), 0), which is the first arc sample.
    assert np.array_equal(lift["positions"][-1], lift["positions"][0])
    assert np.linalg.norm(lift["tangents"][-1] - lift["tangents"][0]) <= 0.05 + 1e-12
    open_bound = lib.consecutive_bound(lift["positions"], lift["tangents"], 5.0, closed=False, kind=lift["kind"])
    closed_bound = lib.consecutive_bound(lift["positions"], lift["tangents"], 5.0, closed=True, kind=lift["kind"])
    assert closed_bound["max"] >= open_bound["max"]
    # The last arc of an archive orbit ends without an impact, so it cannot be closed. A mid-arc start does not close either.
    try:
        lib.restrict_orbit(orbit, first_arc=len(orbit.arcs) - 1, n_arcs=1, closed=True)
    except ValueError:
        pass
    else:
        raise AssertionError("an arc without a final jump was closed")
    shifted = lib.HybridOrbit(
        arcs=[{key: orbit.arcs[0][key][3:] for key in ("t", "x", "v")}] + orbit.arcs[1:3],
        jumps=orbit.jumps[:2],
        closed=False,
        meta={},
    )
    try:
        lib.restrict_orbit(shifted, first_arc=0, n_arcs=1, closed=True)
    except ValueError:
        pass
    else:
        raise AssertionError("an orbit that does not close was accepted as closed")
    # A hand-built orbit whose arc end differs from the guard state is refused.
    broken = lib.HybridOrbit(
        arcs=[{key: orbit.arcs[0][key][:-1] for key in ("t", "x", "v")}, orbit.arcs[1]],
        jumps=orbit.jumps[:1],
        closed=False,
        meta={},
    )
    try:
        lib.assemble_lift(broken, 8)
    except ValueError:
        pass
    else:
        raise AssertionError("an arc that does not end at its guard state was accepted")
    print(f"ok  closed period-1 orbit from restrict_orbit: closure defect {cycle.meta['closure_defect']:.3e}, {len(lift['positions'])} samples")
    return cycle, lift


def test_orbit_from_segments():
    from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel
    from chyll_v2.cycling_signature.export.prepare_rimless_lift import LIMIT_CYCLE_IC, simulate_limit_cycle

    system = RimlessWheel()
    kwargs = dict(max_time=50.0, max_step=0.01, rtol=1e-8, atol=1e-10)
    segments, jump_pairs = simulate_limit_cycle(system=system, x0=LIMIT_CYCLE_IC, n_impacts=40, **kwargs)
    assert len(segments) == 40 and len(jump_pairs) == 40
    # Open orbit: a one-point arc is appended at the last reset state.
    open_orbit = lib.orbit_from_segments(segments, jump_pairs, system.base_vector_field)
    assert not open_orbit.closed and len(open_orbit.arcs) == 41 and len(open_orbit.jumps) == 40
    assert open_orbit.meta["appended_terminal_arc"] and open_orbit.meta["time_source"] == "estimated"
    assert len(open_orbit.arcs[-1]["x"]) == 1
    lift = lib.assemble_lift(open_orbit, 20, 0.5, corner_max_chord=0.1)
    check_lift_invariants(open_orbit, lift, 0.1)
    assert np.all(np.diff(lift["t_phys"]) >= 0.0)
    # Closed orbit: restart on the converged cycle and take one stride.
    x0 = jump_pairs[-1][1]
    segments1, jump_pairs1 = simulate_limit_cycle(system=system, x0=x0, n_impacts=1, **kwargs)
    cycle = lib.orbit_from_segments(segments1, jump_pairs1, system.base_vector_field, closed=True)
    assert cycle.closed and len(cycle.arcs) == 1 and len(cycle.jumps) == 1
    assert np.array_equal(cycle.jumps[0][1], cycle.arcs[0]["x"][0])
    lift = lib.assemble_lift(cycle, 20, 0.5, corner_max_chord=0.1)
    check_lift_invariants(cycle, lift, 0.1)
    # Estimated time of one stride against the integrator.
    from scipy.integrate import solve_ivp

    event = lambda t, y: system.is_guard_hit(t, y)  # noqa: E731
    event.terminal = True
    event.direction = system.guard_direction
    sol = solve_ivp(lambda t, y: system.base_vector_field(y), (0.0, 50.0), x0, events=event, max_step=0.01, rtol=1e-8, atol=1e-10)
    period_error = abs(cycle.arcs[0]["t"][-1] - sol.t[-1])
    assert period_error < 1e-4, period_error
    # Supplied times are used as given.
    timed = lib.orbit_from_segments([sol.y.T.copy()], [(sol.y[:, -1].copy(), system.reset_map(sol.y[:, -1]))], system.base_vector_field, closed=True, times=[sol.t])
    assert timed.meta["time_source"] == "supplied" and np.array_equal(timed.arcs[0]["t"], sol.t)
    # A stride that does not close is refused.
    try:
        lib.orbit_from_segments(segments[:1], jump_pairs[:1], system.base_vector_field, closed=True, closure_tol=1e-12)
    except ValueError:
        pass
    else:
        raise AssertionError("an orbit that does not close was accepted as closed")
    angles = {side: max(s["angle"] for s in lift["seam_angles"] if s["side"] == side) for side in ("arc_to_bridge", "bridge_to_arc")}
    print(
        f"ok  orbit_from_segments on the rimless wheel: closure defect {cycle.meta['closure_defect']:.3e}, "
        f"estimated stride time off by {period_error:.3e}, seam angles at H=0.5 {angles}"
    )


def test_distances():
    rng = np.random.default_rng(3)
    count, d, C = 257, 3, 0.8
    angle = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    positions = np.column_stack([np.cos(angle), np.sin(2 * angle), 0.3 * np.sin(angle)]) + 0.01 * rng.normal(size=(count, d))
    tangents = rng.normal(size=(count, d))
    tangents /= np.linalg.norm(tangents, axis=1)[:, None]
    # dynamic_distance against the definition.
    i, j = 5, 100
    expected = max(np.linalg.norm(positions[i] - positions[j]), C * np.linalg.norm(tangents[i] - tangents[j]))
    assert lib.dynamic_distance(positions[i], tangents[i], positions[j], tangents[j], C) == expected
    rows = lib.dynamic_distance(positions[:-1], tangents[:-1], positions[1:], tangents[1:], C)
    assert rows.shape == (count - 1,)
    bound = lib.consecutive_bound(positions, tangents, C)
    assert bound["max"] == rows.max() and bound["index"] == int(np.argmax(rows)) and bound["kinds"] is None
    closing = lib.dynamic_distance(positions[-1], tangents[-1], positions[0], tangents[0], C)
    assert lib.consecutive_bound(positions, tangents, C, closed=True)["max"] == max(rows.max(), closing)
    # nonlocal_min_distance against a direct double loop.
    full = np.array([[lib.dynamic_distance(positions[a], tangents[a], positions[b], tangents[b], C) for b in range(count)] for a in range(count)])
    for closed in (True, False):
        steps = np.append(rows, closing) if closed else rows
        cumulative = np.concatenate([[0.0], np.cumsum(rows)])
        total = steps.sum()
        for window in (0.0, 0.7, 5.0, 1e9):
            expected = np.full(count, np.inf)
            for a in range(count):
                sep = np.abs(cumulative[a] - cumulative)
                if closed:
                    sep = np.minimum(sep, total - sep)
                ok = sep > window
                if ok.any():
                    expected[a] = full[a, ok].min()
            for chunk in (7, 2000):
                got, index = lib.nonlocal_min_distance(positions, tangents, C, window, closed=closed, chunk=chunk, return_index=True)
                assert np.allclose(got, expected, rtol=1e-13, atol=0.0, equal_nan=False), (closed, window, chunk)
                finite = np.isfinite(got)
                assert np.all(index[~finite] == -1)
                assert np.allclose(full[np.where(finite)[0], index[finite]], got[finite], rtol=1e-13)
    assert np.all(np.isinf(lib.nonlocal_min_distance(positions, tangents, C, 1e9)))
    print("ok  dynamic_distance, consecutive_bound, nonlocal_min_distance against direct computation")


def test_orbit_from_npz_duplicates():
    """A stored sample at an impact time is the reset state and is not duplicated."""
    out_root = Path(tempfile.mkdtemp(prefix="exact_suspension_lib_test_"))
    # Constant vector field (1, 0) on the strip 0 <= x_0 <= 1 with reset (1, y) -> (0, y + 0.5): impacts at t = 1, 2.
    t = np.linspace(0.0, 2.5, 11)
    x = np.column_stack([t % 1.0, 0.5 * np.floor(t)])
    impact_times = np.array([1.0, 2.0])
    jump_minus = np.array([[1.0, 0.0], [1.0, 0.5]])
    jump_plus = np.array([[0.0, 0.5], [0.0, 1.0]])
    path = out_root / "strip.npz"
    np.savez(path, t=t, x=x, v=np.tile([1.0, 0.0], (len(t), 1)), impact_times=impact_times, jump_minus=jump_minus, jump_plus=jump_plus, meta_json=json.dumps({"dt": 0.25}))
    orbit = lib.orbit_from_npz(path, lambda state: np.array([1.0, 0.0]))
    assert orbit.meta["n_dropped_duplicates"] == 2
    assert [len(arc["x"]) for arc in orbit.arcs] == [5, 5, 3]
    assert np.array_equal(orbit.arcs[1]["t"], [1.0, 1.25, 1.5, 1.75, 2.0])
    assert np.array_equal(orbit.arcs[1]["x"][0], jump_plus[0]) and np.array_equal(orbit.arcs[1]["x"][-1], jump_minus[1])
    lift = lib.assemble_lift(orbit, 5, 1.0, corner_max_chord=0.1)
    check_lift_invariants(orbit, lift, 0.1)
    # Arc direction (1, 0, 0), bridge end directions (-1, 0.5, pi) and (-1, 0.5, -pi), normalized.
    expected = float(np.arccos(-1.0 / np.sqrt(1.25 + np.pi**2)))
    for seam in lift["seam_angles"]:
        assert abs(seam["angle"] - expected) < 1e-14, (seam, expected)
    print("ok  orbit_from_npz: a stored sample equal to a reset state is not duplicated; seam angles match the closed form")


def test_write_lift(cycle, lift):
    out_root = Path(tempfile.mkdtemp(prefix="exact_suspension_lib_test_"))
    out_dir = out_root / "lift"
    paths = lib.write_lift(out_dir, "compass_period1_cycle", lift, {**cycle.meta, "C_values": [1.0, 5.0]})
    for path in paths.values():
        assert Path(path).is_file()
    positions = np.loadtxt(paths["positions"])
    tangents = np.loadtxt(paths["tangents"])
    assert np.array_equal(positions, lift["positions"]) and np.array_equal(tangents, lift["tangents"])
    with np.load(paths["npz"], allow_pickle=False) as archive:
        for key in ("positions", "tangents", "kind", "t_phys", "piece"):
            assert np.array_equal(archive[key], lift[key]), key
        meta = json.loads(str(archive["meta_json"]))
        assert meta["closed"] is True and meta["lift_params"]["corner_max_chord"] == 0.05
        assert len(archive["seam_angle"]) == len(lift["seam_angles"])
    report = Path(paths["report"]).read_text()
    assert "samples_corner=" in report and "consecutive_bound C=5" in report and "seam_angle_rad arc_to_bridge" in report
    try:
        lib.write_lift(out_dir, "compass_period1_cycle", lift, {})
    except FileExistsError:
        pass
    else:
        raise AssertionError("write_lift overwrote existing files")
    print(f"ok  write_lift: CSV round trip is exact, existing files are not overwritten ({out_dir})")


def main() -> int:
    test_seam_angle_and_slerp()
    test_corner_chord_bound()
    test_bridge_points()
    test_distances()
    test_orbit_from_npz_duplicates()
    orbit = compass_orbit()
    summary = {"reproduction": test_reproduces_existing_script(orbit)}
    summary["compass_period1"] = test_corner_filling_on_compass(orbit)
    cycle, lift = test_closed_orbit(orbit)
    test_orbit_from_segments()
    test_write_lift(cycle, lift)
    print("all tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
