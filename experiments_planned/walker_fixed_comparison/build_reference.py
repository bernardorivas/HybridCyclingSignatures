#!/usr/bin/env python3
"""Step 1 of the walker fixed-comparison experiment: reference sets from the exact periodic orbits.

Rules: `outputs/walker_fixed_comparison_2026-11-18/PROTOCOL.md`, Step 1. This script reads no stored lift: it uses the simulator classes, the exporter's simulation of the initial transient (compass initial guess only), and the checkpoints.

Run from ``code/``:
    OMP_NUM_THREADS=1 .venv/bin/python experiments_planned/walker_fixed_comparison/build_reference.py
Writes ``outputs/walker_fixed_comparison_2026-11-18/<run>/reference/`` for the four runs and refuses to overwrite.
"""
from __future__ import annotations

import datetime as _dt
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
PLANNED = HERE.parent
CODE_ROOT = PLANNED.parent
sys.path.insert(0, str(CODE_ROOT))

from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402
from chyll_v2.cycling_signature.export import prepare_rimless_lift as exporter  # noqa: E402  (read-only import)

OUT_ROOT = PLANNED / "outputs" / "walker_fixed_comparison_2026-11-18"
RUNS = CODE_ROOT / "chyll_v2" / "runs"

RTOL, ATOL, MAX_STEP, METHOD = 1e-12, 1e-14, 0.005, "DOP853"
DT_ARC = 1e-3
N_BRIDGE = 1000          # s = k / N_BRIDGE, k = 0..N_BRIDGE
DELTA_REF = 0.02
C_METRIC = 0.3
TANGENT_EPS = 1e-12

SYSTEMS = {
    "rimless": {"model": RUNS / "rimless_wheel_phaseB_finetune" / "model.pt",
                "config": RUNS / "rimless_wheel_phaseB_finetune" / "config.json"},
    "compass": {"model": RUNS / "compass_gait_phi007" / "model.pt",
                "config": RUNS / "compass_gait_phi007" / "config.json", "phi": 0.07,
                "ic_offset": (-0.27, 0.27, -0.38, -1.09), "n_impacts": 10, "max_time": 5.0, "max_step": 0.01},
}
RUN_SPECS = {
    "rimless_diff": ("rimless", "diff"),
    "rimless_vfield": ("rimless", "vfield"),
    "compass_vfield": ("compass", "vfield"),
    "compass_diff": ("compass", "diff"),
}


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def flow_to_guard(system, x_plus, dense=False, max_time=50.0):
    event = lambda t, y: system.is_guard_hit(t, y)  # noqa: E731
    event.terminal = True
    event.direction = system.guard_direction
    sol = solve_ivp(lambda t, y: system.base_vector_field(y), (0.0, max_time), np.asarray(x_plus, dtype=np.float64),
                    method=METHOD, events=event, dense_output=dense, rtol=RTOL, atol=ATOL, max_step=MAX_STEP)
    if sol.status != 1:
        raise RuntimeError("no guard event")
    tau = float(sol.t_events[0][0])
    x_minus = np.array(sol.y_events[0][0], dtype=np.float64)
    return tau, x_minus, (sol.sol if dense else None)


# ---------------------------------------------------------------------------
# Periodic orbits
# ---------------------------------------------------------------------------

def rimless_orbit(system: RimlessWheel) -> dict:
    c = system.omega_restitution
    delta = np.cos(system.theta_reset) - np.cos(system.theta_guard)
    omega_closed = c * np.sqrt(2.0 * delta / (1.0 - c * c))

    def P(omega):
        _, x_minus, _ = flow_to_guard(system, np.array([system.theta_reset, omega]))
        return float(system.reset_map(x_minus)[1])

    w = omega_closed
    history = []
    for _ in range(20):
        res = P(w) - w
        history.append(abs(res))
        if abs(res) < 1e-15:
            break
        h = 1e-7
        dP = (P(w + h) - P(w - h)) / (2 * h)
        w_new = w - res / (dP - 1.0)
        if abs(w_new - w) < 1e-16:
            w = w_new
            break
        w = w_new
    x_star = np.array([system.theta_reset, w])
    tau, g_star, sol = flow_to_guard(system, x_star, dense=True)
    closure = float(np.linalg.norm(system.reset_map(g_star) - x_star))
    h = 1e-7
    multiplier = (P(w + h) - P(w - h)) / (2 * h)
    return {"x_star": x_star, "g_star": g_star, "tau": tau, "sol": sol, "closure_error": closure,
            "omega_star_newton": float(w), "omega_star_closed_form": float(omega_closed),
            "newton_minus_closed_form": float(w - omega_closed), "residual_history": history,
            "multiplier": float(multiplier)}


def compass_orbit(system: CompassGait, spec: dict) -> dict:
    phi = spec["phi"]
    cfg = exporter.load_config(spec["config"])
    x0 = np.array([-phi, -phi, 0.0, 0.0]) + np.array(spec["ic_offset"])
    _, jump_pairs = exporter.simulate_limit_cycle(system=system, x0=x0, n_impacts=spec["n_impacts"],
                                                  max_time=spec["max_time"], max_step=spec["max_step"],
                                                  rtol=cfg.sim_rtol, atol=cfg.sim_atol)
    guess_state = jump_pairs[-1][1]

    def to_state(y):
        return np.array([y[0], -2.0 * phi - y[0], y[1], y[2]])

    def to_section(x):
        return np.array([x[0], x[2], x[3]])

    def P(y):
        _, x_minus, _ = flow_to_guard(system, to_state(y), max_time=5.0)
        return to_section(system.reset_map(x_minus))

    def jac(y, step=1e-6):
        J = np.zeros((3, 3))
        for k in range(3):
            e = np.zeros(3)
            e[k] = step
            J[:, k] = (P(y + e) - P(y - e)) / (2 * step)
        return J

    y = to_section(guess_state)
    guess_section = y.copy()
    history = []
    best = (np.inf, y.copy())
    for _ in range(20):
        res = P(y) - y
        nrm = float(np.linalg.norm(res))
        history.append(nrm)
        if nrm < best[0]:
            best = (nrm, y.copy())
        if nrm < 5e-15:
            break
        if len(history) >= 3 and history[-1] >= history[-2] and history[-2] < 1e-12:
            break
        y = y - np.linalg.solve(jac(y) - np.eye(3), res)
    y = best[1]
    x_star = to_state(y)
    tau, g_star, sol = flow_to_guard(system, x_star, dense=True, max_time=5.0)
    x_reset = system.reset_map(g_star)
    closure = float(np.linalg.norm(x_reset - x_star))
    mult = np.linalg.eigvals(jac(y))
    return {"x_star": x_star, "g_star": g_star, "tau": tau, "sol": sol, "closure_error": closure,
            "guard_residual_at_g_star": float(g_star[0] + g_star[1] + 2 * phi),
            "post_reset_section_residual": float(x_star[0] + x_star[1] + 2 * phi),
            "initial_guess_section": guess_section.tolist(), "section_point": y.tolist(),
            "residual_history": history, "multipliers_abs": sorted(np.abs(mult).tolist()),
            "multipliers": [complex(m).__repr__() for m in mult]}


# ---------------------------------------------------------------------------
# Reference samples
# ---------------------------------------------------------------------------

def load_nets(model_path: Path, config_path: Path):
    import torch
    from chyll_v2.chyll_v2.networks import CHyLLv2Networks
    torch.set_num_threads(1)
    cfg = exporter.load_config(config_path)
    cfg.device = "cpu"
    nets = CHyLLv2Networks(cfg)
    nets.load_state_dict(exporter.load_state_dict(model_path))
    nets.eval()
    return nets


def dC(a_p, a_u, b_p, b_u):
    return max(float(np.linalg.norm(a_p - b_p)), C_METRIC * float(np.linalg.norm(a_u - b_u)))


def dense_relaxed(orbit: dict):
    tau = orbit["tau"]
    times = np.arange(0.0, tau, DT_ARC)
    if tau - times[-1] < 0.25 * DT_ARC:
        times = times[:-1]
    times = np.append(times, tau)
    arc = orbit["sol"](times).T
    arc[-1] = orbit["g_star"]
    arc[0] = orbit["x_star"]
    s_vals = np.arange(N_BRIDGE + 1) / N_BRIDGE
    x_arc = np.hstack([arc, np.zeros((len(arc), 1))])
    x_bridge = np.hstack([np.tile(orbit["g_star"], (len(s_vals), 1)), s_vals[:, None]])
    x_all = np.vstack([x_arc, x_bridge])
    piece = np.array([0] * len(x_arc) + [1] * len(x_bridge))
    return x_all, piece, times, s_vals


def thin(P, U, piece):
    keep = [0]
    n = len(P)
    for i in range(1, n):
        first_of_piece = piece[i] != piece[i - 1]
        last_of_piece = (i == n - 1) or (piece[i + 1] != piece[i])
        if first_of_piece or last_of_piece:
            keep.append(i)
            continue
        j = keep[-1]
        if dC(P[j], U[j], P[i + 1], U[i + 1]) > DELTA_REF:
            keep.append(i)
    return np.array(sorted(set(keep)))


def build(run: str) -> dict:
    system_key, source = RUN_SPECS[run]
    spec = SYSTEMS[system_key]
    out = OUT_ROOT / run / "reference"
    if (out / "reference.npz").exists():
        raise FileExistsError(out / "reference.npz")
    out.mkdir(parents=True, exist_ok=True)
    started = now()
    if system_key == "rimless":
        system = RimlessWheel()
        orbit = rimless_orbit(system)
    else:
        system = CompassGait(phi=spec["phi"])
        orbit = compass_orbit(system, spec)
    nets = load_nets(spec["model"], spec["config"])
    x_all, piece, times, s_vals = dense_relaxed(orbit)
    z = exporter.model_call(nets.encoder, x_all).astype(np.float64)
    if source == "vfield":
        u, tiny = exporter.vfield_tangents(nets.vfield, z.astype(np.float32), TANGENT_EPS)
        u = u.astype(np.float64)
        u = u / np.linalg.norm(u, axis=1)[:, None]
    else:
        tags = [("arc" if p == 0 else "bridge", 0) for p in piece]
        u, tiny = exporter.tag_aware_finite_difference_tangents(z, tags, TANGENT_EPS)
    # Gluing gap and seam terms of the dense reference.
    gap_pos = float(np.linalg.norm(z[-1] - z[0]))
    closing_dC = dC(z[-1], u[-1], z[0], u[0])
    i_guard = int(np.sum(piece == 0)) - 1
    guard_dC = dC(z[i_guard], u[i_guard], z[i_guard + 1], u[i_guard + 1])
    keep = thin(z, u, piece)
    Q, Uq, pq = z[keep], u[keep], piece[keep]
    steps = np.array([dC(Q[i], Uq[i], Q[i + 1], Uq[i + 1]) for i in range(len(Q) - 1)] + [dC(Q[-1], Uq[-1], Q[0], Uq[0])])
    L = float(steps.sum())
    phase = np.concatenate([[0.0], np.cumsum(steps[:-1])]) / L
    np.savez_compressed(out / "reference.npz", Q=Q, U=Uq, piece=pq, phase=phase, steps=steps, dense_index=keep,
                        x_relaxed=x_all[keep])
    np.savetxt(out / "reference_points.csv", np.hstack([Q, Uq]), delimiter=" ")
    np.savetxt(out / "reference_phase.csv", phase)
    meta = {
        "run": run, "system": system_key, "direction_source": source, "started": started, "finished": now(),
        "integrator": {"method": METHOD, "rtol": RTOL, "atol": ATOL, "max_step": MAX_STEP},
        "orbit": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in orbit.items() if k != "sol"},
        "dense": {"arc_samples": int(np.sum(piece == 0)), "dt_arc": DT_ARC, "bridge_samples": int(np.sum(piece == 1)),
                  "n_bridge_steps": N_BRIDGE, "tiny_tangent_repairs": int(tiny)},
        "gluing_gap_position": gap_pos, "closing_edge_dC_dense": closing_dC, "guard_seam_dC_dense": guard_dC,
        "thinning": {"delta_ref": DELTA_REF, "kept": int(len(Q)), "arc_kept": int(np.sum(pq == 0)), "bridge_kept": int(np.sum(pq == 1))},
        "reference_steps": {"max": float(steps.max()), "argmax": int(steps.argmax()), "closing_edge": float(steps[-1]),
                            "max_excluding_closing": float(steps[:-1].max()), "median": float(np.median(steps))},
        "total_length_L": L, "C": C_METRIC, "latent_dim": int(Q.shape[1]),
    }
    with open(out / "reference_meta.json", "x") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def main(argv) -> int:
    runs = argv[1:] or list(RUN_SPECS)
    for run in runs:
        meta = build(run)
        print(json.dumps({k: meta[k] for k in ("run", "thinning", "reference_steps", "gluing_gap_position", "total_length_L")}))
        print(json.dumps({k: meta["orbit"][k] for k in meta["orbit"] if k in ("closure_error", "newton_minus_closed_form", "multiplier", "multipliers_abs", "residual_history")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
