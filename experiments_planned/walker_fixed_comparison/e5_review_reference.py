#!/usr/bin/env python3
"""Independent review of the E5 fixed-comparison runs, step 1: periodic orbits, dense relaxed samples, encoding,
tag-aware finite-difference directions, thinning, phase, d* and R_P of the reference set.

Written from scratch for the review of 2026-11-19. It imports none of the protocol's scripts (build_reference,
common, select_R, analyze_segments) and none of the exporter's helpers. From the code base it uses only the model
definitions (the simulator classes for the vector field, guard and reset, and the network classes to load the
checkpoint). The worker's reference.npz is read only at the end, for the comparison.

Usage (from code/, single-threaded): python e5_review_reference.py <run> [<run> ...]
Runs: <lane>_<exp>_seed<k>, lane gpu|cpu, exp rimless|phi007, k 1..5.
Writes REV/<run>/my_reference.npz, my_reference_points.csv, my_reference.json (refuses to overwrite).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy.integrate import quad, solve_ivp  # noqa: E402
from scipy.optimize import root  # noqa: E402

HERE = Path(__file__).resolve().parent
PLANNED = HERE.parent
CODE = PLANNED.parent
sys.path.insert(0, str(CODE))

from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402

FX = PLANNED / "outputs" / "walker_fixed_comparison_E5_2026-11-19"
REV = FX / "review_2026-11-19"
LANES = {"gpu": PLANNED / "outputs" / "multiseed_matched_2026-11-17",
         "cpu": PLANNED / "outputs" / "multiseed_matched_cpu_2026-11-17"}
C = 0.3
DT = 1e-3
NB = 1000
DELTA = 0.02
PHI = 0.07


def stamp():
    return dt.datetime.now().astimezone().isoformat(timespec="microseconds")


def spec(run):
    lane, exp, s = run.split("_")
    k = int(s[4:])
    sd = LANES[lane] / exp / f"seed_{k:03d}"
    ck = sd / ("phase_b" if exp == "rimless" else "run")
    base = f"rimless_seed_{k:03d}" if exp == "rimless" else f"compass_phi007_seed_{k:03d}"
    return {"run": run, "lane": lane, "exp": exp, "seed": k, "system": "rimless" if exp == "rimless" else "compass",
            "model": ck / "model.pt", "config": ck / "config.json", "lift": sd / "lift", "base": base}


# ------------------------------------------------------------------ orbits (own numerics)

def guard_event(sysm):
    def ev(t, y):
        return sysm.is_guard_hit(t, y)
    ev.terminal = True
    ev.direction = sysm.guard_direction
    return ev


def flow(sysm, x0, t_eval=None, tmax=10.0):
    sol = solve_ivp(lambda t, y: sysm.base_vector_field(y), (0.0, tmax), np.asarray(x0, float), method="Radau",
                    rtol=1e-12, atol=1e-14, max_step=1e-3, events=guard_event(sysm), dense_output=True)
    if len(sol.t_events[0]) != 1:
        raise RuntimeError("guard not reached exactly once")
    return float(sol.t_events[0][0]), np.array(sol.y_events[0][0]), sol


def rimless_orbit():
    w = RimlessWheel()
    c, th_r, th_g = w.omega_restitution, w.theta_reset, w.theta_guard
    delta = np.cos(th_r) - np.cos(th_g)
    # energy of theta'' = sin(theta): omega^2/2 + cos(theta) is constant along the arc
    om = c * np.sqrt(2 * delta / (1 - c * c))
    om_minus = np.sqrt(om * om + 2 * delta)
    # period by quadrature of dt = dtheta / omega(theta)
    tau_q, err = quad(lambda th: 1.0 / np.sqrt(om * om + 2 * (np.cos(th_r) - np.cos(th))), th_r, th_g,
                      epsabs=1e-15, epsrel=1e-14, limit=200)
    x_star = np.array([th_r, om])
    tau, g_ev, sol = flow(w, x_star)
    g_star = np.array([th_g, om_minus])
    closure = float(np.linalg.norm(w.reset_map(g_star) - x_star))
    return {"sys": w, "x_star": x_star, "g_star": g_star, "tau": tau, "sol": sol,
            "info": {"omega_star": om, "tau_quadrature": tau_q, "tau_event": tau, "tau_diff": tau - tau_q,
                     "event_minus_exact_guard": (g_ev - g_star).tolist(), "closure": closure,
                     "multiplier_c2": c * c}}


def compass_orbit():
    cg = CompassGait(phi=PHI)
    x = np.array([-(PHI + 0.27), -(PHI - 0.27), -0.38, -1.09])
    for _ in range(12):                     # own transient simulation from the canonical initial condition
        _, gm, _ = flow(cg, x, tmax=5.0)
        x = cg.reset_map(gm)

    def st(y):
        return np.array([y[0], -2 * PHI - y[0], y[1], y[2]])

    def P(y):
        _, gm, _ = flow(cg, st(y), tmax=5.0)
        xp = cg.reset_map(gm)
        return np.array([xp[0], xp[2], xp[3]])

    y0 = np.array([x[0], x[2], x[3]])
    r = root(lambda y: P(y) - y, y0, method="hybr", options={"xtol": 1e-14})
    y = r.x
    x_star = st(y)
    tau, g_star, sol = flow(cg, x_star, tmax=5.0)
    closure = float(np.linalg.norm(cg.reset_map(g_star) - x_star))
    J = np.zeros((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1e-6
        J[:, k] = (P(y + e) - P(y - e)) / 2e-6
    mult = np.linalg.eigvals(J)
    return {"sys": cg, "x_star": x_star, "g_star": g_star, "tau": tau, "sol": sol,
            "info": {"section_point": y.tolist(), "root_success": bool(r.success), "closure": closure,
                     "guard_residual": float(g_star[0] + g_star[1] + 2 * PHI), "tau": tau,
                     "multipliers_abs": sorted(np.abs(mult).tolist())}}


def dense(orb):
    tau = orb["tau"]
    k = int(np.floor(tau / DT))
    times = np.arange(k + 1) * DT
    if times[-1] >= tau:
        times = times[:-1]
    times = np.append(times, tau)
    arc = orb["sol"].sol(times).T.copy()
    arc[0] = orb["x_star"]
    arc[-1] = orb["g_star"]
    s = np.arange(NB + 1) / NB
    xa = np.hstack([arc, np.zeros((len(arc), 1))])
    xb = np.hstack([np.repeat(orb["g_star"][None, :], NB + 1, axis=0), s[:, None]])
    return np.vstack([xa, xb]), np.r_[np.zeros(len(xa), int), np.ones(len(xb), int)], times


# ------------------------------------------------------------------ encoder

def encode(model, config, X):
    import dataclasses

    import torch
    from chyll_v2.chyll_v2.config import CHyLLv2Config
    from chyll_v2.chyll_v2.networks import CHyLLv2Networks
    torch.set_num_threads(1)
    raw = json.loads(Path(config).read_text())
    names = {f.name for f in dataclasses.fields(CHyLLv2Config)}
    cfg = CHyLLv2Config(**{k: v for k, v in raw.items() if k in names})
    cfg.device = "cpu"
    nets = CHyLLv2Networks(cfg)
    nets.load_state_dict(torch.load(model, map_location="cpu", weights_only=True))
    nets.eval()
    with torch.no_grad():
        return nets.encoder(torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))).numpy().astype(np.float64)


def directions(Z, piece):
    """Forward differences inside each piece, the last sample of a piece copying the previous one."""
    U = np.empty_like(Z)
    for p in np.unique(piece):
        idx = np.flatnonzero(piece == p)
        assert np.all(np.diff(idx) == 1) and len(idx) >= 2
        d = Z[idx[1:]] - Z[idx[:-1]]
        U[idx[:-1]] = d
        U[idx[-1]] = d[-1]
    n = np.linalg.norm(U, axis=1)
    assert n.min() > 1e-12, n.min()
    return U / n[:, None]


def dC(p, u, q, w):
    return max(np.sqrt(np.sum((p - q) ** 2)), C * np.sqrt(np.sum((u - w) ** 2)))


def thin(Z, U, piece):
    n = len(Z)
    keep = [0]
    for i in range(1, n):
        if piece[i] != piece[i - 1] or i == n - 1 or piece[i + 1] != piece[i]:
            keep.append(i)
        elif dC(Z[keep[-1]], U[keep[-1]], Z[i + 1], U[i + 1]) > DELTA:
            keep.append(i)
    return np.array(keep)


def pair_dC(P, U, Q, W):
    a = np.sqrt(np.maximum(((P[:, None, :] - Q[None, :, :]) ** 2).sum(-1), 0))
    b = np.sqrt(np.maximum(((U[:, None, :] - W[None, :, :]) ** 2).sum(-1), 0))
    return np.maximum(a, C * b)


def min_arc(ph):
    """Length of the shortest closed arc of R/Z containing the phases."""
    s = np.sort(np.mod(ph, 1.0))
    gaps = np.r_[np.diff(s), s[0] + 1.0 - s[-1]]
    return 1.0 - gaps.max()


def dstar_row(drow, phase):
    """Smallest distance value delta with the phases of {q : d(q) <= delta} not in an open half circle
    (inf if never). The phases of {q : d(q) < rho} then lie in an open half circle iff rho <= delta."""
    vals = np.unique(drow)
    order = np.argsort(drow, kind="stable")
    sd = drow[order]
    ph = phase[order]
    lo, hi = 0, len(vals) - 1
    cnt = lambda v: np.searchsorted(sd, v, side="right")  # noqa: E731
    if min_arc(ph[:cnt(vals[hi])]) < 0.5:
        return np.inf
    while lo < hi:
        mid = (lo + hi) // 2
        if min_arc(ph[:cnt(vals[mid])]) >= 0.5:
            hi = mid
        else:
            lo = mid + 1
    return float(vals[lo])


def main(argv):
    REV.mkdir(parents=True, exist_ok=True)
    orbits = {}
    for run in argv[1:]:
        sp = spec(run)
        out = REV / run
        out.mkdir(exist_ok=True)
        if (out / "my_reference.npz").exists():
            raise FileExistsError(out / "my_reference.npz")
        t0 = stamp()
        if sp["system"] not in orbits:
            orbits[sp["system"]] = rimless_orbit() if sp["system"] == "rimless" else compass_orbit()
        orb = orbits[sp["system"]]
        X, piece, times = dense(orb)
        Z = encode(sp["model"], sp["config"], X)
        U = directions(Z, piece)
        keep = thin(Z, U, piece)
        Q, W, pq = Z[keep], U[keep], piece[keep]
        steps = np.array([dC(Q[i], W[i], Q[(i + 1) % len(Q)], W[(i + 1) % len(Q)]) for i in range(len(Q))])
        L = steps.sum()
        phase = np.r_[0.0, np.cumsum(steps[:-1])] / L
        D = pair_dC(Q, W, Q, W)
        dst = np.array([dstar_row(D[i], phase) for i in range(len(Q))])
        R_P = float(dst.min() / 2)
        np.savez_compressed(out / "my_reference.npz", Q=Q, W=W, piece=pq, phase=phase, steps=steps, keep=keep,
                            X=X[keep], dstar=dst, Zdense=Z, Udense=U, piece_dense=piece)
        np.savetxt(out / "my_reference_points.csv", np.hstack([Q, W]), delimiter=" ")
        # comparison with the worker's reference set
        wr = np.load(FX / "runs" / run / "reference" / "reference.npz")
        same_keep = len(keep) == len(wr["dense_index"]) and bool(np.array_equal(keep, wr["dense_index"]))
        cmp = {"kept_mine": int(len(keep)), "kept_worker": int(len(wr["dense_index"])), "same_kept_indices": same_keep}
        if same_keep:
            cmp.update({"max_abs_Q": float(np.abs(Q - wr["Q"]).max()), "max_abs_U": float(np.abs(W - wr["U"]).max()),
                        "max_abs_phase": float(np.abs(phase - wr["phase"]).max()),
                        "max_abs_steps": float(np.abs(steps - wr["steps"]).max()),
                        "max_abs_relaxed_input": float(np.abs(X[keep] - wr["x_relaxed"]).max())})
        wd = np.load(FX / "runs" / run / "reference" / "dstar_reference.npy")
        if same_keep:
            cmp["max_abs_dstar"] = float(np.abs(dst - wd).max())
        Yw = json.load(open(FX / "runs" / run / "Y.json"))
        cmp["R_P_mine"], cmp["R_P_worker"] = R_P, Yw["R_P"]
        # stored lift: largest distance to my reference set and bound h (information)
        res = {"run": run, "started": t0, "finished": stamp(), "orbit": orb["info"], "x_star": orb["x_star"].tolist(),
               "g_star": orb["g_star"].tolist(), "dense_arc": int(np.sum(piece == 0)), "dense_bridge": int(np.sum(piece == 1)),
               "gap_position": float(np.linalg.norm(Z[np.flatnonzero(piece == 1)[-1]] - Z[0])),
               "closing_edge_dC": float(steps[-1]), "max_step": float(steps.max()), "R_P": R_P,
               "argmin_dstar": int(dst.argmin()), "comparison_with_worker": cmp}
        with open(out / "my_reference.json", "x") as fh:
            json.dump(res, fh, indent=1)
        print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
