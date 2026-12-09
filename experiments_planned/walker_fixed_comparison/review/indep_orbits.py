#!/usr/bin/env python3
"""Independent check (review r2-rev) of the reference orbits and reference sets of the walker fixed-comparison run.

Written from scratch by the reviewer. Uses only the simulator classes, the checkpoints and the exporter's model-loading and
simulation helpers (the code that produced the stored lifts), never the worker's scripts.
1. Rimless wheel: fixed point by Brent's method on P(omega) - omega with the Radau integrator, the closed form, the
   multiplier c^2, and the period by quadrature of the energy integral.
2. Compass gait at phi = 0.07: fixed point by scipy.optimize.root (hybr) with the Radau integrator, multipliers from a
   central-difference Jacobian with step 1e-5.
3. Reference sets: my own dense samples of one period (arc time step 1e-3, bridge s step 1e-3) encoded by the checkpoint,
   with directions from the run's source; distance of every dense sample to the worker's reference set Q, and of every
   point of Q to my dense samples.
4. Compass transient: physical distance of the exporter's simulated trajectory (the stored lift's arcs and bridges, in
   storage order) to the periodic orbit.
Writes outputs/walker_fixed_comparison_2026-11-18/review_r2-rev/indep_orbits.json (refuses to overwrite).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy.integrate import quad, solve_ivp  # noqa: E402
from scipy.optimize import brentq, root  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
sys.path.insert(0, str(CODE))
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402
from chyll_v2.cycling_signature.export import prepare_rimless_lift as ex  # noqa: E402

OUT = CODE / "experiments_planned/outputs/walker_fixed_comparison_2026-11-18"
REV = OUT / "review_r2-rev"
C = 0.3
TOL = dict(method="Radau", rtol=1e-11, atol=1e-13, max_step=0.002)


def to_guard(sys_, x, dense=False, T=60.0):
    ev = lambda t, y: sys_.is_guard_hit(t, y)  # noqa: E731
    ev.terminal = True
    ev.direction = sys_.guard_direction
    sol = solve_ivp(lambda t, y: sys_.base_vector_field(y), (0, T), np.asarray(x, float), events=ev, dense_output=dense, **TOL)
    assert sol.status == 1
    return float(sol.t_events[0][0]), np.array(sol.y_events[0][0]), sol


def rimless():
    w = RimlessWheel()
    c = w.omega_restitution
    P = lambda om: w.reset_map(to_guard(w, [w.theta_reset, om])[1])[1]  # noqa: E731
    om = brentq(lambda o: P(o) - o, 0.3, 1.2, xtol=1e-15, rtol=4 * np.finfo(float).eps)
    closed = c * math.sqrt(2 * (math.cos(w.theta_reset) - math.cos(w.theta_guard)) / (1 - c * c))
    tau_q = quad(lambda th: 1 / math.sqrt(om ** 2 + 2 * (math.cos(w.theta_reset) - math.cos(th))), w.theta_reset, w.theta_guard,
                 epsabs=1e-14, epsrel=1e-13)[0]
    tau, g, sol = to_guard(w, [w.theta_reset, om], dense=True)
    hh = 1e-6
    mult = (P(om + hh) - P(om - hh)) / (2 * hh)
    return {"omega_star": om, "closed_form": closed, "diff": om - closed, "closure": abs(P(om) - om), "tau_integrator": tau,
            "tau_quadrature": tau_q, "multiplier_fd": mult, "c_squared": c * c}, w, np.array([w.theta_reset, om]), g, tau, sol


def compass():
    cg = CompassGait(phi=0.07)
    phi = cg.phi
    st = lambda y: np.array([y[0], -2 * phi - y[0], y[1], y[2]])  # noqa: E731
    sec = lambda x: np.array([x[0], x[2], x[3]])  # noqa: E731
    P = lambda y: sec(cg.reset_map(to_guard(cg, st(y), T=5.0)[1]))  # noqa: E731
    x = np.array([-(phi + 0.27), -(phi - 0.27), -0.38, -1.09])
    for _ in range(12):                      # settle from the canonical initial condition
        x = cg.reset_map(to_guard(cg, x, T=5.0)[1])
    sol = root(lambda y: P(y) - y, sec(x), method="hybr", tol=1e-14)
    y = sol.x
    J = np.zeros((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = 1e-5
        J[:, k] = (P(y + e) - P(y - e)) / 2e-5
    ev = np.linalg.eigvals(J)
    xs = st(y)
    tau, g, dsol = to_guard(cg, xs, dense=True, T=5.0)
    return {"section_point": y.tolist(), "closure": float(np.linalg.norm(P(y) - y)), "tau": tau, "multipliers": [str(v) for v in ev],
            "multipliers_abs": sorted(np.abs(ev).tolist()), "root_success": bool(sol.success)}, cg, xs, g, tau, dsol


def dense_orbit(x_star, g_star, tau, dsol):
    ts = np.arange(0.0, tau, 1e-3)
    arc = dsol.sol(ts).T
    arc = np.vstack([arc, g_star])
    s = np.arange(1001) / 1000.0
    xa = np.hstack([arc, np.zeros((len(arc), 1))])
    xb = np.hstack([np.tile(g_star, (len(s), 1)), s[:, None]])
    return xa, xb


def nets_for(model_dir):
    import torch
    from chyll_v2.chyll_v2.networks import CHyLLv2Networks
    torch.set_num_threads(1)
    cfg = ex.load_config(model_dir / "config.json")
    cfg.device = "cpu"
    nets = CHyLLv2Networks(cfg)
    nets.load_state_dict(ex.load_state_dict(model_dir / "model.pt"))
    nets.eval()
    return nets


def unit(v):
    return v / np.linalg.norm(v, axis=1)[:, None]


def ref_check(run, nets, xa, xb, source):
    za = ex.model_call(nets.encoder, xa).astype(np.float64)
    zb = ex.model_call(nets.encoder, xb).astype(np.float64)
    if source == "vfield":
        ua = unit(ex.model_call(nets.vfield, za.astype(np.float32)).astype(np.float64))
        ub = unit(ex.model_call(nets.vfield, zb.astype(np.float32)).astype(np.float64))
    else:
        da = np.diff(za, axis=0)
        ua = unit(np.vstack([da, da[-1:]]))
        db = np.diff(zb, axis=0)
        ub = unit(np.vstack([db, db[-1:]]))
    Z = np.vstack([np.hstack([za, ua]), np.hstack([zb, ub])])
    Q = np.loadtxt(OUT / run / "reference/reference_points.csv")
    k = Q.shape[1] // 2
    D = np.maximum(cdist(Z[:, :k], Q[:, :k]), C * cdist(Z[:, k:], Q[:, k:]))
    gap = float(np.linalg.norm(zb[-1] - za[0]))
    return {"dense_samples": len(Z), "max_dist_dense_to_Q": float(D.min(1).max()), "max_dist_Q_to_dense": float(D.min(0).max()),
            "gluing_gap_position": gap}


def compass_transient(cg, orbit_xa):
    x0 = np.array([-0.07, -0.07, 0.0, 0.0]) + np.array([-0.27, 0.27, -0.38, -1.09])
    cfg = ex.load_config(CODE / "chyll_v2/runs/compass_gait_phi007/config.json")
    segs, jumps = ex.simulate_limit_cycle(system=cg, x0=x0, n_impacts=10, max_time=5.0, max_step=0.01, rtol=cfg.sim_rtol, atol=cfg.sim_atol)
    rows = []
    for j, sg in enumerate(segs):
        rows.append(np.hstack([sg, np.zeros((len(sg), 1))]))
        if j < len(jumps):
            sv = np.linspace(0, 1, 52)[1:-1]
            rows.append(np.hstack([np.tile(jumps[j][0], (50, 1)), sv[:, None]]))
    X = np.vstack(rows)
    # physical distance of arc samples to the orbit arc (bridge samples: distance of their guard point to the orbit's guard point)
    d = cdist(X[:, :4], orbit_xa[:, :4]).min(1)
    arc_len = [len(s) for s in segs]
    return X, d, arc_len


def main():
    out = REV / "indep_orbits.json"
    if out.exists():
        raise FileExistsError(out)
    res = {}
    r_info, w, xs, g, tau, sol = rimless()
    res["rimless"] = r_info
    xa, xb = dense_orbit(xs, g, tau, sol)
    nets = nets_for(CODE / "chyll_v2/runs/rimless_wheel_phaseB_finetune")
    res["rimless_diff_reference"] = ref_check("rimless_diff", nets, xa, xb, "diff")
    res["rimless_vfield_reference"] = ref_check("rimless_vfield", nets, xa, xb, "vfield")
    c_info, cg, xs, g, tau, sol = compass()
    res["compass"] = c_info
    xa, xb = dense_orbit(xs, g, tau, sol)
    nets = nets_for(CODE / "chyll_v2/runs/compass_gait_phi007")
    res["compass_vfield_reference"] = ref_check("compass_vfield", nets, xa, xb, "vfield")
    res["compass_diff_reference"] = ref_check("compass_diff", nets, xa, xb, "diff")
    X, d, arc_len = compass_transient(cg, xa)
    stored = np.loadtxt(CODE / "chyll_v2/cycling_signature/data/compass_gait_phi007/continuous_lift_chyll_v2_compass_vfield_positions.csv")
    zre = ex.model_call(nets.encoder, X).astype(np.float64)
    res["compass_transient"] = {"samples": len(X), "arc_lengths": arc_len,
                                "max_abs_reencode_minus_stored": float(np.abs(zre - stored).max()) if len(X) == len(stored) else None,
                                "physical_dist_quantiles_by_block": {f"{a}-{b}": float(d[a - 1:b].max()) for a, b in
                                                                     ((1, 29), (30, 456), (457, 1260))},
                                "first_1based_with_phys_dist_below_0.01": int(np.argmax(d < 0.01)) + 1}
    np.save(REV / "compass_transient_physical_distance.npy", d)
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
