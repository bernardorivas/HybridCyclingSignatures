"""Independent recomputation of selected numbers of the uniform error bounds, for the review of this experiment.

Nothing here calls uniform_error_bounds.py. The networks are the chyll_v2 modules in float64 on the CPU, the reference trajectory is integrated here (DOP853, rtol 1e-13, atol 1e-14), and the net of K1 is uniform in time on each arc with a step fixed by the largest speed of that arc.

Recomputed: the Lipschitz bounds of E, V, D (with a check of each spectral-norm bound by a Cholesky factorization in 400-bit arithmetic of the exactly formed Gram matrix), the reconstruction maxima on a net of K1 (raw, quotient-aware, away from the seams), the distance from the encoded curve to the stored positions, the seam gaps and one-sided direction chords, the consecutive d_C distances of the stored lift, the one-step residual with the solver of the checkpoint's own config, Jacobian norms, the diameter of K1, the lower-distortion ratios, and the rimless seam gap on a guard interval.

Usage (from code/):
    .venv/bin/python experiments_planned/uniform_error_bounds/review_recomputation.py --system rimless --delta 1e-6 --out-dir <abs path>
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from scipy.integrate import solve_ivp
from scipy.optimize import minimize_scalar
from scipy.special import erf as erf_np
from torchdiffeq import odeint

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from chyll_v2.chyll_v2.config import CHyLLv2Config  # noqa: E402
from chyll_v2.chyll_v2.networks import CHyLLv2Networks  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402
from chyll_v2.cycling_signature.export.prepare_rimless_lift import simulate_limit_cycle  # noqa: E402

SPEC = {
    "rimless": dict(run="rimless_wheel_phaseB_finetune", lift="rimless_wheel", base="continuous_lift_chyll_v2_phaseB", n_impacts=5, max_time=50.0),
    "compass": dict(run="compass_gait_phi007", lift="compass_gait_phi007", base="continuous_lift_chyll_v2_compass", n_impacts=10, max_time=5.0),
}
NO_MM = "donot_use_mm_for_euclid_dist"


def load_checkpoint(run_dir: Path):
    payload = json.loads((run_dir / "config.json").read_text())
    allowed = {f.name for f in fields(CHyLLv2Config)}
    cfg = CHyLLv2Config(**{k: v for k, v in payload.items() if k in allowed})
    state = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
    module = CHyLLv2Networks(cfg).double()
    module.load_state_dict(state)
    module.eval()
    return cfg, state, module


# ----------------------------------------------------------------------
# Lipschitz bounds
# ----------------------------------------------------------------------


def gelu_derivative_supremum():
    """sup |GELU'| in closed form, and a numerical maximization as a cross-check."""
    import mpmath as mp

    mp.mp.dps = 40
    closed = (1 + mp.erf(1)) / 2 + 1 / (mp.e * mp.sqrt(mp.pi))

    def neg_abs(x):
        return -abs(0.5 * (1.0 + erf_np(x / math.sqrt(2.0))) + x * math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi))

    best = min((minimize_scalar(neg_abs, bounds=(a, a + 2.0), method="bounded", options=dict(xatol=1e-13)) for a in np.arange(-12.0, 12.0, 2.0)), key=lambda r: r.fun)
    return float(closed), mp.nstr(closed, 20), float(-best.fun), float(best.x)


def gram_is_dominated(weight32: np.ndarray, bound: float) -> bool:
    """True if bound^2 I - G is positive definite, G the Gram matrix of the float32 weight formed exactly.

    The entries of the weight are dyadic rationals, so G is formed in integer arithmetic. The factorization runs in 400-bit floating point, far below the relative margin of the bound.
    """
    import mpmath as mp

    w = weight32 if weight32.shape[0] >= weight32.shape[1] else weight32.T
    ratios = [[float(v).as_integer_ratio() for v in row] for row in w]
    shift = max(d.bit_length() - 1 for row in ratios for _, d in row)
    ints = np.array([[n * (1 << (shift - (d.bit_length() - 1))) for n, d in row] for row in ratios], dtype=object)
    gram = ints.T.dot(ints)
    mp.mp.prec = 400
    scale = mp.mpf(2) ** (2 * shift)
    s2 = mp.mpf(bound) ** 2
    k = gram.shape[0]
    a = mp.matrix(k, k)
    for i in range(k):
        for j in range(k):
            a[i, j] = -mp.mpf(int(gram[i, j])) / scale
        a[i, i] += s2
    try:
        mp.cholesky(a)
    except ValueError:
        return False
    return True


def lipschitz(state, tau, safety=1e-9, exact_check=True):
    sup, sup_text, sup_numeric, sup_at = gelu_derivative_supremum()
    out = dict(gelu_derivative_supremum=sup, gelu_derivative_supremum_20_digits=sup_text, gelu_derivative_numerical_maximum=sup_numeric, attained_at=sup_at, networks={})
    for name in ("encoder", "vfield", "decoder"):
        keys = sorted((k for k in state if k.startswith(name + ".mlp.") and k.endswith(".weight")), key=lambda k: int(k.split(".")[2]))
        norms, checks = [], []
        for k in keys:
            w32 = state[k].numpy()
            sigma = float(np.linalg.norm(w32.astype(np.float64), 2))
            norms.append(sigma)
            if exact_check:
                checks.append(bool(gram_is_dominated(w32, sigma * (1.0 + safety))))
        product = float(np.prod([s * (1.0 + safety) for s in norms]))
        mlp = sup ** (len(keys) - 1) * product
        out["networks"][name] = dict(spectral_norms=norms, bounds_checked_in_400_bit_arithmetic=checks, mlp_bound=mlp, bound=mlp + (0.0 if name == "vfield" else 1.0))
    out["L_E"] = out["networks"]["encoder"]["bound"]
    out["L_V"] = out["networks"]["vfield"]["bound"]
    out["L_D"] = out["networks"]["decoder"]["bound"]
    out["exp_L_V_tau"] = math.exp(out["L_V"] * tau)
    return out


# ----------------------------------------------------------------------
# Trajectory and net
# ----------------------------------------------------------------------


def integrate(system, x0, n_arcs, max_time):
    arcs, x = [], np.array(x0, dtype=np.float64)
    for _ in range(n_arcs):
        event = lambda t, y: system.is_guard_hit(t, y)  # noqa: E731
        event.terminal = True
        event.direction = system.guard_direction
        sol = solve_ivp(lambda t, y: system.base_vector_field(y), (0.0, max_time), x, method="DOP853", rtol=1e-13, atol=1e-14, events=event, dense_output=True)
        if sol.status != 1:
            raise RuntimeError("no impact")
        g = sol.y[:, -1].copy()
        r = np.asarray(system.reset_map(g), dtype=np.float64)
        arcs.append(dict(sol=sol.sol, T=float(sol.t[-1]), start=x.copy(), g=g, r=r))
        x = r.copy()
    return arcs


def arc_times(arc, delta):
    probe = np.linspace(0.0, arc["T"], 20001)
    pts = arc["sol"](probe).T
    speed = np.linalg.norm(np.diff(pts, axis=0), axis=1) / np.diff(probe)
    step = 2.0 * delta / (1.01 * speed.max())
    return np.linspace(0.0, arc["T"], int(math.ceil(arc["T"] / step)) + 1), float(speed.max())


class Maximum:
    def __init__(self):
        self.value, self.where = -math.inf, None

    def update(self, values, piece, params):
        if values.numel() == 0:
            return
        v, i = values.max(0)
        if v.item() > self.value:
            self.value, self.where = v.item(), [piece, float(params[i])]

    def get(self):
        return dict(value=self.value, where=self.where)


def net_pass(module, arcs, n_impacts, delta, stored_positions, chunk=16384):
    top = torch.tensor(np.array([np.append(a["g"], 1.0) for a in arcs[:n_impacts]]))
    bot = torch.tensor(np.array([np.append(a["r"], 0.0) for a in arcs[:n_impacts]]))
    zs = torch.tensor(stored_positions)
    with torch.no_grad():
        z_top, z_bot = module.encoder(top), module.encoder(bot)
    names = ("reconstruction_raw", "reconstruction_quotient_aware", "position_distance_to_stored_positions", "reconstruction_at_seam_distance_0.3", "reconstruction_at_seam_distance_0.5")
    best = {k: Maximum() for k in names}
    per_piece = {}
    near_top = [dict(value=math.inf) for _ in range(n_impacts)]
    near_bot = [dict(value=math.inf) for _ in range(n_impacts)]
    reverse = torch.full((zs.shape[0],), math.inf, dtype=torch.float64)
    n_points, max_chord, speed_max = 0, 0.0, 0.0
    for j in range(n_impacts):
        for kind in ("arc", "cyl"):
            if kind == "arc":
                params, v = arc_times(arcs[j], delta)
                speed_max = max(speed_max, v)
            else:
                params = np.linspace(0.0, 1.0, int(math.ceil(1.0 / (2.0 * delta))) + 1)
            piece = f"{kind}{j}"
            local = Maximum()
            last = None
            for start in range(0, len(params), chunk):
                par = params[start : start + chunk]
                if kind == "arc":
                    x_np = np.hstack([arcs[j]["sol"](par).T, np.zeros((len(par), 1))])
                else:
                    x_np = np.hstack([np.tile(arcs[j]["g"], (len(par), 1)), par[:, None]])
                x = torch.tensor(x_np)
                t = torch.tensor(par)
                if len(par) > 1:
                    max_chord = max(max_chord, (x[1:] - x[:-1]).norm(dim=1).max().item())
                if last is not None:
                    max_chord = max(max_chord, (x[0] - last).norm().item())
                last = x[-1].clone()
                with torch.no_grad():
                    z = module.encoder(x)
                    rec = module.decoder(z)
                raw = (rec - x).norm(dim=1)
                x_top, x_bot = torch.cdist(x, top, compute_mode=NO_MM), torch.cdist(x, bot, compute_mode=NO_MM)
                via_top = (torch.cdist(rec, top, compute_mode=NO_MM) + x_bot).min(1).values
                via_bot = (torch.cdist(rec, bot, compute_mode=NO_MM) + x_top).min(1).values
                quotient = torch.minimum(raw, torch.minimum(via_top, via_bot))
                seam = torch.minimum(x_top.min(1).values, x_bot.min(1).values)
                to_stored = torch.cdist(z, zs, compute_mode=NO_MM)
                reverse = torch.minimum(reverse, to_stored.min(0).values)
                pos = to_stored.min(1).values
                best["reconstruction_raw"].update(raw, piece, t)
                best["reconstruction_quotient_aware"].update(quotient, piece, t)
                best["position_distance_to_stored_positions"].update(pos, piece, t)
                local.update(raw, piece, t)
                for sigma in (0.3, 0.5):
                    mask = seam >= sigma - delta
                    best[f"reconstruction_at_seam_distance_{sigma}"].update(raw[mask], piece, t[mask])
                targets, record = (z_top, near_top) if kind == "arc" else (z_bot, near_bot)
                d = torch.cdist(z, targets, compute_mode=NO_MM)
                v, i = d.min(0)
                for jj in range(n_impacts):
                    if v[jj].item() < record[jj]["value"]:
                        record[jj] = dict(value=v[jj].item(), piece=piece, parameter=float(par[i[jj]]))
                n_points += len(par)
            per_piece[piece] = local.get()
    out = dict(delta=delta, n_points=n_points, max_consecutive_chord=max_chord, arc_speed_max=speed_max, maxima={k: v.get() for k, v in best.items()}, per_piece_reconstruction_raw=per_piece)
    out["reverse_position_distance_max"] = reverse.max().item()
    out["nearest_encoded_arc_point_to_E_g1"] = near_top
    out["nearest_encoded_cylinder_point_to_E_r0"] = near_bot
    return out


# ----------------------------------------------------------------------
# Seams
# ----------------------------------------------------------------------


def direction(module, point, velocity):
    _, w = torch.autograd.functional.jvp(module.encoder, torch.tensor(point), torch.tensor(velocity))
    return (w / w.norm()).detach()


def chord_angle(a, b):
    chord = (a - b).norm().item()
    return chord, math.degrees(math.acos(max(-1.0, min(1.0, float(a @ b)))))


def seams(module, system, arcs, n_impacts, net):
    rows = []
    n = len(arcs[0]["g"])
    e_s = np.zeros(n + 1)
    e_s[-1] = 1.0
    for j in range(n_impacts):
        g, r = arcs[j]["g"], arcs[j]["r"]
        g0, g1, r0 = np.append(g, 0.0), np.append(g, 1.0), np.append(r, 0.0)
        flow_g = np.append(system.base_vector_field(g), 0.0)
        flow_r = np.append(system.base_vector_field(r), 0.0)
        with torch.no_grad():
            gap = (module.encoder(torch.tensor(g1)) - module.encoder(torch.tensor(r0))).norm().item()
        entry = chord_angle(direction(module, g0, flow_g), direction(module, g0, e_s))
        u_cyl_end, u_arc_start = direction(module, g1, e_s), direction(module, r0, flow_r)
        exit_ = chord_angle(u_cyl_end, u_arc_start)
        row = dict(impact=j, seam_gap=gap, entry_chord=entry[0], entry_angle_deg=entry[1], exit_chord=exit_[0], exit_angle_deg=exit_[1], relaxed_distance_g1_r0=float(np.linalg.norm(g1 - r0)))
        # Directions at the nearest points of the two encoded pieces, which the exit chord does not compare.
        a = net["nearest_encoded_arc_point_to_E_g1"][j]
        ja = int(a["piece"][3:])
        xa = arcs[ja]["sol"](a["parameter"])
        row["chord_cylinder_end_vs_nearest_arc_point"] = chord_angle(u_cyl_end, direction(module, np.append(xa, 0.0), np.append(system.base_vector_field(xa), 0.0)))[0]
        b = net["nearest_encoded_cylinder_point_to_E_r0"][j]
        jb = int(b["piece"][3:])
        row["chord_arc_start_vs_nearest_cylinder_point"] = chord_angle(u_arc_start, direction(module, np.append(arcs[jb]["g"], b["parameter"]), e_s))[0]
        rows.append(row)
    return rows


# ----------------------------------------------------------------------
# Stored lift
# ----------------------------------------------------------------------


def stored_lift(system, x0, cfg, spec, lift_dir, C):
    z = np.loadtxt(lift_dir / f"{spec['base']}_positions.csv")
    u = np.loadtxt(lift_dir / f"{spec['base']}_tangents.csv")
    segments, jumps = simulate_limit_cycle(system=system, x0=x0, n_impacts=spec["n_impacts"], max_time=spec["max_time"], max_step=0.01, rtol=cfg.sim_rtol, atol=cfg.sim_atol)
    labels = []
    for j, seg in enumerate(segments):
        labels += [2 * j] * len(seg)
        if j < len(jumps):
            labels += [2 * j + 1] * 50
    labels = np.array(labels)
    if len(labels) != len(z):
        raise RuntimeError(f"{len(labels)} labels for {len(z)} stored samples")
    step = np.linalg.norm(np.diff(z, axis=0), axis=1)
    chord = np.linalg.norm(np.diff(u, axis=0), axis=1)
    dc = np.maximum(step, C * chord)
    same = labels[:-1] == labels[1:]
    arc_steps = np.concatenate([np.linalg.norm(np.diff(seg, axis=0), axis=1) for seg in segments])
    return dict(
        n_samples=int(len(z)),
        tangent_norm_range=[float(np.linalg.norm(u, axis=1).min()), float(np.linalg.norm(u, axis=1).max())],
        n_pairs=int(len(dc)),
        n_seam_pairs=int((~same).sum()),
        max_dC_all_pairs=float(dc.max()),
        argmax_all_pairs=int(dc.argmax()),
        max_dC_without_seam_pairs=float(dc[same].max()),
        max_dC_seam_pairs=float(dc[~same].max()),
        max_position_step=float(step.max()),
        max_position_step_without_seam_pairs=float(step[same].max()),
        max_tangent_chord_all_pairs=float(chord.max()),
        max_tangent_chord_without_seam_pairs=float(chord[same].max()),
        arc_samples_per_arc=[int(len(seg)) for seg in segments],
        largest_state_step_within_arcs=float(arc_steps.max()),
    )


# ----------------------------------------------------------------------
# One-step residual, Jacobians, diameter, lower distortion
# ----------------------------------------------------------------------


def suspended_points(arcs, n_impacts, n, times):
    bounds = [0.0]
    for j in range(n_impacts):
        bounds += [bounds[-1] + arcs[j]["T"], bounds[-1] + arcs[j]["T"] + 1.0]
    bounds.append(bounds[-1] + arcs[n_impacts]["T"])
    bounds = np.array(bounds)
    piece = np.clip(np.searchsorted(bounds, times, side="right") - 1, 0, 2 * n_impacts)
    out = np.zeros((len(times), n + 1))
    for p in np.unique(piece):
        m = piece == p
        local = times[m] - bounds[p]
        j = p // 2
        if p % 2 == 0:
            out[m, :n] = arcs[j]["sol"](np.clip(local, 0.0, arcs[j]["T"])).T
        else:
            out[m, :n] = arcs[j]["g"]
            out[m, n] = np.clip(local, 0.0, 1.0)
    return out, float(bounds[2 * n_impacts])


def residual(module, cfg, arcs, n_impacts, n, dt):
    _, end = suspended_points(arcs, n_impacts, n, np.array([0.0]))
    times = np.arange(0.0, end, dt)
    tau = float(cfg.tau)
    span = torch.tensor([0.0, tau], dtype=torch.float64)
    func = lambda t, z: module.vfield(z)  # noqa: E731
    if cfg.ode_method in ("euler", "midpoint", "rk4", "explicit_adams"):
        own = dict(method=cfg.ode_method, options=dict(step_size=cfg.ode_step_size))
    else:
        own = dict(method=cfg.ode_method, rtol=cfg.ode_rtol, atol=cfg.ode_atol)
    solvers = {"solver_of_the_config": own, "dopri5_rtol_1e-10": dict(method="dopri5", rtol=1e-10, atol=1e-12)}
    best = {k: Maximum() for k in solvers}
    gap = 0.0
    for start in range(0, len(times), 4096):
        t = times[start : start + 4096]
        x, _ = suspended_points(arcs, n_impacts, n, t)
        y, _ = suspended_points(arcs, n_impacts, n, t + tau)
        with torch.no_grad():
            z0 = module.encoder(torch.tensor(x))
            target = module.encoder(torch.tensor(y))
            ends = {k: odeint(func, z0, span, **kw)[-1] for k, kw in solvers.items()}
        for k, zf in ends.items():
            best[k].update((zf - target).norm(dim=1), "t", torch.tensor(t))
        gap = max(gap, (ends["solver_of_the_config"] - ends["dopri5_rtol_1e-10"]).norm(dim=1).max().item())
    return dict(time_spacing=dt, n_times=int(len(times)), solver_of_the_config=own, maxima={k: v.get() for k, v in best.items()}, max_difference_between_the_two_flows=gap)


def coarse_points(arcs, n_impacts, mesh):
    pts, tags = [], []
    for j in range(n_impacts):
        t, _ = arc_times(arcs[j], mesh)
        pts.append(np.hstack([arcs[j]["sol"](t).T, np.zeros((len(t), 1))]))
        tags += [(f"arc{j}", float(v)) for v in t]
        s = np.linspace(0.0, 1.0, int(math.ceil(1.0 / (2.0 * mesh))) + 1)
        pts.append(np.hstack([np.tile(arcs[j]["g"], (len(s), 1)), s[:, None]]))
        tags += [(f"cyl{j}", float(v)) for v in s]
    return np.vstack(pts), tags


def jacobian_norms(module, x):
    def largest(net, batch):
        # Each output row depends only on its own input row, so the Jacobian of the sum over the batch holds the per-point Jacobians.
        jac = torch.autograd.functional.jacobian(lambda v: net(v).sum(0), batch)
        return torch.linalg.svdvals(jac.permute(1, 0, 2))[:, 0].max().item()

    out = dict(E=0.0, V=0.0, D=0.0, n_points=int(len(x)))
    for start in range(0, len(x), 2048):
        xb = torch.tensor(x[start : start + 2048])
        with torch.no_grad():
            zb = module.encoder(xb)
        out["E"] = max(out["E"], largest(module.encoder, xb))
        out["V"] = max(out["V"], largest(module.vfield, zb))
        out["D"] = max(out["D"], largest(module.decoder, zb))
    return out


def diameter_and_distortion(module, arcs, n_impacts, mesh, rho_values):
    x_np, tags = coarse_points(arcs, n_impacts, mesh)
    x = torch.tensor(x_np)
    with torch.no_grad():
        z = module.encoder(x)
    top = torch.tensor(np.array([np.append(a["g"], 1.0) for a in arcs[:n_impacts]]))
    bot = torch.tensor(np.array([np.append(a["r"], 0.0) for a in arcs[:n_impacts]]))
    to_top, to_bot = torch.cdist(x, top, compute_mode=NO_MM), torch.cdist(x, bot, compute_mode=NO_MM)
    diam = 0.0
    best = {rho: dict(min_ratio=math.inf) for rho in rho_values}
    rows = max(16, int(4e6 // len(x)))
    for start in range(0, len(x), rows):
        sl = slice(start, start + rows)
        d_rel = torch.cdist(x[sl], x, compute_mode=NO_MM)
        diam = max(diam, d_rel.max().item())
        d_one = d_rel.clone()
        for j in range(n_impacts):
            d_one = torch.minimum(d_one, to_top[sl, j][:, None] + to_bot[:, j][None, :])
            d_one = torch.minimum(d_one, to_bot[sl, j][:, None] + to_top[:, j][None, :])
        d_lat = torch.cdist(z[sl], z, compute_mode=NO_MM)
        for rho in rho_values:
            ratio = torch.where(d_one >= rho, d_lat / d_one.clamp_min(1e-300), torch.full_like(d_lat, math.inf))
            v, i = ratio.flatten().min(0)
            if v.item() < best[rho]["min_ratio"]:
                a, b = divmod(i.item(), len(x))
                best[rho] = dict(min_ratio=v.item(), x=list(tags[start + a]), y=list(tags[b]), d_1=d_one[a, b].item(), latent_distance=d_lat[a, b].item())
    return dict(mesh=mesh, n_points=int(len(x)), diameter_of_net=diam, diameter_upper_bound=diam + 2.0 * mesh, min_ratio_one_identification={str(k): v for k, v in best.items()})


def rimless_guard_interval(module, system, arcs, n_impacts, L_E, rho, delta):
    omega = np.array([a["g"][1] for a in arcs[:n_impacts]])
    lo, hi = omega.min() - rho, omega.max() + rho
    w = torch.tensor(np.linspace(lo, hi, int(math.ceil((hi - lo) / (2.0 * delta))) + 1))
    c = system.omega_restitution
    with torch.no_grad():
        top = module.encoder(torch.stack([torch.full_like(w, system.theta_guard), w, torch.ones_like(w)], 1))
        bot = module.encoder(torch.stack([torch.full_like(w, system.theta_reset), c * w, torch.zeros_like(w)], 1))
    best = (top - bot).norm(dim=1).max().item()
    mesh = 0.5 * float(w[1] - w[0])
    return dict(rho=rho, max_over_net=best, mesh=mesh, L_f=L_E * (1.0 + c), bound=best + L_E * (1.0 + c) * mesh)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=sorted(SPEC), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--delta", type=float, default=1e-5, help="mesh of the net of K1")
    parser.add_argument("--coarse-mesh", type=float, default=2e-3)
    parser.add_argument("--residual-dt", type=float, default=2e-4)
    parser.add_argument("--C", type=float, default=0.3)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-exact-check", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    spec = SPEC[args.system]
    t0 = time.time()
    cfg, state, module = load_checkpoint(CODE_ROOT / "chyll_v2" / "runs" / spec["run"])
    lift_dir = CODE_ROOT / "chyll_v2" / "cycling_signature" / "data" / spec["lift"]
    if args.system == "rimless":
        system, x0 = RimlessWheel(), np.array([-0.2, 0.54])
    else:
        system, x0 = CompassGait(phi=0.07), np.array([-0.07 - 0.27, -0.07 + 0.27, -0.38, -1.09])
    n_impacts = spec["n_impacts"]
    n = len(x0)
    out = dict(system=args.system, arguments={k: str(v) for k, v in vars(args).items()})

    out["lipschitz"] = lipschitz(state, float(cfg.tau), exact_check=not args.skip_exact_check)
    print(f"[{args.system}] lipschitz {json.dumps({k: out['lipschitz'][k] for k in ('L_E', 'L_V', 'L_D', 'exp_L_V_tau')})} ({time.time() - t0:.0f} s)", flush=True)

    arcs = integrate(system, x0, n_impacts + 1, spec["max_time"])
    out["flight_times"] = [a["T"] for a in arcs[:n_impacts]]
    out["stored_lift"] = stored_lift(system, x0, cfg, spec, lift_dir, args.C)
    print(f"[{args.system}] stored lift {json.dumps(out['stored_lift'])}", flush=True)

    stored_positions = np.loadtxt(lift_dir / f"{spec['base']}_positions.csv")
    out["net"] = net_pass(module, arcs, n_impacts, args.delta, stored_positions)
    L_rec = 1.0 + out["lipschitz"]["L_D"] * out["lipschitz"]["L_E"]
    mesh = 0.5 * out["net"]["max_consecutive_chord"]
    out["net"]["mesh_from_chords"] = mesh
    out["net"]["L_reconstruction"] = L_rec
    out["net"]["bounds"] = {k: v["value"] + (out["lipschitz"]["L_E"] if k.startswith("position") else L_rec) * mesh for k, v in out["net"]["maxima"].items()}
    print(f"[{args.system}] net {json.dumps({k: v['value'] for k, v in out['net']['maxima'].items()})} points {out['net']['n_points']} chord {out['net']['max_consecutive_chord']:.3e} ({time.time() - t0:.0f} s)", flush=True)

    out["seams"] = seams(module, system, arcs, n_impacts, out["net"])
    print(f"[{args.system}] seams {json.dumps(out['seams'][:2])}", flush=True)

    out["residual"] = residual(module, cfg, arcs, n_impacts, n, args.residual_dt)
    print(f"[{args.system}] residual {json.dumps(out['residual']['maxima'])} ({time.time() - t0:.0f} s)", flush=True)

    x_coarse, _ = coarse_points(arcs, n_impacts, args.coarse_mesh)
    out["jacobian_spectral_norm_maxima"] = jacobian_norms(module, x_coarse)
    out["pairs"] = diameter_and_distortion(module, arcs, n_impacts, args.coarse_mesh, (0.1, 0.5))
    print(f"[{args.system}] jacobians {json.dumps(out['jacobian_spectral_norm_maxima'])} pairs {json.dumps(out['pairs'])} ({time.time() - t0:.0f} s)", flush=True)

    if args.system == "rimless":
        out["seam_gap_on_guard_interval"] = [rimless_guard_interval(module, system, arcs, n_impacts, out["lipschitz"]["L_E"], rho, 1e-6) for rho in (0.03, 0.1)]
    out["seconds"] = time.time() - t0
    target = args.out_dir / "review"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"recomputation_{args.system}.json").write_text(json.dumps(out, indent=2))
    print(f"[{args.system}] wrote {target / f'recomputation_{args.system}.json'} in {out['seconds']:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
