"""Uniform error bounds for a stored chyll_v2 checkpoint on a declared compact set.

The script computes, for the rimless-wheel Phase B checkpoint or the compass-gait checkpoint at phi = 0.07:

1. Global Lipschitz upper bounds of the encoder E, the latent field V and the decoder D in the Euclidean norms, from the spectral norms of the weight matrices and the supremum of the GELU derivative.
2. A net of mesh delta on the declared set K1, the trace in the relaxed space of the suspended trajectory that the lift exporter uses: the flow arcs and the cylinder segments {g} x [0, 1].
3. Maxima over the net of the reconstruction error (raw and quotient-aware), the distance from the encoded curve to the stored lift, and related quantities, with the bound sup over K1 <= max over the net + L_f * delta whenever a Lipschitz constant L_f is available.
4. Seam gaps and one-sided direction defects at the impacts, the one-step dynamics residual, consecutive d_C distances of the stored lift, a lower-distortion diagnostic, and random-sample diagnostics on a tubular neighborhood K2.

Every quantity without a Lipschitz constant, or with one too large to use, is labeled a diagnostic in the output tables.

Usage (from code/):
    .venv/bin/python experiments_planned/uniform_error_bounds/uniform_error_bounds.py --system rimless --out-dir <abs path>
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.integrate import solve_ivp
from scipy.special import erf

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT))

from chyll_v2.chyll_v2.networks import CHyLLv2Networks  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402
from chyll_v2.cycling_signature.export.prepare_rimless_lift import (  # noqa: E402
    encode_lift,
    load_config,
    load_state_dict,
    simulate_limit_cycle,
)

INV_SQRT2 = 1.0 / math.sqrt(2.0)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)

# sup |GELU'|. GELU(x) = x Phi(x), GELU'(x) = Phi(x) + x phi(x), GELU''(x) = phi(x) (2 - x^2), so the critical points are x = +-sqrt(2). GELU'(sqrt(2)) = (1 + erf(1)) / 2 + 1 / (e sqrt(pi)) and GELU'(-sqrt(2)) = (1 - erf(1)) / 2 - 1 / (e sqrt(pi)); the limits at -infinity and +infinity are 0 and 1.
GELU_LIPSCHITZ = 0.5 * (1.0 + float(erf(1.0))) + 1.0 / (math.e * math.sqrt(math.pi))

SPECTRAL_SAFETY = 1e-9

SYSTEMS = {
    "rimless": dict(
        run="rimless_wheel_phaseB_finetune",
        lift_dir="rimless_wheel",
        base="continuous_lift_chyll_v2_phaseB",
        n_impacts=5,
        max_time=50.0,
    ),
    "compass": dict(
        run="compass_gait_phi007",
        lift_dir="compass_gait_phi007",
        base="continuous_lift_chyll_v2_compass",
        n_impacts=10,
        max_time=5.0,
    ),
}


# ----------------------------------------------------------------------
# Exact maps of the two systems, vectorized (xp is numpy or torch)
# ----------------------------------------------------------------------


def field_rimless(x, xp):
    return xp.stack([x[..., 1], xp.sin(x[..., 0])], -1)


def field_compass(x, xp, p):
    th_ns, th_s, dns, ds = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    m, m_h, a, b, l, g = p["m"], p["m_H"], p["a"], p["b"], p["l"], p["g"]
    c = xp.cos(th_s - th_ns)
    s = xp.sin(th_s - th_ns)
    m00 = m * b**2
    m01 = -m * l * b * c
    m11 = (m_h + m) * l**2 + m * a**2
    n01 = m * l * b * s * ds
    n10 = -m * l * b * s * dns
    g0 = m * b * g * xp.sin(th_ns)
    g1 = -(m_h * l + m * a + m * l) * g * xp.sin(th_s)
    r0 = -(n01 * ds + g0)
    r1 = -(n10 * dns + g1)
    det = m00 * m11 - m01 * m01
    dd0 = (m11 * r0 - m01 * r1) / det
    dd1 = (-m01 * r0 + m00 * r1) / det
    return xp.stack([dns, ds, dd0, dd1], -1)


def reset_rimless(g, xp, system):
    return xp.stack([0.0 * g[..., 1] + system.theta_reset, g[..., 1] * system.omega_restitution], -1)


def reset_compass(g, xp, p):
    th_ns, th_s, dns, ds = g[..., 0], g[..., 1], g[..., 2], g[..., 3]
    m, m_h, a, b, l = p["m"], p["m_H"], p["a"], p["b"], p["l"]
    cos2a = xp.cos(th_s - th_ns)
    qm00 = -m * a * b
    qm01 = (m_h * l**2 + 2 * m * a * l) * cos2a - m * a * b
    qm11 = -m * a * b
    qp00 = m * b * (b - l * cos2a)
    qp01 = m * l * (l - b * cos2a) + m_h * l**2 + m * a**2
    qp10 = m * b**2
    qp11 = -m * b * l * cos2a
    r0 = qm00 * dns + qm01 * ds
    r1 = qm11 * ds
    det = qp00 * qp11 - qp01 * qp10
    p0 = (qp11 * r0 - qp01 * r1) / det
    p1 = (-qp10 * r0 + qp00 * r1) / det
    return xp.stack([th_s, th_ns, p0, p1], -1)


class Exact:
    """Vector field, reset map and domain test of one system."""

    def __init__(self, name: str):
        self.name = name
        if name == "rimless":
            self.system = RimlessWheel()
            self.x0 = np.array([-0.2, 0.54], dtype=np.float64)
            self.n = 2
        else:
            phi = 0.07
            self.system = CompassGait(phi=phi)
            offset = np.array([-0.27, 0.27, -0.38, -1.09], dtype=np.float64)
            self.x0 = np.array([-phi, -phi, 0.0, 0.0], dtype=np.float64) + offset
            self.n = 4
            s = self.system
            self.p = dict(m=s.m, m_H=s.m_H, a=s.a, b=s.b, l=s.l, g=s.g)

    def field(self, x, xp):
        if self.name == "rimless":
            return field_rimless(x, xp)
        return field_compass(x, xp, self.p)

    def reset(self, g, xp):
        if self.name == "rimless":
            return reset_rimless(g, xp, self.system)
        return reset_compass(g, xp, self.p)

    def in_domain(self, x):
        if self.name == "rimless":
            return x[:, 0] <= self.system.theta_guard
        beyond = (x[:, 0] - x[:, 1] > 0.01) & (x[:, 0] + x[:, 1] + 2 * self.system.phi < 0)
        return ~beyond

    def guard_ball(self, rng, n_samples):
        """Uniform samples of the unit ball of the tangent space of the guard."""
        if self.name == "rimless":
            out = np.zeros((n_samples, 2))
            out[:, 1] = rng.uniform(-1.0, 1.0, n_samples)
            return out
        basis = np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        basis[0] /= math.sqrt(2.0)
        return unit_ball(rng, n_samples, 3) @ basis


def unit_ball(rng, n_samples, dim):
    v = rng.normal(size=(n_samples, dim))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v * rng.uniform(0.0, 1.0, (n_samples, 1)) ** (1.0 / dim)


# ----------------------------------------------------------------------
# Networks in float64, written out from the state dict
# ----------------------------------------------------------------------


def gelu_prime(a):
    return 0.5 * (1.0 + torch.erf(a * INV_SQRT2)) + a * torch.exp(-0.5 * a * a) * INV_SQRT2PI


class Nets:
    """E(x) = pad(x) + M_E(x), V(z) = M_V(z), D(z) = proj(z) + M_D(z), as in chyll_v2/networks.py."""

    def __init__(self, state_dict, cfg, device):
        self.n1 = cfg.state_dim
        self.d = cfg.latent_dim
        self.device = device
        self.W, self.b = {}, {}
        for name in ("encoder", "vfield", "decoder"):
            ids = sorted(
                int(k.split(".")[2])
                for k in state_dict
                if k.startswith(name + ".mlp.") and k.endswith(".weight")
            )
            self.W[name] = [state_dict[f"{name}.mlp.{i}.weight"].to(torch.float64).to(device) for i in ids]
            self.b[name] = [state_dict[f"{name}.mlp.{i}.bias"].to(torch.float64).to(device) for i in ids]

    def mlp(self, name, x):
        W, b = self.W[name], self.b[name]
        for i in range(len(W)):
            x = F.linear(x, W[i], b[i])
            if i < len(W) - 1:
                x = F.gelu(x)
        return x

    def mlp_jvp(self, name, x, v):
        W, b = self.W[name], self.b[name]
        for i in range(len(W)):
            a = F.linear(x, W[i], b[i])
            da = v @ W[i].T
            if i < len(W) - 1:
                x = F.gelu(a)
                v = gelu_prime(a) * da
            else:
                x, v = a, da
        return x, v

    def mlp_jac(self, name, x):
        W, b = self.W[name], self.b[name]
        jac = None
        for i in range(len(W)):
            a = F.linear(x, W[i], b[i])
            jac = W[i].unsqueeze(0).expand(x.shape[0], -1, -1) if jac is None else W[i] @ jac
            if i < len(W) - 1:
                x = F.gelu(a)
                jac = gelu_prime(a).unsqueeze(-1) * jac
        return jac

    def E(self, x):
        m = self.mlp("encoder", x)
        return torch.cat([m[..., : self.n1] + x, m[..., self.n1 :]], -1)

    def E_jvp(self, x, v):
        m, dm = self.mlp_jvp("encoder", x, v)
        z = torch.cat([m[..., : self.n1] + x, m[..., self.n1 :]], -1)
        dz = torch.cat([dm[..., : self.n1] + v, dm[..., self.n1 :]], -1)
        return z, dz

    def E_jac(self, x):
        jac = self.mlp_jac("encoder", x).clone()
        jac[:, : self.n1, :] += torch.eye(self.n1, dtype=jac.dtype, device=jac.device)
        return jac

    def V(self, z):
        return self.mlp("vfield", z)

    def V_jac(self, z):
        return self.mlp_jac("vfield", z)

    def D(self, z):
        return z[..., : self.n1] + self.mlp("decoder", z)

    def D_jac(self, z):
        jac = self.mlp_jac("decoder", z).clone()
        jac[:, :, : self.n1] += torch.eye(self.n1, dtype=jac.dtype, device=jac.device)
        return jac

    def flow_rk4(self, z, tau, n_steps):
        h = tau / n_steps
        for _ in range(n_steps):
            k1 = self.V(z)
            k2 = self.V(z + 0.5 * h * k1)
            k3 = self.V(z + 0.5 * h * k2)
            k4 = self.V(z + h * k3)
            z = z + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return z


# ----------------------------------------------------------------------
# Step 1: Lipschitz bounds from the architecture
# ----------------------------------------------------------------------


def spectral_norm_upper_bound(weight: np.ndarray):
    """Largest singular value in float64 and an upper bound with a relative safety factor.

    The bound s (1 + SPECTRAL_SAFETY) is checked independently: the matrix s^2 I - W^T W (or s^2 I - W W^T, whichever is smaller) must admit a Cholesky factorization.
    """
    sigma = float(np.linalg.svd(weight, compute_uv=False)[0])
    upper = sigma * (1.0 + SPECTRAL_SAFETY)
    gram = weight.T @ weight if weight.shape[0] >= weight.shape[1] else weight @ weight.T
    np.linalg.cholesky(upper * upper * np.eye(gram.shape[0]) - gram)
    return sigma, upper


def lipschitz_bounds(state_dict, cfg):
    grid = np.linspace(-12.0, 12.0, 2_400_001)
    gelu_prime_grid = 0.5 * (1.0 + erf(grid * INV_SQRT2)) + grid * np.exp(-0.5 * grid * grid) * INV_SQRT2PI
    out = {
        "gelu_derivative_supremum": GELU_LIPSCHITZ,
        "gelu_derivative_supremum_formula": "(1 + erf(1)) / 2 + 1 / (e sqrt(pi)), attained at x = sqrt(2), the positive zero of GELU''(x) = phi(x) (2 - x^2)",
        "gelu_derivative_max_abs_on_grid": float(np.abs(gelu_prime_grid).max()),
        "spectral_safety_factor": 1.0 + SPECTRAL_SAFETY,
        "use_sin_last_layer": bool(cfg.use_sin_last_layer),
        "networks": {},
    }
    if cfg.use_sin_last_layer:
        raise NotImplementedError("the bound below assumes GELU at every hidden layer")
    rows = []
    for name in ("encoder", "vfield", "decoder"):
        ids = sorted(
            int(k.split(".")[2])
            for k in state_dict
            if k.startswith(name + ".mlp.") and k.endswith(".weight")
        )
        sigmas, uppers = [], []
        for i in ids:
            w = state_dict[f"{name}.mlp.{i}.weight"].to(torch.float64).numpy()
            sigma, upper = spectral_norm_upper_bound(w)
            sigmas.append(sigma)
            uppers.append(upper)
            rows.append(dict(network=name, layer=i, shape=f"{w.shape[0]}x{w.shape[1]}", sigma_max=sigma, upper_bound=upper))
        n_hidden = len(ids) - 1
        mlp_bound = GELU_LIPSCHITZ**n_hidden * float(np.prod(uppers))
        skip = 0.0 if name == "vfield" else 1.0
        out["networks"][name] = {
            "layer_spectral_norms": sigmas,
            "layer_upper_bounds": uppers,
            "n_gelu": n_hidden,
            "mlp_lipschitz_bound": mlp_bound,
            "skip_connection_norm": skip,
            "lipschitz_bound": skip + mlp_bound,
        }
    out["L_E"] = out["networks"]["encoder"]["lipschitz_bound"]
    out["L_V"] = out["networks"]["vfield"]["lipschitz_bound"]
    out["L_D"] = out["networks"]["decoder"]["lipschitz_bound"]
    out["tau"] = float(cfg.tau)
    out["L_V_tau"] = out["L_V"] * float(cfg.tau)
    out["flow_lipschitz_bound_exp_L_V_tau"] = math.exp(out["L_V"] * float(cfg.tau))
    return out, rows


# ----------------------------------------------------------------------
# Step 2: the declared set K1
# ----------------------------------------------------------------------


def simulate_reference(exact: Exact, n_arcs: int, max_time: float, rtol: float, atol: float):
    """Flow arcs with dense output, from the exporter's initial condition."""
    system = exact.system
    arcs = []
    state = exact.x0.copy()
    for _ in range(n_arcs):
        event = lambda t, y: system.is_guard_hit(t, y)  # noqa: E731
        event.terminal = True
        event.direction = system.guard_direction
        sol = solve_ivp(
            lambda t, y: system.base_vector_field(y),
            (0.0, max_time),
            state,
            method="DOP853",
            events=event,
            dense_output=True,
            rtol=rtol,
            atol=atol,
        )
        if sol.status != 1:
            raise RuntimeError("reference arc did not reach the guard")
        g = sol.y[:, -1].copy()
        arcs.append(dict(sol=sol.sol, T=float(sol.t[-1]), start=state.copy(), g=g, r=np.asarray(system.reset_map(g), dtype=np.float64)))
        state = arcs[-1]["r"].copy()
    return arcs


def arc_time_net(exact: Exact, arc, delta: float, n_sub: int = 200, n_probe: int = 100):
    """Times on one arc whose consecutive arc-length gaps are at most 2 delta.

    The arc is cut into n_sub time intervals. On each one the speed is bounded by 1.001 times its maximum over n_probe + 1 probe times, and the times are uniform with spacing 2 delta / (that bound).
    """
    edges = np.linspace(0.0, arc["T"], n_sub + 1)
    pieces = []
    length = 0.0
    v_max = 0.0
    for k in range(n_sub):
        probe = np.linspace(edges[k], edges[k + 1], n_probe + 1)
        speed = np.linalg.norm(exact.field(arc["sol"](probe).T, np), axis=1)
        length += float(np.sum(0.5 * (speed[1:] + speed[:-1]) * np.diff(probe)))
        bound = 1.001 * float(speed.max())
        v_max = max(v_max, float(speed.max()))
        count = max(1, math.ceil((edges[k + 1] - edges[k]) * bound / (2.0 * delta)))
        pieces.append(edges[k] + (edges[k + 1] - edges[k]) * np.arange(count) / count)
    pieces.append(np.array([arc["T"]]))
    return np.concatenate(pieces), length, v_max


class Tracker:
    """Running extremum of a per-point quantity, with its location."""

    def __init__(self, mode="max"):
        self.mode = mode
        self.value = -math.inf if mode == "max" else math.inf
        self.where = None

    def update(self, values: torch.Tensor, piece, params: torch.Tensor):
        if values.numel() == 0:
            return
        if self.mode == "max":
            v, i = values.max(0)
            better = v.item() > self.value
        else:
            v, i = values.min(0)
            better = v.item() < self.value
        if better:
            self.value = v.item()
            self.where = dict(piece=f"{piece[0]}{piece[1]}", parameter=params[i].item())

    def as_dict(self):
        return dict(value=self.value, where=self.where)


QUANTITIES = (
    "reconstruction_raw",
    "reconstruction_quotient_aware",
    "position_distance_to_stored_lift",
    "dC_distance_to_stored_lift_diff",
    "dC_distance_to_stored_lift_vfield",
    "vfield_direction_chord",
    "latent_speed_max",
    "latent_acceleration_max",
)


SEAM_DISTANCES = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5)


def run_k1_net(nets: Nets, exact: Exact, arcs, n_impacts, delta, stored, C, chunk, device, decimate_target=20000, delta_coarse=5e-4):
    """Evaluate the per-point quantities on the net of K1."""
    n1 = nets.n1
    g_all = np.array([a["g"] for a in arcs[:n_impacts]])
    r_all = np.array([a["r"] for a in arcs[:n_impacts]])
    top = torch.tensor(np.hstack([g_all, np.ones((n_impacts, 1))]), device=device)
    bot = torch.tensor(np.hstack([r_all, np.zeros((n_impacts, 1))]), device=device)
    zs = torch.tensor(stored["positions"], device=device)
    us_diff = torch.tensor(stored["tangents_diff"], device=device)
    us_vf = torch.tensor(stored["tangents_vfield"], device=device)
    n_stored = zs.shape[0]
    rev_pos = torch.full((n_stored,), math.inf, dtype=torch.float64, device=device)
    rev_dc_diff = rev_pos.clone()
    rev_dc_vf = rev_pos.clone()

    pieces = []
    for j in range(n_impacts):
        pieces.append(("arc", j))
        pieces.append(("cyl", j))

    trackers = {q: Tracker("max") for q in QUANTITIES}
    trackers["latent_speed_min"] = Tracker("min")
    # Reconstruction error on the part of K1 at distance at least sigma from every seam representative (g_j, 1) and (r(g_j), 0).
    away = {sigma: Tracker("max") for sigma in SEAM_DISTANCES}
    # Distance from E(g_j, 1) to the encoded arcs, and from E(r(g_j), 0) to the encoded cylinders.
    z_top = nets.E(top)
    z_bot = nets.E(bot)
    top_to_arcs = [Tracker("min") for _ in range(n_impacts)]
    bot_to_cyls = [Tracker("min") for _ in range(n_impacts)]
    per_piece = []
    profile = []
    coarse_x = []
    coarse_tag = []
    n_total = 0
    max_chord = 0.0
    total_length = 0.0
    v_max_arcs = 0.0
    coarse_every = max(1, int(round(delta_coarse / delta)))
    cyl_count = math.ceil(1.0 / (2.0 * delta)) + 1

    # First pass over the arcs only to size the net and the decimation.
    arc_times = {}
    for j in range(n_impacts):
        times, length, v_max = arc_time_net(exact, arcs[j], delta)
        arc_times[j] = times
        total_length += length + 1.0
        v_max_arcs = max(v_max_arcs, v_max)
    n_planned = sum(len(t) for t in arc_times.values()) + n_impacts * cyl_count
    decimate = max(1, n_planned // decimate_target)

    for piece in pieces:
        kind, j = piece
        params_np = arc_times[j] if kind == "arc" else np.linspace(0.0, 1.0, cyl_count)
        n_piece = len(params_np)
        piece_track = {q: Tracker("max") for q in QUANTITIES}
        piece_track["latent_speed_min"] = Tracker("min")
        last_x = None
        for start in range(0, n_piece, chunk):
            par = params_np[start : start + chunk]
            if kind == "arc":
                base = arcs[j]["sol"](par).T
                if start == 0:
                    base[0] = arcs[j]["start"]
                if start + chunk >= n_piece:
                    base[-1] = arcs[j]["g"]
                x_np = np.hstack([base, np.zeros((len(par), 1))])
            else:
                x_np = np.hstack([np.tile(arcs[j]["g"], (len(par), 1)), par[:, None]])
            x = torch.tensor(x_np, device=device)
            t = torch.tensor(par, device=device)
            if kind == "arc":
                vel = torch.cat([exact.field(x[:, : n1 - 1], torch), torch.zeros_like(x[:, :1])], -1)
            else:
                vel = torch.zeros_like(x)
                vel[:, -1] = 1.0

            chords = (x[1:] - x[:-1]).norm(dim=1)
            if chords.numel():
                max_chord = max(max_chord, chords.max().item())
            if last_x is not None:
                max_chord = max(max_chord, (x[0] - last_x).norm().item())
            last_x = x[-1].clone()

            z, w = nets.E_jvp(x, vel)
            rec = nets.D(z)
            err_raw = (rec - x).norm(dim=1)
            x_top = torch.cdist(x, top, compute_mode="donot_use_mm_for_euclid_dist")
            x_bot = torch.cdist(x, bot, compute_mode="donot_use_mm_for_euclid_dist")
            via_top = (torch.cdist(rec, top, compute_mode="donot_use_mm_for_euclid_dist") + x_bot).min(1).values
            via_bot = (torch.cdist(rec, bot, compute_mode="donot_use_mm_for_euclid_dist") + x_top).min(1).values
            err_q = torch.minimum(err_raw, torch.minimum(via_top, via_bot))
            seam_distance = torch.minimum(x_top.min(1).values, x_bot.min(1).values)
            for sigma, tracker in away.items():
                mask = seam_distance >= sigma - delta
                if mask.any():
                    tracker.update(err_raw[mask], piece, t[mask])
            overlap = torch.cdist(z, z_top if kind == "arc" else z_bot, compute_mode="donot_use_mm_for_euclid_dist")
            for jj in range(n_impacts):
                (top_to_arcs if kind == "arc" else bot_to_cyls)[jj].update(overlap[:, jj], piece, t)
            speed = w.norm(dim=1)
            u = w / speed[:, None]
            vf = nets.V(z)
            uv = vf / vf.norm(dim=1, keepdim=True)
            vf_chord = (uv - u).norm(dim=1)
            accel = (w[1:] - w[:-1]).norm(dim=1) / (t[1:] - t[:-1])

            # The matrix-product distance matrices only select the nearest indices; the reported distances are recomputed from the selected pairs, so each one is an upper bound of the corresponding minimum.
            dpos = torch.cdist(z, zs)
            dist_pos = (z - zs[dpos.argmin(1)]).norm(dim=1)
            rev_pos = torch.minimum(rev_pos, (z[dpos.argmin(0)] - zs).norm(dim=1))

            def dc_distances(us):
                dc = torch.maximum(dpos, C * torch.cdist(u, us))
                k = dc.argmin(1)
                forward = torch.maximum((z - zs[k]).norm(dim=1), C * (u - us[k]).norm(dim=1))
                i = dc.argmin(0)
                backward = torch.maximum((z[i] - zs).norm(dim=1), C * (u[i] - us).norm(dim=1))
                return forward, backward

            dist_dc_diff, backward = dc_distances(us_diff)
            rev_dc_diff = torch.minimum(rev_dc_diff, backward)
            dist_dc_vf, backward = dc_distances(us_vf)
            rev_dc_vf = torch.minimum(rev_dc_vf, backward)
            del dpos

            values = {
                "reconstruction_raw": err_raw,
                "reconstruction_quotient_aware": err_q,
                "position_distance_to_stored_lift": dist_pos,
                "dC_distance_to_stored_lift_diff": dist_dc_diff,
                "dC_distance_to_stored_lift_vfield": dist_dc_vf,
                "vfield_direction_chord": vf_chord,
                "latent_speed_max": speed,
                "latent_speed_min": speed,
            }
            for q, val in values.items():
                trackers[q].update(val, piece, t)
                piece_track[q].update(val, piece, t)
            trackers["latent_acceleration_max"].update(accel, piece, t[:-1])
            piece_track["latent_acceleration_max"].update(accel, piece, t[:-1])

            idx = np.arange(start, start + len(par))
            keep = (idx % decimate == 0) | (idx == n_piece - 1)
            if keep.any():
                k = torch.tensor(np.where(keep)[0], device=device)
                block = torch.stack([t[k], err_raw[k], err_q[k], dist_pos[k], dist_dc_diff[k], dist_dc_vf[k], vf_chord[k], speed[k]], 1).cpu().numpy()
                for row in block:
                    profile.append([kind, j] + row.tolist())
            keep_c = (idx % coarse_every == 0) | (idx == n_piece - 1)
            if keep_c.any():
                coarse_x.append(x_np[keep_c])
                coarse_tag.extend([(kind, j, float(p)) for p in par[keep_c]])
            n_total += len(par)
        row = dict(piece=f"{kind}{j}", n_points=n_piece)
        for q, tr in piece_track.items():
            row[q] = tr.value
            row[q + "_at"] = None if tr.where is None else tr.where["parameter"]
        per_piece.append(row)

    summary = dict(
        n_net_points=n_total,
        delta_target=delta,
        max_consecutive_chord=max_chord,
        half_max_consecutive_chord=0.5 * max_chord,
        k1_length_estimate=total_length,
        arc_speed_max=v_max_arcs,
        n_arc_points=int(sum(len(t) for t in arc_times.values())),
        n_cylinder_points_each=cyl_count,
        profile_decimation=decimate,
        coarse_every=coarse_every,
        maxima={q: tr.as_dict() for q, tr in trackers.items()},
        reconstruction_raw_away_from_seams={str(sigma): tr.as_dict() for sigma, tr in away.items()},
        distance_from_E_g1_to_encoded_arcs=[tr.as_dict() for tr in top_to_arcs],
        distance_from_E_r0_to_encoded_cylinders=[tr.as_dict() for tr in bot_to_cyls],
        reverse_position_distance_max=rev_pos.max().item(),
        reverse_position_distance_argmax=int(rev_pos.argmax().item()),
        reverse_dC_diff_max=rev_dc_diff.max().item(),
        reverse_dC_diff_argmax=int(rev_dc_diff.argmax().item()),
        reverse_dC_vfield_max=rev_dc_vf.max().item(),
        reverse_dC_vfield_argmax=int(rev_dc_vf.argmax().item()),
    )
    return summary, per_piece, profile, np.vstack(coarse_x), coarse_tag


# ----------------------------------------------------------------------
# Seams, residual, stored lift, lower distortion, K2
# ----------------------------------------------------------------------


def unit(v):
    return v / v.norm(dim=-1, keepdim=True)


def angle_and_chord(a, b):
    chord = (a - b).norm(dim=-1)
    angle = 2.0 * torch.asin(torch.clamp(0.5 * chord, max=1.0))
    return angle, chord


def seam_table(nets: Nets, exact: Exact, arcs, n_impacts, C, stored, device):
    n1 = nets.n1
    rows = []
    corner_rows = []
    zs = torch.tensor(stored["positions"], device=device)
    tangent_sets = {"diff": torch.tensor(stored["tangents_diff"], device=device), "vfield": torch.tensor(stored["tangents_vfield"], device=device)}
    lam = torch.linspace(0.0, 1.0, 2001, dtype=torch.float64, device=device)
    for j in range(n_impacts):
        g = torch.tensor(arcs[j]["g"], device=device)
        r = torch.tensor(arcs[j]["r"], device=device)
        zero = torch.zeros(1, dtype=torch.float64, device=device)
        one = torch.ones(1, dtype=torch.float64, device=device)
        g0 = torch.cat([g, zero])[None]
        g1 = torch.cat([g, one])[None]
        r0 = torch.cat([r, zero])[None]
        flow_g = torch.cat([exact.field(g[None], torch), zero[None]], -1)
        flow_r = torch.cat([exact.field(r[None], torch), zero[None]], -1)
        e_s = torch.zeros(1, n1, dtype=torch.float64, device=device)
        e_s[0, -1] = 1.0
        z_g0, w_arc_end = nets.E_jvp(g0, flow_g)
        _, w_cyl_start = nets.E_jvp(g0, e_s)
        z_g1, w_cyl_end = nets.E_jvp(g1, e_s)
        z_r0, w_arc_start = nets.E_jvp(r0, flow_r)
        gap = (z_g1 - z_r0).norm().item()
        ent_angle, ent_chord = angle_and_chord(unit(w_arc_end), unit(w_cyl_start))
        ex_angle, ex_chord = angle_and_chord(unit(w_cyl_end), unit(w_arc_start))
        v_g0, v_g1, v_r0 = unit(nets.V(z_g0)), unit(nets.V(z_g1)), unit(nets.V(z_r0))
        vf_exit_angle, vf_exit_chord = angle_and_chord(v_g1, v_r0)
        rows.append(
            dict(
                impact=j,
                in_stored_lift_exit=bool(j < n_impacts - 1),
                flight_time=arcs[j]["T"],
                seam_gap=gap,
                relaxed_distance_g1_to_r0=float((g1 - r0).norm().item()),
                entry_angle_rad=ent_angle.item(),
                entry_angle_deg=math.degrees(ent_angle.item()),
                entry_chord=ent_chord.item(),
                entry_C_chord=C * ent_chord.item(),
                exit_angle_rad=ex_angle.item(),
                exit_angle_deg=math.degrees(ex_angle.item()),
                exit_chord=ex_chord.item(),
                exit_C_chord=C * ex_chord.item(),
                speed_arc_end=w_arc_end.norm().item(),
                speed_cyl_start=w_cyl_start.norm().item(),
                speed_cyl_end=w_cyl_end.norm().item(),
                speed_arc_start=w_arc_start.norm().item(),
                vfield_exit_chord=vf_exit_chord.item(),
                vfield_vs_curve_chord_arc_end=(v_g0 - unit(w_arc_end)).norm().item(),
                vfield_vs_curve_chord_cyl_start=(v_g0 - unit(w_cyl_start)).norm().item(),
                vfield_vs_curve_chord_cyl_end=(v_g1 - unit(w_cyl_end)).norm().item(),
                vfield_vs_curve_chord_arc_start=(v_r0 - unit(w_arc_start)).norm().item(),
            )
        )
        # Great-circle arcs of the corner-filled trace and their d_C distance to the stored lift.
        corners = [
            ("entry", z_g0, unit(w_arc_end), unit(w_cyl_start), ent_angle.item()),
            ("exit_at_E(g,1)", z_g1, unit(w_cyl_end), unit(w_arc_start), ex_angle.item()),
            ("exit_at_E(r(g),0)", z_r0, unit(w_cyl_end), unit(w_arc_start), ex_angle.item()),
        ]
        for label, pos, ua, ub, theta in corners:
            if theta < 1e-12:
                path = ua.expand(lam.shape[0], -1)
            else:
                path = (torch.sin((1.0 - lam) * theta)[:, None] * ua + torch.sin(lam * theta)[:, None] * ub) / math.sin(theta)
            dpos = (zs - pos).norm(dim=1)[None, :]
            row = dict(impact=j, corner=label, angle_rad=theta, n_points=int(lam.shape[0]))
            for key, us in tangent_sets.items():
                dtan = torch.cdist(path, us, compute_mode="donot_use_mm_for_euclid_dist")
                dist = torch.maximum(dpos, C * dtan).min(1).values
                row[f"max_dC_to_stored_{key}"] = dist.max().item()
                # The distance is C * theta Lipschitz in lambda, and the lambda mesh is 1 / 4000.
                row[f"bound_dC_to_stored_{key}"] = dist.max().item() + C * theta / 4000.0
            row["position_distance_to_stored"] = dpos.min().item()
            corner_rows.append(row)
    return rows, corner_rows


class SuspendedCurve:
    """The relaxed trajectory as a function of suspended time, with one arc beyond K1."""

    def __init__(self, arcs, n_impacts, n):
        self.arcs = arcs
        self.n = n
        self.kinds, self.index, bounds = [], [], [0.0]
        for j in range(n_impacts):
            self.kinds.append("arc")
            self.index.append(j)
            bounds.append(bounds[-1] + arcs[j]["T"])
            self.kinds.append("cyl")
            self.index.append(j)
            bounds.append(bounds[-1] + 1.0)
        self.k1_end = bounds[-1]
        self.kinds.append("arc")
        self.index.append(n_impacts)
        bounds.append(bounds[-1] + arcs[n_impacts]["T"])
        self.bounds = np.array(bounds)
        self.exit_times = np.array([self.bounds[2 * j + 2] for j in range(n_impacts)])
        self.entry_times = np.array([self.bounds[2 * j + 1] for j in range(n_impacts)])

    def __call__(self, t):
        piece = np.clip(np.searchsorted(self.bounds, t, side="right") - 1, 0, len(self.kinds) - 1)
        out = np.zeros((len(t), self.n + 1))
        for p in np.unique(piece):
            mask = piece == p
            local = t[mask] - self.bounds[p]
            j = self.index[p]
            if self.kinds[p] == "arc":
                local = np.clip(local, 0.0, self.arcs[j]["T"])
                out[mask, : self.n] = self.arcs[j]["sol"](local).T
            else:
                out[mask, : self.n] = self.arcs[j]["g"]
                out[mask, self.n] = np.clip(local, 0.0, 1.0)
        return out, piece


def dynamics_residual_k1(nets: Nets, curve: SuspendedCurve, tau, dt, device, chunk):
    """f(t) = |F_tau(E(x(t))) - E(x(t + tau))| on a uniform grid of suspended times of K1."""
    n_grid = int(math.ceil(curve.k1_end / dt)) + 1
    times = np.linspace(0.0, curve.k1_end, n_grid)
    classes = {"all": Tracker(), "no_seam_in_step": Tracker(), "entry_seam_in_step": Tracker(), "exit_seam_in_step": Tracker()}
    rk_gap = 0.0
    profile = []
    decimate = max(1, n_grid // 20000)
    for start in range(0, n_grid, chunk):
        t = times[start : start + chunk]
        x, _ = curve(t)
        y, _ = curve(t + tau)
        xt = torch.tensor(x, device=device)
        yt = torch.tensor(y, device=device)
        z = nets.E(xt)
        f5 = nets.flow_rk4(z, tau, 5)
        res = (f5 - nets.E(yt)).norm(dim=1)
        if start % (8 * chunk) == 0:
            f40 = nets.flow_rk4(z, tau, 40)
            rk_gap = max(rk_gap, (f40 - f5).norm(dim=1).max().item())
        crosses_exit = ((curve.exit_times[None, :] > t[:, None]) & (curve.exit_times[None, :] <= t[:, None] + tau)).any(1)
        crosses_entry = ((curve.entry_times[None, :] > t[:, None]) & (curve.entry_times[None, :] <= t[:, None] + tau)).any(1)
        tt = torch.tensor(t, device=device)
        masks = {
            "all": np.ones(len(t), dtype=bool),
            "no_seam_in_step": ~(crosses_exit | crosses_entry),
            "entry_seam_in_step": crosses_entry,
            "exit_seam_in_step": crosses_exit,
        }
        for key, mask in masks.items():
            if mask.any():
                m = torch.tensor(mask, device=device)
                classes[key].update(res[m], ("t", ""), tt[m])
        keep = np.arange(start, start + len(t)) % decimate == 0
        for ti, ri in zip(t[keep], res[torch.tensor(keep, device=device)].cpu().numpy()):
            profile.append([float(ti), float(ri)])
    # One-sided limits at the times whose image under the time-tau map is an exit seam.
    limits = []
    for j, te in enumerate(curve.exit_times):
        x, _ = curve(np.array([te - tau]))
        z = nets.E(torch.tensor(x, device=device))
        f5 = nets.flow_rk4(z, tau, 5)
        g1 = torch.tensor(np.concatenate([curve.arcs[j]["g"], [1.0]])[None], device=device)
        r0 = torch.tensor(np.concatenate([curve.arcs[j]["r"], [0.0]])[None], device=device)
        limits.append(dict(impact=j, source_time=float(te - tau), residual_target_g1=(f5 - nets.E(g1)).norm().item(), residual_target_r0=(f5 - nets.E(r0)).norm().item()))
    out = dict(
        n_grid=n_grid,
        dt=float(times[1] - times[0]),
        time_mesh=float(0.5 * (times[1] - times[0])),
        latent_flow="RK4 with 5 steps of tau / 5",
        max_difference_rk4_5_vs_40_steps=rk_gap,
        maxima={k: v.as_dict() for k, v in classes.items()},
        one_sided_limits_at_exit_seams=limits,
    )
    return out, profile


def stored_lift_consecutive(stored, tags, C):
    """Consecutive d_C distances of the stored lift at stride 1, by pair type."""
    z = stored["positions"]
    kinds = np.array([t[0] for t in tags])
    pair_type = np.where(
        kinds[:-1] == kinds[1:],
        np.where(kinds[:-1] == "arc", "within_arc", "within_bridge"),
        np.where(kinds[:-1] == "arc", "entry_arc_to_bridge", "exit_bridge_to_arc"),
    )
    dpos = np.linalg.norm(np.diff(z, axis=0), axis=1)
    out = {}
    rows = []
    for key in ("diff", "vfield"):
        u = stored[f"tangents_{key}"]
        dtan = np.linalg.norm(np.diff(u, axis=0), axis=1)
        dc = np.maximum(dpos, C * dtan)
        entry = {}
        selections = {
            "all_pairs": np.ones(len(dc), dtype=bool),
            "without_seam_pairs": (pair_type == "within_arc") | (pair_type == "within_bridge"),
            "within_arc": pair_type == "within_arc",
            "within_bridge": pair_type == "within_bridge",
            "entry_arc_to_bridge": pair_type == "entry_arc_to_bridge",
            "exit_bridge_to_arc": pair_type == "exit_bridge_to_arc",
        }
        for name, mask in selections.items():
            i = int(np.argmax(np.where(mask, dc, -np.inf)))
            entry[name] = dict(
                n_pairs=int(mask.sum()),
                max_dC=float(dc[mask].max()),
                argmax_index=i,
                max_position_step=float(dpos[mask].max()),
                max_tangent_chord=float(dtan[mask].max()),
                max_C_tangent_chord=float(C * dtan[mask].max()),
            )
        out[key] = entry
        for i in np.where((pair_type == "entry_arc_to_bridge") | (pair_type == "exit_bridge_to_arc"))[0]:
            rows.append(dict(tangents=key, index=int(i), pair_type=str(pair_type[i]), position_step=float(dpos[i]), tangent_chord=float(dtan[i]), dC=float(dc[i])))
    return out, rows


def lower_distortion(nets: Nets, coarse_x, coarse_tag, arcs, n_impacts, rho_values, L_E, delta_coarse, device):
    """min |E(x) - E(y)| and min |E(x) - E(y)| / d(x, y) over pairs of the coarse net with d(x, y) >= rho_0.

    d is the Euclidean distance of the relaxed coordinates, or the one-identification distance d_1(x, y) = min(|x - y|, min_j |x - (g_j, 1)| + |(r(g_j), 0) - y|, min_j |x - (r(g_j), 0)| + |(g_j, 1) - y|), an upper bound of the quotient pseudo-metric of the gluing.
    """
    x = torch.tensor(coarse_x, device=device)
    z = torch.cat([nets.E(x[i : i + 65536]) for i in range(0, x.shape[0], 65536)])
    g_all = np.array([a["g"] for a in arcs[:n_impacts]])
    r_all = np.array([a["r"] for a in arcs[:n_impacts]])
    top = torch.tensor(np.hstack([g_all, np.ones((n_impacts, 1))]), device=device)
    bot = torch.tensor(np.hstack([r_all, np.zeros((n_impacts, 1))]), device=device)
    to_top = torch.cdist(x, top, compute_mode="donot_use_mm_for_euclid_dist")
    to_bot = torch.cdist(x, bot, compute_mode="donot_use_mm_for_euclid_dist")
    n_pts = x.shape[0]
    rows_per_chunk = max(8, int(1.2e7 // n_pts))
    best = {(metric, rho): dict(min_ratio=math.inf, ratio_pair=None, min_latent=math.inf, latent_pair=None) for metric in ("relaxed", "one_identification") for rho in rho_values}
    for start in range(0, n_pts, rows_per_chunk):
        sl = slice(start, start + rows_per_chunk)
        # Matrix-product distance matrices: their absolute error is of the order of 1e-8 near zero and far below the thresholds rho_0 used here.
        d_rel = torch.cdist(x[sl], x)
        d_lat = torch.cdist(z[sl], z)
        d_one = d_rel.clone()
        for j in range(n_impacts):
            d_one = torch.minimum(d_one, to_top[sl, j][:, None] + to_bot[:, j][None, :])
            d_one = torch.minimum(d_one, to_bot[sl, j][:, None] + to_top[:, j][None, :])
        for metric, dist in (("relaxed", d_rel), ("one_identification", d_one)):
            for rho in rho_values:
                mask = dist >= rho
                if not mask.any():
                    continue
                ratio = torch.where(mask, d_lat / dist.clamp_min(1e-300), torch.full_like(d_lat, math.inf))
                lat = torch.where(mask, d_lat, torch.full_like(d_lat, math.inf))
                rec = best[(metric, rho)]
                v, i = ratio.flatten().min(0)
                if v.item() < rec["min_ratio"]:
                    a, b = divmod(i.item(), n_pts)
                    rec["min_ratio"] = v.item()
                    rec["ratio_pair"] = (start + a, b, dist[a, b].item(), d_lat[a, b].item())
                v, i = lat.flatten().min(0)
                if v.item() < rec["min_latent"]:
                    a, b = divmod(i.item(), n_pts)
                    rec["min_latent"] = v.item()
                    rec["latent_pair"] = (start + a, b, dist[a, b].item(), d_lat[a, b].item())
        del d_rel, d_lat, d_one
    rows = []
    for (metric, rho), rec in best.items():
        def describe(pair):
            if pair is None:
                return dict(x="", y="", distance=float("nan"), latent=float("nan"))
            ta, tb = coarse_tag[pair[0]], coarse_tag[pair[1]]
            return dict(x=f"{ta[0]}{ta[1]}@{ta[2]:.6f}", y=f"{tb[0]}{tb[1]}@{tb[2]:.6f}", distance=pair[2], latent=pair[3])
        pr, pl = describe(rec["ratio_pair"]), describe(rec["latent_pair"])
        certified = rec["min_latent"] - 2.0 * L_E * delta_coarse
        rows.append(
            dict(
                metric=metric,
                rho_0=rho,
                n_coarse_points=n_pts,
                coarse_mesh=delta_coarse,
                min_ratio=rec["min_ratio"],
                min_ratio_x=pr["x"],
                min_ratio_y=pr["y"],
                min_ratio_distance=pr["distance"],
                min_ratio_latent_distance=pr["latent"],
                min_latent_distance=rec["min_latent"],
                min_latent_x=pl["x"],
                min_latent_y=pl["y"],
                min_latent_pair_distance=pl["distance"],
                separation_bound_for_pairs_at_distance_rho_0_plus_2_mesh=certified,
                separation_bound_is_positive=bool(certified > 0),
            )
        )
    return rows


def jacobian_diagnostics(nets: Nets, x, batch=4096):
    """Spectral norms of the Jacobians at the relaxed points x (lower estimates of local Lipschitz constants)."""
    out = dict(E_max=0.0, E_sigma_min=math.inf, V_max=0.0, D_max=0.0, DE_minus_identity_max=0.0)
    eye = torch.eye(nets.n1, dtype=torch.float64, device=x.device)
    for i in range(0, x.shape[0], batch):
        xb = x[i : i + batch]
        je = nets.E_jac(xb)
        zb = nets.E(xb)
        jv = nets.V_jac(zb)
        jd = nets.D_jac(zb)
        sv = torch.linalg.svdvals(je)
        out["E_max"] = max(out["E_max"], sv[:, 0].max().item())
        out["E_sigma_min"] = min(out["E_sigma_min"], sv[:, -1].min().item())
        out["V_max"] = max(out["V_max"], torch.linalg.svdvals(jv)[:, 0].max().item())
        out["D_max"] = max(out["D_max"], torch.linalg.svdvals(jd)[:, 0].max().item())
        out["DE_minus_identity_max"] = max(out["DE_minus_identity_max"], torch.linalg.svdvals(jd @ je - eye)[:, 0].max().item())
    out["n_points"] = int(x.shape[0])
    return out


def k2_diagnostics(nets: Nets, exact: Exact, arcs, n_impacts, rho, tau, n_samples, n_residual, seed, device):
    """Random-sample maxima on the tubular neighborhood K2(rho) of K1."""
    rng = np.random.default_rng(seed)
    n = exact.n
    n1 = nets.n1
    flight = np.array([a["T"] for a in arcs[:n_impacts]])
    g_all = np.array([a["g"] for a in arcs[:n_impacts]])
    r_all = np.array([a["r"] for a in arcs[:n_impacts]])
    top = torch.tensor(np.hstack([g_all, np.ones((n_impacts, 1))]), device=device)
    bot = torch.tensor(np.hstack([r_all, np.zeros((n_impacts, 1))]), device=device)

    j = rng.choice(n_impacts, size=n_samples, p=flight / flight.sum())
    t = rng.uniform(0.0, flight[j])
    base = np.empty((n_samples, n))
    for jj in range(n_impacts):
        mask = j == jj
        base[mask] = arcs[jj]["sol"](t[mask]).T
    arc_pts = base + rho * unit_ball(rng, n_samples, n)
    inside = exact.in_domain(arc_pts)
    arc_pts = np.hstack([arc_pts[inside], np.zeros((int(inside.sum()), 1))])

    jc = rng.integers(n_impacts, size=n_samples)
    guard_pts = g_all[jc] + rho * exact.guard_ball(rng, n_samples)
    cyl_pts = np.hstack([guard_pts, rng.uniform(0.0, 1.0, (n_samples, 1))])

    def reconstruction(points, own_guard=None):
        raw_max, q_max = 0.0, 0.0
        for i in range(0, points.shape[0], 32768):
            x = torch.tensor(points[i : i + 32768], device=device)
            rec = nets.D(nets.E(x))
            raw = (rec - x).norm(dim=1)
            via_top = (torch.cdist(rec, top, compute_mode="donot_use_mm_for_euclid_dist") + torch.cdist(x, bot, compute_mode="donot_use_mm_for_euclid_dist")).min(1).values
            via_bot = (torch.cdist(rec, bot, compute_mode="donot_use_mm_for_euclid_dist") + torch.cdist(x, top, compute_mode="donot_use_mm_for_euclid_dist")).min(1).values
            q = torch.minimum(raw, torch.minimum(via_top, via_bot))
            if own_guard is not None:
                # For a cylinder point (g', s), the identified pair of its own fiber is (g', 1) and (r(g'), 0).
                gp = torch.tensor(own_guard[i : i + 32768], device=device)
                own_bot = torch.cat([exact.reset(gp, torch), torch.zeros_like(gp[:, :1])], -1)
                q = torch.minimum(q, (rec - own_bot).norm(dim=1) + (1.0 - x[:, -1]))
            raw_max = max(raw_max, raw.max().item())
            q_max = max(q_max, q.max().item())
        return raw_max, q_max

    arc_raw, arc_q = reconstruction(arc_pts)
    cyl_raw, cyl_q = reconstruction(cyl_pts, own_guard=guard_pts)

    gp = torch.tensor(guard_pts, device=device)
    one = torch.ones_like(gp[:, :1])
    gap = (nets.E(torch.cat([gp, one], -1)) - nets.E(torch.cat([exact.reset(gp, torch), 0.0 * one], -1))).norm(dim=1)

    sub = rng.choice(arc_pts.shape[0], size=min(20000, arc_pts.shape[0]), replace=False)
    jac_arc = jacobian_diagnostics(nets, torch.tensor(arc_pts[sub], device=device))
    jac_cyl = jacobian_diagnostics(nets, torch.tensor(cyl_pts[:20000], device=device))

    # One-step residual with the exact time-tau map of the relaxed space (scipy, as in the training data).
    res_pts = np.vstack([arc_pts[rng.choice(arc_pts.shape[0], size=n_residual, replace=False)], cyl_pts[rng.choice(n_samples, size=n_residual, replace=False)]])
    images = np.array([exact.system.tau_step(p, tau) for p in res_pts])
    z = nets.E(torch.tensor(res_pts, device=device))
    res = (nets.flow_rk4(z, tau, 5) - nets.E(torch.tensor(images, device=device))).norm(dim=1).cpu().numpy()

    return dict(
        rho=rho,
        n_arc_samples=int(arc_pts.shape[0]),
        n_cylinder_samples=int(cyl_pts.shape[0]),
        reconstruction_raw_max_arcs=arc_raw,
        reconstruction_raw_max_cylinders=cyl_raw,
        reconstruction_quotient_aware_max_arcs=arc_q,
        reconstruction_quotient_aware_max_cylinders=cyl_q,
        seam_gap_max=gap.max().item(),
        seam_gap_min=gap.min().item(),
        seam_gap_mean=gap.mean().item(),
        residual_n_samples=int(len(res)),
        residual_max_arc_samples=float(res[:n_residual].max()),
        residual_max_cylinder_samples=float(res[n_residual:].max()),
        jacobian_arcs=jac_arc,
        jacobian_cylinders=jac_cyl,
    )


def reset_jacobian_norms(exact: Exact, arcs, n_impacts):
    """Spectral norm of the Jacobian of the reset map restricted to the guard, at the impacts (central differences)."""
    out = []
    if exact.name == "rimless":
        basis = np.array([[0.0, 1.0]])
    else:
        basis = np.array([[1.0, -1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        basis[0] /= math.sqrt(2.0)
    h = 1e-6
    for j in range(n_impacts):
        g = arcs[j]["g"]
        cols = [(exact.reset(g + h * e, np) - exact.reset(g - h * e, np)) / (2 * h) for e in basis]
        out.append(float(np.linalg.svd(np.array(cols).T, compute_uv=False)[0]))
    return out


def write_csv(path: Path, rows, header=None):
    if not rows:
        return
    with path.open("w", newline="") as fh:
        if isinstance(rows[0], dict):
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        else:
            writer = csv.writer(fh)
            if header:
                writer.writerow(header)
            writer.writerows(rows)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=sorted(SYSTEMS), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--delta", type=float, default=1e-6, help="mesh of the net of K1 in the relaxed coordinates")
    parser.add_argument("--delta-coarse", type=float, default=5e-4, help="mesh of the coarse net used for pairs")
    parser.add_argument("--residual-dt", type=float, default=2e-5, help="suspended-time spacing of the residual grid")
    parser.add_argument("--rho", type=float, nargs="+", default=[0.01, 0.03, 0.1], help="radii of the tubular neighborhood K2")
    parser.add_argument("--rho0", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.5])
    parser.add_argument("--C", type=float, default=0.3)
    parser.add_argument("--k2-samples", type=int, default=200000)
    parser.add_argument("--k2-residual-samples", type=int, default=1000)
    parser.add_argument("--chunk", type=int, default=16384)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-memory-gb", type=float, default=2.0)
    parser.add_argument("--ref-rtol", type=float, default=1e-12)
    parser.add_argument("--ref-atol", type=float, default=1e-13)
    parser.add_argument("--seed", type=int, default=20261117)
    args = parser.parse_args()

    spec = SYSTEMS[args.system]
    out_dir = args.out_dir / args.system
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gb * 2**30 / total))
    t_start = time.time()

    run_dir = CODE_ROOT / "chyll_v2" / "runs" / spec["run"]
    lift_dir = CODE_ROOT / "chyll_v2" / "cycling_signature" / "data" / spec["lift_dir"]
    cfg = load_config(run_dir / "config.json")
    cfg.device = "cpu"
    state_dict = load_state_dict(run_dir / "model.pt")
    exact = Exact(args.system)
    n_impacts = spec["n_impacts"]
    tau = float(cfg.tau)

    # --- Step 1 ---------------------------------------------------------
    lip, lip_rows = lipschitz_bounds(state_dict, cfg)
    L_E, L_V, L_D = lip["L_E"], lip["L_V"], lip["L_D"]
    write_csv(out_dir / "lipschitz_layers.csv", lip_rows)
    print(f"[{args.system}] L_E <= {L_E:.6g}  L_V <= {L_V:.6g}  L_D <= {L_D:.6g}  exp(L_V tau) <= {lip['flow_lipschitz_bound_exp_L_V_tau']:.6g}", flush=True)

    nets = Nets(state_dict, cfg, device)
    module = CHyLLv2Networks(cfg).double()
    module.load_state_dict(state_dict)
    module.eval()
    probe = torch.randn(4096, cfg.state_dim, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    zp = module.encoder(probe)
    check = dict(
        encoder=float((nets.E(probe.to(device)).cpu() - zp).abs().max()),
        vfield=float((nets.V(zp.to(device)).cpu() - module.vfield(zp)).abs().max()),
        decoder=float((nets.D(zp.to(device)).cpu() - module.decoder(zp)).abs().max()),
    )
    direction = torch.randn(4096, cfg.state_dim, dtype=torch.float64, generator=torch.Generator().manual_seed(1)).to(device)
    pd = probe.to(device)
    central = (nets.E(pd + 1e-6 * direction) - nets.E(pd - 1e-6 * direction)) / 2e-6
    check["encoder_jvp_vs_central_difference"] = float((nets.E_jvp(pd, direction)[1] - central).abs().max())
    check["encoder_jacobian_vs_jvp"] = float((torch.einsum("bij,bj->bi", nets.E_jac(pd), direction) - nets.E_jvp(pd, direction)[1]).abs().max())
    # The vectorized exact maps against the scalar ones of the system classes.
    pts = exact.x0 + 0.05 * np.random.default_rng(0).normal(size=(64, exact.n))
    check["field_vs_class"] = float(max(np.abs(exact.field(p, np) - exact.system.base_vector_field(p)).max() for p in pts))
    check["reset_vs_class"] = float(max(np.abs(exact.reset(p, np) - exact.system.reset_map(p)).max() for p in pts))
    print(f"[{args.system}] implementation checks {check}", flush=True)

    # --- The exporter's samples and the stored lift --------------------
    segments, jump_pairs = simulate_limit_cycle(
        system=exact.system, x0=exact.x0, n_impacts=n_impacts, max_time=spec["max_time"], max_step=0.01, rtol=cfg.sim_rtol, atol=cfg.sim_atol
    )
    module32 = CHyLLv2Networks(cfg)
    module32.load_state_dict(state_dict)
    module32.eval()
    z32, x_aug, tags = encode_lift(module32.encoder, segments, jump_pairs, 50)
    base = spec["base"]
    stored = dict(
        positions=np.loadtxt(lift_dir / f"{base}_positions.csv"),
        tangents_diff=np.loadtxt(lift_dir / f"{base}_tangents.csv"),
        tangents_vfield=np.loadtxt(lift_dir / f"{base}_vfield_tangents.csv"),
    )
    positions_vfield = np.loadtxt(lift_dir / f"{base}_vfield_positions.csv")
    reproduction = dict(
        regenerated_shape=list(z32.shape),
        stored_shape=list(stored["positions"].shape),
        vfield_positions_equal_diff_positions=bool(np.array_equal(positions_vfield, stored["positions"])),
    )
    same_shape = z32.shape == stored["positions"].shape
    reproduction["same_shape"] = bool(same_shape)
    if same_shape:
        reproduction["max_abs_difference_positions"] = float(np.abs(z32 - stored["positions"]).max())
    else:
        raise RuntimeError(f"regenerated lift has shape {z32.shape}, stored lift has shape {stored['positions'].shape}")
    x_rec32 = module32.decoder(torch.as_tensor(z32, dtype=torch.float32)).numpy()
    err32 = np.linalg.norm(x_rec32 - x_aug, axis=1)
    g_aug = np.vstack([np.concatenate([g, [1.0]]) for g, _ in jump_pairs])
    rg_aug = np.vstack([np.concatenate([rg, [0.0]]) for _, rg in jump_pairs])
    gap32 = np.linalg.norm(
        module32.encoder(torch.as_tensor(g_aug, dtype=torch.float32)).numpy() - module32.encoder(torch.as_tensor(rg_aug, dtype=torch.float32)).numpy(), axis=1
    )
    arc_mask = np.array([t[0] == "arc" for t in tags])
    reproduction["report_recomputed"] = dict(
        reconstruction_mean=float(err32.mean()),
        reconstruction_median=float(np.median(err32)),
        reconstruction_p95=float(np.percentile(err32, 95)),
        reconstruction_max=float(err32.max()),
        reconstruction_argmax_index=int(err32.argmax()),
        reconstruction_argmax_tag=f"{tags[int(err32.argmax())][0]}{tags[int(err32.argmax())][1]}",
        reconstruction_max_arcs=float(err32[arc_mask].max()),
        reconstruction_max_bridges=float(err32[~arc_mask].max()),
        seam_gap_mean=float(gap32.mean()),
        seam_gap_max=float(gap32.max()),
        seam_gaps=[float(v) for v in gap32],
    )
    print(f"[{args.system}] exporter reproduction {reproduction}", flush=True)

    # --- Step 2: reference trajectory and K1 ----------------------------
    arcs = simulate_reference(exact, n_impacts + 1, spec["max_time"], args.ref_rtol, args.ref_atol)
    arcs_loose = simulate_reference(exact, n_impacts + 1, spec["max_time"], 1e-10, 1e-11)
    trajectory = dict(
        initial_condition=[float(v) for v in exact.x0],
        n_impacts=n_impacts,
        reference_solver=f"DOP853 rtol={args.ref_rtol} atol={args.ref_atol}",
        flight_times=[a["T"] for a in arcs[:n_impacts]],
        impacts=[[float(v) for v in a["g"]] for a in arcs[:n_impacts]],
        resets=[[float(v) for v in a["r"]] for a in arcs[:n_impacts]],
        impact_difference_reference_vs_looser_tolerance=float(max(np.abs(a["g"] - b["g"]).max() for a, b in zip(arcs[:n_impacts], arcs_loose[:n_impacts]))),
        impact_difference_reference_vs_exporter=float(max(np.linalg.norm(a["g"] - g) for a, (g, _) in zip(arcs[:n_impacts], jump_pairs))),
        reset_jacobian_norm_on_guard_at_impacts=reset_jacobian_norms(exact, arcs, n_impacts),
    )
    probe_t = [np.linspace(0.0, a["T"], 2001) for a in arcs[:n_impacts]]
    trajectory["arc_difference_reference_vs_looser_tolerance"] = float(max(np.abs(a["sol"](t) - b["sol"](np.minimum(t, b["T"]))).max() for a, b, t in zip(arcs[:n_impacts], arcs_loose[:n_impacts], probe_t)))
    print(f"[{args.system}] trajectory {json.dumps(trajectory)[:600]}", flush=True)

    # --- Step 3 on the net of K1 ---------------------------------------
    t0 = time.time()
    k1, per_piece, profile, coarse_x, coarse_tag = run_k1_net(nets, exact, arcs, n_impacts, args.delta, stored, args.C, args.chunk, device, delta_coarse=args.delta_coarse)
    k1["seconds"] = time.time() - t0
    print(f"[{args.system}] K1 net: {k1['n_net_points']} points in {k1['seconds']:.1f} s; half max chord {k1['half_max_consecutive_chord']:.3e}", flush=True)
    write_csv(out_dir / "k1_per_piece.csv", per_piece)
    write_csv(
        out_dir / "k1_profile_decimated.csv",
        profile,
        header=["piece_kind", "piece_index", "parameter", "reconstruction_raw", "reconstruction_quotient_aware", "position_distance_to_stored_lift", "dC_distance_to_stored_lift_diff", "dC_distance_to_stored_lift_vfield", "vfield_direction_chord", "latent_speed"],
    )

    seams, corners = seam_table(nets, exact, arcs, n_impacts, args.C, stored, device)
    write_csv(out_dir / "seam_table.csv", seams)
    write_csv(out_dir / "corner_arcs_to_stored_lift.csv", corners)

    curve = SuspendedCurve(arcs, n_impacts, exact.n)
    t0 = time.time()
    residual, residual_profile = dynamics_residual_k1(nets, curve, tau, args.residual_dt, device, 65536)
    residual["seconds"] = time.time() - t0
    write_csv(out_dir / "k1_dynamics_residual_decimated.csv", residual_profile, header=["suspended_time", "residual"])
    print(f"[{args.system}] residual maxima {residual['maxima']}", flush=True)

    consecutive, consecutive_rows = stored_lift_consecutive(stored, tags, args.C)
    write_csv(out_dir / "stored_lift_seam_pairs.csv", consecutive_rows)

    t0 = time.time()
    coarse_mesh = k1["coarse_every"] * args.delta
    distortion = lower_distortion(nets, coarse_x, coarse_tag, arcs, n_impacts, args.rho0, L_E, coarse_mesh, device)
    write_csv(out_dir / "lower_distortion.csv", distortion)
    print(f"[{args.system}] lower distortion on {coarse_x.shape[0]} coarse points in {time.time() - t0:.1f} s", flush=True)

    sub = torch.tensor(coarse_x, device=device)
    jac_k1 = jacobian_diagnostics(nets, sub)

    k2 = [k2_diagnostics(nets, exact, arcs, n_impacts, rho, tau, args.k2_samples, args.k2_residual_samples, args.seed, device) for rho in args.rho]
    k2_rows = []
    for entry in k2:
        row = {k: v for k, v in entry.items() if not isinstance(v, dict)}
        for part in ("jacobian_arcs", "jacobian_cylinders"):
            for k, v in entry[part].items():
                row[f"{part}_{k}"] = v
        k2_rows.append(row)
    write_csv(out_dir / "k2_diagnostics.csv", k2_rows)

    # Rimless wheel: the guard is one-dimensional, so the seam gap admits a net bound on a guard interval.
    guard_interval = None
    if args.system == "rimless":
        guard_interval = []
        omegas = np.array([a["g"][1] for a in arcs[:n_impacts]])
        c = exact.system.omega_restitution
        for rho in args.rho:
            lo, hi = omegas.min() - rho, omegas.max() + rho
            count = math.ceil((hi - lo) / (2.0 * args.delta)) + 1
            best = 0.0
            for start in range(0, count, 262144):
                w = torch.tensor(lo + (hi - lo) * np.arange(start, min(count, start + 262144)) / (count - 1), device=device)
                gpt = torch.stack([torch.full_like(w, exact.system.theta_guard), w, torch.ones_like(w)], 1)
                rpt = torch.stack([torch.full_like(w, exact.system.theta_reset), c * w, torch.zeros_like(w)], 1)
                best = max(best, (nets.E(gpt) - nets.E(rpt)).norm(dim=1).max().item())
            mesh = 0.5 * (hi - lo) / (count - 1)
            L_gap = L_E * (1.0 + c)
            guard_interval.append(dict(rho=rho, omega_low=float(lo), omega_high=float(hi), n_points=count, mesh=mesh, max_over_net=best, L_f=L_gap, bound=best + L_gap * mesh))

    # --- Tables ----------------------------------------------------------
    delta = args.delta
    L_rec = 1.0 + L_D * L_E
    mx = k1["maxima"]
    gaps = [s["seam_gap"] for s in seams]
    v_curve = max(1.0, k1["arc_speed_max"])
    L_res_time = L_E * v_curve * (lip["flow_lipschitz_bound_exp_L_V_tau"] + 1.0)
    table = [
        dict(quantity="(i) reconstruction |D(E(x)) - x|", declared_set="K1", max_over_net=mx["reconstruction_raw"]["value"], mesh=delta, L_f=L_rec, bound=mx["reconstruction_raw"]["value"] + L_rec * delta, status="certified on K1", note="L_f = 1 + L_D L_E"),
        dict(quantity="(i) quotient-aware reconstruction", declared_set="K1", max_over_net=mx["reconstruction_quotient_aware"]["value"], mesh=delta, L_f=L_rec, bound=mx["reconstruction_quotient_aware"]["value"] + L_rec * delta, status="certified on K1", note="minimum of three functions with Lipschitz constant 1 + L_D L_E"),
        dict(quantity="(ii) seam gap |E(g,1) - E(r(g),0)|", declared_set="impacts of K1 (finite)", max_over_net=max(gaps), mesh=0.0, L_f=float("nan"), bound=max(gaps), status="exact on the finite set", note="no net is needed; min over impacts %.6g" % min(gaps)),
        dict(quantity="(iii) one-step residual |F_tau(E(x)) - E(Phi_tau(x))|", declared_set="K1, suspended-time grid", max_over_net=residual["maxima"]["all"]["value"], mesh=residual["time_mesh"], L_f=L_res_time, bound=float("nan"), status="diagnostic", note="L_f = L_E v_max (exp(L_V tau) + 1) per unit of suspended time is too large for any usable mesh"),
        dict(quantity="(iv) entry direction chord |u^- - u^+|", declared_set="entry seams of K1 (finite)", max_over_net=max(s["entry_chord"] for s in seams), mesh=0.0, L_f=float("nan"), bound=float("nan"), status="diagnostic", note="pointwise values; the dependence on the impact point needs a Lipschitz bound of the Jacobian of E, which is not derived"),
        dict(quantity="(iv) exit direction chord |u^- - u^+|", declared_set="exit seams of K1 (finite)", max_over_net=max(s["exit_chord"] for s in seams), mesh=0.0, L_f=float("nan"), bound=float("nan"), status="diagnostic", note="pointwise values; same reason"),
        dict(quantity="(v) max consecutive d_C of the stored lift, all pairs", declared_set="stored lift (finite), diff tangents", max_over_net=consecutive["diff"]["all_pairs"]["max_dC"], mesh=0.0, L_f=float("nan"), bound=consecutive["diff"]["all_pairs"]["max_dC"], status="exact on the finite set", note="C = %.3g, stride 1" % args.C),
        dict(quantity="(v) max consecutive d_C of the stored lift, without seam pairs", declared_set="stored lift (finite), diff tangents", max_over_net=consecutive["diff"]["without_seam_pairs"]["max_dC"], mesh=0.0, L_f=float("nan"), bound=consecutive["diff"]["without_seam_pairs"]["max_dC"], status="exact on the finite set", note="C = %.3g, stride 1" % args.C),
        dict(quantity="(v) sup over K1 of the distance from E(x) to the stored positions", declared_set="K1", max_over_net=mx["position_distance_to_stored_lift"]["value"], mesh=delta, L_f=L_E, bound=mx["position_distance_to_stored_lift"]["value"] + L_E * delta, status="certified on K1", note="L_f = L_E; position component only"),
        dict(quantity="(v) sup over K1 of the d_C distance from the unit-direction lift to the stored lift", declared_set="K1 without corner arcs, diff tangents", max_over_net=mx["dC_distance_to_stored_lift_diff"]["value"], mesh=delta, L_f=float("nan"), bound=float("nan"), status="diagnostic", note="the unit direction has no Lipschitz bound from first-order data"),
    ]
    for sigma, entry in k1["reconstruction_raw_away_from_seams"].items():
        table.insert(
            2,
            dict(quantity="(i) reconstruction, points of K1 at distance >= %s from every (g_j,1) and (r(g_j),0)" % sigma, declared_set="K1 minus seam neighborhoods", max_over_net=entry["value"], mesh=delta, L_f=L_rec, bound=entry["value"] + L_rec * delta, status="certified on the restricted set", note="maximum over net points at seam distance >= sigma - mesh"),
        )
    for row in distortion:
        if row["metric"] == "one_identification":
            table.append(
                dict(
                    quantity="(vi) min |E(x)-E(y)| / d_1(x,y), d_1 >= %.3g" % row["rho_0"],
                    declared_set="pairs of the coarse net of K1",
                    max_over_net=row["min_ratio"],
                    mesh=row["coarse_mesh"],
                    L_f=L_E,
                    bound=row["separation_bound_for_pairs_at_distance_rho_0_plus_2_mesh"],
                    status="diagnostic (ratio); separation bound " + ("positive" if row["separation_bound_is_positive"] else "not positive"),
                    note="the column bound holds min |E(x)-E(y)| - 2 L_E mesh for pairs of K1 with d_1 >= rho_0 + 2 mesh",
                )
            )
    write_csv(out_dir / "bounds_table.csv", table)

    summary = dict(
        system=args.system,
        checkpoint=str(run_dir / "model.pt"),
        stored_lift=str(lift_dir / f"{base}_positions.csv"),
        arguments={k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        device=str(device),
        implementation_checks=check,
        lipschitz=lip,
        exporter_reproduction=reproduction,
        trajectory=trajectory,
        k1=k1,
        jacobian_spectral_norms_on_coarse_net_of_k1=jac_k1,
        seams=seams,
        dynamics_residual_k1=residual,
        stored_lift_consecutive_dC=consecutive,
        lower_distortion=distortion,
        k2=k2,
        seam_gap_on_guard_interval=guard_interval,
        bounds_table=table,
        seconds_total=time.time() - t_start,
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[{args.system}] wrote {out_dir} in {time.time() - t_start:.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
