"""Encoder of the relaxed space of the integrate-and-fire oscillator into R^2 with a linear latent vector field.

The relaxed space X' = [0, 1] union ({1} x [0, 1]) is parametrized by (x, s): the flow interval is (x, 0) and the cylinder is (1, s). The relaxed trajectory is w(t) = (t, 0) for t in [0, 1] and w(t) = (1, t - 1) for t in [1, 2]. The encoder E is an MLP of (x, s). The latent field is V(z) = Omega (z - c).
"""

from __future__ import annotations

import json
import math
import os

import numpy as np
import torch
from torch import nn


class Encoder(nn.Module):
    def __init__(self, width=64, depth=3):
        super().__init__()
        layers, d_in = [], 2
        for _ in range(depth):
            layers += [nn.Linear(d_in, width), nn.Tanh()]
            d_in = width
        layers.append(nn.Linear(d_in, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, w):
        return self.net(w)


class LatentModel(nn.Module):
    def __init__(self, width=64, depth=3):
        super().__init__()
        self.encoder = Encoder(width, depth)
        self.omega = nn.Parameter(0.1 * torch.randn(2, 2))
        self.center = nn.Parameter(torch.zeros(2))

    def field(self, z):
        return (z - self.center) @ self.omega.T


def relaxed_point(t):
    """w(t) and its velocity for t in [0, 2]. The sample t = 1 belongs to the cylinder piece (s = 0)."""
    t = torch.as_tensor(t, dtype=torch.float64)
    on_flow = t < 1.0
    w = torch.stack([torch.where(on_flow, t, torch.ones_like(t)), torch.where(on_flow, torch.zeros_like(t), t - 1.0)], dim=-1)
    dw = torch.stack([on_flow.to(t.dtype), (~on_flow).to(t.dtype)], dim=-1)
    return w, dw


def encode_with_velocity(model, w, dw):
    """E(w) and the directional derivative of E along dw."""
    return torch.func.jvp(model.encoder, (w,), (dw,))


def save_model(model, path, config):
    torch.save({"state_dict": model.state_dict(), "config": config}, path)


def load_model(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    model = LatentModel(cfg["width"], cfg["depth"]).double()
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, cfg


def flow_piece(model, n):
    """Positions and velocities of E(x, 0) at n equally spaced x in [0, 1], end points included."""
    x = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    w = torch.stack([x, torch.zeros_like(x)], dim=-1)
    dw = torch.tensor([1.0, 0.0], dtype=torch.float64).expand_as(w)
    z, v = encode_with_velocity(model, w, dw)
    return z.detach().numpy(), v.detach().numpy()


def cylinder_piece(model, n):
    """Positions and velocities of E(1, s) at n equally spaced s in [0, 1], end points included."""
    s = torch.linspace(0.0, 1.0, n, dtype=torch.float64)
    w = torch.stack([torch.ones_like(s), s], dim=-1)
    dw = torch.tensor([0.0, 1.0], dtype=torch.float64).expand_as(w)
    z, v = encode_with_velocity(model, w, dw)
    return z.detach().numpy(), v.detach().numpy()


def sample_trajectory(model, t):
    """Positions, autodiff velocities, and latent-field values along the relaxed trajectory at times t (taken mod 2)."""
    t = torch.as_tensor(np.mod(np.asarray(t, dtype=float), 2.0), dtype=torch.float64)
    w, dw = relaxed_point(t)
    z, v = encode_with_velocity(model, w, dw)
    f = model.field(z)
    return z.detach().numpy(), v.detach().numpy(), f.detach().numpy()


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def fit_rigid_alignment(Z, Z_ref):
    """Orthogonal Procrustes: Q in O(2) and b minimizing sum |Q z_i + b - zref_i|^2. No scaling."""
    mu, mu_ref = Z.mean(axis=0), Z_ref.mean(axis=0)
    H = (Z - mu).T @ (Z_ref - mu_ref)
    U, _, Vt = np.linalg.svd(H)
    Q = (U @ Vt).T
    b = mu_ref - Q @ mu
    return Q, b


def minimizing_arc(u_minus, u_plus, n=4001):
    """Points of the minimizing great-circle arc from u_minus to u_plus in S^1.

    Consecutive arc points are C theta / (n - 1) apart in d_C, where theta is the seam angle. With n = 4001 this is at most 1.3e-5 for the seam angles measured here (theta <= 0.155 rad, C = 1 / pi). The earlier default n = 64 left up to 7.8e-4.
    """
    a0 = math.atan2(u_minus[1], u_minus[0])
    da = math.atan2(u_minus[0] * u_plus[1] - u_minus[1] * u_plus[0], float(np.dot(u_minus, u_plus)))
    a = a0 + da * np.linspace(0.0, 1.0, n)
    return np.stack([np.cos(a), np.sin(a)], axis=1), abs(da)


def learned_ideal_trace(model, Q, b, n=20000, corner_filled=True):
    """Dense unit-direction trace of the learned map in the aligned coordinates.

    The trace is the union of the lifts of the flow piece and of the cylinder piece with autodiff tangents. With corner_filled, the arc of directions between the one-sided tangents is added at the flow-to-cylinder seam E(1, 0) and at the reset image E(0, 0). The position gap between E(1, 1) and E(0, 0) is not filled. Returns the points (flow piece, cylinder piece, then the two arcs), the number of points of each piece, and the seam data.
    """
    zf, vf = flow_piece(model, n)
    zc, vc = cylinder_piece(model, n)
    pieces = []
    for z, v in ((zf, vf), (zc, vc)):
        pieces.append(np.hstack([z @ Q.T + b, unit(v) @ Q.T]))
    seam = {
        "seam_gap": float(np.linalg.norm(zc[-1] - zf[0])),
        "joint_gap": float(np.linalg.norm(zc[0] - zf[-1])),
    }
    arc1, angle1 = minimizing_arc(unit(vf[-1]) @ Q.T, unit(vc[0]) @ Q.T)
    arc2, angle2 = minimizing_arc(unit(vc[-1]) @ Q.T, unit(vf[0]) @ Q.T)
    seam["seam_angle_flow_to_cylinder"] = angle1
    seam["seam_angle_cylinder_to_flow"] = angle2
    if corner_filled:
        pieces.append(np.hstack([np.tile(zf[-1] @ Q.T + b, (len(arc1), 1)), arc1]))
        pieces.append(np.hstack([np.tile(zf[0] @ Q.T + b, (len(arc2), 1)), arc2]))
    return np.vstack(pieces), (len(zf), len(zc)), seam


def write_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
