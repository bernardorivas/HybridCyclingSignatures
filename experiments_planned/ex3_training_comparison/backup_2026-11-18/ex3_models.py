"""Networks, labeled slice loader, anchoring term and model loading for the Example 3 training comparison.

- Independent and predictor-corrector models are the chyll_v2 ``CHyLLv2Networks`` bundle unchanged (encoder, latent field ``V(z)``, decoder), so their ``model.pt`` loads in the chyll_v2 exporters.
- The joint model is ``JointNetworks``: the chyll_v2 ``Encoder`` and ``Decoder`` and a slope-conditioned field ``V(z, phi_n)``, an MLP of the chyll_v2 shape (``build_mlp``, GELU, 3 hidden layers of 128) with input ``(z, phi_n)`` and output in ``R^m``. ``phi_n = (phi - PHI_MEAN) / PHI_STD`` with the mean and the population standard deviation of the five slopes of the experiment, in radians, fixed constants.
- ``anchor_loss(E_k, E_prev, x) = mean_x || E_k(x) - E_prev(x) ||^2`` (squared Euclidean norm in ``R^m``, mean over every sample of the batch).
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for p in (str(CODE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chyll_v2.chyll_v2.config import CHyLLv2Config, make_default  # noqa: E402
from chyll_v2.chyll_v2.data import TrajectorySliceDataset, _seed_worker  # noqa: E402
from chyll_v2.chyll_v2.networks import CHyLLv2Networks, Decoder, Encoder, build_mlp  # noqa: E402
from psi_system import SLOPE_BY_LABEL, SLOPES  # noqa: E402

_PHIS = np.array([s.phi for s in SLOPES], dtype=np.float64)
PHI_MEAN = float(_PHIS.mean())
PHI_STD = float(_PHIS.std())


def phi_normalized(phi: float) -> float:
    return (phi - PHI_MEAN) / PHI_STD


# ----------------------------------------------------------------------
# Joint model
# ----------------------------------------------------------------------


class SlopeConditionedVectorField(nn.Module):
    """``V(z, phi_n)``: chyll_v2 ``VectorField`` with one extra input coordinate."""

    def __init__(self, cfg: CHyLLv2Config):
        super().__init__()
        self.mlp = build_mlp(
            in_dim=cfg.latent_dim + 1,
            out_dim=cfg.latent_dim,
            hidden=cfg.vfield_hidden,
            n_layers=cfg.vfield_layers,
            use_sin_last=False,
            sin_omega=cfg.sin_omega,
        )

    def forward(self, z: torch.Tensor, phi_n: torch.Tensor) -> torch.Tensor:
        # phi_n: shape (..., 1) matching the leading shape of z, or a single value of shape () or (1,).
        phi_n = phi_n.to(dtype=z.dtype, device=z.device)
        if phi_n.dim() != z.dim():
            if phi_n.numel() != 1:
                raise ValueError(f"phi_n of shape {tuple(phi_n.shape)} does not match z of shape {tuple(z.shape)}")
            phi_n = phi_n.reshape([1] * z.dim())
        phi_n = phi_n.expand(*z.shape[:-1], 1)
        return self.mlp(torch.cat([z, phi_n], dim=-1))


class JointNetworks(nn.Module):
    """Encoder, slope-conditioned field and decoder, built in the order of ``CHyLLv2Networks``."""

    def __init__(self, cfg: CHyLLv2Config):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.vfield = SlopeConditionedVectorField(cfg)
        self.decoder = Decoder(cfg)


class ConditionedODEFunc(nn.Module):
    """torchdiffeq function ``(t, z) -> V(z, phi_n)`` with ``phi_n`` of shape (B, 1) set per batch.

    ``phi_n`` is a plain tensor attribute, not a parameter, so the adjoint method does not differentiate it.
    """

    def __init__(self, vfield: SlopeConditionedVectorField):
        super().__init__()
        self.vfield = vfield
        self.phi_n: torch.Tensor | None = None

    def set_phi(self, phi_n: torch.Tensor) -> None:
        self.phi_n = phi_n.detach().reshape(-1, 1)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        if self.phi_n is None:
            raise RuntimeError("phi_n is not set")
        return self.vfield(z, self.phi_n)


class _FixedSlopeField(nn.Module):
    """``z -> V(z, phi_n)`` at one fixed slope, with the signature of the chyll_v2 ``VectorField``."""

    def __init__(self, vfield: SlopeConditionedVectorField, phi_n: float):
        super().__init__()
        self.vfield = vfield
        self.register_buffer("phi_n", torch.tensor([phi_n], dtype=torch.float32))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.vfield(z, self.phi_n)


# ----------------------------------------------------------------------
# Labeled slices
# ----------------------------------------------------------------------


class LabeledSliceDataset(TrajectorySliceDataset):
    """``TrajectorySliceDataset`` that also returns the slope index of the slice's trajectory."""

    def __init__(self, trajectories, labels, horizon, s_high=0.9, s_low=0.1):
        super().__init__(trajectories, horizon, s_high=s_high, s_low=s_low)
        if len(labels) != len(trajectories):
            raise ValueError("one label per trajectory")
        self.labels = np.asarray(labels, dtype=np.int64)

    def __getitem__(self, idx: int):
        states, times, glue, seam = super().__getitem__(idx)
        traj_idx = int(np.searchsorted(self._cumulative, idx, side="right") - 1)
        return states, times, glue, seam, int(self.labels[traj_idx])


def collate_labeled(batch):
    return (
        torch.stack([b[0] for b in batch]),
        torch.stack([b[1] for b in batch]),
        torch.stack([b[2] for b in batch]),
        torch.stack([b[3] for b in batch]),
        torch.tensor([b[4] for b in batch], dtype=torch.long),
    )


def make_labeled_loader(trajectories, labels, horizon, batch_size, s_high, s_low, seed) -> DataLoader:
    """Same construction as ``chyll_v2.data.make_slice_loader`` (shuffle, drop_last, seeded generator)."""
    ds = LabeledSliceDataset(trajectories, labels, horizon, s_high=s_high, s_low=s_low)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_labeled,
        drop_last=True,
        generator=generator,
        worker_init_fn=_seed_worker,
    )


# ----------------------------------------------------------------------
# Anchoring
# ----------------------------------------------------------------------


def anchor_loss(encoder: nn.Module, anchor_encoder: nn.Module, states: torch.Tensor) -> torch.Tensor:
    """``mean over samples of || E_k(x) - E_prev(x) ||^2``; ``anchor_encoder`` is frozen."""
    with torch.no_grad():
        z_prev = anchor_encoder(states)
    z = encoder(states)
    return ((z - z_prev) ** 2).sum(dim=-1).mean()


# ----------------------------------------------------------------------
# Hashes and loading
# ----------------------------------------------------------------------


def state_dict_digest(state: dict) -> str:
    h = hashlib.sha256()
    for name in sorted(state):
        h.update(name.encode())
        h.update(state[name].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compass_config() -> CHyLLv2Config:
    return make_default("compass_gait")


class LoadedModel:
    """A trained model as the analysis uses it.

    ``coords`` is ``"psi"`` (models of this experiment) or ``"theta"`` (archived per-slope models, trained in absolute angles at slope ``theta_phi``). ``encode(x_psi_aug, phi)`` returns latent points for relaxed states given in psi at slope ``phi``. ``field(phi)`` returns ``z -> V(z)`` at that slope.
    """

    def __init__(self, path: Path, kind: str, coords: str, label: str, theta_phi: float | None = None):
        self.path = Path(path)
        self.kind = kind
        self.coords = coords
        self.label = label
        self.theta_phi = theta_phi
        cfg = compass_config()
        self.cfg = cfg
        state = torch.load(self.path, map_location="cpu", weights_only=True)
        self.nets = JointNetworks(cfg) if kind == "joint" else CHyLLv2Networks(cfg)
        self.nets.load_state_dict(state)
        self.nets.eval()
        for p in self.nets.parameters():
            p.requires_grad_(False)
        self.sha256 = file_sha256(self.path)

    def to_input(self, x_psi_aug: np.ndarray, phi: float) -> np.ndarray:
        x = np.array(x_psi_aug, dtype=np.float64, copy=True)
        if self.coords == "theta":
            if self.theta_phi is not None and abs(self.theta_phi - phi) > 1e-12:
                raise ValueError(f"theta model trained at {self.theta_phi} used at slope {phi}")
            x[..., :2] -= phi
        return x

    def from_output(self, x_aug: np.ndarray, phi: float) -> np.ndarray:
        x = np.array(x_aug, dtype=np.float64, copy=True)
        if self.coords == "theta":
            x[..., :2] += phi
        return x

    def encoder_torch(self, x_psi_aug: torch.Tensor, phi: float) -> torch.Tensor:
        if self.coords == "theta":
            shift = torch.zeros(x_psi_aug.shape[-1], dtype=x_psi_aug.dtype)
            shift[:2] = phi
            x_psi_aug = x_psi_aug - shift
        return self.nets.encoder(x_psi_aug)

    @torch.no_grad()
    def encode(self, x_psi_aug: np.ndarray, phi: float, batch: int = 65536) -> np.ndarray:
        x = self.to_input(x_psi_aug, phi)
        flat = x.reshape(-1, x.shape[-1])
        out = []
        for i in range(0, len(flat), batch):
            out.append(self.nets.encoder(torch.as_tensor(flat[i:i + batch], dtype=torch.float32)).double().numpy())
        z = np.concatenate(out) if out else np.zeros((0, self.cfg.latent_dim))
        return z.reshape(*x.shape[:-1], z.shape[-1])

    @torch.no_grad()
    def decode(self, z: np.ndarray, phi: float) -> np.ndarray:
        x = self.nets.decoder(torch.as_tensor(z, dtype=torch.float32)).double().numpy()
        return self.from_output(x, phi)

    def field(self, phi: float) -> nn.Module:
        if self.kind == "joint":
            return _FixedSlopeField(self.nets.vfield, phi_normalized(phi))
        return self.nets.vfield


def load_run(run_dir: Path) -> LoadedModel:
    """Load a run of this experiment from its ``ex3_run.json``."""
    run_dir = Path(run_dir)
    side = json.loads((run_dir / "ex3_run.json").read_text())
    kind = "joint" if side["arm"] == "joint" else "standard"
    label = side["arm"] + ":" + ",".join(side["slopes"]) + f":seed{side['seed']}"
    return LoadedModel(run_dir / "model.pt", kind, "psi", label)


def load_archived(label: str) -> LoadedModel:
    """Archived per-slope reference model (absolute angles, ``w_v = 0``)."""
    spec = SLOPE_BY_LABEL[label]
    path = CODE_ROOT / "chyll_v2" / "runs" / spec.archived_run / "model.pt"
    return LoadedModel(path, "standard", "theta", f"archived:{label}", theta_phi=spec.phi)
