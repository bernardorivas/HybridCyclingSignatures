"""Encoder-only ablation of the CHyLL v2 model (experiment E5b).

The full model (``train.py``) encodes a slice of the tau-semiflow on the
mapping cylinder, integrates the latent vector field from the first encoded
sample, and minimizes

    w_x L_x + w_z L_z + w_g L_g + w_v L_v + w_c L_c,

where ``L_x`` decodes the rolled-out latent states and ``L_z`` compares the
rolled-out latent states with the encoded ones.

This module removes the latent vector field, its ODE integration, and every
term that involves a rolled-out latent state. What is trained is the encoder
``E`` and the decoder ``D`` on the same slices, with

    w_x L_x + w_g L_g + w_v L_v + w_c L_c + w_conf L_conf.

- ``L_x``: ``losses.reconstruction_loss`` of ``D(E(x_k))`` against ``x_k``
  over every sample of the slice. The original term has no mask near the
  seam, so none is applied here.
- ``L_g``: ``losses.gluing_loss`` (unchanged) on the detected gluing edges.
- ``L_v``: seam tangent matching on the detected seam edges (cylinder entry
  and gluing exit). ``seam_mode="velocity"`` is ``losses.seam_velocity_loss``
  (unchanged; it never used the vector field). ``seam_mode="direction"`` is
  :func:`seam_direction_loss`, the same stencil with both one-sided
  differences normalized.
- ``L_c``: ``losses.anti_collapse_loss`` (unchanged).
- ``L_conf``: :func:`conformal_loss`, a port of ``compute_conformal_loss``
  from ``src/losses.py``.

The data, the detected jumps, the slice loader and its seed, the network
classes, the optimizer settings and the schedule are those of ``train.py``.
The full ``CHyLLv2Networks`` bundle is instantiated so that the encoder and
decoder receive the same initial weights as in the full model for the same
seed and so that ``model.pt`` loads in the existing exporters. The vector
field is frozen, is never evaluated, and is saved with its initial values.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from .config import CHyLLv2Config
from .data import (
    identify_entry_bool,
    identify_gluing_bool,
    identify_gluing_indices,
    identify_seam_bool,
    make_slice_loader,
)
from .losses import (
    anti_collapse_loss,
    gluing_loss,
    reconstruction_loss,
    seam_velocity_loss,
)
from .networks import CHyLLv2Networks
from .systems.base import Trajectory
from .train import resolve_device, seed_training


SEAM_MODES = ("direction", "velocity")
SEAM_DIRECTION_EPS = 1e-8
LEGACY_CONFORMAL_WEIGHT = 0.01
CONFORMAL_MAX_SAMPLES = 64


@dataclass
class EncoderOnlyLossOutputs:
    total: torch.Tensor
    L_x: torch.Tensor
    L_g: torch.Tensor
    L_v: torch.Tensor
    L_c: torch.Tensor
    L_conf: torch.Tensor


# ----------------------------------------------------------------------
# Loss terms that do not exist in ``losses.py``
# ----------------------------------------------------------------------


def seam_direction_loss(
    z_encoded: torch.Tensor,
    seam_mask: torch.Tensor,
    eps: float = SEAM_DIRECTION_EPS,
) -> torch.Tensor:
    """Seam tangent matching on normalized finite-difference directions.

    The stencil and the index set are those of
    :func:`chyll_v2.losses.seam_velocity_loss`. For every seam edge ``k``
    (``seam_mask[:, k]`` true, ``1 <= k <= T - 3``) put

        a_k = z_k - z_{k-1}        backward difference ending at the tail,
        b_k = z_{k+2} - z_{k+1}    forward difference starting at the head.

    The seam edge ``z_{k+1} - z_k`` itself is skipped, as in the original.
    The loss is the mean over the seam edges of

        1 - <a_k, b_k> / ((|a_k| + eps) (|b_k| + eps)),

    the cosine mismatch used by ``compute_seam_loss`` in ``src/losses.py``.
    At a cylinder-entry edge ``a_k`` lies on the incoming base arc and
    ``b_k`` on the bridge; at a gluing-exit edge ``a_k`` lies on the bridge
    and ``b_k`` on the outgoing base arc.

    Relation to the original: ``seam_velocity_loss`` is the mean of
    ``|a_k - b_k|^2 / dt^2``, which penalizes a mismatch of direction and of
    speed. When ``|a_k| = |b_k| = l`` it equals ``(2 l^2 / dt^2)`` times the
    summand above. The normalized version constrains the direction only and
    does not depend on ``dt``.
    """
    _, T, _ = z_encoded.shape
    if seam_mask.dtype != torch.bool:
        seam_mask = seam_mask.bool()
    if T < 4 or not seam_mask.any():
        return z_encoded.new_zeros(())
    interior = torch.zeros_like(seam_mask)
    interior[:, 1:T - 2] = seam_mask[:, 1:T - 2]
    if not interior.any():
        return z_encoded.new_zeros(())
    backward = z_encoded[:, 1:T - 2, :] - z_encoded[:, 0:T - 3, :]
    forward = z_encoded[:, 3:T, :] - z_encoded[:, 2:T - 1, :]
    sub_mask = interior[:, 1:T - 2]
    a = backward[sub_mask]
    b = forward[sub_mask]
    ua = a / (a.norm(dim=-1, keepdim=True) + eps)
    ub = b / (b.norm(dim=-1, keepdim=True) + eps)
    return (1.0 - (ua * ub).sum(dim=-1)).mean()


def encoder_jacobian(encoder: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Per-sample Jacobian of the encoder, shape ``(N, m, n + 1)``.

    One reverse pass per latent coordinate, with the graph kept so that the
    result can be differentiated with respect to the encoder parameters.
    ``src/losses.py`` uses ``vmap(jacrev(.))``, which fails on this encoder
    because its forward pass writes the input into a zero tensor in place.
    """
    x = x.detach().requires_grad_(True)
    z = encoder(x)
    rows = [
        torch.autograd.grad(z[:, j].sum(), x, create_graph=True)[0]
        for j in range(z.shape[-1])
    ]
    return torch.stack(rows, dim=1)


def conformal_loss(
    encoder: torch.nn.Module,
    x: torch.Tensor,
    max_samples: int = CONFORMAL_MAX_SAMPLES,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Port of ``compute_conformal_loss`` from ``src/losses.py``.

    ``L_conf = mean_i || lambda_i I - J_i^T J_i ||_F^2`` with
    ``lambda_i = tr(J_i^T J_i) / (n + 1)``, where ``J_i`` is the Jacobian of
    the encoder with respect to the augmented state ``(x, s)`` at sample
    ``i``. ``x`` has shape ``(N, n + 1)``; when ``N > max_samples`` a random
    subset of ``max_samples`` rows is used, as in the original.

    Two implementation differences from the original, neither of which
    changes the value for a given subset: the Jacobian comes from
    :func:`encoder_jacobian`, and the subset is drawn on the CPU from
    ``generator`` (the original draws from the global generator of the
    device), so that training does not consume the global random stream.
    """
    n_aug = x.shape[-1]
    if x.shape[0] > max_samples:
        idx = torch.randperm(x.shape[0], generator=generator)[:max_samples]
        x = x[idx.to(x.device)]
    jac = encoder_jacobian(encoder, x)                          # (N, m, n+1)
    jtj = jac.transpose(-2, -1) @ jac                           # (N, n+1, n+1)
    lam = jtj.diagonal(dim1=-2, dim2=-1).sum(-1) / n_aug        # (N,)
    eye = torch.eye(n_aug, device=x.device, dtype=x.dtype)
    target = lam.view(-1, 1, 1) * eye.unsqueeze(0)
    return ((jtj - target) ** 2).sum(dim=(-2, -1)).mean()


# ----------------------------------------------------------------------
# Composite
# ----------------------------------------------------------------------


def encoder_only_losses(
    nets: CHyLLv2Networks,
    cfg: CHyLLv2Config,
    states: torch.Tensor,           # (B, T, n + 1)
    glue_mask: torch.Tensor,        # (B, T - 1) bool
    seam_mask: torch.Tensor,        # (B, T - 1) bool
    *,
    seam_mode: str,
    w_conf: float,
    conformal_max_samples: int = CONFORMAL_MAX_SAMPLES,
    conformal_generator: torch.Generator | None = None,
) -> EncoderOnlyLossOutputs:
    """One forward pass of the encoder-only model. ``nets.vfield`` is not used."""
    if seam_mode not in SEAM_MODES:
        raise ValueError(f"seam_mode must be one of {SEAM_MODES}, got {seam_mode!r}")
    z_encoded = nets.encoder(states)                          # (B, T, m)
    states_decoded = nets.decoder(z_encoded)                  # (B, T, n + 1)

    L_x = reconstruction_loss(states, states_decoded)
    L_g = gluing_loss(z_encoded, glue_mask)
    if cfg.w_v > 0:
        if seam_mode == "velocity":
            L_v = seam_velocity_loss(z_encoded, seam_mask, dt=cfg.tau)
        else:
            L_v = seam_direction_loss(z_encoded, seam_mask)
    else:
        L_v = z_encoded.new_zeros(())
    L_c = anti_collapse_loss(z_encoded, cfg.collapse_threshold)
    if w_conf > 0:
        L_conf = conformal_loss(
            nets.encoder,
            states.reshape(-1, states.shape[-1]),
            max_samples=conformal_max_samples,
            generator=conformal_generator,
        )
    else:
        L_conf = z_encoded.new_zeros(())

    total = (
        cfg.w_x * L_x
        + cfg.w_g * L_g
        + cfg.w_v * L_v
        + cfg.w_c * L_c
        + w_conf * L_conf
    )
    return EncoderOnlyLossOutputs(
        total=total, L_x=L_x, L_g=L_g, L_v=L_v, L_c=L_c, L_conf=L_conf
    )


# ----------------------------------------------------------------------
# Provenance helpers
# ----------------------------------------------------------------------


def module_digest(module: torch.nn.Module) -> str:
    """SHA-256 of the names and the raw bytes of a module's state dict."""
    digest = hashlib.sha256()
    for name, tensor in module.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def data_digest(
    trajectories: List[Trajectory], s_high: float, s_low: float
) -> dict:
    """Hashes and counts of the training data and of the detected seams.

    The masks are the ones ``TrajectorySliceDataset`` builds, so two runs with
    equal digests train on the same samples, gluing edges and seam edges.
    """
    h_states = hashlib.sha256()
    h_times = hashlib.sha256()
    h_glue = hashlib.sha256()
    h_seam = hashlib.sha256()
    h_glue_idx = hashlib.sha256()
    n_samples = n_glue = n_entry = n_cylinder = 0
    for traj in trajectories:
        h_states.update(np.ascontiguousarray(traj.states).tobytes())
        h_times.update(np.ascontiguousarray(traj.times).tobytes())
        glue = identify_gluing_bool(traj, s_high=s_high, s_low=s_low)
        seam = identify_seam_bool(traj, s_high=s_high, s_low=s_low)
        entry = identify_entry_bool(traj)
        glue_idx = identify_gluing_indices(traj, s_high=s_high, s_low=s_low)
        h_glue.update(np.ascontiguousarray(glue).tobytes())
        h_seam.update(np.ascontiguousarray(seam).tobytes())
        h_glue_idx.update(np.ascontiguousarray(glue_idx, dtype=np.int64).tobytes())
        n_samples += len(traj)
        n_glue += int(glue.sum())
        n_entry += int(entry.sum())
        n_cylinder += int((traj.states[:, -1] > 0).sum())
    return {
        "n_trajectories": len(trajectories),
        "n_samples": n_samples,
        "n_cylinder_samples": n_cylinder,
        "n_gluing_edges": n_glue,
        "n_entry_edges": n_entry,
        "sha256_states": h_states.hexdigest(),
        "sha256_times": h_times.hexdigest(),
        "sha256_glue_mask": h_glue.hexdigest(),
        "sha256_seam_mask": h_seam.hexdigest(),
        "sha256_gluing_indices": h_glue_idx.hexdigest(),
    }


IDENTICAL_TO_FULL_MODEL = [
    "system configuration defaults (make_default) and command-line overrides",
    "seeding (train.seed_training with the same seed)",
    "training data: same simulator calls and same random draws (generate_trajectories)",
    "data-driven jump detection: same thresholds and functions (identify_gluing_bool, identify_seam_bool)",
    "curriculum windows and mini-batches: make_slice_loader with the same horizon, batch size and loader seed, so batch k of a horizon holds the same slices",
    "encoder and decoder classes, latent dimension, and initial weights (the full CHyLLv2Networks bundle is built in the same order after the same seeding)",
    "AdamW learning rate and weight decay, cosine schedule with the same T_max, number of steps, gradient-clipping threshold",
    "L_g (losses.gluing_loss) and L_c (losses.anti_collapse_loss), unchanged functions on the same encoded samples",
]

DIFFERENCES_FROM_FULL_MODEL = [
    "the latent vector field is frozen and never evaluated; no ODE integration; model.pt stores its initial values",
    "L_z (rolled-out against encoded latent states) is removed; config.json records w_z = 0.0",
    "L_x decodes the encoded sample E(x_k) instead of the rolled-out latent state; as in the original it has no mask near the seam",
    "the optimizer holds the encoder and decoder parameters only, and the gradient norm that is clipped is taken over those parameters only (in the full model it includes the vector-field gradients)",
    "seam_mode='direction' replaces losses.seam_velocity_loss by the normalized version (same stencil and seam edges); seam_mode='velocity' keeps the original function",
    "w_conf > 0 adds the conformal term, which the full model does not have; its subsample is drawn from a separate CPU generator seeded with the run seed",
    "the training loop of the full model draws no random numbers apart from the seeded loader generator, so removing the vector field does not shift any random stream; GPU arithmetic is not deterministic in either model",
    "a Phase B run starts from the encoder-only Phase A checkpoint, not from a full-model checkpoint",
    "no rollout figure is produced; train_log.jsonl has no L_z column and has an L_conf column",
]


# ----------------------------------------------------------------------
# Training loop (mirrors ``train.train``)
# ----------------------------------------------------------------------


def build_networks(
    cfg: CHyLLv2Config, load_from: str | None = None
) -> tuple[CHyLLv2Networks, torch.device]:
    """Seed and build the networks as ``train.train`` does, then freeze the
    vector field."""
    seed_training(cfg.seed)
    device = resolve_device(cfg.device)
    nets = CHyLLv2Networks(cfg).to(device)
    if load_from is not None:
        state = torch.load(load_from, map_location=device, weights_only=True)
        nets.load_state_dict(state)
        print(f"[encoder_only] initialized from checkpoint: {load_from}", flush=True)
    for param in nets.vfield.parameters():
        param.requires_grad_(False)
    return nets, device


def train_encoder_only(
    cfg: CHyLLv2Config,
    trajectories: List[Trajectory],
    *,
    seam_mode: str,
    w_conf: float,
    load_from: str | None = None,
    conformal_max_samples: int = CONFORMAL_MAX_SAMPLES,
    sidecar: dict | None = None,
) -> CHyLLv2Networks:
    """Train the encoder and the decoder; write ``model.pt``, ``config.json``,
    ``train_log.jsonl`` and ``ablation.json`` into ``cfg.run_dir``."""
    if seam_mode not in SEAM_MODES:
        raise ValueError(f"seam_mode must be one of {SEAM_MODES}, got {seam_mode!r}")
    nets, device = build_networks(cfg, load_from)
    trainable = [p for p in nets.parameters() if p.requires_grad]
    vfield_before = module_digest(nets.vfield)
    encoder_initial = module_digest(nets.encoder)
    decoder_initial = module_digest(nets.decoder)

    optim = AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_updates = cfg.steps_per_horizon * len(cfg.curriculum_horizons)
    scheduler = (
        CosineAnnealingLR(optim, T_max=total_updates)
        if cfg.cosine_schedule
        else None
    )
    conformal_generator = torch.Generator()
    conformal_generator.manual_seed(cfg.seed)

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config_payload = asdict(cfg)
    config_payload["ablation"] = "encoder_only"
    (run_dir / "config.json").write_text(
        json.dumps(config_payload, indent=2, default=str)
    )
    record_base = {
        "experiment": "E5b: encoder-only ablation of the chyll_v2 model",
        "system": cfg.system_name,
        "seed": cfg.seed,
        "device": str(device),
        "torch_version": torch.__version__,
        "argv": list(sys.argv),
        "load_from": load_from,
        "loss": {
            "formula": "w_x L_x + w_g L_g + w_v L_v + w_c L_c + w_conf L_conf",
            "w_x": cfg.w_x,
            "w_g": cfg.w_g,
            "w_v": cfg.w_v,
            "w_c": cfg.w_c,
            "w_conf": w_conf,
            "w_z": "term removed",
            "seam_mode": seam_mode,
            "seam_direction_eps": SEAM_DIRECTION_EPS,
            "collapse_threshold": cfg.collapse_threshold,
            "conformal_max_samples": conformal_max_samples,
            "L_x": "losses.reconstruction_loss(x, D(E(x))) over all samples of the slice, no mask",
            "L_g": "losses.gluing_loss(E(x), glue_mask)",
            "L_v": (
                "losses.seam_velocity_loss(E(x), seam_mask, dt=tau)"
                if seam_mode == "velocity"
                else "encoder_only.seam_direction_loss(E(x), seam_mask)"
            ),
            "L_c": "losses.anti_collapse_loss(E(x), collapse_threshold)",
            "L_conf": "encoder_only.conformal_loss(E, slice samples), port of src/losses.py compute_conformal_loss",
        },
        "curriculum_horizons": list(cfg.curriculum_horizons),
        "steps_per_horizon": cfg.steps_per_horizon,
        "identical_to_full_model": IDENTICAL_TO_FULL_MODEL,
        "differences_from_full_model": DIFFERENCES_FROM_FULL_MODEL,
        "data": data_digest(trajectories, cfg.glue_s_high, cfg.glue_s_low),
        "initial_state": {
            "sha256_encoder": encoder_initial,
            "sha256_decoder": decoder_initial,
            "sha256_vector_field": vfield_before,
        },
    }
    if sidecar:
        record_base.update(sidecar)
    sidecar_path = run_dir / "ablation.json"
    sidecar_path.write_text(
        json.dumps({**record_base, "status": "running"}, indent=2, default=str) + "\n"
    )

    log_path = run_dir / "train_log.jsonl"
    log_file = log_path.open("w")
    global_step = 0
    t_start = time.time()
    last_record: dict | None = None

    try:
        for horizon in cfg.curriculum_horizons:
            loader = make_slice_loader(
                trajectories=trajectories,
                horizon=horizon,
                batch_size=cfg.batch_size,
                s_high=cfg.glue_s_high,
                s_low=cfg.glue_s_low,
                seed=cfg.seed,
            )
            iterator = iter(loader)
            for _ in range(cfg.steps_per_horizon):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)

                states = batch.states.to(device)
                glue_mask = batch.glue_mask.to(device)
                seam_mask = batch.seam_mask.to(device)

                losses = encoder_only_losses(
                    nets=nets,
                    cfg=cfg,
                    states=states,
                    glue_mask=glue_mask,
                    seam_mask=seam_mask,
                    seam_mode=seam_mode,
                    w_conf=w_conf,
                    conformal_max_samples=conformal_max_samples,
                    conformal_generator=conformal_generator,
                )
                if not torch.isfinite(losses.total):
                    raise FloatingPointError(
                        f"non-finite loss at step {global_step}: {losses.total.item()}"
                    )
                optim.zero_grad(set_to_none=True)
                losses.total.backward()
                torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
                optim.step()
                if scheduler is not None:
                    scheduler.step()

                if global_step % cfg.log_every == 0:
                    last_record = {
                        "step": global_step,
                        "horizon": horizon,
                        "lr": optim.param_groups[0]["lr"],
                        "total": float(losses.total.item()),
                        "L_x": float(losses.L_x.item()),
                        "L_g": float(losses.L_g.item()),
                        "L_v": float(losses.L_v.item()),
                        "L_c": float(losses.L_c.item()),
                        "L_conf": float(losses.L_conf.item()),
                        "elapsed": time.time() - t_start,
                    }
                    log_file.write(json.dumps(last_record) + "\n")
                    log_file.flush()
                    print(
                        f"[step {global_step:6d} | H={horizon:3d}] "
                        f"total={last_record['total']:.4f} "
                        f"L_x={last_record['L_x']:.4f} "
                        f"L_g={last_record['L_g']:.4f} L_v={last_record['L_v']:.4f} "
                        f"L_c={last_record['L_c']:.4f} "
                        f"L_conf={last_record['L_conf']:.4f}",
                        flush=True,
                    )

                if (
                    cfg.save_every > 0
                    and global_step > 0
                    and global_step % cfg.save_every == 0
                ):
                    torch.save(nets.state_dict(), run_dir / "model.pt")

                global_step += 1
    finally:
        log_file.close()

    vfield_after = module_digest(nets.vfield)
    if vfield_after != vfield_before:
        raise RuntimeError("the frozen vector field changed during training")
    torch.save(nets.state_dict(), run_dir / "model.pt")
    sidecar_path.write_text(
        json.dumps(
            {
                **record_base,
                "status": "complete",
                "steps": global_step,
                "elapsed_seconds": time.time() - t_start,
                "last_logged": last_record,
                "vector_field": {
                    "trained": False,
                    "evaluated": False,
                    "sha256_before": vfield_before,
                    "sha256_after": vfield_after,
                    "unchanged": True,
                },
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    return nets
