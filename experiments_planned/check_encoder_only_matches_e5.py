#!/usr/bin/env python3
"""Check that the encoder-only trainer (E5b) matches the full-model trainers (E5).

Two modes, both on the CPU and both writing only under ``--scratch``.

``--mode losses`` (seconds, no simulation): the conformal port against
``compute_conformal_loss`` of ``src/losses.py``; ``seam_direction_loss``
against a per-edge loop; the composite with ``seam_mode="velocity"`` and no
conformal term against ``losses.compute_losses`` evaluated with the rollout
replaced by the encoded samples; no gradient reaches the vector field.

``--mode data`` (minutes: it simulates the full training set twice): runs the
full-model trainer script and the encoder-only trainer script in this process
for one system and seed, each for one optimization step per horizon, and
records what each of them passes to its training function and to
``make_slice_loader``. It then compares the configurations, the trajectory
arrays, the detected gluing indices and seam masks, the loader arguments, the
first mini-batch of every horizon, and the initial network weights. The full
model's one step per horizon integrates the latent ODE on the CPU; this is
not an E5 training run.

Exit status 0 means every comparison passed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MPLBACKEND", "Agg")

CODE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from chyll_v2.chyll_v2 import encoder_only as eo  # noqa: E402
from chyll_v2.chyll_v2 import losses as full_losses  # noqa: E402
from chyll_v2.chyll_v2 import train as full_train  # noqa: E402
from chyll_v2.chyll_v2.config import make_default  # noqa: E402
from chyll_v2.chyll_v2.data import (  # noqa: E402
    identify_gluing_indices,
    identify_seam_bool,
)
from chyll_v2.chyll_v2.networks import CHyLLv2Networks  # noqa: E402

SCRIPTS = CODE_ROOT / "chyll_v2" / "scripts"
E5_TRAINER = {
    "rimless_wheel": SCRIPTS / "train_rimless.py",
    "compass_gait": SCRIPTS / "train_compass.py",
}
E5B_TRAINER = SCRIPTS / "train_encoder_only.py"
ALLOWED_CONFIG_DIFFERENCES = {"run_dir", "figure_dir", "w_z"}

FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def load_script(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tensor_digest(*tensors: torch.Tensor) -> str:
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


# ----------------------------------------------------------------------
# Mode: losses
# ----------------------------------------------------------------------


def check_losses() -> None:
    torch.manual_seed(0)
    cfg = make_default("compass_gait")
    cfg.device = "cpu"
    cfg.w_v = 1.0
    nets = CHyLLv2Networks(cfg)
    # Move the encoder away from its near-identity initialization.
    with torch.no_grad():
        for param in nets.encoder.parameters():
            param.add_(0.05 * torch.randn_like(param))

    # Conformal term against the src/ implementation on the same map.
    sys.path.insert(0, str(CODE_ROOT / "src"))
    import losses as legacy_losses  # noqa: E402  (src/losses.py)

    def encoder_out_of_place(x):
        pad = torch.zeros(
            *x.shape[:-1], cfg.latent_dim - cfg.state_dim, dtype=x.dtype
        )
        return torch.cat([x, pad], dim=-1) + nets.encoder.mlp(x)

    x = torch.randn(48, cfg.state_dim)
    same_map = torch.allclose(encoder_out_of_place(x), nets.encoder(x), atol=0, rtol=0)
    check("out-of-place copy of the encoder equals the encoder", same_map)
    legacy = legacy_losses.compute_conformal_loss(
        SimpleNamespace(E=encoder_out_of_place),
        x,
        SimpleNamespace(state_dim=cfg.base_dim),
    )
    port = eo.conformal_loss(nets.encoder, x)
    rel = abs(port.item() - legacy.item()) / max(abs(legacy.item()), 1e-30)
    check(
        "conformal port equals src/losses.py compute_conformal_loss",
        rel < 1e-5,
        f"port={port.item():.9g} legacy={legacy.item():.9g} rel={rel:.2e}",
    )
    # The bias of the last layer does not enter the Jacobian, hence allow_unused.
    grad = [
        g
        for g in torch.autograd.grad(
            port, list(nets.encoder.parameters()), allow_unused=True
        )
        if g is not None
    ]
    check(
        "conformal port is differentiable in the encoder parameters",
        len(grad) > 0
        and all(torch.isfinite(g).all() for g in grad)
        and any(g.abs().sum() > 0 for g in grad),
        f"{len(grad)} parameter tensors receive a gradient",
    )
    try:
        legacy_losses.compute_conformal_loss(
            SimpleNamespace(E=nets.encoder), x, SimpleNamespace(state_dim=cfg.base_dim)
        )
        literal = "runs"
    except RuntimeError as error:
        literal = f"fails ({str(error)[:60]}...)"
    print(f"[info] src/losses.py compute_conformal_loss on the chyll_v2 encoder itself: {literal}")

    # Seam direction loss against a per-edge loop.
    B, T, m = 6, 12, cfg.latent_dim
    z = torch.randn(B, T, m)
    seam = torch.rand(B, T - 1) < 0.3
    terms = []
    for b in range(B):
        for k in range(1, T - 2):
            if seam[b, k]:
                a = z[b, k] - z[b, k - 1]
                c = z[b, k + 2] - z[b, k + 1]
                terms.append(
                    1.0 - torch.dot(a, c) / ((a.norm() + 1e-8) * (c.norm() + 1e-8))
                )
    loop = torch.stack(terms).mean()
    vec = eo.seam_direction_loss(z, seam)
    check(
        "seam_direction_loss equals the per-edge loop",
        abs(vec.item() - loop.item()) < 1e-6,
        f"{vec.item():.8f} vs {loop.item():.8f} on {len(terms)} edges",
    )
    # A straight path with a speed jump at the seam: direction 0, velocity > 0.
    line = torch.zeros(1, 8, m)
    line[0, :, 0] = torch.tensor([0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0, 11.0])
    seam_line = torch.zeros(1, 7, dtype=torch.bool)
    seam_line[0, 3] = True
    d_line = eo.seam_direction_loss(line, seam_line).item()
    v_line = full_losses.seam_velocity_loss(line, seam_line, dt=1.0).item()
    check(
        "aligned directions with unequal speeds: direction loss 0, velocity loss > 0",
        abs(d_line) < 1e-6 and v_line > 0.5,
        f"direction={d_line:.2e} velocity={v_line:.3f}",
    )

    # Composite against the full-model composite with the rollout removed.
    states = torch.randn(B, T, cfg.state_dim)
    glue = torch.rand(B, T - 1) < 0.2
    seam = glue | (torch.rand(B, T - 1) < 0.2)
    out = eo.encoder_only_losses(
        nets, cfg, states, glue, seam, seam_mode="velocity", w_conf=0.0
    )
    z_enc = nets.encoder(states)
    ref = full_losses.compute_losses(
        cfg=cfg,
        states=states,
        z_predicted=z_enc,
        z_encoded=z_enc,
        states_decoded=nets.decoder(z_enc),
        glue_mask=glue,
        seam_mask=seam,
    )
    check(
        "velocity mode without conformal equals compute_losses with z_predicted = E(x)",
        abs(out.total.item() - ref.total.item()) < 1e-5 * max(1.0, abs(ref.total.item()))
        and ref.L_z.item() == 0.0,
        f"encoder-only={out.total.item():.7f} full composite={ref.total.item():.7f} L_z={ref.L_z.item()}",
    )
    for name in ("L_x", "L_g", "L_v", "L_c"):
        a, b = getattr(out, name).item(), getattr(ref, name).item()
        check(f"term {name} equals the full-model term", abs(a - b) <= 1e-6 * max(1.0, abs(b)), f"{a:.7f} vs {b:.7f}")

    nets.zero_grad()
    full = eo.encoder_only_losses(
        nets, cfg, states, glue, seam, seam_mode="direction", w_conf=0.01
    )
    full.total.backward()
    check(
        "no gradient reaches the vector field",
        all(p.grad is None for p in nets.vfield.parameters()),
    )
    check(
        "encoder and decoder receive finite gradients",
        all(
            p.grad is not None and torch.isfinite(p.grad).all()
            for p in list(nets.encoder.parameters()) + list(nets.decoder.parameters())
        ),
    )


# ----------------------------------------------------------------------
# Mode: data
# ----------------------------------------------------------------------


class Recorder:
    """What one trainer passes to its training function and to the loader."""

    def __init__(self) -> None:
        self.cfg: dict | None = None
        self.trajectories = None
        self.loader_calls: list[dict] = []
        self.initial: dict | None = None

    def wrap_networks(self, original):
        def build(cfg):
            nets = original(cfg)
            self.initial = {
                "encoder": eo.module_digest(nets.encoder),
                "vector_field": eo.module_digest(nets.vfield),
                "decoder": eo.module_digest(nets.decoder),
            }
            return nets

        return build

    def wrap_loader(self, original):
        def build(**kwargs):
            probe = next(iter(original(**kwargs)))
            self.loader_calls.append(
                {
                    "kwargs": {k: v for k, v in kwargs.items() if k != "trajectories"},
                    "trajectories_are_the_training_set": kwargs["trajectories"] is self.trajectories,
                    "first_batch_shape": tuple(probe.states.shape),
                    "first_batch_sha256": tensor_digest(
                        probe.states, probe.times, probe.glue_mask, probe.seam_mask
                    ),
                }
            )
            return original(**kwargs)

        return build


def run_e5_path(system: str, slope: str | None, seed: int, scratch: Path) -> Recorder:
    recorder = Recorder()
    module = load_script(E5_TRAINER[system], f"e5_trainer_{system}")
    real_train = module.train

    def train(cfg, system, trajectories, load_from=None):
        recorder.cfg = asdict(cfg)
        recorder.trajectories = trajectories
        return real_train(
            cfg=cfg, system=system, trajectories=trajectories, load_from=load_from
        )

    module.train = train
    saved = (full_train.CHyLLv2Networks, full_train.make_slice_loader, sys.argv)
    full_train.CHyLLv2Networks = recorder.wrap_networks(saved[0])
    full_train.make_slice_loader = recorder.wrap_loader(saved[1])
    run = scratch / "e5_path"
    sys.argv = [
        str(E5_TRAINER[system]), "--seed", str(seed), "--device", "cpu",
        "--steps-per-horizon", "1",
        "--run-dir", str(run / "run"), "--figure-dir", str(run / "figures"),
    ] + (["--slope-config", slope] if slope else [])
    try:
        module.main()
    finally:
        full_train.CHyLLv2Networks, full_train.make_slice_loader, sys.argv = saved
    return recorder


def run_e5b_path(system: str, slope: str | None, seed: int, scratch: Path) -> Recorder:
    recorder = Recorder()
    module = load_script(E5B_TRAINER, "e5b_trainer")
    real_train = module.train_encoder_only

    def train(cfg, trajectories, **kwargs):
        recorder.cfg = asdict(cfg)
        recorder.trajectories = trajectories
        return real_train(cfg=cfg, trajectories=trajectories, **kwargs)

    module.train_encoder_only = train
    saved = (eo.CHyLLv2Networks, eo.make_slice_loader)
    eo.CHyLLv2Networks = recorder.wrap_networks(saved[0])
    eo.make_slice_loader = recorder.wrap_loader(saved[1])
    run = scratch / "e5b_path"
    argv = [
        "--system", system, "--seed", str(seed), "--device", "cpu",
        "--steps-per-horizon", "1",
        "--run-dir", str(run / "run"), "--figure-dir", str(run / "figures"),
    ] + (["--slope-config", slope] if slope else [])
    try:
        module.main(argv)
    finally:
        eo.CHyLLv2Networks, eo.make_slice_loader = saved
    return recorder


def check_data(system: str, slope: str | None, seed: int, scratch: Path) -> None:
    label = f"{system}{'/' + slope if slope else ''} seed {seed}"
    print(f"== full-model trainer path ({label}) ==", flush=True)
    e5 = run_e5_path(system, slope, seed, scratch)
    print(f"== encoder-only trainer path ({label}) ==", flush=True)
    e5b = run_e5b_path(system, slope, seed, scratch)
    print(f"== comparison ({label}) ==")

    differing = sorted(k for k in e5.cfg if e5.cfg[k] != e5b.cfg.get(k))
    check(
        "configurations have the same fields",
        set(e5.cfg) == set(e5b.cfg),
    )
    check(
        "configurations differ only in run_dir, figure_dir, w_z",
        set(differing) <= ALLOWED_CONFIG_DIFFERENCES,
        ", ".join(f"{k}: {e5.cfg[k]!r} -> {e5b.cfg[k]!r}" for k in differing if k == "w_z")
        + f" (differing fields: {differing})",
    )

    a, b = e5.trajectories, e5b.trajectories
    check("same number of trajectories", len(a) == len(b), f"{len(a)} and {len(b)}")
    states_equal = all(np.array_equal(s.states, t.states) for s, t in zip(a, b))
    times_equal = all(np.array_equal(s.times, t.times) for s, t in zip(a, b))
    check(
        "trajectory state arrays are equal bit for bit",
        states_equal,
        f"{sum(len(t) for t in a)} samples of dimension {a[0].states.shape[1]}",
    )
    check("trajectory time arrays are equal bit for bit", times_equal)
    s_high, s_low = e5.cfg["glue_s_high"], e5.cfg["glue_s_low"]
    glue_a = [identify_gluing_indices(t, s_high=s_high, s_low=s_low) for t in a]
    glue_b = [identify_gluing_indices(t, s_high=s_high, s_low=s_low) for t in b]
    check(
        "detected gluing indices are equal",
        all(np.array_equal(u, v) for u, v in zip(glue_a, glue_b)),
        f"{sum(len(u) for u in glue_a)} gluing edges",
    )
    seam_a = [identify_seam_bool(t, s_high=s_high, s_low=s_low) for t in a]
    seam_b = [identify_seam_bool(t, s_high=s_high, s_low=s_low) for t in b]
    check(
        "seam masks (cylinder entry and gluing exit) are equal",
        all(np.array_equal(u, v) for u, v in zip(seam_a, seam_b)),
        f"{sum(int(u.sum()) for u in seam_a)} seam edges",
    )
    digest_a = eo.data_digest(a, s_high, s_low)
    digest_b = eo.data_digest(b, s_high, s_low)
    check("data digests are equal", digest_a == digest_b)
    for key, value in digest_b.items():
        print(f"    {key}: {value}")

    check(
        "same number of loader calls (one per horizon)",
        len(e5.loader_calls) == len(e5b.loader_calls),
        f"{len(e5.loader_calls)} and {len(e5b.loader_calls)}",
    )
    for call_a, call_b in zip(e5.loader_calls, e5b.loader_calls):
        horizon = call_a["kwargs"]["horizon"]
        check(
            f"horizon {horizon}: loader arguments are equal",
            call_a["kwargs"] == call_b["kwargs"]
            and call_a["trajectories_are_the_training_set"]
            and call_b["trajectories_are_the_training_set"],
            str(call_b["kwargs"]),
        )
        check(
            f"horizon {horizon}: first mini-batch is equal",
            call_a["first_batch_sha256"] == call_b["first_batch_sha256"],
            f"shape {call_b['first_batch_shape']} sha256 {call_b['first_batch_sha256'][:16]}",
        )

    for part in ("encoder", "decoder", "vector_field"):
        check(
            f"initial {part} weights are equal",
            e5.initial[part] == e5b.initial[part],
            e5b.initial[part][:16],
        )
    saved = torch.load(
        scratch / "e5b_path" / "run" / "model.pt", map_location="cpu", weights_only=True
    )
    probe = CHyLLv2Networks(make_default(system))
    probe.load_state_dict(saved)
    check(
        "encoder-only model.pt holds the vector field at its initial values",
        eo.module_digest(probe.vfield) == e5.initial["vector_field"],
    )
    check(
        "encoder-only model.pt encoder differs from its initial values (it trained)",
        eo.module_digest(probe.encoder) != e5b.initial["encoder"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=("losses", "data"), required=True)
    parser.add_argument("--system", choices=tuple(E5_TRAINER), default="rimless_wheel")
    parser.add_argument("--slope-config", default=None)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--scratch", type=Path, default=None,
                        help="folder for the two short runs of --mode data")
    args = parser.parse_args()
    if args.mode == "losses":
        check_losses()
    else:
        if args.scratch is None:
            parser.error("--mode data needs --scratch")
        scratch = args.scratch.resolve()
        if scratch.is_relative_to(CODE_ROOT):
            parser.error("--scratch must be outside the code repository")
        check_data(args.system, args.slope_config, args.seed, scratch)
    print(f"{len(FAILURES)} failed check(s)" + (f": {FAILURES}" if FAILURES else ""))
    return 1 if FAILURES else 0


if __name__ == "__main__":
    raise SystemExit(main())
