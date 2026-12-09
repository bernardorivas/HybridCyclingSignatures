"""Train the encoder-only ablation of the CHyLL v2 model (experiment E5b).

Same configuration, data, jump detection, slice loader, encoder and decoder as
``train_rimless.py`` and ``train_compass.py``; the latent vector field and
every term that uses a rolled-out latent state are removed. The loss and the
list of differences are in ``chyll_v2/chyll_v2/encoder_only.py``; each run
writes them to ``ablation.json`` next to ``model.pt``.

``--run-dir`` is required, and a directory that holds a run without
``ablation.json`` (a full-model run) is refused, so that this trainer cannot
overwrite the output of the existing trainers.

Usage (from ``code/``):
    python chyll_v2/scripts/train_encoder_only.py --system rimless_wheel \
        --seed 1 --w-v 0.0 --run-dir <dir>/phase_a
    python chyll_v2/scripts/train_encoder_only.py --system rimless_wheel \
        --seed 1 --w-v 1.0 --load-from <dir>/phase_a/model.pt \
        --curriculum-horizons 50,100 --steps-per-horizon 500 --run-dir <dir>/phase_b
    python chyll_v2/scripts/train_encoder_only.py --system compass_gait \
        --slope-config phi_3 --seed 1 --w-v 1.0 --w-conf 0.01 --run-dir <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

# Make ``chyll_v2`` importable as a package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from chyll_v2.chyll_v2.config import CHyLLv2Config, make_default  # noqa: E402
from chyll_v2.chyll_v2.data import generate_trajectories  # noqa: E402
from chyll_v2.chyll_v2.encoder_only import (  # noqa: E402
    CONFORMAL_MAX_SAMPLES,
    LEGACY_CONFORMAL_WEIGHT,
    SEAM_MODES,
    train_encoder_only,
)
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait_slope_configs import (  # noqa: E402
    GOSWAMI_COMPASS_SLOPE_CONFIGS,
)
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402


SYSTEMS = ("rimless_wheel", "compass_gait")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument(
        "--slope-config",
        choices=tuple(GOSWAMI_COMPASS_SLOPE_CONFIGS),
        default=None,
        help="Goswami cascade slope record (compass_gait only)",
    )
    parser.add_argument("--seed", type=int, default=None,
                        help="override the deterministic training/data seed")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--w-v", type=float, default=None,
        help="seam tangent-matching weight (default: the system default, 0.0)",
    )
    parser.add_argument(
        "--seam-mode", choices=SEAM_MODES, default="direction",
        help="'direction': normalized finite-difference directions; "
             "'velocity': the original losses.seam_velocity_loss",
    )
    parser.add_argument(
        "--w-conf", type=float, default=0.0,
        help=f"conformal weight (src/ pipeline value: {LEGACY_CONFORMAL_WEIGHT}; "
             "default 0.0)",
    )
    parser.add_argument("--conformal-max-samples", type=int,
                        default=CONFORMAL_MAX_SAMPLES)
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--figure-dir", type=str, default=None,
                        help="default: <run-dir>/figures")
    parser.add_argument(
        "--load-from", type=str, default=None,
        help="state dict to initialize from (Phase B fine-tune)",
    )
    parser.add_argument(
        "--curriculum-horizons", type=str, default=None,
        help="comma-separated override, e.g. '50,100'",
    )
    parser.add_argument("--steps-per-horizon", type=int, default=None)
    parser.add_argument(
        "--n-trajectories", type=int, default=None,
        help="testing only: number of training trajectories (default: system "
             "default). A non-default value changes the training data.",
    )
    parser.add_argument("--log-every", type=int, default=None,
                        help="steps between log records (default: 50)")
    parser.add_argument("--arm", type=str, default=None,
                        help="label recorded in ablation.json")
    args = parser.parse_args(argv)
    if args.slope_config is not None and args.system != "compass_gait":
        parser.error("--slope-config applies to --system compass_gait only")
    return args


def build_config(args: argparse.Namespace):
    """Configuration and system, with the override order of the full-model
    trainers (``train_rimless.py``, ``train_compass.py``)."""
    cfg = make_default(args.system)
    if args.seed is not None:
        cfg.seed = args.seed
    slope_cfg = None
    if args.system == "compass_gait" and args.slope_config is not None:
        slope_cfg = GOSWAMI_COMPASS_SLOPE_CONFIGS[args.slope_config]
        cfg.system_params = {
            "slope_config": args.slope_config,
            "compass_gait_slope_config": asdict(slope_cfg),
        }
    if args.device is not None:
        cfg.device = args.device
    if args.w_v is not None:
        cfg.w_v = args.w_v
    cfg.run_dir = args.run_dir
    cfg.figure_dir = (
        args.figure_dir
        if args.figure_dir is not None
        else str(Path(args.run_dir) / "figures")
    )
    if args.curriculum_horizons is not None:
        cfg.curriculum_horizons = tuple(
            int(t) for t in args.curriculum_horizons.split(",")
        )
    if args.steps_per_horizon is not None:
        cfg.steps_per_horizon = args.steps_per_horizon
    if args.n_trajectories is not None:
        cfg.n_trajectories = args.n_trajectories
    if args.log_every is not None:
        cfg.log_every = args.log_every
    # The latent-consistency term does not exist in this model.
    cfg.w_z = 0.0

    if args.system == "rimless_wheel":
        system = RimlessWheel()
    else:
        system = CompassGait(slope_config=slope_cfg)
    return cfg, system, slope_cfg


def build_data(cfg: CHyLLv2Config, system):
    """Training trajectories, generated by the call the full-model trainers make."""
    return generate_trajectories(
        system=system,
        n_trajectories=cfg.n_trajectories,
        tau=cfg.tau,
        trajectory_steps=cfg.trajectory_steps,
        seed=cfg.seed,
        sim_rtol=cfg.sim_rtol,
        sim_atol=cfg.sim_atol,
    )


def refuse_foreign_run_dir(run_dir: Path) -> None:
    """Stop before writing into a run directory of another trainer."""
    occupied = [
        name for name in ("model.pt", "config.json", "train_log.jsonl")
        if (run_dir / name).exists()
    ]
    if occupied and not (run_dir / "ablation.json").exists():
        raise SystemExit(
            f"{run_dir} holds {occupied} but no ablation.json: it is not an "
            "encoder-only run and will not be overwritten"
        )


def plot_loss_history(jsonl_path: Path, out_path: Path) -> None:
    keys = ("total", "L_x", "L_g", "L_v", "L_c", "L_conf")
    records = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line]
    if not records:
        return
    steps = [r["step"] for r in records]
    fig, ax = plt.subplots(figsize=(7, 4))
    for key in keys:
        ax.plot(
            steps,
            [r[key] for r in records],
            label=key,
            color="black" if key == "total" else None,
            lw=1.5 if key == "total" else 1.0,
            alpha=1.0 if key == "total" else 0.8,
        )
    ax.set_yscale("log")
    ax.set_xlabel("step")
    ax.set_ylabel("loss (log)")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_reconstruction(cfg, nets, trajectory, out_path: Path, n_samples: int) -> None:
    """Ground truth against ``D(E(x_k))`` for the first samples of a trajectory."""
    device = next(nets.parameters()).device
    x_true = trajectory.states[:n_samples]
    nets.eval()
    with torch.no_grad():
        x = torch.as_tensor(x_true, dtype=torch.float32, device=device)
        x_rec = nets.decoder(nets.encoder(x)).cpu().numpy()
    nets.train()
    idx = np.arange(len(x_true))
    labels = [f"$x_{i}$" for i in range(cfg.base_dim)] + [r"$s$"]
    fig, axes = plt.subplots(
        cfg.state_dim, 1, figsize=(7, 2.0 * cfg.state_dim), sharex=True
    )
    for i in range(cfg.state_dim):
        axes[i].plot(idx, x_true[:, i], label="truth", color="black", lw=1.2)
        axes[i].plot(idx, x_rec[:, i], label="D(E(x))", color="C1", lw=1.2, ls="--")
        axes[i].set_ylabel(labels[i])
    axes[-1].set_xlabel("sample index $k$")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg, system, slope_cfg = build_config(args)
    refuse_foreign_run_dir(Path(cfg.run_dir))

    print(f"[encoder_only] system={cfg.system_name} device={cfg.device} seed={cfg.seed}")
    print(
        f"[encoder_only] base_dim={cfg.base_dim} state_dim(aug)={cfg.state_dim} "
        f"latent_dim={cfg.latent_dim}"
    )
    print(
        f"[encoder_only] no latent vector field; tau={cfg.tau} "
        f"w_x={cfg.w_x} w_g={cfg.w_g} w_v={cfg.w_v} ({args.seam_mode}) "
        f"w_c={cfg.w_c} w_conf={args.w_conf}"
    )
    if slope_cfg is not None:
        print(
            f"[encoder_only] slope_config={args.slope_config} "
            f"phi={slope_cfg.phi:.15f} rad ({slope_cfg.phi_deg:g} deg) "
            f"expected_period={slope_cfg.expected_period or 'chaos'}"
        )
    print(
        f"[encoder_only] curriculum={cfg.curriculum_horizons} "
        f"steps/h={cfg.steps_per_horizon}"
    )

    trajs = build_data(cfg, system)
    on_cyl = sum(int((t.states[:, -1] > 0).sum()) for t in trajs)
    n_total = sum(len(t) for t in trajs)
    print(
        f"[encoder_only] {len(trajs)} trajectories x {cfg.trajectory_steps} steps; "
        f"cylinder fraction = {on_cyl / max(1, n_total):.3f}"
    )

    nets = train_encoder_only(
        cfg=cfg,
        trajectories=trajs,
        seam_mode=args.seam_mode,
        w_conf=args.w_conf,
        load_from=args.load_from,
        conformal_max_samples=args.conformal_max_samples,
        sidecar={"arm": args.arm, "slope_config": args.slope_config},
    )

    plot_loss_history(
        Path(cfg.run_dir) / "train_log.jsonl",
        Path(cfg.figure_dir) / "loss_history.png",
    )
    plot_reconstruction(
        cfg,
        nets,
        trajs[0],
        Path(cfg.figure_dir) / "reconstruction_vs_truth.png",
        n_samples=min(151, cfg.trajectory_steps),
    )
    print(f"[encoder_only] done; artifacts in {cfg.run_dir} and {cfg.figure_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
