"""Opt-in trainer for the three arms of the Example 3 training comparison (independent, predictor-corrector, joint).

The loss, the networks, the latent ODE rollout, the slice construction, the optimizer and the schedule are those of ``chyll_v2/chyll_v2/train.py``, called through its functions (``seed_training``, ``resolve_device``, ``forward_step``, ``compute_losses`` via ``forward_step``, ``rollout``). No chyll_v2 file is changed, and the chyll_v2 trainers keep their defaults. What differs:

- data: the cached psi datasets of ``ex3_data.py`` (fixed data seed); ``--seed`` sets only the initialization and the batch order;
- ``w_v = 1.0`` (seam term on, ``losses.seam_velocity_loss``) unless ``--w-v`` says otherwise;
- budget: ``--budget-S`` is the number of gradient steps of one per-slope model. Independent and predictor-corrector runs take ``S`` steps, the joint run takes ``n_slopes * S`` steps, split equally over the curriculum horizons (the cosine schedule has ``T_max`` equal to the total);
- predictor-corrector: ``--init-from`` loads all weights of the previous stage, ``--anchor-from`` loads a frozen copy of its encoder, and the loss gets ``w_anchor * mean ||E_k(x) - E_prev(x)||^2`` over the union of the states of slopes k-1 and k (decision 20, 2026-11-18): the ``B * H`` states of the batch (slope k) and ``B * H`` states of slope k-1, drawn uniformly with replacement from the stored states of the cached, hash-checked slope k-1 training set by a separate NumPy generator seeded from the training seed, so the slope-k batch stream is the one of the slope-k-only anchoring. Slope k-1 is read from the anchor run's ``ex3_run.json`` and ``config.json``, and the run fails unless it is the slope just before k in ``SLOPE_ORDER``;
- joint: the union of the slope datasets in one slice loader (mixed batches), the slope-conditioned field ``V(z, phi_n)`` with the slope of each slice, and one gluing term ``L_g`` pooled over all gluing edges of the batch, which lie on the common guard ``psi_ns + psi_s = 0``.

Every run writes ``model.pt``, ``config.json``, ``train_log.jsonl`` and ``ex3_run.json`` (arm, data hashes, initial-weight hashes, timings, device). The run directory must not exist or be empty.

Usage (from ``code/``):
    python experiments_planned/ex3_training_comparison/ex3_train.py --arm independent --slope phi_1 --seed 1 \
        --budget-S 1500 --data-dir <data> --run-dir <run>
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for p in (str(CODE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chyll_v2.chyll_v2.networks import CHyLLv2Networks, Encoder  # noqa: E402
from chyll_v2.chyll_v2.ode import make_ode_func  # noqa: E402
from chyll_v2.chyll_v2.train import forward_step, resolve_device, seed_training  # noqa: E402
from ex3_data import load_dataset  # noqa: E402
from ex3_models import (  # noqa: E402
    PHI_MEAN,
    PHI_STD,
    ConditionedODEFunc,
    JointNetworks,
    anchor_loss,
    compass_config,
    file_sha256,
    make_labeled_loader,
    phi_normalized,
    state_dict_digest,
)
from psi_system import SLOPE_BY_LABEL, SLOPE_ORDER  # noqa: E402

ARMS = ("independent", "pc", "joint")
DEFAULT_W_ANCHOR = 1.0
# Decision 20 (2026-11-18): the slope k-1 anchoring states come from their own generator,
# numpy.random.Generator(PCG64(SeedSequence([training seed, ANCHOR_PREV_STREAM_KEY]))), so the
# DataLoader generator and the global torch and NumPy streams of the slope-k batches are untouched.
ANCHOR_PREV_STREAM_KEY = 20
ANCHOR_STATES_RULE = ("union of the B*H slope-k states of the batch and B*H slope k-1 states drawn uniformly with "
                      "replacement from the stored states of the slope k-1 training set")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--slope", choices=SLOPE_ORDER, default=None, help="independent and pc arms")
    ap.add_argument("--slopes", type=str, default=",".join(SLOPE_ORDER),
                    help="joint arm: comma-separated slope labels (default: all five)")
    ap.add_argument("--seed", type=int, required=True, help="training seed (initialization and batch order)")
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--budget-S", type=int, required=True, help="gradient steps of one per-slope model")
    ap.add_argument("--curriculum-horizons", type=str, default="5,10,25,50,100")
    ap.add_argument("--init-from", type=Path, default=None, help="pc: model.pt of the previous stage")
    ap.add_argument("--anchor-from", type=Path, default=None, help="pc: model.pt whose encoder is the frozen anchor")
    ap.add_argument("--w-anchor", type=float, default=None, help=f"pc anchoring weight (default {DEFAULT_W_ANCHOR})")
    ap.add_argument("--w-v", type=float, default=1.0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--ode-method", type=str, default=None)
    ap.add_argument("--ode-step-size", type=float, default=None)
    ap.add_argument("--no-adjoint", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None, help="testing only (default 64)")
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: OMP_NUM_THREADS or 1)")
    args = ap.parse_args(argv)
    if args.arm in ("independent", "pc") and args.slope is None:
        ap.error("--slope is required for the independent and pc arms")
    if args.arm != "pc" and (args.init_from or args.anchor_from or args.w_anchor is not None):
        ap.error("--init-from, --anchor-from and --w-anchor belong to the pc arm")
    if args.arm == "pc" and (args.init_from is None) != (args.anchor_from is None):
        ap.error("a pc stage after the first needs both --init-from and --anchor-from")
    return args


def refuse_existing(run_dir: Path) -> None:
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"{run_dir} exists and is not empty; runs are never overwritten")


def resolve_anchor_previous_slope(anchor_from: Path, slope: str) -> dict:
    """Slope k-1 of a pc stage, read from the anchor run's own metadata; any inconsistency stops the run."""
    anchor_from = Path(anchor_from)
    anchor_dir = anchor_from.parent
    side_path, cfg_path = anchor_dir / "ex3_run.json", anchor_dir / "config.json"
    if not side_path.is_file() or not cfg_path.is_file():
        raise SystemExit(f"anchor run metadata missing: need {side_path} and {cfg_path} to determine slope k-1")
    side = json.loads(side_path.read_text())
    cfg_json = json.loads(cfg_path.read_text())
    if side.get("status") != "complete":
        raise SystemExit(f"anchor run {anchor_dir} has status {side.get('status')!r}, not 'complete'")
    if side.get("arm") not in ("independent", "pc"):
        raise SystemExit(f"anchor run {anchor_dir} has arm {side.get('arm')!r}; a pc anchor is an independent or pc run")
    slopes_side = side.get("slopes")
    slopes_cfg = (cfg_json.get("system_params") or {}).get("slopes")
    if not (isinstance(slopes_side, list) and len(slopes_side) == 1 and slopes_side == slopes_cfg):
        raise SystemExit(f"cannot determine slope k-1 of anchor run {anchor_dir}: ex3_run.json slopes {slopes_side!r}, "
                         f"config.json slopes {slopes_cfg!r}")
    prev = slopes_side[0]
    if prev not in SLOPE_ORDER or slope not in SLOPE_ORDER:
        raise SystemExit(f"unknown slope in the chain: anchor {prev!r}, stage {slope!r}")
    if SLOPE_ORDER.index(slope) != SLOPE_ORDER.index(prev) + 1:
        raise SystemExit(f"slope order is not the chain order {SLOPE_ORDER}: anchor slope {prev}, stage slope {slope}")
    model_sha = file_sha256(anchor_from)
    if side.get("model_sha256") != model_sha:
        raise SystemExit(f"{anchor_from} has sha256 {model_sha}, its run recorded {side.get('model_sha256')}")
    data_rec = (side.get("data") or {}).get(prev)
    if not data_rec:
        raise SystemExit(f"anchor run {anchor_dir} records no training data for slope {prev}")
    return {"slope": prev, "anchor_run_dir": str(anchor_dir), "anchor_arm": side["arm"], "anchor_seed": side.get("seed"),
            "anchor_model_sha256": model_sha, "anchor_data_record": data_rec}


def build_config(args):
    cfg = compass_config()
    cfg.seed = args.seed
    cfg.w_v = args.w_v
    cfg.device = args.device
    cfg.run_dir = str(args.run_dir)
    cfg.figure_dir = str(args.run_dir / "figures")
    cfg.curriculum_horizons = tuple(int(h) for h in args.curriculum_horizons.split(","))
    slopes = [args.slope] if args.arm != "joint" else [s for s in args.slopes.split(",") if s]
    for s in slopes:
        if s not in SLOPE_BY_LABEL:
            raise SystemExit(f"unknown slope {s}")
    n_equiv = len(slopes) if args.arm == "joint" else 1
    total = args.budget_S * n_equiv
    if total % len(cfg.curriculum_horizons):
        raise SystemExit("total steps must be divisible by the number of horizons")
    cfg.steps_per_horizon = total // len(cfg.curriculum_horizons)
    if args.ode_method is not None:
        cfg.ode_method = args.ode_method
    if args.ode_step_size is not None:
        cfg.ode_step_size = args.ode_step_size
    if args.no_adjoint:
        cfg.ode_use_adjoint = False
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.log_every is not None:
        cfg.log_every = args.log_every
    cfg.save_every = 0
    cfg.system_name = "compass_gait_psi"
    cfg.system_params = {"coordinates": "psi", "slopes": slopes}
    return cfg, slopes


def train_ex3(cfg, args, slopes, trajectories, labels, data_meta, anchor_prev=None) -> dict:
    seed_training(cfg.seed)
    device = resolve_device(cfg.device)
    joint = args.arm == "joint"
    nets = (JointNetworks(cfg) if joint else CHyLLv2Networks(cfg)).to(device)
    initial_digest = state_dict_digest(nets.state_dict())
    init_info = None
    if args.init_from is not None:
        state = torch.load(args.init_from, map_location=device, weights_only=True)
        nets.load_state_dict(state)
        init_info = {"path": str(args.init_from), "file_sha256": file_sha256(args.init_from),
                     "state_digest": state_dict_digest(state),
                     "loaded_state_digest": state_dict_digest(nets.state_dict())}
        if init_info["state_digest"] != init_info["loaded_state_digest"]:
            raise RuntimeError("warm start did not load the previous weights")
    anchor_enc = None
    w_anchor = 0.0
    anchor_info = None
    anchor_pool = anchor_rng = anchor_states_info = None
    if args.arm == "pc" and args.anchor_from is not None:
        w_anchor = DEFAULT_W_ANCHOR if args.w_anchor is None else args.w_anchor
        anchor_state = torch.load(args.anchor_from, map_location=device, weights_only=True)
        enc_state = {k[len("encoder."):]: v for k, v in anchor_state.items() if k.startswith("encoder.")}
        anchor_enc = Encoder(cfg).to(device)
        anchor_enc.load_state_dict(enc_state)
        anchor_enc.eval()
        for p in anchor_enc.parameters():
            p.requires_grad_(False)
        anchor_info = {"path": str(args.anchor_from), "file_sha256": file_sha256(args.anchor_from),
                       "encoder_digest": state_dict_digest(anchor_enc.state_dict()), "w_anchor": w_anchor}
        if anchor_prev is None:
            raise RuntimeError("a pc stage with --anchor-from needs the slope k-1 anchoring states")
        anchor_pool = anchor_prev["pool"].to(device)
        anchor_rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([cfg.seed, ANCHOR_PREV_STREAM_KEY])))
        anchor_states_info = {k: v for k, v in anchor_prev.items() if k != "pool"}
        anchor_states_info.update({
            "rule": ANCHOR_STATES_RULE,
            "decision": "decision 20 (2026-11-18): anchoring on the union of the states of slopes k-1 and k",
            "pool_size": int(anchor_pool.shape[0]),
            "generator": (f"numpy.random.Generator(numpy.random.PCG64(numpy.random.SeedSequence("
                          f"[{cfg.seed}, {ANCHOR_PREV_STREAM_KEY}])))"),
            "generator_seed_entropy": [cfg.seed, ANCHOR_PREV_STREAM_KEY],
        })
        anchor_info["previous_slope"] = anchor_states_info["slope_prev"]
        cfg.system_params = {**cfg.system_params, "pc_anchor_states": {
            "rule": ANCHOR_STATES_RULE,
            "slopes": [anchor_states_info["slope_prev"], anchor_states_info["slope_k"]],
            "slope_prev_sha256_states_array": anchor_states_info["sha256_states_array"],
            "slope_prev_digest": anchor_states_info["digest"],
            "generator_seed_entropy": [cfg.seed, ANCHOR_PREV_STREAM_KEY],
        }}
    elif args.arm == "pc" and args.w_anchor is not None:
        w_anchor = args.w_anchor

    if joint:
        ode_func = ConditionedODEFunc(nets.vfield).to(device)
        phi_n_table = torch.tensor([phi_normalized(SLOPE_BY_LABEL[s].phi) for s in slopes],
                                   dtype=torch.float32, device=device)
    else:
        ode_func = make_ode_func(nets.vfield).to(device)
        phi_n_table = None

    optim = AdamW(nets.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_updates = cfg.steps_per_horizon * len(cfg.curriculum_horizons)
    scheduler = CosineAnnealingLR(optim, T_max=total_updates) if cfg.cosine_schedule else None

    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2, default=str))
    sidecar = {
        "experiment": "Ex3 training comparison (2026-11-18)",
        "arm": args.arm,
        "slopes": slopes,
        "phi": {s: SLOPE_BY_LABEL[s].phi for s in slopes},
        "seed": cfg.seed,
        "budget_S": args.budget_S,
        "total_steps": total_updates,
        "curriculum_horizons": list(cfg.curriculum_horizons),
        "steps_per_horizon": cfg.steps_per_horizon,
        "loss": {
            "formula": "w_x L_x + w_z L_z + w_g L_g + w_v L_v + w_c L_c" + (" + w_anchor L_anchor" if args.arm == "pc" else ""),
            "w_x": cfg.w_x, "w_z": cfg.w_z, "w_g": cfg.w_g, "w_v": cfg.w_v, "w_c": cfg.w_c,
            "collapse_threshold": cfg.collapse_threshold,
            "w_anchor": w_anchor if args.arm == "pc" else None,
            "L_anchor": (("mean of ||E(x) - E_prev(x)||^2 over the " + ANCHOR_STATES_RULE + ", E_prev frozen")
                         if anchor_states_info is not None
                         else "mean over batch samples of ||E(x) - E_prev(x)||^2, E_prev frozen") if args.arm == "pc" else None,
            "terms": "chyll_v2.losses.compute_losses through chyll_v2.train.forward_step",
        },
        "ode": {"method": cfg.ode_method, "adjoint": cfg.ode_use_adjoint, "rtol": cfg.ode_rtol,
                "atol": cfg.ode_atol, "step_size": cfg.ode_step_size},
        "joint_phi_normalization": {"mean": PHI_MEAN, "std": PHI_STD} if joint else None,
        "data": data_meta,
        "initial_state_digest": initial_digest,
        "init_from": init_info,
        "anchor_from": anchor_info,
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "host": platform.node(),
        "argv": sys.argv,
        "status": "running",
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if args.arm == "pc":
        sidecar["anchor_states"] = anchor_states_info
    side_path = run_dir / "ex3_run.json"
    side_path.write_text(json.dumps(sidecar, indent=1, default=str) + "\n")

    log_file = (run_dir / "train_log.jsonl").open("w")
    global_step = 0
    t_wall = time.time()
    t_cpu = time.process_time()
    horizon_wall = {}
    first_last = {}
    last_record = None
    try:
        for horizon in cfg.curriculum_horizons:
            t_h = time.time()
            loader = make_labeled_loader(trajectories, labels, horizon, cfg.batch_size,
                                         cfg.glue_s_high, cfg.glue_s_low, cfg.seed)
            integration_times = torch.linspace(0.0, (horizon - 1) * cfg.tau, horizon, device=device)
            iterator = iter(loader)
            for _ in range(cfg.steps_per_horizon):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                states = batch[0].to(device)
                glue_mask = batch[2].to(device)
                seam_mask = batch[3].to(device)
                if joint:
                    ode_func.set_phi(phi_n_table[batch[4].to(device)])
                losses = forward_step(nets=nets, cfg=cfg, states=states, glue_mask=glue_mask,
                                      seam_mask=seam_mask, ode_func=ode_func,
                                      integration_times=integration_times)
                total = losses.total
                if anchor_enc is not None:
                    states_k = states.reshape(-1, states.shape[-1])
                    idx_prev = anchor_rng.integers(0, anchor_pool.shape[0], size=states_k.shape[0])
                    states_prev = anchor_pool[torch.from_numpy(idx_prev).to(anchor_pool.device)]
                    anchor_states = torch.cat([states_k, states_prev], dim=0)
                    L_anchor = anchor_loss(nets.encoder, anchor_enc, anchor_states)
                    total = total + w_anchor * L_anchor
                else:
                    L_anchor = total.new_zeros(())
                if not torch.isfinite(total):
                    raise FloatingPointError(f"non-finite loss at step {global_step}: {total.item()}")
                optim.zero_grad(set_to_none=True)
                total.backward()
                torch.nn.utils.clip_grad_norm_(nets.parameters(), cfg.grad_clip)
                optim.step()
                if scheduler is not None:
                    scheduler.step()
                record = None
                if global_step % cfg.log_every == 0 or global_step == total_updates - 1:
                    record = {
                        "step": global_step, "horizon": horizon, "lr": optim.param_groups[0]["lr"],
                        "total": float(total.item()), "L_x": float(losses.L_x.item()),
                        "L_z": float(losses.L_z.item()), "L_g": float(losses.L_g.item()),
                        "L_v": float(losses.L_v.item()), "L_c": float(losses.L_c.item()),
                        "L_anchor": float(L_anchor.item()), "elapsed": time.time() - t_wall,
                    }
                    if anchor_enc is not None:
                        record["anchor_n_states"] = [int(states_k.shape[0]), int(states_prev.shape[0])]
                    if joint:
                        record["slope_counts"] = np.bincount(batch[4].numpy(), minlength=len(slopes)).tolist()
                    log_file.write(json.dumps(record) + "\n")
                    log_file.flush()
                    print(f"[ex3 {args.arm} step {global_step:6d} | H={horizon:3d}] total={record['total']:.4f} "
                          f"L_x={record['L_x']:.4f} L_z={record['L_z']:.4f} L_g={record['L_g']:.4f} "
                          f"L_v={record['L_v']:.4f} L_c={record['L_c']:.4f} L_anchor={record['L_anchor']:.5f}",
                          flush=True)
                    last_record = record
                    first_last.setdefault(horizon, [record, record])[1] = record
                global_step += 1
            horizon_wall[str(horizon)] = time.time() - t_h
    except BaseException as exc:
        log_file.close()
        sidecar.update({"status": "failed", "error": repr(exc), "steps_done": global_step,
                        "wall_seconds": time.time() - t_wall})
        side_path.write_text(json.dumps(sidecar, indent=1, default=str) + "\n")
        raise
    log_file.close()
    torch.save(nets.state_dict(), run_dir / "model.pt")
    peak_gpu = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
    sidecar.update({
        "status": "complete",
        "steps_done": global_step,
        "wall_seconds": time.time() - t_wall,
        "process_cpu_seconds": time.process_time() - t_cpu,
        "horizon_wall_seconds": horizon_wall,
        "max_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        "peak_gpu_bytes": peak_gpu,
        "last_logged": last_record,
        "first_and_last_logged_per_horizon": {str(k): v for k, v in first_last.items()},
        "final_state_digest": state_dict_digest(nets.state_dict()),
        "model_sha256": file_sha256(run_dir / "model.pt"),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    })
    side_path.write_text(json.dumps(sidecar, indent=1, default=str) + "\n")
    return sidecar


def main(argv=None) -> int:
    args = parse_args(argv)
    threads = args.threads if args.threads is not None else int(os.environ.get("OMP_NUM_THREADS", "1"))
    torch.set_num_threads(threads)
    refuse_existing(args.run_dir)
    cfg, slopes = build_config(args)
    trajectories, labels, data_meta = [], [], {}
    for i, s in enumerate(slopes):
        trajs, meta = load_dataset(args.data_dir, s, "train", verify=True)
        trajectories += trajs
        labels += [i] * len(trajs)
        data_meta[s] = {"dir": str(args.data_dir), "n_trajectories": len(trajs),
                        "sha256_states_array": meta["sha256_states_array"],
                        "sha256_times_array": meta["sha256_times_array"], "digest": meta["digest"],
                        "data_seed": meta["data_seed"]}
    anchor_prev = None
    if args.arm == "pc" and args.anchor_from is not None:
        resolved = resolve_anchor_previous_slope(args.anchor_from, args.slope)
        prev = resolved["slope"]
        prev_trajs, prev_meta = load_dataset(args.data_dir, prev, "train", verify=True)
        rec = resolved["anchor_data_record"]
        for key in ("sha256_states_array", "sha256_times_array", "digest"):
            if rec.get(key) != prev_meta[key]:
                raise SystemExit(f"slope {prev} training set in {args.data_dir} has {key} {prev_meta[key]}, "
                                 f"the anchor run {resolved['anchor_run_dir']} was trained on {rec.get(key)}")
        # Same float32 conversion as the slice loader (torch.from_numpy(states).float()).
        pool = torch.from_numpy(np.concatenate([t.states for t in prev_trajs], axis=0)).float()
        anchor_prev = {"slope_prev": prev, "slope_k": args.slope, "data_dir": str(args.data_dir),
                       "n_trajectories": len(prev_trajs), "sha256_states_array": prev_meta["sha256_states_array"],
                       "sha256_times_array": prev_meta["sha256_times_array"], "digest": prev_meta["digest"],
                       "data_seed": prev_meta["data_seed"], "resolved_from": resolved, "pool": pool}
        print(f"[ex3] pc anchoring states: union of slopes {prev} and {args.slope}; {prev} pool {tuple(pool.shape)}",
              flush=True)
    print(f"[ex3] arm={args.arm} slopes={slopes} seed={cfg.seed} device={cfg.device} S={args.budget_S} "
          f"total={cfg.steps_per_horizon * len(cfg.curriculum_horizons)} horizons={cfg.curriculum_horizons} "
          f"ode={cfg.ode_method} adjoint={cfg.ode_use_adjoint} w_v={cfg.w_v} trajectories={len(trajectories)}",
          flush=True)
    side = train_ex3(cfg, args, slopes, trajectories, labels, data_meta, anchor_prev=anchor_prev)
    print(f"[ex3] done in {side['wall_seconds']:.1f} s; {args.run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
