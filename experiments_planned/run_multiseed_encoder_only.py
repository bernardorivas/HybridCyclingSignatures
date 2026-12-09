#!/usr/bin/env python3
"""Queue the encoder-only ablation (E5b) of the matched multi-seed run (E5).

The command plan of each arm comes from ``run_multiseed_ensemble.build_plan``
with the arm's folder as output root, so the export and signature commands are
the ones of ``run_multiseed_matched.py`` (E5) up to the output path. Three
things change:

* every training command calls ``chyll_v2/scripts/train_encoder_only.py``
  (no latent vector field) with the loss weights of the arm; the other
  options of the E5 command (seed, device, slope, run folder, Phase B
  checkpoint, horizons, steps) are carried over unchanged;
* every Julia signature command gets the same subsegment seed, as in E5;
* for the cascade slope, whose E5 signature command reads the encoder-JVP
  tangents, two stages are added before it: one copies the positions and the
  tag-aware finite-difference tangents of the export into a sibling folder
  ``lift_fd``, and one runs the same signature command there. The rimless
  wheel and phi = 0.07 exports already write finite-difference tangents.

Arms:

* ``spec``: gluing, seam tangent matching on normalized finite-difference
  directions, reconstruction, anti-collapse, and the conformal term of the
  ``src/`` pipeline with its weight 0.01. The seam weight is 1.0 for the
  compass runs and follows the E5 schedule for the rimless wheel (Phase A 0,
  Phase B 1).
* ``e5_weights``: the E5 loss with the vector-field terms removed and nothing
  else changed: the seam weight of the E5 command (rimless Phase A 0, Phase B
  1, compass 0) with the original ``seam_velocity_loss``, no conformal term.

Seeds run in parallel; the stages of one arm and seed run in plan order. Each
stage writes a log under ``--log-dir`` and a ``<stage>.done`` marker under
``<output-root>/_stages``; a stage with a marker is skipped, so the run can be
resumed. A failed stage stops the remaining stages of the same arm,
experiment and seed only. Without ``--execute`` the script prints the plan
and exits.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_multiseed_ensemble as base  # noqa: E402

sys.path.insert(0, str(base.CODE_ROOT))
from chyll_v2.chyll_v2.config import make_default  # noqa: E402


TRAIN_ENCODER_ONLY = base.CODE_ROOT / "chyll_v2" / "scripts" / "train_encoder_only.py"
STAGE_FD_LIFT = base.PLAN_ROOT / "prepare_fd_tangent_lift.py"

SYSTEM_OF_TRAINER = {
    base.TRAIN_RIMLESS: "rimless_wheel",
    base.TRAIN_COMPASS: "compass_gait",
}

# ``w_v`` maps a training stage of the E5 plan to the seam weight; ``None``
# keeps the weight of the E5 command.
ARMS = {
    "spec": {
        "seam_mode": "direction",
        "w_conf": 0.01,
        "w_v": {"train_phase_a": 0.0, "train_phase_b": 1.0, "train": 1.0},
    },
    "e5_weights": {
        "seam_mode": "velocity",
        "w_conf": 0.0,
        "w_v": None,
    },
}

FD_TANGENTS = "tag-aware finite differences of the encoded samples"
JVP_TANGENTS = "encoder JVP of the physical tangents (the literal E5 command)"


def stage_key(record: dict) -> str:
    return (
        f"{record['arm']}_{record['experiment']}_seed_{record['seed']:03d}"
        f"_{record['stage']}"
    )


def option_pairs(tail: list[str]) -> dict[str, str]:
    """Parse ``--key value`` pairs; every option of the E5 training commands
    takes exactly one value."""
    if len(tail) % 2:
        raise ValueError(f"cannot pair options: {tail}")
    pairs: dict[str, str] = {}
    for key, value in zip(tail[0::2], tail[1::2]):
        if not key.startswith("--") or key in pairs:
            raise ValueError(f"unexpected option layout: {tail}")
        pairs[key] = value
    return pairs


def rewrite_training(record: dict, arm: str) -> dict:
    """Replace an E5 training command by the encoder-only trainer."""
    argv = record["argv"]
    system = SYSTEM_OF_TRAINER[Path(argv[1])]
    options = option_pairs(argv[2:])
    e5_w_v = float(options.pop("--w-v", make_default(system).w_v))
    arm_spec = ARMS[arm]
    w_v = e5_w_v if arm_spec["w_v"] is None else arm_spec["w_v"][record["stage"]]
    new_argv = [argv[0], str(TRAIN_ENCODER_ONLY), "--system", system, "--arm", arm]
    for key, value in options.items():
        new_argv += [key, value]
    new_argv += [
        "--w-v", str(w_v),
        "--seam-mode", arm_spec["seam_mode"],
        "--w-conf", str(arm_spec["w_conf"]),
    ]
    return {**record, "argv": new_argv, "e5_argv": argv, "e5_w_v": e5_w_v}


def matched_signature(record: dict, julia_seed: int, julia_bin: str) -> dict:
    """Same rewrite as ``run_multiseed_matched.rewrite``."""
    argv = list(record["argv"])
    argv[0] = julia_bin
    argv[argv.index("--seed") + 1] = str(julia_seed)
    return {**record, "argv": argv}


def build_plan(
    seeds: list[int],
    output_root: Path,
    device: str,
    cascade_slope: str,
    arms: list[str],
    julia_seed: int,
    julia_bin: str,
    test_train_args: list[str],
    test_signature_args: list[str],
) -> list[dict]:
    regime, _ = base.CASCADE_MATCHED_DESIGN[cascade_slope]
    plan: list[dict] = []
    for arm in arms:
        for raw in base.build_plan(seeds, output_root / arm, device, cascade_slope):
            record = {**raw, "arm": arm, "argv": [str(item) for item in raw["argv"]]}
            stage = record["stage"]
            if stage.startswith("train"):
                record = rewrite_training(record, arm)
                record["argv"] += test_train_args
            elif stage == "signature":
                record = matched_signature(record, julia_seed, julia_bin)
                record["argv"] += test_signature_args
                if record["experiment"] == cascade_slope:
                    argv = record["argv"]
                    lift = Path(argv[argv.index("--data-dir") + 1])
                    lift_fd = lift.parent / "lift_fd"
                    src_base = f"compass_{regime}"
                    fd_base = f"{src_base}_fdta"
                    plan.append(
                        {
                            **raw,
                            "arm": arm,
                            "stage": "stage_fd_lift",
                            "argv": [
                                sys.executable, str(STAGE_FD_LIFT),
                                "--src-dir", str(lift), "--src-base", src_base,
                                "--out-dir", str(lift_fd), "--out-base", fd_base,
                            ],
                        }
                    )
                    fd_argv = list(argv)
                    fd_argv[fd_argv.index("--data-dir") + 1] = str(lift_fd)
                    fd_argv[fd_argv.index("--base") + 1] = fd_base
                    plan.append(
                        {
                            **record,
                            "stage": "signature_fd",
                            "argv": fd_argv,
                            "tangents": FD_TANGENTS,
                        }
                    )
                    record["tangents"] = JVP_TANGENTS
                else:
                    record["tangents"] = FD_TANGENTS
            plan.append(record)
    return plan


def run_group(records: list[dict], marker_dir: Path, log_dir: Path) -> list[dict]:
    """Run the stages of one arm and seed in plan order."""
    env = dict(os.environ)
    env.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        JULIA_NUM_THREADS="1",
        MPLBACKEND="Agg",
    )
    failed_experiments: set[str] = set()
    outcomes = []
    for record in records:
        key = stage_key(record)
        marker = marker_dir / f"{key}.done"
        if record["experiment"] in failed_experiments:
            outcomes.append({"stage": key, "status": "skipped_after_failure"})
            continue
        if marker.exists():
            outcomes.append({"stage": key, "status": "already_done"})
            continue
        log_path = log_dir / f"{key}.log"
        start = time.time()
        print(f"[start] {key}", flush=True)
        with log_path.open("a") as log:
            log.write(f"$ {shlex.join(record['argv'])}\n")
            log.flush()
            result = subprocess.run(
                record["argv"],
                cwd=base.CODE_ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        elapsed = time.time() - start
        if result.returncode == 0:
            marker.write_text(f"elapsed_seconds={elapsed:.1f}\n")
            status = "done"
        else:
            failed_experiments.add(record["experiment"])
            status = f"failed_exit_{result.returncode}"
        print(f"[{status}] {key} ({elapsed / 60:.1f} min)", flush=True)
        outcomes.append({"stage": key, "status": status, "elapsed_seconds": elapsed})
    return outcomes


def summarize_arm(plan: list[dict], arm: str, output_root: Path) -> None:
    """Write ``<arm>/ensemble_summary.csv`` in the format of the E5 summary.

    ``base.summarize`` reads the records whose stage is ``signature``; the
    finite-difference cascade runs are passed as experiment ``<slope>_fd``.
    """
    records = []
    for record in plan:
        if record["arm"] != arm or record["stage"] not in ("signature", "signature_fd"):
            continue
        # ``base.summarize`` reads the first ``--n-runs``; Julia uses the last
        # one, which differs only when ``--test-signature-args`` repeats it.
        argv = list(record["argv"])
        positions = [i for i, item in enumerate(argv) if item == "--n-runs"]
        argv[positions[0] + 1] = argv[positions[-1] + 1]
        experiment = record["experiment"]
        if record["stage"] == "signature_fd":
            experiment = f"{experiment}_fd"
        records.append(
            {**record, "stage": "signature", "experiment": experiment, "argv": argv}
        )
    base.summarize(records, output_root / arm)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--cascade-slope", choices=tuple(base.CASCADE_MATCHED_DESIGN), default="phi_3"
    )
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--julia-seed", type=int, default=20260512)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--test-train-args", default="",
        help="testing only: options appended to every training command, e.g. "
             "'--n-trajectories 24 --steps-per-horizon 30'",
    )
    parser.add_argument(
        "--test-signature-args", default="",
        help="testing only: options appended to every Julia command, e.g. "
             "'--segment-lengths 20:20:60 --n-runs 4'",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must contain distinct integers")
    arms = [item.strip() for item in args.arms.split(",") if item.strip()]
    if not arms or len(set(arms)) != len(arms) or any(a not in ARMS for a in arms):
        raise ValueError(f"--arms must be distinct names from {tuple(ARMS)}")
    test_train_args = shlex.split(args.test_train_args)
    test_signature_args = shlex.split(args.test_signature_args)
    testing = bool(test_train_args or test_signature_args)

    output_root = args.output_root.resolve()
    log_dir = args.log_dir.resolve()
    if (output_root / "matched-plan.json").exists():
        raise SystemExit(f"{output_root} is an output folder of run_multiseed_matched.py")
    if testing and output_root.is_relative_to(base.PLAN_ROOT / "outputs"):
        raise SystemExit(
            "--test-train-args and --test-signature-args are for test runs "
            f"outside {base.PLAN_ROOT / 'outputs'}"
        )

    julia_bin = shutil.which("julia") or str(Path.home() / ".juliaup" / "bin" / "julia")
    plan = build_plan(
        seeds,
        output_root,
        args.device,
        args.cascade_slope,
        arms,
        args.julia_seed,
        julia_bin,
        test_train_args,
        test_signature_args,
    )
    for record in plan:
        print(f"[{stage_key(record)}] {shlex.join(record['argv'])}")
    if testing:
        print("TEST RUN: the commands above carry test overrides")
    if not args.execute:
        print("plan only; nothing was launched")
        return 0

    marker_dir = output_root / "_stages"
    marker_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    (output_root / "encoder-only-plan.json").write_text(
        json.dumps(
            {
                "julia_seed": args.julia_seed,
                "device": args.device,
                "cascade_slope": args.cascade_slope,
                "seeds": seeds,
                "arms": {arm: ARMS[arm] for arm in arms},
                "test_train_args": test_train_args,
                "test_signature_args": test_signature_args,
                "plan": plan,
            },
            indent=2,
        )
        + "\n"
    )
    groups = {
        f"{arm}_seed_{seed:03d}": [
            r for r in plan if r["arm"] == arm and r["seed"] == seed
        ]
        for arm in arms
        for seed in seeds
    }
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            name: pool.submit(run_group, records, marker_dir, log_dir)
            for name, records in groups.items()
        }
        outcomes = {name: future.result() for name, future in futures.items()}
    (output_root / "encoder-only-outcomes.json").write_text(
        json.dumps(outcomes, indent=2) + "\n"
    )
    for arm in arms:
        summarize_arm(plan, arm, output_root)
    failures = [
        o for items in outcomes.values() for o in items if o["status"].startswith("failed")
    ]
    print(f"finished; {len(failures)} failed stage(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
