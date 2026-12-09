#!/usr/bin/env python3
"""Run the multi-seed ensemble of ``run_multiseed_ensemble.py`` with matched starts.

The command plan comes from ``run_multiseed_ensemble.build_plan``.  Two things
change:

* every Julia signature command gets the same subsegment seed, so all training
  seeds are evaluated on the same subsegment starts of the same physical
  trajectory (the exporters use a fixed initial condition);
* training seeds run in parallel, one worker per seed, and the stages of one
  seed run in plan order.

Each stage writes a log under ``--log-dir`` and a ``<stage>.done`` marker under
the output root; a stage with a marker is skipped, so the run can be resumed.
A failed stage stops the remaining stages of the same experiment and seed
only.  Without ``--execute`` the script prints the plan and exits.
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


def stage_key(record: dict) -> str:
    return f"{record['experiment']}_seed_{record['seed']:03d}_{record['stage']}"


def rewrite(record: dict, julia_seed: int, julia_bin: str) -> dict:
    argv = [str(item) for item in record["argv"]]
    if record["stage"] == "signature":
        argv[0] = julia_bin
        argv[argv.index("--seed") + 1] = str(julia_seed)
    return {**record, "argv": argv}


def run_seed(records: list[dict], marker_dir: Path, log_dir: Path) -> list[dict]:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="1,2,3,4,5")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--cascade-slope", choices=tuple(base.CASCADE_MATCHED_DESIGN), default="phi_3"
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--log-dir", type=Path, required=True)
    parser.add_argument("--julia-seed", type=int, default=20260512)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("--seeds must contain distinct integers")
    julia_bin = shutil.which("julia") or str(Path.home() / ".juliaup" / "bin" / "julia")
    output_root = args.output_root.resolve()
    plan = [
        rewrite(record, args.julia_seed, julia_bin)
        for record in base.build_plan(seeds, output_root, args.device, args.cascade_slope)
    ]
    for record in plan:
        print(f"[{stage_key(record)}] {shlex.join(record['argv'])}")
    if not args.execute:
        print("plan only; nothing was launched")
        return 0

    marker_dir = output_root / "_stages"
    marker_dir.mkdir(parents=True, exist_ok=True)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    (output_root / "matched-plan.json").write_text(
        json.dumps(
            {
                "julia_seed": args.julia_seed,
                "device": args.device,
                "cascade_slope": args.cascade_slope,
                "seeds": seeds,
                "plan": plan,
            },
            indent=2,
        )
        + "\n"
    )
    by_seed = {seed: [r for r in plan if r["seed"] == seed] for seed in seeds}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            seed: pool.submit(run_seed, records, marker_dir, args.log_dir)
            for seed, records in by_seed.items()
        }
        outcomes = {seed: future.result() for seed, future in futures.items()}
    (output_root / "matched-outcomes.json").write_text(json.dumps(outcomes, indent=2) + "\n")
    base.summarize(plan, output_root)
    failures = [o for items in outcomes.values() for o in items if o["status"].startswith("failed")]
    print(f"finished; {len(failures)} failed stage(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
