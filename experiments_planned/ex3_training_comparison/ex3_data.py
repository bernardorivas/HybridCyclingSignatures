"""Cached per-slope datasets in psi for the Example 3 training comparison.

Each slope has a training set and a held-out set, generated once by ``PsiCompassGait.generate_dataset`` (the chyll_v2 tau-semiflow on the mapping cylinder, the chyll_v2 tolerances, tau and trajectory length) and stored as

    <data_dir>/<label>_<split>.npz        states (N, T, 5) float64 in psi, times (T,) float64
    <data_dir>/<label>_<split>.json       generation report, configuration and hashes

The hashes are those of ``chyll_v2.encoder_only.data_digest`` (states, times, gluing and seam masks as the slice loader builds them) plus the sha256 of the two stored arrays. ``load_dataset`` recomputes them and refuses data whose hashes differ from the stored ones, so every arm that loads a slope trains on the same arrays.

Usage (from ``code/``):
    python experiments_planned/ex3_training_comparison/ex3_data.py --out-dir <dir> --slope phi_1 --split train
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for p in (str(CODE_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chyll_v2.chyll_v2.config import make_default  # noqa: E402
from chyll_v2.chyll_v2.encoder_only import data_digest  # noqa: E402
from chyll_v2.chyll_v2.systems.base import Trajectory  # noqa: E402
from psi_system import SLOPE_BY_LABEL, SLOPE_ORDER, PsiCompassGait  # noqa: E402

DEFAULT_OUT = CODE_ROOT / "experiments_planned" / "outputs" / "ex3_training_comparison_2026-11-18" / "data"

# Fixed data seeds. The training seed equals the chyll_v2 default seed 0, so the training sets
# draw the same initial conditions as the archived per-slope models (up to the off-guard filter).
SPLITS = {
    "train": {"seed": 0, "n_trajectories": 800},
    "heldout": {"seed": 1000, "n_trajectories": 100},
}


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def dataset_paths(data_dir: Path, label: str, split: str) -> tuple[Path, Path]:
    return data_dir / f"{label}_{split}.npz", data_dir / f"{label}_{split}.json"


def generate(label: str, split: str, out_dir: Path, *, n_trajectories: int | None = None,
             n_steps: int | None = None, seed: int | None = None,
             divergence_filter: str = "theta", off_guard_filter: bool = True) -> dict:
    out_dir = Path(out_dir)
    npz_path, json_path = dataset_paths(out_dir, label, split)
    if npz_path.exists() or json_path.exists():
        raise SystemExit(f"{npz_path} or {json_path} exists; cached data are never overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_default("compass_gait")
    split_cfg = SPLITS[split]
    n_traj = split_cfg["n_trajectories"] if n_trajectories is None else n_trajectories
    steps = cfg.trajectory_steps if n_steps is None else n_steps
    data_seed = split_cfg["seed"] if seed is None else seed
    system = PsiCompassGait(label, divergence_filter=divergence_filter, off_guard_filter=off_guard_filter)
    t0 = time.time()
    trajs = system.generate_dataset(n_traj, cfg.tau, steps, seed=data_seed, rtol=cfg.sim_rtol, atol=cfg.sim_atol)
    seconds = time.time() - t0
    states = np.stack([t.states for t in trajs]).astype(np.float64)
    times = trajs[0].times.astype(np.float64)
    for t in trajs:
        if not np.array_equal(t.times, times):
            raise RuntimeError("trajectory time grids differ")
    spec = SLOPE_BY_LABEL[label]
    meta = {
        "label": label,
        "split": split,
        "coordinates": "psi = theta + phi on both leg angles; velocities and s unchanged",
        "phi": spec.phi,
        "phi_deg": spec.phi_deg,
        "ic_source": spec.source,
        "ic_sigma": spec.ic_sigma,
        "data_seed": data_seed,
        "n_trajectories_requested": n_traj,
        "trajectory_steps": steps,
        "tau": cfg.tau,
        "sim_rtol": cfg.sim_rtol,
        "sim_atol": cfg.sim_atol,
        "divergence_filter": divergence_filter,
        "off_guard_filter": off_guard_filter,
        "generation_report": system.last_generation_report,
        "generation_seconds": seconds,
        "shape": list(states.shape),
        "sha256_states_array": sha256_array(states),
        "sha256_times_array": sha256_array(times),
        "digest": data_digest(trajs, cfg.glue_s_high, cfg.glue_s_low),
        "host": platform.node(),
        "argv": sys.argv,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    # Review fix (2026-11-18): temporary names carry the pid, and the targets are checked again right before the
    # rename, so a second process for the same dataset can neither share the temporary file nor replace the output.
    tag = f".tmp-{os.getpid()}"
    tmp_npz = npz_path.with_name(npz_path.with_suffix("").name + tag + ".npz")
    np.savez(tmp_npz, states=states, times=times)
    tmp_json = json_path.with_name(json_path.with_suffix("").name + tag + ".json")
    tmp_json.write_text(json.dumps(meta, indent=1) + "\n")
    if npz_path.exists() or json_path.exists():
        raise SystemExit(f"{npz_path} or {json_path} appeared during generation; left the new arrays in {tmp_npz}")
    os.replace(tmp_npz, npz_path)
    os.replace(tmp_json, json_path)
    return meta


def load_dataset(data_dir: Path, label: str, split: str, verify: bool = True) -> tuple[list[Trajectory], dict]:
    """Trajectories in psi and the stored metadata; with ``verify`` the hashes are recomputed and compared."""
    npz_path, json_path = dataset_paths(Path(data_dir), label, split)
    meta = json.loads(json_path.read_text())
    with np.load(npz_path) as z:
        states = z["states"]
        times = z["times"]
    if verify:
        if sha256_array(states) != meta["sha256_states_array"] or sha256_array(times) != meta["sha256_times_array"]:
            raise RuntimeError(f"hash mismatch for {npz_path}")
    trajs = [Trajectory(states=np.array(states[i]), times=np.array(times)) for i in range(states.shape[0])]
    if verify:
        cfg = make_default("compass_gait")
        digest = data_digest(trajs, cfg.glue_s_high, cfg.glue_s_low)
        if digest != meta["digest"]:
            raise RuntimeError(f"data digest mismatch for {npz_path}")
    return trajs, meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--slope", choices=SLOPE_ORDER, required=True)
    ap.add_argument("--split", choices=tuple(SPLITS), required=True)
    ap.add_argument("--n-trajectories", type=int, default=None, help="testing only")
    ap.add_argument("--n-steps", type=int, default=None, help="testing only")
    ap.add_argument("--divergence-filter", choices=("theta", "psi"), default="theta")
    ap.add_argument("--no-off-guard-filter", action="store_true")
    args = ap.parse_args(argv)
    meta = generate(args.slope, args.split, args.out_dir, n_trajectories=args.n_trajectories,
                    n_steps=args.n_steps, divergence_filter=args.divergence_filter,
                    off_guard_filter=not args.no_off_guard_filter)
    print(json.dumps({k: meta[k] for k in ("label", "split", "shape", "generation_report", "sha256_states_array")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
