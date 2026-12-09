#!/usr/bin/env python3
"""Exact-suspension control for the rimless wheel and the compass gait at phi = 0.07.

The stored learned lifts of the two examples are the encoded images of one simulated hybrid trajectory each (``chyll_v2/cycling_signature/export/prepare_rimless_lift.py`` and ``prepare_compass_lift.py``). This script reproduces that trajectory with the same ``simulate_limit_cycle`` call and replaces the encoder by the exact embedding of ``exact_suspension_lib``: flow arcs go to (x, 0) and each reset from g to r(g) is replaced by the bridge ((1 - s) g + s r(g), H sin(pi s)).

Arms, one directory each under ``outputs/exact_suspension_control_2026-11-17/<system>/``:

raw                                              hybrid states (x, 0) without bridges, directions f(x) / |f(x)|
exact_suspension_finite_difference_directions    arcs and bridges at the s values of the stored lift, tag-aware finite-difference directions as in the learned exporter
exact_suspension_exact_directions                the same positions with exact directions
exact_suspension_corner_filled                   exact directions, both bridge ends sampled, great-circle direction samples at every seam
learned_stored_lift                              the stored latent lift, copied
learned_reexported_lift                          the latent lift exported again on this machine from the stored checkpoint

Cells: ``stored_parameters`` uses the parameters of the stored learned run (read from its metadata file); ``boxsize_<b>`` uses boxsize b, sb-radius 1 and radii up to b. The grid cells of the corner-filled arm use longer segments that cover the same number of strides as the stored lengths, because that lift has more samples per impact.

Every cell is one call of the existing ``run_subsegments.jl``; the calls are executed by ``run_julia_driver_batch.jl`` so that several cells share one Julia process. A job whose claim directory under ``julia_jobs/`` holds a file ``*_by_hand.txt`` was stopped or deferred by hand and is reported with that label.

Subcommands:

    export      simulate, check against the stored lifts, write every lift and cell directory and the Julia job list
    run         run the Julia jobs with a fixed number of worker processes
    summarize   read the Julia outputs and write the summary tables

Run from ``code/`` with ``.venv/bin/python experiments_planned/run_exact_suspension_control_e2.py <subcommand>``.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(HERE))

import exact_suspension_lib as lib  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402
from chyll_v2.cycling_signature.export import prepare_rimless_lift as exporter  # noqa: E402

OUT_ROOT = HERE / "outputs" / "exact_suspension_control_2026-11-17"
STATE_DIR = OUT_ROOT / "julia_jobs"
JULIA = Path.home() / ".juliaup" / "bin" / "julia"
JULIA_PROJECT = CODE_ROOT / "period_doubling" / "julia"
SUBSEGMENT_DRIVER = CODE_ROOT / "chyll_v2" / "cycling_signature" / "julia" / "run_subsegments.jl"
BETTI_SWEEP_DRIVER = CODE_ROOT / "chyll_v2" / "cycling_signature" / "julia" / "sweep_beta1_comparison_space.jl"
BATCH_WRAPPER = HERE / "run_julia_driver_batch.jl"
STORED_DATA = CODE_ROOT / "chyll_v2" / "cycling_signature" / "data"
RUNS = CODE_ROOT / "chyll_v2" / "runs"

# Declared design constants. BOXSIZE_GRID, BRIDGE_HEIGHT, CORNER_MAX_CHORD and BRIDGE_HEIGHT_SENSITIVITY are provisional defaults.
BRIDGE_HEIGHT = 1.0
BRIDGE_HEIGHT_SENSITIVITY = 0.25
CORNER_MAX_CHORD = 0.1
BOXSIZE_GRID = (0.1, 0.2, 0.3, 0.4, 0.6)
GRID_R_SUBDIVISIONS = 101
SB_RADIUS = 1
MAX_RANK = 3
SWEEP_BOXSIZES = "0.05,0.075,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.6"
SWEEP_SB_RADII = "1,2,3"
SWEEP_OUT = "comparison_space_betti1_sweep.csv"

RAW = "raw"
EXACT_FD = "exact_suspension_finite_difference_directions"
EXACT = "exact_suspension_exact_directions"
CORNER = "exact_suspension_corner_filled"
LEARNED_STORED = "learned_stored_lift"
LEARNED_NEW = "learned_reexported_lift"
EXACT_ARMS = (RAW, EXACT_FD, EXACT, CORNER)
ARMS = EXACT_ARMS + (LEARNED_STORED, LEARNED_NEW)
STORED_CELL = "stored_parameters"

SYSTEMS = {
    "rimless": {
        "stored_dir": STORED_DATA / "rimless_wheel",
        "stored_base": "continuous_lift_chyll_v2_phaseB",
        "stored_prefix": "subsegments_chyll_v2_phaseB_diff",
        "model": RUNS / "rimless_wheel_phaseB_finetune" / "model.pt",
        "config": RUNS / "rimless_wheel_phaseB_finetune" / "config.json",
        # Defaults of prepare_rimless_lift.py.
        "n_impacts": 5,
        "n_s": 50,
        "max_time": 50.0,
        "max_step": 0.01,
        # Lengths at which the stored learned run has rank one in every trial.
        "longest_lengths": (270, 300),
    },
    "compass_phi007": {
        "stored_dir": STORED_DATA / "compass_gait_phi007",
        "stored_base": "continuous_lift_chyll_v2_compass",
        "stored_prefix": "subsegments_chyll_v2_compass_phaseA",
        "model": RUNS / "compass_gait_phi007" / "model.pt",
        "config": RUNS / "compass_gait_phi007" / "config.json",
        # Defaults of prepare_compass_lift.py.
        "phi": 0.07,
        "ic_offset": (-0.27, 0.27, -0.38, -1.09),
        "n_impacts": 10,
        "n_s": 50,
        "max_time": 5.0,
        "max_step": 0.01,
        "longest_lengths": (470, 600),
    },
}


# ---------------------------------------------------------------------------
# Trajectory and lifts
# ---------------------------------------------------------------------------


def tag(value: float) -> str:
    """File-name form of a number: 0.3 -> 0p3."""
    return repr(float(value)).replace(".", "p").replace("-", "m")


def read_key_value(path: Path) -> dict:
    out = {}
    for line in path.read_text().replace("\r", "").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip()
    return out


def stored_parameters(spec: dict) -> dict:
    """Parameters of the stored learned run, read from its metadata file."""
    meta = read_key_value(spec["stored_dir"] / f"{spec['stored_prefix']}_metadata.txt")
    return {
        "boxsize": float(meta["boxsize"]),
        "sb_radius": int(meta["sb_radius"]),
        "r_max": float(meta["r_max"]),
        "r_subdivisions": int(meta["r_subdivisions"]),
        "eval_radius": float(meta["eval_radius"]),
        "segment_lengths": meta["segment_lengths"],
        "n_runs": int(meta["n_runs"]),
        "seed": int(meta["seed"]),
        "stored_samples": int(meta["samples"]),
        "stored_beta1_Y": int(meta["beta1_Y"]),
        "stored_max_rank": int(meta["max_rank"]),
    }


def simulate(system_key: str):
    """The physical trajectory behind the stored lift: same call and arguments as the exporter defaults."""
    spec = SYSTEMS[system_key]
    cfg = exporter.load_config(spec["config"])
    cfg.device = "cpu"
    if system_key == "rimless":
        system = RimlessWheel()
        x0 = exporter.LIMIT_CYCLE_IC
    else:
        phi = spec["phi"]
        system = CompassGait(phi=phi)
        x0 = np.array([-phi, -phi, 0.0, 0.0], dtype=np.float64) + np.array(spec["ic_offset"], dtype=np.float64)
    segments, jump_pairs = exporter.simulate_limit_cycle(
        system=system,
        x0=x0,
        n_impacts=spec["n_impacts"],
        max_time=spec["max_time"],
        max_step=spec["max_step"],
        rtol=cfg.sim_rtol,
        atol=cfg.sim_atol,
    )
    return system, cfg, segments, jump_pairs


def exporter_tags(segments, jump_pairs, n_s: int) -> list:
    """The tag sequence of ``encode_lift``: ("arc", j) per arc sample, then ("bridge", j) for the n_s cylinder samples."""
    tags = []
    for j, seg in enumerate(segments):
        tags.extend([("arc", j)] * len(seg))
        if j < len(jump_pairs):
            tags.extend([("bridge", j)] * n_s)
    return tags


def encode_with_checkpoint(spec: dict, cfg, segments, jump_pairs):
    """Latent lift of the stored checkpoint on this machine (CPU), with tag-aware finite-difference directions."""
    import torch
    from chyll_v2.chyll_v2.networks import CHyLLv2Networks

    torch.set_num_threads(1)
    nets = CHyLLv2Networks(cfg)
    nets.load_state_dict(exporter.load_state_dict(spec["model"]))
    nets.eval()
    z, _, tags = exporter.encode_lift(nets.encoder, segments, jump_pairs, spec["n_s"])
    tangents, tiny = exporter.tag_aware_finite_difference_tangents(z, tags, 1e-12)
    return z, tangents, tags, tiny


def slice_lift(lift: dict, mask: np.ndarray) -> dict:
    out = dict(lift)
    for key in ("positions", "tangents", "kind", "t_phys", "piece", "s_bridge"):
        out[key] = np.asarray(lift[key])[mask]
    return out


def build_lifts(system, segments, jump_pairs, n_s: int, height: float, corner_max_chord: float) -> dict:
    """The four exact arms for one bridge height."""
    orbit = lib.orbit_from_segments(segments, jump_pairs, system.base_vector_field, closed=False)
    tags = exporter_tags(segments, jump_pairs, n_s)

    # The library appends a one-point arc at the last reset state so that the last bridge has an outgoing direction. The stored lift ends with the last cylinder sample, so that point is dropped in the arms that must have the stored sample count.
    full = lib.assemble_lift(orbit, n_bridge=n_s, bridge_height=height, corner_max_chord=None, bridge_ends="interior")
    keep = np.ones(len(full["positions"]), dtype=bool)
    if orbit.meta.get("appended_terminal_arc"):
        keep[-1] = False
    exact = slice_lift(full, keep)
    lift_tags = [("arc" if k == lib.ARC else "bridge", int(p)) for k, p in zip(exact["kind"], exact["piece"])]
    if lift_tags != tags:
        raise RuntimeError("the exact-suspension sample order differs from the tag sequence of encode_lift")

    fd_tangents, tiny = exporter.tag_aware_finite_difference_tangents(exact["positions"], tags, 1e-12)
    finite_difference = dict(exact)
    finite_difference["tangents"] = fd_tangents
    finite_difference["tiny_tangent_repairs"] = int(tiny)

    raw = slice_lift(exact, exact["kind"] == lib.ARC)
    raw["seam_angles"] = []

    # n_s + 2 samples with both ends: the interior values are the s values of the stored lift.
    corner = lib.assemble_lift(orbit, n_bridge=n_s + 2, bridge_height=height, corner_max_chord=corner_max_chord)
    return {"orbit": orbit, "tags": tags, RAW: raw, EXACT_FD: finite_difference, EXACT: exact, CORNER: corner}


def pair_statistics(positions, tangents, kind=None, piece=None) -> dict:
    """Largest position step and direction chord of consecutive samples, by the kinds of the two samples."""
    positions = np.asarray(positions, dtype=np.float64)
    tangents = np.asarray(tangents, dtype=np.float64)
    dp = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    du = np.linalg.norm(np.diff(tangents, axis=0), axis=1)
    out = {"all": {"pairs": int(len(dp)), "max_position_step": float(dp.max()), "max_direction_chord": float(du.max())}}
    if kind is None:
        return out
    kind = np.asarray(kind)
    piece = np.asarray(piece)
    labels = []
    for i in range(len(dp)):
        a, b = lib.KIND_NAMES[int(kind[i])], lib.KIND_NAMES[int(kind[i + 1])]
        label = f"{a}_to_{b}"
        if a == "arc" and b == "arc" and piece[i] != piece[i + 1]:
            label = "arc_to_arc_across_reset"
        labels.append(label)
    labels = np.array(labels)
    for label in sorted(set(labels.tolist())):
        mask = labels == label
        out[str(label)] = {
            "pairs": int(mask.sum()),
            "max_position_step": float(dp[mask].max()),
            "max_direction_chord": float(du[mask].max()),
        }
    return out


def seam_summary(seams: list) -> dict:
    """Exact one-sided seam angles (radians) and chords, by seam side."""
    out = {}
    for side in ("arc_to_bridge", "bridge_to_arc"):
        selected = [s for s in seams if s["side"] == side]
        if not selected:
            continue
        angles = np.array([s["angle"] for s in selected])
        chords = np.array([s["chord"] for s in selected])
        corners = np.array([s.get("n_corner", 0) for s in selected])
        out[side] = {
            "seams": len(selected),
            "angle_min": float(angles.min()),
            "angle_mean": float(angles.mean()),
            "angle_max": float(angles.max()),
            "chord_min": float(chords.min()),
            "chord_mean": float(chords.mean()),
            "chord_max": float(chords.max()),
            "corner_samples_min": int(corners.min()),
            "corner_samples_max": int(corners.max()),
        }
    return out


def resolution_bound(positions, tangents, C: float, kind=None) -> dict:
    """The curve-resolution bound h: the largest d_C distance of consecutive samples (open curve)."""
    bound = lib.consecutive_bound(positions, tangents, C, closed=False, kind=kind)
    if bound["kinds"] is not None:
        bound["kinds"] = [lib.KIND_NAMES[k] for k in bound["kinds"]]
    return bound


# ---------------------------------------------------------------------------
# Cells and jobs
# ---------------------------------------------------------------------------


def radius_grid(r_max: float, subdivisions: int) -> np.ndarray:
    return np.linspace(0.0, r_max, subdivisions)


def first_grid_radius_above(h: float, r_max: float, subdivisions: int):
    radii = radius_grid(r_max, subdivisions)
    above = radii[radii > h]
    return float(above[0]) if len(above) else None


def cell_parameters(stored: dict, cell: str, boxsize: float | None, h_of_C, segment_lengths: str | None = None) -> dict:
    """Driver parameters of one cell. ``h_of_C`` maps C to the resolution bound of the lift. ``segment_lengths`` replaces the stored lengths in a grid cell."""
    if cell == STORED_CELL:
        params = {key: stored[key] for key in ("boxsize", "sb_radius", "r_max", "r_subdivisions", "eval_radius", "segment_lengths", "n_runs", "seed")}
    else:
        params = {
            "boxsize": float(boxsize),
            "sb_radius": SB_RADIUS,
            "r_max": float(boxsize),
            "r_subdivisions": GRID_R_SUBDIVISIONS,
            "eval_radius": None,
            "segment_lengths": segment_lengths or stored["segment_lengths"],
            "n_runs": stored["n_runs"],
            "seed": stored["seed"],
        }
    params["C"] = params["boxsize"] * params["sb_radius"]
    bound = h_of_C(params["C"])
    params["h"] = bound["max"]
    params["h_pair"] = bound
    params["first_grid_radius_above_h"] = first_grid_radius_above(bound["max"], params["r_max"], params["r_subdivisions"])
    if params["eval_radius"] is None:
        above = params["first_grid_radius_above_h"]
        params["eval_radius"] = above if above is not None else params["r_max"]
    return params


def subsegment_args(cell_dir: Path, base: str, params: dict, max_rank: int, out_prefix: str | None = None) -> list:
    args = [
        "--data-dir", str(cell_dir),
        "--base", base,
        "--boxsize", repr(params["boxsize"]),
        "--sb-radius", str(params["sb_radius"]),
        "--r-max", repr(params["r_max"]),
        "--r-subdivisions", str(params["r_subdivisions"]),
        "--eval-radius", repr(params["eval_radius"]),
        "--segment-lengths", params["segment_lengths"],
        "--n-runs", str(params["n_runs"]),
        "--seed", str(params["seed"]),
        "--max-rank", str(max_rank),
        "--progress", "false",
    ]
    if out_prefix:
        args += ["--out-prefix", out_prefix]
    return args


def stride_equivalent_lengths(stored: dict, window, ratio: float):
    """Segment lengths and longest-length window covering the same number of strides when a lift has ``ratio`` times the samples per impact of the stored lift."""
    lengths = [int(v) for v in stored["segment_lengths"].split(",")]
    first, step = lengths[0], lengths[1] - lengths[0]
    last = int(np.ceil(lengths[-1] * ratio / step) * step)
    low = int(np.ceil(window[0] * ratio / step) * step)
    return ",".join(str(v) for v in range(first, last + 1, step)), (low, last)


def write_json(path: Path, payload) -> None:
    with open(path, "x") as handle:
        json.dump(payload, handle, indent=1, default=lib._json_default)
        handle.write("\n")


def write_plain_lift(cell_dir: Path, base: str, positions: np.ndarray, tangents: np.ndarray) -> None:
    """Position and tangent CSV files in the number format of the learned exporter. Never overwrites."""
    cell_dir.mkdir(parents=True, exist_ok=False)
    with open(cell_dir / f"{base}_positions.csv", "x") as handle:
        np.savetxt(handle, positions, delimiter=" ")
    with open(cell_dir / f"{base}_tangents.csv", "x") as handle:
        np.savetxt(handle, tangents, delimiter=" ")


def copy_new(source: Path, target: Path) -> None:
    if target.exists():
        raise FileExistsError(f"refusing to overwrite {target}")
    shutil.copyfile(source, target)


def export_system(system_key: str, jobs: dict) -> None:
    spec = SYSTEMS[system_key]
    stored = stored_parameters(spec)
    system, cfg, segments, jump_pairs = simulate(system_key)
    n_s = spec["n_s"]
    root = OUT_ROOT / system_key
    root.mkdir(parents=True, exist_ok=False)

    lifts = build_lifts(system, segments, jump_pairs, n_s, BRIDGE_HEIGHT, CORNER_MAX_CHORD)
    tags = lifts["tags"]
    n_matched = len(tags)

    # Check against the stored lift: sample count, tag sequence (through the encoded positions), directions.
    stored_positions = np.loadtxt(spec["stored_dir"] / f"{spec['stored_base']}_positions.csv")
    stored_tangents = np.loadtxt(spec["stored_dir"] / f"{spec['stored_base']}_tangents.csv")
    z, z_tangents, z_tags, tiny = encode_with_checkpoint(spec, cfg, segments, jump_pairs)
    if z_tags != tags:
        raise RuntimeError("tag sequence of encode_lift differs from the reconstructed one")
    check = {
        "system": system_key,
        "simulate_limit_cycle": {"n_impacts": spec["n_impacts"], "max_time": spec["max_time"], "max_step": spec["max_step"], "rtol": cfg.sim_rtol, "atol": cfg.sim_atol, "x0": np.asarray(segments[0][0]).tolist()},
        "n_s": n_s,
        "arcs": len(segments),
        "jumps": len(jump_pairs),
        "arc_samples": [int(len(seg)) for seg in segments],
        "samples_matched": n_matched,
        "samples_stored": int(len(stored_positions)),
        "sample_count_matches": bool(n_matched == len(stored_positions) == stored["stored_samples"]),
        "tag_sequence_of_encode_lift_matches": True,
        "reexported_minus_stored_positions_max_abs": float(np.max(np.abs(z - stored_positions))) if z.shape == stored_positions.shape else None,
        "reexported_minus_stored_tangents_max_abs": float(np.max(np.abs(z_tangents - stored_tangents))) if z_tangents.shape == stored_tangents.shape else None,
        "reexported_tiny_tangent_repairs": int(tiny),
        "reset_state_defects": [float(np.linalg.norm(rg - segments[j][0])) for j, (_, rg) in enumerate(jump_pairs)],
        "state_coordinate_min": np.vstack(segments).min(axis=0).tolist(),
        "state_coordinate_max": np.vstack(segments).max(axis=0).tolist(),
        "state_coordinate_range": np.ptp(np.vstack(segments), axis=0).tolist(),
        "bridge_height": BRIDGE_HEIGHT,
        "corner_max_chord": CORNER_MAX_CHORD,
        "boxsize_grid": list(BOXSIZE_GRID),
        "stored_parameters": stored,
        "time_source": lifts["orbit"].meta.get("time_source"),
    }
    if not check["sample_count_matches"]:
        raise RuntimeError(f"{system_key}: sample count {n_matched} differs from the stored lift")
    write_json(root / "trajectory_check.json", check)
    print(f"[{system_key}] arcs={len(segments)} jumps={len(jump_pairs)} samples={n_matched} stored={len(stored_positions)}")
    print(f"[{system_key}] re-exported minus stored latent positions, max abs: {check['reexported_minus_stored_positions_max_abs']:.3e}; tangents: {check['reexported_minus_stored_tangents_max_abs']:.3e}")

    cells = [(STORED_CELL, None)] + [(f"boxsize_{tag(b)}", b) for b in BOXSIZE_GRID]

    # Exact arms.
    for arm in EXACT_ARMS:
        lift = lifts[arm]
        base = f"{system_key}_{arm}"
        stats = pair_statistics(lift["positions"], lift["tangents"], lift["kind"], lift["piece"])
        seams = seam_summary(lift["seam_angles"])
        for cell, boxsize in cells:
            lengths, window = None, tuple(spec["longest_lengths"])
            if arm == CORNER and cell != STORED_CELL:
                # The corner-filled lift has more samples per impact. Its grid cells use lengths that cover the same number of strides as the stored lengths.
                lengths, window = stride_equivalent_lengths(stored, spec["longest_lengths"], len(lift["positions"]) / stored["stored_samples"])
            params = cell_parameters(stored, cell, boxsize, lambda C, lift=lift: resolution_bound(lift["positions"], lift["tangents"], C, lift["kind"]), lengths)
            cell_dir = root / arm / cell
            lift_meta = {
                "system": system_key,
                "arm": arm,
                "cell": cell,
                "C_values": [params["C"]],
                "bridge_height": None if arm == RAW else BRIDGE_HEIGHT,
                "time_source": lifts["orbit"].meta.get("time_source"),
            }
            lib.write_lift(cell_dir, base, lift, lift_meta)
            args = subsegment_args(cell_dir, base, params, MAX_RANK)
            record = {
                "system": system_key,
                "arm": arm,
                "cell": cell,
                "base": base,
                "out_prefix": f"subsegments_{base}",
                "samples": int(len(lift["positions"])),
                "dimension": int(lift["positions"].shape[1]),
                "samples_per_impact": len(lift["positions"]) / len(jump_pairs),
                "longest_lengths": list(window),
                "sample_count_equals_stored": bool(len(lift["positions"]) == stored["stored_samples"]),
                "bridge_height": None if arm == RAW else BRIDGE_HEIGHT,
                "corner_max_chord": CORNER_MAX_CHORD if arm == CORNER else None,
                "lift_params": lift.get("params"),
                "parameters": params,
                "consecutive_pairs": stats,
                "seam_angles_exact": seams,
                "driver": str(SUBSEGMENT_DRIVER),
                "driver_args": args,
            }
            write_json(cell_dir / "cell.json", record)
            jobs[f"{system_key}__{arm}__{cell}"] = {"script": str(SUBSEGMENT_DRIVER), "args": args, "group": ("stored" if cell == STORED_CELL else "grid"), "arm": arm, "system": system_key}

    # Learned arms: the stored cell only, with the stored output prefix and max rank.
    learned = {
        LEARNED_STORED: None,
        LEARNED_NEW: (z, z_tangents),
    }
    for arm, arrays in learned.items():
        cell_dir = root / arm / STORED_CELL
        base = spec["stored_base"]
        if arrays is None:
            cell_dir.mkdir(parents=True, exist_ok=False)
            for suffix in ("_positions.csv", "_tangents.csv"):
                copy_new(spec["stored_dir"] / f"{base}{suffix}", cell_dir / f"{base}{suffix}")
            positions, tangents = stored_positions, stored_tangents
        else:
            positions, tangents = arrays
            write_plain_lift(cell_dir, base, positions, tangents)
            positions = np.loadtxt(cell_dir / f"{base}_positions.csv")
            tangents = np.loadtxt(cell_dir / f"{base}_tangents.csv")
        params = cell_parameters(stored, STORED_CELL, None, lambda C, p=positions, t=tangents: resolution_bound(p, t, C))
        args = subsegment_args(cell_dir, base, params, stored["stored_max_rank"], spec["stored_prefix"])
        kind = np.array([lib.ARC if name == "arc" else lib.BRIDGE for name, _ in tags], dtype=np.uint8)
        piece = np.array([index for _, index in tags], dtype=np.int64)
        record = {
            "system": system_key,
            "arm": arm,
            "cell": STORED_CELL,
            "base": base,
            "out_prefix": spec["stored_prefix"],
            "samples": int(len(positions)),
            "dimension": int(positions.shape[1]),
            "samples_per_impact": len(positions) / len(jump_pairs),
            "longest_lengths": list(spec["longest_lengths"]),
            "sample_count_equals_stored": True,
            "parameters": params,
            "consecutive_pairs": pair_statistics(positions, tangents, kind, piece),
            "driver": str(SUBSEGMENT_DRIVER),
            "driver_args": args,
        }
        write_json(cell_dir / "cell.json", record)
        jobs[f"{system_key}__{arm}__{STORED_CELL}"] = {"script": str(SUBSEGMENT_DRIVER), "args": args, "group": "learned", "arm": arm, "system": system_key}

    # Comparison-space beta_1 sweeps on the grid of the stored learned sweeps, and the bridge-height sensitivity.
    sensitivity = build_lifts(system, segments, jump_pairs, n_s, BRIDGE_HEIGHT_SENSITIVITY, CORNER_MAX_CHORD)
    sweep_lifts = {arm: lifts[arm] for arm in EXACT_ARMS}
    sweep_lifts[f"{EXACT}_H{tag(BRIDGE_HEIGHT_SENSITIVITY)}"] = sensitivity[EXACT]
    sweep_lifts[f"{CORNER}_H{tag(BRIDGE_HEIGHT_SENSITIVITY)}"] = sensitivity[CORNER]
    heights = {}
    for name, lift in sweep_lifts.items():
        sweep_dir = root / "comparison_space_betti1_sweep" / name
        base = f"{system_key}_{name}"
        height = None if name == RAW else (BRIDGE_HEIGHT_SENSITIVITY if name.endswith(f"_H{tag(BRIDGE_HEIGHT_SENSITIVITY)}") else BRIDGE_HEIGHT)
        lib.write_lift(sweep_dir, base, lift, {"system": system_key, "lift": name, "bridge_height": height, "C_values": list(BOXSIZE_GRID)})
        heights[name] = {
            "bridge_height": height,
            "samples": int(len(lift["positions"])),
            "seam_angles_exact": seam_summary(lift["seam_angles"]),
            "consecutive_pairs": pair_statistics(lift["positions"], lift["tangents"], lift["kind"], lift["piece"]),
            "h_by_boxsize": {repr(b): resolution_bound(lift["positions"], lift["tangents"], b * SB_RADIUS, lift["kind"]) for b in BOXSIZE_GRID},
        }
        args = ["--data-dir", str(sweep_dir), "--base", base, "--boxsizes", SWEEP_BOXSIZES, "--sb-radii", SWEEP_SB_RADII, "--out", SWEEP_OUT]
        jobs[f"{system_key}__betti1_sweep__{name}"] = {"script": str(BETTI_SWEEP_DRIVER), "args": args, "group": "sweep", "arm": name, "system": system_key}
    write_json(root / "lift_geometry.json", heights)


def job_order(jobs: dict) -> list:
    """Learned arms first, then the stored cells, the corner-filled grid, the beta_1 sweeps, and the remaining grid cells. Within a group the rimless wheel comes first."""
    def key(item):
        name, job = item
        if job["group"] == "learned":
            rank = 0
        elif job["group"] == "stored":
            rank = 1
        elif job["group"] == "grid" and job["arm"] == CORNER:
            rank = 2
        elif job["group"] == "sweep":
            rank = 3
        else:
            rank = 4
        return (rank, 0 if job["system"] == "rimless" else 1, name)

    return [name for name, _ in sorted(jobs.items(), key=key)]


def command_export(_args) -> int:
    if OUT_ROOT.exists():
        raise FileExistsError(f"{OUT_ROOT} exists; this command never overwrites")
    OUT_ROOT.mkdir(parents=True)
    jobs: dict = {}
    for system_key in SYSTEMS:
        export_system(system_key, jobs)
    STATE_DIR.mkdir()
    order = job_order(jobs)
    write_json(OUT_ROOT / "jobs.json", {"order": order, "jobs": jobs})
    with open(STATE_DIR / "jobs.tsv", "x") as handle:
        for name in order:
            handle.write("\t".join([name, jobs[name]["script"], *jobs[name]["args"]]) + "\n")
    print(f"wrote {len(order)} jobs to {STATE_DIR / 'jobs.tsv'}")
    return 0


def available_memory_gb() -> float:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return float(line.split()[1]) / 1024**2
    return float("inf")


def command_run(args) -> int:
    jobs_file = STATE_DIR / "jobs.tsv"
    n_jobs = sum(1 for line in jobs_file.read_text().splitlines() if line.strip())
    if available_memory_gb() < args.min_memory_gb + args.workers:
        raise RuntimeError(f"only {available_memory_gb():.1f} GB available; not starting {args.workers} Julia processes")
    env = dict(os.environ, JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    command = [str(JULIA), f"--project={JULIA_PROJECT}", str(BATCH_WRAPPER), str(jobs_file), str(STATE_DIR), str(args.min_memory_gb)]
    print("worker command:", " ".join(command), flush=True)
    workers = []
    for index in range(args.workers):
        stamp = time.strftime("%Y%m%dT%H%M%S")
        log = open(STATE_DIR / f"worker_{stamp}_{index}.log", "x")
        workers.append((subprocess.Popen(command, cwd=CODE_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log))
    reported = set()
    while True:
        running = [proc for proc, _ in workers if proc.poll() is None]
        for status in sorted(STATE_DIR.glob("*.status")):
            if status.name not in reported:
                reported.add(status.name)
                info = read_key_value(status)
                print(f"[{time.strftime('%H:%M:%S')}] {len(reported)}/{n_jobs} {status.stem}: {info.get('status')} in {info.get('seconds')} s {info.get('error', '')}", flush=True)
        if not running:
            break
        time.sleep(10)
    for _, log in workers:
        log.close()
    codes = [proc.returncode for proc, _ in workers]
    print("worker exit codes:", codes, flush=True)
    return 0 if all(code == 0 for code in codes) else 1


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def read_births(path: Path) -> dict:
    """birth_summary.csv -> {segment length: array (runs, largest rank) of births, padded with inf}."""
    rows: dict = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            rows.setdefault(int(row["segment_length"]), []).append(sorted(float(v) for v in row["births"].split(";") if v))
    width = max(1, max(len(b) for runs in rows.values() for b in runs))
    out = {}
    for length, runs in rows.items():
        table = np.full((len(runs), width), np.inf)
        for index, births in enumerate(runs):
            table[index, : len(births)] = births
        out[length] = table
    return out


def rank_counts(births: dict, radius: float) -> dict:
    """Per segment length, the number of runs with rank 0, 1, 2 and at least 3 at the radius: the rank is the number of births <= radius."""
    out = {}
    for length, table in births.items():
        ranks = np.sum(table <= radius, axis=1)
        out[length] = [int(np.sum(ranks == 0)), int(np.sum(ranks == 1)), int(np.sum(ranks == 2)), int(np.sum(ranks >= 3))]
    return out


def onset_length(counts: dict, n_runs: int, fraction: float = 0.95):
    """(smallest length with rank one in at least the fraction of runs, smallest length from which this holds for every longer length)."""
    lengths = sorted(counts)
    ok = [counts[length][1] >= fraction * n_runs for length in lengths]
    first = next((length for length, good in zip(lengths, ok) if good), None)
    sustained = None
    for index in range(len(lengths) - 1, -1, -1):
        if not ok[index]:
            break
        sustained = lengths[index]
    return first, sustained


def longest_fraction(counts: dict, n_runs: int, bounds) -> float:
    selected = [length for length in counts if bounds[0] <= length <= bounds[1]]
    return min(counts[length][1] for length in selected) / n_runs


def heatmap_mismatches(path: Path, births: dict, rank: int) -> int:
    """Entries of a rank heatmap CSV that differ from the counts obtained from the births."""
    if not path.exists():
        return -1
    with open(path, newline="") as handle:
        rows = list(csv.reader(handle))
    lengths = [int(v) for v in rows[0][1:]]
    mismatches = 0
    for row in rows[1:]:
        radius = float(row[0])
        for length, value in zip(lengths, row[1:]):
            count = int(np.sum(np.sum(births[length] <= radius, axis=1) == rank))
            mismatches += int(count != int(value))
    return mismatches


def files_equal(a: Path, b: Path) -> bool:
    return a.exists() and b.exists() and a.read_bytes().replace(b"\r", b"") == b.read_bytes().replace(b"\r", b"")


def claim_state(name: str) -> str:
    """State of a job without a status file: not run, claimed by a worker, or marked by hand inside its claim directory."""
    claim = STATE_DIR / f"{name}.claim"
    if not claim.exists():
        return "not run"
    markers = sorted(claim.glob("*_by_hand.txt"))
    if markers:
        return markers[0].stem.replace("_", " ")
    return "claimed, not finished"


def summarize_cell(cell_dir: Path) -> dict:
    record = json.loads((cell_dir / "cell.json").read_text())
    spec = SYSTEMS[record["system"]]
    stored = stored_parameters(spec)
    params = record["parameters"]
    prefix = record["out_prefix"]
    name = f"{record['system']}__{record['arm']}__{record['cell']}"
    status = read_key_value(STATE_DIR / f"{name}.status") if (STATE_DIR / f"{name}.status").exists() else {}
    row = {
        "system": record["system"],
        "arm": record["arm"],
        "cell": record["cell"],
        "samples": record["samples"],
        "samples_per_impact": record["samples_per_impact"],
        "boxsize": params["boxsize"],
        "C": params["C"],
        "r_max": params["r_max"],
        "segment_lengths": f"{params['segment_lengths'].split(',')[0]}..{params['segment_lengths'].split(',')[-1]}",
        "n_runs": params["n_runs"],
        "longest_lengths": f"{record['longest_lengths'][0]}..{record['longest_lengths'][1]}",
        "h": params["h"],
        "h_pair_kinds": "->".join(params["h_pair"]["kinds"]) if params["h_pair"].get("kinds") else "",
        "h_position_part": params["h_pair"]["position_part"],
        "h_direction_part": params["h_pair"]["direction_part"],
        "first_grid_radius_above_h": params["first_grid_radius_above_h"],
        "stored_radius": stored["eval_radius"],
        "job_status": status.get("status", claim_state(name)),
        "job_seconds": status.get("seconds", ""),
        "job_error": status.get("error", ""),
    }
    metadata = cell_dir / f"{prefix}_metadata.txt"
    births_path = cell_dir / f"{prefix}_birth_summary.csv"
    if not metadata.exists() or not births_path.exists():
        return row
    meta = read_key_value(metadata)
    births = read_births(births_path)
    n_runs = params["n_runs"]
    row["beta1_Y"] = int(meta["beta1_Y"])
    row["max_rank_observed"] = int(max(np.sum(np.isfinite(table), axis=1).max() for table in births.values()))
    row["heatmap_rank1_mismatches"] = heatmap_mismatches(cell_dir / f"{prefix}_rank_heatmap_rank1.csv", births, 1)
    stored_starts = spec["stored_dir"] / f"{spec['stored_prefix']}_segment_starts.csv"
    row["segment_starts_equal_stored"] = files_equal(cell_dir / f"{prefix}_segment_starts.csv", stored_starts)

    selected = {}
    if stored["eval_radius"] <= params["r_max"]:
        selected["stored_radius"] = stored["eval_radius"]
    if params["h"] / 2 <= params["r_max"]:
        selected["half_h"] = params["h"] / 2
    if params["first_grid_radius_above_h"] is not None:
        selected["first_grid_radius_above_h"] = params["first_grid_radius_above_h"]
    selected["r_max"] = params["r_max"]
    with open(cell_dir / "rank_counts_selected_radii.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["radius_label", "radius", "segment_length", "rank0", "rank1", "rank2", "rank3_or_more"])
        for label, radius in selected.items():
            counts = rank_counts(births, radius)
            for length in sorted(counts):
                writer.writerow([label, repr(radius), length, *counts[length]])
            first, sustained = onset_length(counts, n_runs)
            row[f"rank1_fraction_longest_at_{label}"] = longest_fraction(counts, n_runs, record["longest_lengths"])
            row[f"onset95_at_{label}"] = first
            row[f"onset95_sustained_at_{label}"] = sustained
            row[f"max_rank2_or_more_count_at_{label}"] = max(c[2] + c[3] for c in counts.values())

    # Grid radii above h at which every run at the longest lengths has rank one, and at which at least 95 percent have.
    radii = radius_grid(params["r_max"], params["r_subdivisions"])
    above = [float(r) for r in radii if r > params["h"]]
    fractions = [longest_fraction(rank_counts(births, r), n_runs, record["longest_lengths"]) for r in above]
    full = [r for r, f in zip(above, fractions) if f == 1.0]
    most = [r for r, f in zip(above, fractions) if f >= 0.95]
    row["grid_radii_above_h"] = len(above)
    row["rank1_all_runs_radii_above_h"] = len(full)
    row["rank1_all_runs_interval"] = f"[{min(full):.6g}, {max(full):.6g}]" if full else ""
    row["rank1_95_percent_radii_above_h"] = len(most)
    row["rank1_95_percent_interval"] = f"[{min(most):.6g}, {max(most):.6g}]" if most else ""

    # First births (the radius at which the first class appears) over the runs at the longest lengths.
    low, high = record["longest_lengths"]
    first_births = np.concatenate([table[:, 0] for length, table in births.items() if low <= length <= high])
    finite = first_births[np.isfinite(first_births)]
    row["first_birth_runs_without_class_longest"] = int(len(first_births) - len(finite))
    if len(finite):
        row["first_birth_min_longest"] = float(finite.min())
        row["first_birth_median_longest"] = float(np.median(finite))
        row["first_birth_max_longest"] = float(finite.max())

    # Trial-by-trial comparison with the stored learned lift at the stored radius, when the starts are the same.
    learned_dir = OUT_ROOT / record["system"] / LEARNED_STORED / STORED_CELL
    learned_births_path = learned_dir / f"{spec['stored_prefix']}_birth_summary.csv"
    if row["segment_starts_equal_stored"] and record["arm"] != LEARNED_STORED and learned_births_path.exists() and stored["eval_radius"] <= params["r_max"]:
        learned = read_births(learned_births_path)
        both = neither = only_learned = only_here = 0
        for length, table in births.items():
            here = np.sum(table <= stored["eval_radius"], axis=1) == 1
            there = np.sum(learned[length] <= stored["eval_radius"], axis=1) == 1
            both += int(np.sum(here & there))
            neither += int(np.sum(~here & ~there))
            only_learned += int(np.sum(~here & there))
            only_here += int(np.sum(here & ~there))
        row["trials_rank1_both"] = both
        row["trials_rank1_neither"] = neither
        row["trials_rank1_only_learned_stored"] = only_learned
        row["trials_rank1_only_this_arm"] = only_here

    if record["arm"] in (LEARNED_STORED, LEARNED_NEW):
        same = {}
        for suffix in ("rank_heatmap_rank0", "rank_heatmap_rank1", "rank_at_radius", "rank1_spaces_at_radius", "segment_starts", "birth_summary"):
            same[suffix] = files_equal(cell_dir / f"{prefix}_{suffix}.csv", spec["stored_dir"] / f"{prefix}_{suffix}.csv")
        row["files_equal_stored"] = ";".join(f"{key}={value}" for key, value in same.items())
        row["all_files_equal_stored"] = all(same.values())
        # Size of the differences from the stored files: births and rank-one heatmap counts.
        stored_births = read_births(spec["stored_dir"] / f"{prefix}_birth_summary.csv")
        rows_different, relative = 0, 0.0
        for length, table in births.items():
            other = stored_births[length]
            if other.shape != table.shape or not np.array_equal(np.isfinite(other), np.isfinite(table)):
                rows_different = -1
                break
            mask = np.isfinite(table)
            rows_different += int(np.sum(np.any((table != other) & mask, axis=1)))
            if mask.any():
                relative = max(relative, float(np.max(np.abs(table[mask] - other[mask]) / np.abs(other[mask]))))
        row["birth_rows_different_from_stored"] = rows_different
        row["birth_max_relative_difference_from_stored"] = relative
        here = np.loadtxt(cell_dir / f"{prefix}_rank_heatmap_rank1.csv", delimiter=",", skiprows=1)[:, 1:]
        there = np.loadtxt(spec["stored_dir"] / f"{prefix}_rank_heatmap_rank1.csv", delimiter=",", skiprows=1)[:, 1:]
        row["heatmap_rank1_entries_different_from_stored"] = int(np.sum(here != there))
        row["heatmap_rank1_max_count_difference_from_stored"] = int(np.max(np.abs(here - there)))
    return row


def read_sweep(path: Path) -> dict:
    out = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            out[(float(row["boxsize"]), int(row["sb_radius"]))] = int(row["beta1_Y"])
    return out


def command_summarize(_args) -> int:
    rows = []
    for system_key in SYSTEMS:
        for arm in ARMS:
            arm_dir = OUT_ROOT / system_key / arm
            if not arm_dir.exists():
                continue
            cells = sorted((p for p in arm_dir.iterdir() if (p / "cell.json").exists()), key=lambda p: (p.name != STORED_CELL, json.loads((p / "cell.json").read_text())["parameters"]["boxsize"]))
            for cell_dir in cells:
                rows.append(summarize_cell(cell_dir))
    columns = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
    with open(OUT_ROOT / "summary_cells.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (OUT_ROOT / "summary_cells.json").write_text(json.dumps(rows, indent=1) + "\n")

    # Rank-one counts by segment length at the stored radius, stored cell, all arms side by side.
    for system_key in SYSTEMS:
        spec = SYSTEMS[system_key]
        radius = stored_parameters(spec)["eval_radius"]
        tables = {}
        for arm in ARMS:
            cell_dir = OUT_ROOT / system_key / arm / STORED_CELL
            if not (cell_dir / "cell.json").exists():
                continue
            prefix = json.loads((cell_dir / "cell.json").read_text())["out_prefix"]
            births_path = cell_dir / f"{prefix}_birth_summary.csv"
            if births_path.exists():
                tables[arm] = rank_counts(read_births(births_path), radius)
        if tables:
            lengths = sorted(next(iter(tables.values())))
            with open(OUT_ROOT / system_key / "stored_cell_rank1_counts_by_length.csv", "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["segment_length", *tables])
                for length in lengths:
                    writer.writerow([length, *[tables[arm][length][1] for arm in tables]])

    # beta_1 sweeps, next to the stored learned sweeps.
    sweep_rows = []
    stored_sweeps = {
        "rimless": STORED_DATA / "rimless_wheel" / "subsegments_chyll_v2_rimless_phaseB_beta1_sweep.csv",
        "compass_phi007": STORED_DATA / "compass_gait_phi007" / "subsegments_chyll_v2_compass_phaseA_beta1_sweep.csv",
    }
    for system_key in SYSTEMS:
        sweeps = {"learned_stored_sweep": read_sweep(stored_sweeps[system_key])}
        sweep_root = OUT_ROOT / system_key / "comparison_space_betti1_sweep"
        if sweep_root.exists():
            for lift_dir in sorted(sweep_root.iterdir()):
                if (lift_dir / SWEEP_OUT).exists():
                    sweeps[lift_dir.name] = read_sweep(lift_dir / SWEEP_OUT)
        keys = sorted({key for sweep in sweeps.values() for key in sweep})
        for boxsize, sb_radius in keys:
            entry = {"system": system_key, "boxsize": boxsize, "sb_radius": sb_radius}
            for name, sweep in sweeps.items():
                entry[name] = sweep.get((boxsize, sb_radius), "")
            sweep_rows.append(entry)
    if sweep_rows:
        columns = []
        for row in sweep_rows:
            for key in row:
                if key not in columns:
                    columns.append(key)
        with open(OUT_ROOT / "summary_betti1_sweeps.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(sweep_rows)

    def fmt(value, digits=4):
        if value is None or value == "":
            return ""
        if isinstance(value, bool):
            return "yes" if value else "no"
        if isinstance(value, float):
            return f"{value:.{digits}g}"
        return str(value)

    arm_labels = {
        RAW: "raw hybrid states",
        EXACT_FD: "exact suspension, finite-difference directions",
        EXACT: "exact suspension, exact directions",
        CORNER: "exact suspension, corner filled",
        LEARNED_STORED: "learned, stored lift",
        LEARNED_NEW: "learned, re-exported lift",
    }
    lines = []
    for system_key in SYSTEMS:
        stored_radius = stored_parameters(SYSTEMS[system_key])["eval_radius"]
        lines.append(f"### {system_key}")
        lines.append("")
        lines.append(f"| arm | cell | boxsize | r_max | samples | beta_1(Y) | h | longest lengths | rank-one fraction at r = {stored_radius:g} | first grid radius above h | rank-one fraction there | rank-one fraction at r_max | 95 percent onset length at r = {stored_radius:g} | 95 percent onset length above h | grid radii in (h, r_max] with rank one in all runs | starts equal stored | status |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for row in rows:
            if row["system"] != system_key:
                continue
            if "grid_radii_above_h" not in row:
                window = ""
            elif row["grid_radii_above_h"] == 0:
                window = "no grid radius above h"
            else:
                window = f"{row['rank1_all_runs_radii_above_h']} of {row['grid_radii_above_h']} {row['rank1_all_runs_interval']}".strip()
            lines.append(
                "| " + " | ".join([
                    arm_labels[row["arm"]], row["cell"], fmt(row["boxsize"]), fmt(row["r_max"]), str(row["samples"]), fmt(row.get("beta1_Y")), fmt(row["h"]),
                    row["longest_lengths"].replace("..", " to "),
                    fmt(row.get("rank1_fraction_longest_at_stored_radius")), fmt(row.get("first_grid_radius_above_h")) or "none",
                    fmt(row.get("rank1_fraction_longest_at_first_grid_radius_above_h")), fmt(row.get("rank1_fraction_longest_at_r_max")),
                    fmt(row.get("onset95_at_stored_radius")) or "none", fmt(row.get("onset95_at_first_grid_radius_above_h")) or "none",
                    window, fmt(row.get("segment_starts_equal_stored")), row["job_status"],
                ]) + " |"
            )
        lines.append("")
    # Seam direction jumps and consecutive-pair bounds of every lift, and the beta_1 sweeps.
    for system_key in SYSTEMS:
        geometry_path = OUT_ROOT / system_key / "lift_geometry.json"
        if not geometry_path.exists():
            continue
        geometry = json.loads(geometry_path.read_text())
        lines.append(f"### {system_key}: seam direction jumps (exact one-sided directions) and largest consecutive steps")
        lines.append("")
        lines.append("| lift | H | samples | arc to bridge angle (min, mean, max) | arc to bridge chord (min, max) | bridge to arc angle (min, mean, max) | bridge to arc chord (min, max) | largest position step (pair) | largest direction chord (pair) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for name, entry in geometry.items():
            seams = entry["seam_angles_exact"]
            cells = []
            for side in ("arc_to_bridge", "bridge_to_arc"):
                if side in seams:
                    d = seams[side]
                    cells.append(f"{d['angle_min']:.4f}, {d['angle_mean']:.4f}, {d['angle_max']:.4f}")
                    cells.append(f"{d['chord_min']:.4f}, {d['chord_max']:.4f}")
                else:
                    cells += ["", ""]
            pairs = {key: value for key, value in entry["consecutive_pairs"].items() if key != "all"}
            step_pair = max(pairs, key=lambda key: pairs[key]["max_position_step"])
            chord_pair = max(pairs, key=lambda key: pairs[key]["max_direction_chord"])
            lines.append("| " + " | ".join([
                name, fmt(entry["bridge_height"]), str(entry["samples"]), *cells,
                f"{pairs[step_pair]['max_position_step']:.4f} ({step_pair.replace('_', ' ')})",
                f"{pairs[chord_pair]['max_direction_chord']:.4f} ({chord_pair.replace('_', ' ')})",
            ]) + " |")
        lines.append("")
    if sweep_rows:
        for system_key in SYSTEMS:
            selected = [row for row in sweep_rows if row["system"] == system_key]
            names = [key for key in selected[0] if key not in ("system", "boxsize", "sb_radius")] if selected else []
            lines.append(f"### {system_key}: beta_1(Y) by boxsize and sb-radius")
            lines.append("")
            lines.append("| boxsize | sb-radius | " + " | ".join(names) + " |")
            lines.append("|---|---|" + "---|" * len(names))
            for row in selected:
                lines.append(f"| {row['boxsize']:g} | {row['sb_radius']} | " + " | ".join(str(row.get(name, "")) for name in names) + " |")
            lines.append("")
    (OUT_ROOT / "summary_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("export")
    run = sub.add_parser("run")
    run.add_argument("--workers", type=int, default=3, help="concurrent Julia processes")
    run.add_argument("--min-memory-gb", type=float, default=4.0, help="a job waits while less memory than this is available")
    sub.add_parser("summarize")
    args = parser.parse_args()
    return {"export": command_export, "run": command_run, "summarize": command_summarize}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
