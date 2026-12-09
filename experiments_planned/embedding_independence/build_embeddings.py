#!/usr/bin/env python3
"""Matched sample sets of several embeddings of one relaxed hybrid trajectory (experiment E2c).

For the rimless wheel and the compass gait at phi = 0.07 this script rebuilds the physical trajectory behind the stored learned lift (same ``simulate_limit_cycle`` call and arguments as the exporters and as experiment E2) and writes, for every embedding, the images of the same relaxed points in the same order:

explicit_H1          arcs to (x, 0), the reset g -> r(g) replaced by ((1 - s) g + s r(g), H sin(pi s)), H = 1
explicit_H0p25       the same with H = 0.25
explicit_H1_diffeo   the image of explicit_H1 under F(y) = Lam (y + a sin(w y_1) e_2), Lam = diag(1.5, 1, ..., 1, 1/1.5), a = 0.1, w = 3
learned              the stored learned lift (positions and stored tag-aware finite-difference directions)
learned_seed_<k>     lifts of further trained seeds, if they exist (multiseed runs)

Two sample sets per embedding:

interior   the stored correspondence: arc samples (x, 0) and n_s = 50 bridge samples at s = k / 51, k = 1..50 (960 samples rimless, 1260 compass)
closed     arcs and bridges at s = k / 51, k = 0..51 (both bridge ends), positions only; for the learned embedding the extra points are encoded with the stored checkpoint on CPU

and a corner-filled direction set (corner_filled) built from the closed set (see ``corner_fill``).

Directions: exact for the explicit embeddings (f(x) / |f(x)| on arcs, the normalized bridge derivative on bridges), pushed forward by DF for the diffeomorphism, the stored finite-difference directions for the learned lift.

Run from ``code/``: ``.venv/bin/python experiments_planned/embedding_independence/build_embeddings.py``. Writes ``outputs/embedding_independence_2026-11-18/<system>/embeddings.npz`` and ``build_report.json``; refuses to overwrite.
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
HERE = Path(__file__).resolve().parent
PLANNED = HERE.parent
CODE_ROOT = PLANNED.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(PLANNED))

import exact_suspension_lib as lib  # noqa: E402  (read-only import)
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402
from chyll_v2.cycling_signature.export import prepare_rimless_lift as exporter  # noqa: E402  (read-only import)

OUT_ROOT = PLANNED / "outputs" / "embedding_independence_2026-11-18"
STORED_DATA = CODE_ROOT / "chyll_v2" / "cycling_signature" / "data"
RUNS = CODE_ROOT / "chyll_v2" / "runs"
MULTISEED_GLOBS = [
    str(PLANNED / "outputs" / "multiseed_matched_cpu_2026-11-17" / "{system}" / "seed_*" / "lift"),
    str(PLANNED / "outputs" / "multiseed_matched_2026-11-17" / "{system}" / "seed_*" / "lift"),
]

N_S = 50
HEIGHTS = {"explicit_H1": 1.0, "explicit_H0p25": 0.25}
CORNER_MAX_CHORD = 0.1
# Diffeomorphism F(y) = Lam (y + A sin(W y_1) e_2) of R^(n+1).
DIFFEO_A = 0.1
DIFFEO_W = 3.0
DIFFEO_SCALE = 1.5

SYSTEMS = {
    "rimless": {
        "stored_dir": STORED_DATA / "rimless_wheel",
        "stored_base": "continuous_lift_chyll_v2_phaseB",
        "stored_prefix": "subsegments_chyll_v2_phaseB_diff",
        "model": RUNS / "rimless_wheel_phaseB_finetune" / "model.pt",
        "config": RUNS / "rimless_wheel_phaseB_finetune" / "config.json",
        "n_impacts": 5,
        "max_time": 50.0,
        "max_step": 0.01,
        "multiseed_system": "rimless",
    },
    "compass_phi007": {
        "stored_dir": STORED_DATA / "compass_gait_phi007",
        "stored_base": "continuous_lift_chyll_v2_compass",
        "stored_prefix": "subsegments_chyll_v2_compass_phaseA",
        "model": RUNS / "compass_gait_phi007" / "model.pt",
        "config": RUNS / "compass_gait_phi007" / "config.json",
        "phi": 0.07,
        "ic_offset": (-0.27, 0.27, -0.38, -1.09),
        "n_impacts": 10,
        "max_time": 5.0,
        "max_step": 0.01,
        "multiseed_system": "compass_phi007",
    },
}


def simulate(system_key: str):
    """Same call and arguments as the exporter defaults (and as E2)."""
    spec = SYSTEMS[system_key]
    cfg = exporter.load_config(spec["config"])
    cfg.device = "cpu"
    if system_key == "rimless":
        system = RimlessWheel()
        x0 = exporter.LIMIT_CYCLE_IC
    else:
        phi = spec["phi"]
        system = CompassGait(phi=phi)
        x0 = np.array([-phi, -phi, 0.0, 0.0]) + np.array(spec["ic_offset"])
    segments, jump_pairs = exporter.simulate_limit_cycle(
        system=system, x0=x0, n_impacts=spec["n_impacts"], max_time=spec["max_time"],
        max_step=spec["max_step"], rtol=cfg.sim_rtol, atol=cfg.sim_atol,
    )
    return system, cfg, segments, jump_pairs


def relaxed_inputs(segments, jump_pairs, s_values):
    """Encoder inputs (x, s) in the order arc 0, bridge 0, arc 1, ...: arcs (x, 0), bridges (g, s)."""
    rows, kind, piece, s_out = [], [], [], []
    for j, seg in enumerate(segments):
        rows.append(np.hstack([seg, np.zeros((len(seg), 1))]))
        kind += [lib.ARC] * len(seg)
        piece += [j] * len(seg)
        s_out += [np.nan] * len(seg)
        if j < len(jump_pairs):
            g = jump_pairs[j][0]
            rows.append(np.hstack([np.tile(g, (len(s_values), 1)), s_values[:, None]]))
            kind += [lib.BRIDGE] * len(s_values)
            piece += [j] * len(s_values)
            s_out += list(s_values)
    return np.vstack(rows), np.array(kind, dtype=np.uint8), np.array(piece), np.array(s_out)


def explicit_lift(orbit, height: float, ends: str, n_bridge: int):
    lift = lib.assemble_lift(orbit, n_bridge=n_bridge, bridge_height=height, corner_max_chord=None, bridge_ends=ends)
    keep = np.ones(len(lift["positions"]), dtype=bool)
    if orbit.meta.get("appended_terminal_arc"):
        keep[-1] = False  # the stored lift ends with the last cylinder sample
    return {k: np.asarray(lift[k])[keep] for k in ("positions", "tangents", "kind", "piece", "s_bridge", "t_phys")}


def diffeo(y: np.ndarray, u: np.ndarray | None = None):
    """F(y) = Lam (y + A sin(W y_1) e_2) and the pushforward DF(y) u, normalized."""
    m = y.shape[1]
    lam = np.ones(m)
    lam[0] = DIFFEO_SCALE
    lam[-1] = 1.0 / DIFFEO_SCALE
    z = y.copy()
    z[:, 1] = z[:, 1] + DIFFEO_A * np.sin(DIFFEO_W * y[:, 0])
    out = z * lam
    if u is None:
        return out, None
    v = u.copy()
    v[:, 1] = v[:, 1] + DIFFEO_A * DIFFEO_W * np.cos(DIFFEO_W * y[:, 0]) * u[:, 0]
    v = v * lam
    return out, v / np.linalg.norm(v, axis=1)[:, None]


def diffeo_lipschitz(y: np.ndarray) -> dict:
    """Lipschitz constants of F and F^{-1} as sup of the operator norm of the derivative.

    DF(y) = Lam (I + k e_2 e_1^T) with k = A W cos(W y_1). Over the box of the samples the shear k ranges over K = A W cos(W [min y_1, max y_1]). The supremum of ||DF|| over that box is the Lipschitz constant of F on the box (convex set). F^{-1}(z) = Lam^{-1} z - A sin(W z_1 / Lam_1) e_2 has DF^{-1} = (I - k e_2 e_1^T) Lam^{-1} with the same set K of shears; its supremum norm is an upper bound for the Lipschitz constant of F^{-1} on F(box).
    """
    m = y.shape[1]
    lam = np.ones(m)
    lam[0] = DIFFEO_SCALE
    lam[-1] = 1.0 / DIFFEO_SCALE
    grid = np.linspace(y[:, 0].min(), y[:, 0].max(), 20001)
    ks = DIFFEO_A * DIFFEO_W * np.cos(DIFFEO_W * grid)
    k_values = np.unique(np.round(np.concatenate([ks, [ks.min(), ks.max()]]), 12))
    # The norm is monotone in |k| on each sign branch, so the extremes of k suffice; evaluate a fine subset anyway.
    k_eval = np.unique(np.concatenate([np.linspace(ks.min(), ks.max(), 201), [ks.min(), ks.max()]]))
    norms_f, norms_inv, smin_f = [], [], []
    for k in k_eval:
        shear = np.eye(m)
        shear[1, 0] = k
        dfm = np.diag(lam) @ shear
        inv = np.eye(m)
        inv[1, 0] = -k
        dinv = inv @ np.diag(1.0 / lam)
        sv = np.linalg.svd(dfm, compute_uv=False)
        norms_f.append(sv.max())
        smin_f.append(sv.min())
        norms_inv.append(np.linalg.svd(dinv, compute_uv=False).max())
    del k_values
    lip_f = float(max(norms_f))
    lip_inv = float(max(norms_inv))
    return {
        "A": DIFFEO_A, "W": DIFFEO_W, "Lam_first": DIFFEO_SCALE, "Lam_last": 1.0 / DIFFEO_SCALE,
        "y1_range": [float(y[:, 0].min()), float(y[:, 0].max())],
        "shear_range": [float(ks.min()), float(ks.max())],
        "lip_F": lip_f, "lip_F_inverse": lip_inv,
        "ratio_bounds": {"Lambda_max": lip_f, "lambda_min": 1.0 / lip_inv},
        "s_bound_interval": [1.0 / lip_inv, lip_f],
        "c_bound": float(np.sqrt(lip_f * lip_inv)),
    }


def load_encoder(model_path: Path, config_path: Path):
    import torch
    from chyll_v2.chyll_v2.networks import CHyLLv2Networks

    torch.set_num_threads(1)
    cfg = exporter.load_config(config_path)
    cfg.device = "cpu"
    nets = CHyLLv2Networks(cfg)
    nets.load_state_dict(exporter.load_state_dict(model_path))
    nets.eval()
    return lambda x: exporter.model_call(nets.encoder, np.asarray(x, dtype=np.float64))


def tag_aware_fd(z: np.ndarray, kind: np.ndarray, piece: np.ndarray) -> np.ndarray:
    tags = [(int(k), int(p)) for k, p in zip(kind, piece)]
    tangents, _ = exporter.tag_aware_finite_difference_tangents(z.astype(np.float64), tags, 1e-12)
    return tangents


def corner_fill(positions, tangents, kind, piece, partner_counts=None):
    """Corner-filled direction lift of a closed-bridge sample set.

    At every boundary between consecutive pieces (arc k -> bridge k at the guard, bridge k -> arc k + 1 at the reset), with u_minus the direction of the last sample of the first piece and u_plus that of the first sample of the second piece, insert m - 1 samples at the position of the last sample of the first piece with the interior great-circle directions from u_minus to u_plus, m = max over the given lifts of corner_subdivisions(angle, 0.1). Returns the filled arrays and the per-seam m used. ``partner_counts`` forces m per seam (to keep several lifts matched).
    """
    boundaries = [i for i in range(len(kind) - 1) if (kind[i], piece[i]) != (kind[i + 1], piece[i + 1])]
    ms = []
    for b in boundaries:
        theta = lib.seam_angle(tangents[b], tangents[b + 1])
        ms.append(lib.corner_subdivisions(theta, CORNER_MAX_CHORD))
    if partner_counts is not None:
        ms = [max(a, b) for a, b in zip(ms, partner_counts)]
    pos, tan, kd, pc, seam_id = [], [], [], [], []
    start = 0
    for index, b in enumerate(boundaries):
        pos.append(positions[start:b + 1]); tan.append(tangents[start:b + 1]); kd.append(kind[start:b + 1]); pc.append(piece[start:b + 1]); seam_id.append(np.full(b + 1 - start, -1))
        m = ms[index]
        if m > 1:
            dirs = lib.slerp(tangents[b], tangents[b + 1], np.arange(1, m) / m)
            pos.append(np.repeat(positions[b][None, :], m - 1, axis=0)); tan.append(dirs)
            kd.append(np.full(m - 1, lib.CORNER, dtype=np.uint8)); pc.append(np.full(m - 1, piece[b])); seam_id.append(np.full(m - 1, index))
        start = b + 1
    pos.append(positions[start:]); tan.append(tangents[start:]); kd.append(kind[start:]); pc.append(piece[start:]); seam_id.append(np.full(len(kind) - start, -1))
    return np.vstack(pos), np.vstack(tan), np.concatenate(kd), np.concatenate(pc), np.concatenate(seam_id), ms


def multiseed_lifts(system_key: str):
    found = []
    for pattern in MULTISEED_GLOBS:
        for lift_dir in sorted(glob.glob(pattern.format(system=SYSTEMS[system_key]["multiseed_system"]))):
            lift_dir = Path(lift_dir)
            pos = sorted(p for p in lift_dir.glob("*_positions.csv") if "_vfield" not in p.name)
            if not pos:
                continue
            base = pos[0].name[: -len("_positions.csv")]
            tan = lift_dir / f"{base}_tangents.csv"
            seed_dir = lift_dir.parent
            model = seed_dir / "phase_b" / "model.pt"
            if not model.exists():
                model = seed_dir / "phase_a" / "model.pt"
            config = model.parent / "config.json"
            if tan.exists():
                found.append({"name": f"learned_{lift_dir.parents[2].name.split('_')[-2]}_{seed_dir.name}", "positions": pos[0], "tangents": tan, "model": model, "config": config})
    return found


def build_system(system_key: str) -> dict:
    spec = SYSTEMS[system_key]
    out_dir = OUT_ROOT / system_key
    if (out_dir / "embeddings.npz").exists():
        raise FileExistsError(f"{out_dir / 'embeddings.npz'} exists; refusing to overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    system, cfg, segments, jump_pairs = simulate(system_key)
    orbit = lib.orbit_from_segments(segments, jump_pairs, system.base_vector_field, closed=False)
    s_interior = np.linspace(0.0, 1.0, N_S + 2)[1:-1]
    s_closed = np.linspace(0.0, 1.0, N_S + 2)
    x_int, kind_int, piece_int, s_int = relaxed_inputs(segments, jump_pairs, s_interior)
    x_cl, kind_cl, piece_cl, s_cl = relaxed_inputs(segments, jump_pairs, s_closed)
    report = {"system": system_key, "n_impacts": spec["n_impacts"], "arcs": len(segments), "jumps": len(jump_pairs),
              "arc_samples": [len(s) for s in segments], "n_interior": int(len(x_int)), "n_closed": int(len(x_cl)),
              "reset_state_defects": [float(np.linalg.norm(rg - segments[j + 1][0])) if j + 1 < len(segments) else None for j, (_, rg) in enumerate(jump_pairs)]}

    arrays = {"interior_kind": kind_int, "interior_piece": piece_int, "interior_s": s_int,
              "closed_kind": kind_cl, "closed_piece": piece_cl, "closed_s": s_cl,
              "interior_x_relaxed": x_int, "closed_x_relaxed": x_cl}

    # Explicit embeddings.
    for name, height in HEIGHTS.items():
        lift_int = explicit_lift(orbit, height, "interior", N_S)
        lift_cl = explicit_lift(orbit, height, "closed", N_S + 2)
        # Correspondence checks: order, kind, piece, s, and the explicit formula applied to the relaxed inputs.
        for label, lift, kind, piece, s, x in (("interior", lift_int, kind_int, piece_int, s_int, x_int), ("closed", lift_cl, kind_cl, piece_cl, s_cl, x_cl)):
            assert np.array_equal(lift["kind"], kind), (name, label, "kind")
            assert np.array_equal(lift["piece"], piece), (name, label, "piece")
            bridge = kind == lib.BRIDGE
            assert np.allclose(lift["s_bridge"][bridge], s[bridge], atol=1e-15, rtol=0), (name, label, "s")
            expected = np.zeros_like(lift["positions"])
            n = x.shape[1] - 1
            expected[~bridge, :n] = x[~bridge, :n]
            g = x[bridge, :n]
            rg = np.array([jump_pairs[p][1] for p in piece[bridge]])
            sv = s[bridge][:, None]
            expected[bridge, :n] = (1 - sv) * g + sv * rg
            expected[bridge, n] = height * np.sin(np.pi * s[bridge])
            err = float(np.max(np.abs(expected - lift["positions"])))
            report[f"{name}_{label}_formula_max_abs_error"] = err
            assert err < 1e-12, (name, label, err)
            arrays[f"{label}_{name}_positions"] = lift["positions"]
            arrays[f"{label}_{name}_tangents"] = lift["tangents"]
        arrays[f"interior_{name}_t_phys"] = lift_int["t_phys"]

    # Diffeomorphic image of explicit_H1.
    for label in ("interior", "closed"):
        p, u = diffeo(arrays[f"{label}_explicit_H1_positions"], arrays[f"{label}_explicit_H1_tangents"])
        arrays[f"{label}_explicit_H1_diffeo_positions"] = p
        arrays[f"{label}_explicit_H1_diffeo_tangents"] = u
    report["diffeo"] = diffeo_lipschitz(arrays["closed_explicit_H1_positions"])

    # Learned embedding: stored lift, and the encoder for the closed set and the seam terms.
    stored_p = np.loadtxt(spec["stored_dir"] / f"{spec['stored_base']}_positions.csv")
    stored_t = np.loadtxt(spec["stored_dir"] / f"{spec['stored_base']}_tangents.csv")
    assert stored_p.shape[0] == len(x_int), "stored sample count differs"
    learned_specs = [{"name": "learned", "positions": None, "tangents": None, "model": spec["model"], "config": spec["config"]}]
    learned_specs += multiseed_lifts(system_key)
    report["learned_embeddings"] = []
    for ls in learned_specs:
        name = ls["name"]
        encoder = load_encoder(ls["model"], ls["config"])
        z_int = encoder(x_int)
        if ls["positions"] is None:
            p_int, t_int = stored_p, stored_t
        else:
            p_int = np.loadtxt(ls["positions"])
            t_int = np.loadtxt(ls["tangents"])
        entry = {"name": name, "model": str(ls["model"]),
                 "encoded_minus_lift_positions_max_abs": float(np.max(np.abs(z_int - p_int))) if z_int.shape == p_int.shape else None}
        z_cl = encoder(x_cl)
        # Use the lift's own samples where the closed set coincides with the interior set; encoder values for the bridge ends.
        p_cl = z_cl.copy()
        map_cl = np.full(len(x_cl), -1)
        j = 0
        for i in range(len(x_cl)):
            if j < len(x_int) and np.array_equal(x_cl[i], x_int[j]):
                map_cl[i] = j
                j += 1
        assert j == len(x_int), "interior samples are not a subsequence of the closed samples"
        p_cl[map_cl >= 0] = p_int[map_cl[map_cl >= 0]]
        entry["closed_samples_from_lift"] = int(np.sum(map_cl >= 0))
        entry["closed_samples_encoded"] = int(np.sum(map_cl < 0))
        # Seam terms: E(g, 1) - E(r(g), 0) and E(g, 0) - (last arc sample).
        gaps, guard_gaps = [], []
        for jj, (g, rg) in enumerate(jump_pairs):
            e_top = encoder(np.hstack([g, [1.0]])[None, :])[0]
            e_reset = encoder(np.hstack([rg, [0.0]])[None, :])[0]
            e_bottom = encoder(np.hstack([g, [0.0]])[None, :])[0]
            gaps.append(float(np.linalg.norm(e_top - e_reset)))
            guard_gaps.append(float(np.linalg.norm(e_bottom - encoder(np.hstack([segments[jj][-1], [0.0]])[None, :])[0])))
        entry["gluing_gap_E(g,1)_minus_E(r(g),0)"] = gaps
        entry["guard_gap_E(g,0)_minus_last_arc_sample"] = guard_gaps
        t_cl = tag_aware_fd(p_cl, kind_cl, piece_cl)
        arrays[f"interior_{name}_positions"] = p_int
        arrays[f"interior_{name}_tangents"] = t_int
        arrays[f"closed_{name}_positions"] = p_cl
        arrays[f"closed_{name}_tangents"] = t_cl
        report["learned_embeddings"].append(entry)

    # Corner-filled direction sets from the closed sets, with matched corner counts.
    names = [n for n in ["explicit_H1", "explicit_H0p25", "explicit_H1_diffeo"] + [e["name"] for e in report["learned_embeddings"]]]
    counts = None
    per_lift = {}
    for name in names:
        _, _, _, _, _, ms = corner_fill(arrays[f"closed_{name}_positions"], arrays[f"closed_{name}_tangents"], kind_cl, piece_cl)
        per_lift[name] = ms
        counts = ms if counts is None else [max(a, b) for a, b in zip(counts, ms)]
    report["corner_subdivisions_per_lift_max"] = {k: int(max(v)) for k, v in per_lift.items()}
    for name in names:
        pos, tan, kd, pc, seam_id, ms = corner_fill(arrays[f"closed_{name}_positions"], arrays[f"closed_{name}_tangents"], kind_cl, piece_cl, counts)
        arrays[f"corner_{name}_positions"] = pos
        arrays[f"corner_{name}_tangents"] = tan
        arrays["corner_kind"], arrays["corner_piece"], arrays["corner_seam"] = kd, pc, seam_id
        chords = np.linalg.norm(np.diff(tan, axis=0), axis=1)
        report[f"corner_{name}_max_consecutive_direction_chord"] = float(chords.max())
    report["corner_samples"] = int(len(arrays["corner_kind"]))
    report["embedding_names"] = names
    np.savez_compressed(out_dir / "embeddings.npz", **arrays)
    with open(out_dir / "build_report.json", "x") as handle:
        json.dump(report, handle, indent=1)
    return report


def main() -> int:
    for system_key in SYSTEMS:
        report = build_system(system_key)
        print(json.dumps({k: v for k, v in report.items() if k not in ("arc_samples",)}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
