#!/usr/bin/env python3
"""Independent recomputation of the headline numbers of the exact-suspension control (E2).

This script does not import ``run_exact_suspension_control_e2.py`` or ``exact_suspension_lib.py``. It rebuilds the exact-suspension lifts from the tracked simulator (``simulate_limit_cycle`` of ``prepare_rimless_lift.py``) and compares them with the lift files that the experiment wrote, and it recomputes from the Julia output files every count that the summary note quotes.

Checks, per system:

1. the lift: positions and unit directions of the raw, exact and corner-filled arms rebuilt here against the stored CSV files, and unit norms;
2. the largest d_C distance of consecutive samples, d_C((p, u), (q, w)) = max(|p - q|, C |u - w|), at C = 0.3 and on the boxsize grid, the smallest one, the number of consecutive pairs within the stored radius and within the stored r_max, and, for the rimless wheel, the d_C distance of samples one stride (192 samples) apart;
3. the one-sided seam angles and chords, and the reset-state defects of the trajectory;
4. beta_1 of the comparison space over F_2, from the quantized boxes: the clique complex of the boxes at Chebyshev distance at most one, at sb-radius 1 on the boxsize grid and at sb-radius 1, 2, 3 at boxsize 0.3;
5. rank counts from the birth summaries: rank-one counts by length at the stored radius, onset lengths, trial-by-trial agreement with the learned lift, and the grid radii above the consecutive bound;
6. byte equality of the segment-start files and of the re-run learned outputs with the stored files.
7. bridge height 0.25: the lifts exported for the beta_1 sweeps against the lifts rebuilt here, their consecutive bound and beta_1 over F_2, and the rank cells added in the review.
8. ranks over F_3 and F_101 and with the filtration threshold set to the evaluation radius, from the files written by ``cycling_rank_by_field_and_threshold.jl``, trial by trial against the F_2 births of the cell.

Run from ``code/``:

    OMP_NUM_THREADS=1 .venv/bin/python experiments_planned/check_exact_suspension_control_e2.py

The result is written to ``outputs/exact_suspension_control_2026-11-17/review/independent_checks.json``; an existing file is never overwritten (pass ``--tag`` to write another one).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))

from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel  # noqa: E402
from chyll_v2.cycling_signature.export.prepare_rimless_lift import simulate_limit_cycle  # noqa: E402

OUT = HERE / "outputs" / "exact_suspension_control_2026-11-17"
STORED = CODE / "chyll_v2" / "cycling_signature" / "data"
GRID = (0.1, 0.2, 0.3, 0.4, 0.6)

SYSTEMS = {
    "rimless": dict(
        stored_dir=STORED / "rimless_wheel",
        stored_base="continuous_lift_chyll_v2_phaseB",
        stored_prefix="subsegments_chyll_v2_phaseB_diff",
        n_impacts=5, max_time=50.0, radius=0.001, r_max=0.002, runs=100, window=(270, 300), corner_window=(330, 360), corner_window_H0p25=(340, 380), corner_radius_0p3=0.072,
    ),
    "compass_phi007": dict(
        stored_dir=STORED / "compass_gait_phi007",
        stored_base="continuous_lift_chyll_v2_compass",
        stored_prefix="subsegments_chyll_v2_compass_phaseA",
        n_impacts=10, max_time=5.0, radius=0.05, r_max=0.5, runs=200, window=(470, 600), corner_window=(600, 760), corner_window_H0p25=(600, 760), corner_radius_0p3=0.135,
    ),
}
ARMS = {
    "raw": "raw",
    "fd": "exact_suspension_finite_difference_directions",
    "exact": "exact_suspension_exact_directions",
    "corner": "exact_suspension_corner_filled",
}


# ---------------------------------------------------------------------------
# Lifts rebuilt from the simulator
# ---------------------------------------------------------------------------


def trajectory(key: str):
    if key == "rimless":
        system = RimlessWheel()
        x0 = np.array([-0.2, 0.54])
    else:
        system = CompassGait(phi=0.07)
        x0 = np.array([-0.07, -0.07, 0.0, 0.0]) + np.array([-0.27, 0.27, -0.38, -1.09])
    spec = SYSTEMS[key]
    segments, jumps = simulate_limit_cycle(system=system, x0=x0, n_impacts=spec["n_impacts"], max_time=spec["max_time"], max_step=0.01, rtol=1e-8, atol=1e-10)
    return system, segments, jumps


def unit(rows: np.ndarray) -> np.ndarray:
    rows = np.atleast_2d(np.asarray(rows, dtype=float))
    return rows / np.linalg.norm(rows, axis=1)[:, None]


def arc_lift(system, segment: np.ndarray):
    """Arc samples (x, 0) with unit direction (f(x), 0) / |f(x)|."""
    zeros = np.zeros((len(segment), 1))
    field = np.array([system.base_vector_field(x) for x in segment])
    return np.hstack([segment, zeros]), unit(np.hstack([field, zeros]))


def bridge_lift(g: np.ndarray, rg: np.ndarray, s: np.ndarray, height: float):
    """Bridge ((1 - s) g + s rg, H sin(pi s)) with the unit direction of its derivative (rg - g, H pi cos(pi s))."""
    s = np.asarray(s, dtype=float)
    positions = np.hstack([(1 - s)[:, None] * g + s[:, None] * rg, (height * np.sin(np.pi * s))[:, None]])
    derivative = np.hstack([np.tile(rg - g, (len(s), 1)), (height * np.pi * np.cos(np.pi * s))[:, None]])
    return positions, unit(derivative)


def angle(u: np.ndarray, w: np.ndarray) -> float:
    return float(2.0 * np.arctan2(np.linalg.norm(u - w), np.linalg.norm(u + w)))


def great_circle(u: np.ndarray, w: np.ndarray, max_chord: float) -> np.ndarray:
    """Interior points of the minimizing great-circle arc from u to w, split into the smallest number m of equal parts with chord 2 sin(theta / (2 m)) <= max_chord."""
    theta = angle(u, w)
    m = 1
    while 2.0 * np.sin(theta / (2.0 * m)) > max_chord:
        m += 1
    e = w - np.dot(u, w) * u
    e /= np.linalg.norm(e)
    t = np.arange(1, m) / m * theta
    return np.cos(t)[:, None] * u + np.sin(t)[:, None] * e


def rebuild(system, segments, jumps, height: float = 1.0, n_s: int = 50, corner_chord: float = 0.1) -> dict:
    """The raw, exact (interior bridge samples s = k / (n_s + 1)) and corner-filled lifts, with piece labels."""
    s_interior = np.arange(1, n_s + 1) / (n_s + 1)
    s_closed = np.arange(0, n_s + 2) / (n_s + 1)
    raw_p, raw_u, ex_p, ex_u, labels, co_p, co_u = [], [], [], [], [], [], []
    seams = []
    for j, segment in enumerate(segments):
        p, u = arc_lift(system, segment)
        raw_p.append(p), raw_u.append(u), ex_p.append(p), ex_u.append(u), co_p.append(p), co_u.append(u)
        labels += [("arc", j)] * len(p)
        if j >= len(jumps):
            continue
        g, rg = jumps[j]
        bp, bu = bridge_lift(g, rg, s_interior, height)
        ex_p.append(bp), ex_u.append(bu)
        labels += [("bridge", j)] * len(bp)
        cp, cu = bridge_lift(g, rg, s_closed, height)
        # Outgoing arc direction at the reset state: the first sample of the next arc, or f(r(g)) after the last impact.
        nxt = unit(np.concatenate([system.base_vector_field(rg), [0.0]]))[0]
        fill_in = great_circle(u[-1], cu[0], corner_chord)
        fill_out = great_circle(cu[-1], nxt, corner_chord)
        co_p += [np.tile(cp[0], (len(fill_in), 1)), cp, np.tile(cp[-1], (len(fill_out), 1))]
        co_u += [fill_in, cu, fill_out]
        seams.append({"jump": j, "arc_to_bridge_angle": angle(u[-1], cu[0]), "arc_to_bridge_chord": float(np.linalg.norm(u[-1] - cu[0])),
                      "bridge_to_arc_angle": angle(cu[-1], nxt), "bridge_to_arc_chord": float(np.linalg.norm(cu[-1] - nxt))})
    # The corner-filled lift of the experiment ends with one arc sample at the last reset state.
    g, rg = jumps[-1]
    co_p.append(np.concatenate([rg, [0.0]])[None, :])
    co_u.append(unit(np.concatenate([system.base_vector_field(rg), [0.0]])))
    exact_p = np.vstack(ex_p)
    # Forward differences inside each piece; the last sample of a piece repeats the previous difference.
    fd = np.zeros_like(exact_p)
    start = 0
    for _, group in itertools.groupby(labels):
        n = len(list(group))
        d = np.diff(exact_p[start:start + n], axis=0)
        fd[start:start + n - 1] = d
        fd[start + n - 1] = d[-1]
        start += n
    return {
        "raw": (np.vstack(raw_p), np.vstack(raw_u)),
        "exact": (exact_p, np.vstack(ex_u)),
        "fd": (exact_p, unit(fd)),
        "corner": (np.vstack(co_p), np.vstack(co_u)),
        "labels": labels,
        "seams": seams,
    }


def consecutive_distances(p: np.ndarray, u: np.ndarray, C: float, lag: int = 1) -> np.ndarray:
    """d_C distance of samples i and i + lag."""
    dp = np.linalg.norm(p[lag:] - p[:-lag], axis=1)
    du = np.linalg.norm(u[lag:] - u[:-lag], axis=1)
    return np.maximum(dp, C * du)


def consecutive_bound(p: np.ndarray, u: np.ndarray, C: float) -> float:
    return float(np.max(consecutive_distances(p, u, C)))


def stored_scale_pairs(p: np.ndarray, u: np.ndarray, radius: float, r_max: float) -> dict:
    """Consecutive pairs at C = 0.3 against the stored radius and the stored r_max."""
    d = consecutive_distances(p, u, 0.3)
    return {"pairs": len(d), "smallest_consecutive_distance": float(d.min()), "pairs_within_stored_radius": int(np.sum(d <= radius)), "pairs_within_stored_r_max": int(np.sum(d <= r_max))}


# ---------------------------------------------------------------------------
# beta_1 of the comparison space over F_2
# ---------------------------------------------------------------------------


def boxes(p: np.ndarray, u: np.ndarray, boxsize: float, sb_radius: int) -> np.ndarray:
    """Quantization of the package: round(p / boxsize) and round(sb_radius u / |u|_inf)."""
    q = np.rint(p / boxsize).astype(int)
    v = np.rint(sb_radius * u / np.max(np.abs(u), axis=1)[:, None]).astype(int)
    return np.unique(np.hstack([q, v]), axis=0)


def betti1_f2(vertices: np.ndarray) -> dict:
    """beta_1 over F_2 of the clique complex (2-skeleton) of the graph joining vertices at Chebyshev distance at most one."""
    n = len(vertices)
    adjacent = np.max(np.abs(vertices[:, None, :] - vertices[None, :, :]), axis=2) <= 1
    np.fill_diagonal(adjacent, False)
    edge_index = {}
    for i in range(n):
        for j in np.nonzero(adjacent[i, i + 1:])[0] + i + 1:
            edge_index[(i, int(j))] = len(edge_index)
    # Connected components by union-find.
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in edge_index:
        parent[find(i)] = find(j)
    components = len({find(i) for i in range(n)})
    # Rank of the boundary of the triangles over F_2 by elimination on bit masks.
    pivots: dict = {}
    triangles = 0
    for (i, j) in edge_index:
        common = np.nonzero(adjacent[i] & adjacent[j])[0]
        for k in common[common > j]:
            triangles += 1
            column = (1 << edge_index[(i, j)]) | (1 << edge_index[(i, int(k))]) | (1 << edge_index[(j, int(k))])
            while column:
                low = column & -column
                if low not in pivots:
                    pivots[low] = column
                    break
                column ^= pivots[low]
    edges = len(edge_index)
    return {"vertices": n, "edges": edges, "triangles": triangles, "components": components, "beta1_F2": edges - (n - components) - len(pivots)}


# ---------------------------------------------------------------------------
# Julia outputs
# ---------------------------------------------------------------------------


def births(path: Path) -> dict:
    """{segment length: list over runs of the sorted births}."""
    out: dict = {}
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for length, _, _, text in reader:
            out.setdefault(int(length), []).append(sorted(float(v) for v in text.split(";") if v))
    return out


def rank_one_counts(table: dict, radius: float) -> dict:
    return {length: sum(1 for b in runs if sum(1 for v in b if v <= radius) == 1) for length, runs in table.items()}


def onset(counts: dict, runs: int):
    """(first length with at least 95 percent rank one, first length from which every longer length has at least 95 percent)."""
    lengths = sorted(counts)
    good = [20 * counts[length] >= 19 * runs for length in lengths]
    first = next((length for length, ok in zip(lengths, good) if ok), None)
    sustained = None
    for length, ok in zip(reversed(lengths), reversed(good)):
        if not ok:
            break
        sustained = length
    return first, sustained


def field_runs(path: Path, radius: float) -> dict:
    """{(p, threshold): {segment length: list over runs of the rank at the radius}} from a file written by cycling_rank_by_field_and_threshold.jl."""
    out: dict = {}
    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        next(reader)
        for p, threshold, length, _, _, _, text in reader:
            rank = sum(1 for v in text.split(";") if v and float(v) <= radius)
            out.setdefault((int(p), float(threshold)), {}).setdefault(int(length), []).append(rank)
    return out


def field_report(path: Path, radius: float, runs: int, window, reference: dict) -> dict:
    """Rank-one counts by field, and trial-by-trial agreement with the F_2 births of the cell (``reference``)."""
    report = {}
    for (p, threshold), table in field_runs(path, radius).items():
        counts = {length: sum(1 for rank in ranks if rank == 1) for length, ranks in table.items()}
        in_window = [counts[l] for l in counts if window[0] <= l <= window[1]]
        both = neither = only_p = only_2 = 0
        for length, ranks in table.items():
            for rank, here in zip(ranks, reference[length]):
                a = rank == 1
                b = sum(1 for v in here if v <= radius) == 1
                both += a and b
                neither += (not a) and (not b)
                only_p += a and (not b)
                only_2 += (not a) and b
        entry = {"lengths": len(counts), "largest_rank": max(max(ranks) for ranks in table.values()), "onset95": onset(counts, runs),
                 "trials_rank1_vs_F2": {"both": both, "neither": neither, "only_this_field": only_p, "only_F2": only_2},
                 "rank1_counts_by_length": {str(l): counts[l] for l in sorted(counts)}}
        if in_window:
            entry["rank1_counts_window"] = [min(in_window), max(in_window)]
        report[f"F_{p} threshold {threshold:g}"] = entry
    return report


def metadata(path: Path) -> dict:
    return dict(line.split("=", 1) for line in path.read_text().replace("\r", "").splitlines() if "=" in line)


def same_bytes(a: Path, b: Path) -> bool:
    return a.read_bytes().replace(b"\r", b"") == b.read_bytes().replace(b"\r", b"")


def cell_report(cell: Path, prefix: str, spec: dict, window, stored_births: dict | None, stored_starts: Path) -> dict:
    meta_path = cell / f"{prefix}_metadata.txt"
    if not meta_path.exists():
        return {"finished": False}
    meta = metadata(meta_path)
    table = births(cell / f"{prefix}_birth_summary.csv")
    runs, radius = spec["runs"], spec["radius"]
    r_max, n_radii = float(meta["r_max"]), int(meta["r_subdivisions"])
    out = {"finished": True, "beta1_Y": int(meta["beta1_Y"]), "samples": int(meta["samples"]), "r_max": r_max,
           "largest_rank": max(len(b) for runs_ in table.values() for b in runs_),
           "starts_equal_stored": same_bytes(cell / f"{prefix}_segment_starts.csv", stored_starts)}
    in_window = [length for length in table if window[0] <= length <= window[1]]
    if radius <= r_max:
        counts = rank_one_counts(table, radius)
        out["rank1_counts_window_at_stored_radius"] = [min(counts[l] for l in in_window), max(counts[l] for l in in_window)]
        out["onset95_at_stored_radius"] = onset(counts, runs)
        out["rank1_counts_by_length_at_stored_radius"] = {str(l): counts[l] for l in sorted(counts)}
        if stored_births is not None and out["starts_equal_stored"]:
            both = neither = only_stored = only_here = 0
            for length, runs_ in table.items():
                for here, there in zip(runs_, stored_births[length]):
                    a = sum(1 for v in here if v <= radius) == 1
                    b = sum(1 for v in there if v <= radius) == 1
                    both += a and b
                    neither += (not a) and (not b)
                    only_stored += (not a) and b
                    only_here += a and (not b)
            out["trial_by_trial_vs_stored_learned"] = {"both": both, "neither": neither, "only_stored_learned": only_stored, "only_this_arm": only_here}
    first = sorted(b[0] for length in in_window for b in table[length] if b)
    if first:
        out["first_birth_window_min_median_max"] = [first[0], float(np.median(first)), first[-1]]
    return {**out, "_births": table, "_grid": np.linspace(0.0, r_max, n_radii)}


def radii_above(report: dict, h: float, runs: int, window) -> dict:
    """Grid radii above h, and those at which every run at every length of the window has rank one."""
    table, grid = report["_births"], report["_grid"]
    above = [float(r) for r in grid if r > h]
    full = []
    for r in above:
        counts = rank_one_counts(table, r)
        if all(counts[l] == runs for l in counts if window[0] <= l <= window[1]):
            full.append(r)
    out = {"grid_radii_above_h": len(above), "with_rank_one_in_all_runs": len(full)}
    if above:
        out["first_radius_above_h"] = above[0]
        out["onset95_at_first_radius_above_h"] = onset(rank_one_counts(table, above[0]), runs)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tag", default="independent_checks")
    args = parser.parse_args()
    result: dict = {}
    for key, spec in SYSTEMS.items():
        system, segments, jumps = trajectory(key)
        lifts = rebuild(system, segments, jumps)
        low = rebuild(system, segments, jumps, height=0.25)
        entry: dict = {"arc_samples": [len(s) for s in segments], "samples_exact": len(lifts["exact"][0])}
        entry["reset_state_defects"] = [float(np.linalg.norm(rg - segments[j][0])) for j, (_, rg) in enumerate(jumps)]
        entry["seams_H1"] = {name: [min(s[name] for s in lifts["seams"]), float(np.mean([s[name] for s in lifts["seams"]])), max(s[name] for s in lifts["seams"])] for name in ("arc_to_bridge_angle", "arc_to_bridge_chord", "bridge_to_arc_angle", "bridge_to_arc_chord")}
        entry["seams_H0p25"] = {name: [min(s[name] for s in low["seams"]), float(np.mean([s[name] for s in low["seams"]])), max(s[name] for s in low["seams"])] for name in ("arc_to_bridge_angle", "bridge_to_arc_angle")}

        # 1 and 2: lifts against the files of the experiment, consecutive bounds, comparison-space beta_1.
        entry["lifts"] = {}
        for short, arm in ARMS.items():
            cell = OUT / key / arm / "stored_parameters"
            base = f"{key}_{arm}"
            p_file = np.loadtxt(cell / f"{base}_positions.csv")
            u_file = np.loadtxt(cell / f"{base}_tangents.csv")
            p, u = lifts[short]
            record = {"samples_file": len(p_file), "samples_rebuilt": len(p)}
            if p.shape == p_file.shape:
                record["positions_max_abs_difference"] = float(np.max(np.abs(p - p_file)))
                record["directions_max_abs_difference"] = float(np.max(np.abs(u - u_file)))
            record["direction_norm_range_file"] = [float(np.linalg.norm(u_file, axis=1).min()), float(np.linalg.norm(u_file, axis=1).max())]
            record["h_by_C"] = {repr(C): consecutive_bound(p_file, u_file, C) for C in GRID}
            record["h_sum_metric_C0p3"] = float(np.max(np.linalg.norm(np.diff(p_file, axis=0), axis=1) + 0.3 * np.linalg.norm(np.diff(u_file, axis=0), axis=1)))
            record["beta1_F2_by_boxsize_sb1"] = {repr(b): betti1_f2(boxes(p_file, u_file, b, 1)) for b in (0.2, 0.3, 0.4, 0.6)}
            record["beta1_F2_boxsize_0p3_by_sb_radius"] = {str(sb): betti1_f2(boxes(p_file, u_file, 0.3, sb))["beta1_F2"] for sb in (1, 2, 3)}
            record["consecutive_pairs_at_stored_scales"] = stored_scale_pairs(p_file, u_file, spec["radius"], spec["r_max"])
            if key == "rimless" and short == "exact":
                lag = consecutive_distances(p_file, u_file, 0.3, lag=192)
                record["distance_one_stride_apart_C0p3_min_median_max"] = [float(lag.min()), float(np.median(lag)), float(lag.max())]
            entry["lifts"][short] = record
        stored_p = np.loadtxt(spec["stored_dir"] / f"{spec['stored_base']}_positions.csv")
        stored_u = np.loadtxt(spec["stored_dir"] / f"{spec['stored_base']}_tangents.csv")
        entry["lifts"]["learned_stored"] = {"samples_file": len(stored_p), "h_by_C": {"0.3": consecutive_bound(stored_p, stored_u, 0.3)},
                                            "beta1_F2_by_boxsize_sb1": {"0.3": betti1_f2(boxes(stored_p, stored_u, 0.3, 1))},
                                            "beta1_F2_boxsize_0p3_by_sb_radius": {str(sb): betti1_f2(boxes(stored_p, stored_u, 0.3, sb))["beta1_F2"] for sb in (1, 2, 3)},
                                            "consecutive_pairs_at_stored_scales": stored_scale_pairs(stored_p, stored_u, spec["radius"], spec["r_max"])}

        # Bridge height 0.25: lifts rebuilt here against the files exported for the beta_1 sweeps.
        entry["lifts_H0p25"] = {}
        for short, arm in (("exact", "exact_suspension_exact_directions_H0p25"), ("corner", "exact_suspension_corner_filled_H0p25")):
            folder = OUT / key / "comparison_space_betti1_sweep" / arm
            p_file = np.loadtxt(folder / f"{key}_{arm}_positions.csv")
            u_file = np.loadtxt(folder / f"{key}_{arm}_tangents.csv")
            p, u = low[short]
            record = {"samples_file": len(p_file), "samples_rebuilt": len(p)}
            if p.shape == p_file.shape:
                record["positions_max_abs_difference"] = float(np.max(np.abs(p - p_file)))
                record["directions_max_abs_difference"] = float(np.max(np.abs(u - u_file)))
            record["h_C0p3"] = consecutive_bound(p_file, u_file, 0.3)
            record["beta1_F2_boxsize_0p3_by_sb_radius"] = {str(sb): betti1_f2(boxes(p_file, u_file, 0.3, sb))["beta1_F2"] for sb in (1, 2, 3)}
            entry["lifts_H0p25"][short] = record

        # 5 and 6: counts from the Julia outputs.
        stored_starts = spec["stored_dir"] / f"{spec['stored_prefix']}_segment_starts.csv"
        stored_births = births(spec["stored_dir"] / f"{spec['stored_prefix']}_birth_summary.csv")
        stored_counts = rank_one_counts(stored_births, spec["radius"])
        entry["stored_learned"] = {"rank1_counts_window": [min(stored_counts[l] for l in stored_counts if spec["window"][0] <= l <= spec["window"][1]), max(stored_counts[l] for l in stored_counts if spec["window"][0] <= l <= spec["window"][1])], "onset95": onset(stored_counts, spec["runs"])}
        entry["cells"] = {}
        for short, arm in ARMS.items():
            for cell_name in ["stored_parameters"] + [f"boxsize_{repr(b).replace('.', 'p')}" for b in GRID]:
                cell = OUT / key / arm / cell_name
                window = spec["corner_window"] if (short == "corner" and cell_name != "stored_parameters") else spec["window"]
                report = cell_report(cell, f"subsegments_{key}_{arm}", spec, window, stored_births, stored_starts)
                if report["finished"]:
                    C = 0.3 if cell_name == "stored_parameters" else float(cell_name.split("_")[1].replace("p", "."))
                    h = entry["lifts"][short]["h_by_C"][repr(C)]
                    report["h"] = h
                    report.update(radii_above(report, h, spec["runs"], window))
                    report.pop("_births"), report.pop("_grid")
                    if cell_name != "stored_parameters":
                        report.pop("rank1_counts_by_length_at_stored_radius", None)
                entry["cells"][f"{short}/{cell_name}"] = report
        for arm in ("learned_stored_lift", "learned_reexported_lift"):
            cell = OUT / key / arm / "stored_parameters"
            report = cell_report(cell, spec["stored_prefix"], spec, spec["window"], stored_births, stored_starts)
            if report["finished"]:
                p_file = np.loadtxt(cell / f"{spec['stored_base']}_positions.csv")
                u_file = np.loadtxt(cell / f"{spec['stored_base']}_tangents.csv")
                report["h"] = consecutive_bound(p_file, u_file, 0.3)
                report.update(radii_above(report, report["h"], spec["runs"], spec["window"]))
                report.pop("_births"), report.pop("_grid")
                report["files_equal_stored"] = {suffix: same_bytes(cell / f"{spec['stored_prefix']}_{suffix}.csv", spec["stored_dir"] / f"{spec['stored_prefix']}_{suffix}.csv") for suffix in ("rank_heatmap_rank0", "rank_heatmap_rank1", "rank_at_radius", "rank1_spaces_at_radius", "segment_starts", "birth_summary")}
            entry["cells"][f"{arm}/stored_parameters"] = report
        # Rank cells at bridge height 0.25, added in the review (review/run_bridge_height_0p25_cells.sh).
        for short, arm, cell_name, window in (("exact", "exact_suspension_exact_directions_H0p25", "stored_parameters", spec["window"]), ("corner", "exact_suspension_corner_filled_H0p25", "boxsize_0p3", spec["corner_window_H0p25"])):
            report = cell_report(OUT / key / arm / cell_name, f"subsegments_{key}_{arm}", spec, window, stored_births, stored_starts)
            if report["finished"]:
                report["h"] = entry["lifts_H0p25"][short]["h_C0p3"]
                report.update(radii_above(report, report["h"], spec["runs"], window))
                report.pop("_births"), report.pop("_grid")
            entry["cells"][f"{arm}/{cell_name}"] = report
        # Other coefficient fields and thresholds (review/run_field_threshold_checks.sh and review/run_review_batch.sh).
        entry["fields"] = {}
        for arm, cell_name, prefix, radius, window in (
            ("exact_suspension_exact_directions", "stored_parameters", f"subsegments_{key}_exact_suspension_exact_directions", spec["radius"], spec["window"]),
            ("learned_stored_lift", "stored_parameters", spec["stored_prefix"], spec["radius"], spec["window"]),
            ("exact_suspension_corner_filled", "boxsize_0p3", f"subsegments_{key}_exact_suspension_corner_filled", spec["corner_radius_0p3"], spec["corner_window"]),
        ):
            reference = births(OUT / key / arm / cell_name / f"{prefix}_birth_summary.csv")
            for kind in ("field_threshold", "field_all_lengths"):
                path = OUT / "review" / f"{kind}__{key}__{arm}__{cell_name}.csv"
                if path.exists():
                    entry["fields"][f"{kind}/{arm}/{cell_name}"] = {"eval_radius": radius, **field_report(path, radius, spec["runs"], window, reference)}
        result[key] = entry

    review = OUT / "review"
    review.mkdir(exist_ok=True)
    with open(review / f"{args.tag}.json", "x") as handle:
        json.dump(result, handle, indent=1)
        handle.write("\n")
    print(f"wrote {review / (args.tag + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
