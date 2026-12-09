"""Independent checks of the curve hypothesis audit tools (review of T1, T2, T3).

This file does not import edge_classes.py or the Julia helpers; it recomputes what it checks.

Subcommands
-----------
consecutive     Recomputes the consecutive distances d_C, the edge classes (from a tags file) and the
                violation counts, and compares them with a T1 output folder and an edge-class file.
synthetic       Writes synthetic circle lifts (one circle traversed twice, with and without an
                angular gap closed only by a long consecutive edge) with tags, edge classes, segment
                starts and the expected births, for a T3 run and for independent_checks.jl.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_lift(positions, tangents, stride):
    X = np.loadtxt(positions, ndmin=2)
    T = np.loadtxt(tangents, ndmin=2)
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    return X[::stride], T[::stride]


def d_c(X, T, C, i, j):
    return max(np.linalg.norm(X[i] - X[j]), C * np.linalg.norm(T[i] - T[j]))


def tags_runs(path):
    kinds, ids = [], []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            kinds.append(row["piece_kind"].strip())
            ids.append(int(row["piece_id"]))
    return kinds, ids


def my_classes(kinds, ids, stride):
    """Class of the strided consecutive pair (k, k+1), k 1-based, from the original samples."""
    idx = list(range(0, len(kinds), stride))
    out = []
    for k in range(len(idx) - 1):
        a, b = idx[k], idx[k + 1]
        pieces = {(kinds[t], ids[t]) for t in range(a, b + 1)}
        if "corner_fill" in (kinds[a], kinds[b]):
            out.append(("corner_fill", ""))
        elif len(pieces) == 1:
            out.append(("flow" if kinds[a] == "arc" else "cylinder", ""))
        elif kinds[a] == "arc" and kinds[b] == "cylinder":
            out.append(("seam", "seam_arc_to_cyl"))
        elif kinds[a] == "cylinder" and kinds[b] == "arc":
            out.append(("seam", "seam_cyl_to_arc"))
        elif kinds[a] == "arc" and kinds[b] == "arc":
            out.append(("jump", ""))
        else:
            out.append(("other", ""))
    return out


def cmd_consecutive(a):
    X, T = load_lift(a.positions, a.tangents, a.stride)
    n = len(X)
    dc = np.array([d_c(X, T, a.C, k, k + 1) for k in range(n - 1)])
    rep = {"n_samples_after_stride": n, "n_edges": n - 1, "stride": a.stride, "C": a.C}
    t1 = Path(a.t1_dir)
    # per-edge distances
    rows = list(csv.DictReader(open(t1 / "consecutive_distances.csv")))
    t1_dc = np.array([float(r["d_C"]) for r in rows])
    rep["T1_rows"] = len(rows)
    rep["max_abs_diff_d_C_vs_T1"] = float(np.max(np.abs(t1_dc - dc))) if len(rows) == n - 1 else "row count differs"
    rep["max_consecutive_d_C"] = float(dc.max())
    # classes
    cls = None
    if a.tags:
        kinds, ids = tags_runs(a.tags)
        mine = my_classes(kinds, ids, a.stride)
        cls = [c for c, _ in mine]
        t1_cls = [(r["class"], r["subclass"]) for r in rows]
        rep["classes_equal_T1"] = mine == t1_cls
        rep["n_class_mismatch_vs_T1"] = int(sum(x != y for x, y in zip(mine, t1_cls)))
        if a.edges:
            ef = [(r["class"], r["subclass"]) for r in csv.DictReader(open(a.edges))]
            rep["classes_equal_edges_file"] = mine == ef
        counts = {}
        for c in cls:
            counts[c] = counts.get(c, 0) + 1
        rep["class_counts"] = counts
        rep["max_d_C_by_class"] = {c: float(dc[[k for k in range(n - 1) if cls[k] == c]].max()) for c in counts}
    # violations
    vrows = list(csv.DictReader(open(t1 / "violations_by_radius.csv")))
    n_bad = 0
    n_bad_flag = 0
    n_bad_class = 0
    for r in vrows:
        rad = float(r["radius"])
        mine = int(np.sum(dc >= rad))
        if mine != int(r["package_violations"]):
            n_bad += 1
        if (rad <= dc.max()) != (r["below_bound"] == "true"):
            n_bad_flag += 1
        if cls is not None:
            for c in set(cls):
                key = "violations_" + c
                if key in r and int(r[key]) != int(sum(1 for k in range(n - 1) if cls[k] == c and dc[k] >= rad)):
                    n_bad_class += 1
    rep["violations_rows_checked"] = len(vrows)
    rep["violations_rows_differing"] = n_bad
    rep["below_bound_flags_differing"] = n_bad_flag
    rep["per_class_violation_cells_differing"] = n_bad_class
    # affected segments
    if a.starts and (t1 / "segments_affected.csv").exists():
        starts = {}
        for r in csv.DictReader(open(a.starts)):
            starts.setdefault(int(r["segment_length"]), []).append(int(r["start_index"]))
        n_bad_seg = 0
        srows = list(csv.DictReader(open(t1 / "segments_affected.csv")))
        for r in srows:
            rad = float(r["radius"]); L = int(r["segment_length"])
            na = 0
            for s in starts[L]:
                # segment s..s+L-1 (1-based) uses the pairs (k, k+1) for k = s..s+L-2
                if np.any(dc[s - 1:s + L - 2] >= rad):
                    na += 1
            if na != int(r["n_affected"]):
                n_bad_seg += 1
        rep["segments_affected_rows_checked"] = len(srows)
        rep["segments_affected_rows_differing"] = n_bad_seg
    out = json.dumps(rep, indent=2)
    print(out)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(out + "\n")
    return 0


def circle_lift(n_per_turn, turns, radius, offset, gap):
    """Circle of the given radius traversed `turns` times, turn t at radius radius + t * offset, sampled at
    the angles 2 pi k / n_per_turn; with gap > 0 the samples with angle in (pi - gap/2, pi + gap/2) are
    removed in every turn. Tangents are the unit tangents of the circle."""
    th = 2 * np.pi * np.arange(n_per_turn) / n_per_turn
    keep = np.abs(th - np.pi) >= gap / 2 if gap > 0 else np.ones_like(th, dtype=bool)
    P, U, kinds, ids = [], [], [], []
    piece = 0
    for t in range(turns):
        R = radius + t * offset
        for k in np.nonzero(keep)[0]:
            if gap > 0 and k > 0 and not keep[k - 1]:
                piece += 1  # a new arc starts after the gap
            P.append([R * np.cos(th[k]), R * np.sin(th[k])])
            U.append([-np.sin(th[k]), np.cos(th[k])])
            kinds.append("arc")
            ids.append(piece)
    return np.array(P), np.array(U), kinds, ids


def two_circles_lift(n_per_turn, offset):
    """Circle A (center (0, 0)) twice, the segment from (1, 0) to (3, 0), circle B (center (4, 0)) twice, the
    same segment back, circle A twice. Unit radius, second turn of each visit at radius 1 + offset. The
    tangent jumps at the four corners where a circle meets the segment; those consecutive pairs are tagged
    as seams (cylinder pieces of length one between arcs), so that mode split differs from mode curve.
    Used to test ranks above one."""
    th = 2 * np.pi * np.arange(n_per_turn) / n_per_turn
    P, U, kinds, ids = [], [], [], []
    piece = [0]

    def add(points, tangents, kind):
        for p, u in zip(points, tangents):
            P.append(p); U.append(u); kinds.append(kind); ids.append(piece[0])
        piece[0] += 1

    def circle(cx, phase, sign):
        pts, tan = [], []
        for t in range(2):
            R = 1.0 + t * offset
            for k in range(n_per_turn):
                ang = phase + sign * th[k]
                pts.append([cx + R * np.cos(ang), R * np.sin(ang)])
                tan.append([-sign * np.sin(ang), sign * np.cos(ang)])
        return pts, tan

    seg = np.linspace(1.0, 3.0, 201)[1:-1]
    add(*circle(0.0, 0.0, 1), "arc")
    add([[seg[0], 0.0]], [[1.0, 0.0]], "cylinder")
    add([[x, 0.0] for x in seg[1:]], [[1.0, 0.0]] * (len(seg) - 1), "arc")
    add(*circle(4.0, np.pi, 1), "arc")
    add([[seg[-1], 0.0]], [[-1.0, 0.0]], "cylinder")
    add([[x, 0.0] for x in seg[::-1][1:]], [[-1.0, 0.0]] * (len(seg) - 1), "arc")
    add(*circle(0.0, 0.0, 1), "arc")
    return np.array(P), np.array(U), kinds, ids


def cmd_synthetic(a):
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    P, U, kinds, ids = two_circles_lift(a.n_per_turn, a.offset)
    np.savetxt(out / "two_circles_positions.csv", P, delimiter=" ")
    np.savetxt(out / "two_circles_tangents.csv", U, delimiter=" ")
    cls2 = my_classes(kinds, ids, 1)
    with open(out / "two_circles_edges.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["edge_index", "i", "j", "class", "subclass"])
        for k, (cl, sub) in enumerate(cls2, start=1):
            w.writerow([k, k, k + 1, cl, sub])
    rng = np.random.default_rng(5)
    with open(out / "two_circles_starts.csv", "w") as fh:
        fh.write("segment_length,run_index,start_index\n")
        for L in (1500, 3000, len(P)):
            for r, s in enumerate(rng.integers(1, len(P) - L + 2, size=4 if L < len(P) else 1), start=1):
                fh.write(f"{L},{r},{s}\n")
    cases = {
        "circle": dict(gap=0.0),
        "circle_gap": dict(gap=a.gap),
    }
    summary = {}
    for name, c in cases.items():
        P, U, kinds, ids = circle_lift(a.n_per_turn, a.turns, a.radius, a.offset, c["gap"])
        np.savetxt(out / f"{name}_positions.csv", P, delimiter=" ")
        np.savetxt(out / f"{name}_tangents.csv", U, delimiter=" ")
        with open(out / f"{name}_tags.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["sample_index", "piece_kind", "piece_id"])
            for k, (kd, pid) in enumerate(zip(kinds, ids), start=1):
                w.writerow([k, kd, pid])
        cls = my_classes(kinds, ids, 1)
        with open(out / f"{name}_edges.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["edge_index", "i", "j", "class", "subclass"])
            for k, (cl, sub) in enumerate(cls, start=1):
                w.writerow([k, k, k + 1, cl, sub])
        N = len(P)
        with open(out / f"{name}_starts.csv", "w") as fh:
            fh.write("segment_length,run_index,start_index\n")
            fh.write(f"{N},1,1\n")
        dc = np.array([d_c(P, U, a.C, k, k + 1) for k in range(N - 1)])
        jumps = [k for k, (cl, _) in enumerate(cls) if cl == "jump"]
        # bottleneck across the gap: smallest d_C between a sample on one side of the gap and one on the other
        th = np.arctan2(P[:, 1], P[:, 0]) % (2 * np.pi)
        left = np.nonzero(th < np.pi)[0]; right = np.nonzero(th > np.pi)[0]
        cross = None
        if c["gap"] > 0:
            nearL = left[th[left] > np.pi - c["gap"] / 2 - 0.05]
            nearR = right[th[right] < np.pi + c["gap"] / 2 + 0.05]
            cross = min(d_c(P, U, a.C, i, j) for i in nearL for j in nearR)
        summary[name] = {
            "n_samples": N, "gap_rad": c["gap"], "C": a.C, "boxsize": a.boxsize,
            "consecutive_flow_max": float(dc[[k for k in range(N - 1) if k not in jumps]].max()),
            "jump_edges_1based": [k + 1 for k in jumps],
            "jump_edge_d_C": [float(dc[k]) for k in jumps],
            "smallest_cross_gap_d_C": cross,
            "turn_offset": a.offset,
            "expected": ("curve: rank 1 from about the turn offset; split and cloud: rank 1 from about the "
                         "consecutive flow step (circle) or the cross-gap distance (circle_gap)"),
        }
    (out / "synthetic_cases.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("consecutive")
    p.add_argument("--positions", required=True)
    p.add_argument("--tangents", required=True)
    p.add_argument("--C", type=float, required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--t1-dir", required=True)
    p.add_argument("--tags", default=None)
    p.add_argument("--edges", default=None)
    p.add_argument("--starts", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_consecutive)
    p = sub.add_parser("synthetic")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--n-per-turn", type=int, default=628)
    p.add_argument("--turns", type=int, default=2)
    p.add_argument("--radius", type=float, default=1.0)
    p.add_argument("--offset", type=float, default=0.004)
    p.add_argument("--gap", type=float, default=0.2)
    p.add_argument("--C", type=float, default=0.3)
    p.add_argument("--boxsize", type=float, default=0.3)
    p.set_defaults(func=cmd_synthetic)
    a = ap.parse_args()
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
