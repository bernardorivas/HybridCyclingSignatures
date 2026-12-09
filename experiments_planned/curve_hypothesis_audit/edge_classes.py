"""Edge classes of a lift and reset detection (curve hypothesis audit, tool T2).

Subcommands
-----------
chyll-tags      Per-sample ground-truth tags for a lift written by the chyll_v2 exporters
                (prepare_rimless_lift.py, prepare_compass_lift.py). Reruns the deterministic
                simulation of the exporter, rebuilds the arc and bridge tags exactly as
                encode_lift does, and (unless --skip-encode) re-encodes with the model and
                reports the largest deviation from the stored lift, which validates the tags.
npz-tags        Per-sample tags from an .npz with a kind array and a piece array (for example
                the exact-suspension files: kind 0 = arc, 1 = bridge, 2 = corner fill).
classify        Edge classes of the consecutive pairs after a stride, from a tags file.
detect          Reset detection without ground truth: the fixed threshold rule (with its
                validity check) and the largest-gap rule (documented failure), compared with
                ground truth when an edge-class file is given.
synthetic-test  Synthetic tests of the two detection rules (resets of sizes 1 and 3, noise).

File formats
------------
tags CSV:        sample_index,piece_kind,piece_id    (sample_index 1-based, original sampling;
                 piece_kind in arc, cylinder, corner_fill)
edge-class CSV:  edge_index,i,j,class,subclass       (i, j 1-based indices after the stride,
                 j = i + 1, edge_index = i; class in flow, cylinder, seam, jump, corner_fill,
                 other; subclass refines seam into seam_arc_to_cyl and seam_cyl_to_arc)

The metric is the one of the signature drivers: d_C((p, u), (q, w)) = max(|p - q|, C |u - w|)
with the tangents normalized to unit Euclidean norm, after the stride.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]

KIND_ALIASES = {
    "arc": "arc", "flow": "arc", "0": "arc",
    "bridge": "cylinder", "cylinder": "cylinder", "1": "cylinder",
    "corner": "corner_fill", "corner_fill": "corner_fill", "2": "corner_fill",
}


# ----------------------------------------------------------------------------
# tags
# ----------------------------------------------------------------------------

def write_tags(path: Path, kinds, ids) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["sample_index", "piece_kind", "piece_id"])
        for k, (kind, pid) in enumerate(zip(kinds, ids), start=1):
            w.writerow([k, kind, int(pid)])


def read_tags(path: Path):
    kinds, ids = [], []
    with open(path) as fh:
        r = csv.DictReader(fh)
        for row in r:
            kinds.append(KIND_ALIASES[row["piece_kind"].strip()])
            ids.append(int(row["piece_id"]))
    return kinds, np.array(ids, dtype=np.int64)


def cmd_chyll_tags(args) -> int:
    sys.path.insert(0, str(CODE_ROOT))
    from chyll_v2.cycling_signature.export import prepare_rimless_lift as pr  # noqa: E402

    cfg = pr.load_config(args.config)
    cfg.device = "cpu"
    if args.system == "rimless":
        from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel
        system = RimlessWheel()
        x0 = pr.LIMIT_CYCLE_IC
    else:
        from chyll_v2.chyll_v2.systems.compass_gait import CompassGait
        system = CompassGait(phi=args.phi)
        offset = np.array([float(v) for v in args.ic_offset.split(",")], dtype=np.float64)
        x0 = np.array([-args.phi, -args.phi, 0.0, 0.0], dtype=np.float64) + offset
    segments, jump_pairs = pr.simulate_limit_cycle(
        system=system, x0=x0, n_impacts=args.n_impacts, max_time=args.max_time,
        max_step=args.max_step, rtol=cfg.sim_rtol, atol=cfg.sim_atol,
    )
    kinds, ids = [], []
    for j, seg in enumerate(segments):
        kinds += ["arc"] * len(seg)
        ids += [j] * len(seg)
        if j < len(jump_pairs):
            kinds += ["cylinder"] * args.n_s
            ids += [j] * args.n_s
    report = {
        "system": args.system,
        "n_arcs": len(segments),
        "n_jumps": len(jump_pairs),
        "arc_lengths": [int(len(s)) for s in segments],
        "n_s": args.n_s,
        "n_samples_tags": len(kinds),
    }
    if args.stored_lift is not None:
        z_stored = np.load(args.stored_lift)
        report["n_samples_stored"] = int(z_stored.shape[0])
        report["length_match"] = bool(z_stored.shape[0] == len(kinds))
        if not args.skip_encode and report["length_match"]:
            import torch
            torch.set_num_threads(1)
            from chyll_v2.chyll_v2.networks import CHyLLv2Networks
            nets = CHyLLv2Networks(cfg)
            nets.load_state_dict(pr.load_state_dict(args.model))
            nets.eval()
            z, _, tags = pr.encode_lift(nets.encoder, segments, jump_pairs, args.n_s)
            same_tags = [("arc" if t[0] == "arc" else "cylinder", t[1]) for t in tags] == list(zip(kinds, ids))
            report["tags_equal_encode_lift_tags"] = bool(same_tags)
            report["max_abs_dev_reencoded_vs_stored"] = float(np.max(np.abs(z - z_stored)))
    write_tags(Path(args.out), kinds, ids)
    rep_path = Path(args.out).with_suffix(".json")
    rep_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if args.stored_lift is not None and not report.get("length_match", False):
        print("ERROR: tag count differs from the stored lift; the tags are not valid for it", file=sys.stderr)
        return 2
    return 0


def cmd_npz_tags(args) -> int:
    data = np.load(args.npz, allow_pickle=False)
    kind = np.asarray(data[args.kind_key])
    piece = np.asarray(data[args.piece_key])
    kmap = {}
    for item in args.kind_map.split(","):
        k, v = item.split(":")
        kmap[k.strip()] = KIND_ALIASES[v.strip()]
    kinds = [kmap[str(int(k))] if np.issubdtype(kind.dtype, np.integer) else kmap[str(k)] for k in kind]
    write_tags(Path(args.out), kinds, piece)
    print(f"wrote {args.out} ({len(kinds)} samples)")
    return 0


# ----------------------------------------------------------------------------
# classification
# ----------------------------------------------------------------------------

def classify_edges(kinds, ids, stride: int):
    n = len(kinds)
    orig = np.arange(0, n, stride)
    rows = []
    for k in range(len(orig) - 1):
        a, b = orig[k], orig[k + 1]
        ka, kb = kinds[a], kinds[b]
        ia, ib = ids[a], ids[b]
        span = set(zip(kinds[a:b + 1], ids[a:b + 1].tolist()))
        sub = ""
        if ka == "corner_fill" or kb == "corner_fill":
            cls = "corner_fill"
        elif ka == kb and ia == ib and len(span) == 1:
            cls = "flow" if ka == "arc" else "cylinder"
        elif ka == "arc" and kb == "cylinder":
            cls, sub = "seam", "seam_arc_to_cyl"
        elif ka == "cylinder" and kb == "arc":
            cls, sub = "seam", "seam_cyl_to_arc"
        elif ka == "arc" and kb == "arc" and ia != ib:
            cls = "jump"
        else:
            cls = "other"
        rows.append((k + 1, k + 1, k + 2, cls, sub))
    return rows


def write_edges(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["edge_index", "i", "j", "class", "subclass"])
        w.writerows(rows)


def read_edges(path: Path):
    with open(path) as fh:
        return [(int(r["i"]), int(r["j"]), r["class"], r.get("subclass", "")) for r in csv.DictReader(fh)]


def cmd_classify(args) -> int:
    kinds, ids = read_tags(Path(args.tags))
    rows = classify_edges(kinds, ids, args.stride)
    write_edges(Path(args.out), rows)
    counts = {}
    for r in rows:
        counts[r[3]] = counts.get(r[3], 0) + 1
    print(json.dumps({"n_samples": len(kinds), "stride": args.stride, "n_edges": len(rows), "counts": counts}))
    return 0


# ----------------------------------------------------------------------------
# detection
# ----------------------------------------------------------------------------

def load_lift(positions: Path, tangents: Path, stride: int):
    X = np.loadtxt(positions)
    T = np.loadtxt(tangents)
    if X.ndim == 1:
        X = X[:, None]
        T = T[:, None]
    T = T / np.linalg.norm(T, axis=1, keepdims=True)
    return X[::stride], T[::stride]


def consecutive_dc(X, T, C: float):
    pos = np.linalg.norm(np.diff(X, axis=0), axis=1)
    direc = C * np.linalg.norm(np.diff(T, axis=0), axis=1) if C > 0 else np.zeros_like(pos)
    return np.maximum(pos, direc), pos, direc


def fixed_threshold_rule(dist, V: float, dt: float, sigma: float, j_min):
    """Fixed threshold tau = V dt + 2 sigma, valid when J_min > 2 V dt + 4 sigma.

    Returns a dict; the detection is given only when the validity condition is met.
    """
    tau = V * dt + 2.0 * sigma
    bound = 2.0 * V * dt + 4.0 * sigma
    out = {"rule": "fixed_threshold", "V": V, "dt": dt, "sigma": sigma, "tau": tau,
           "validity_bound_2Vdt_plus_4sigma": bound, "J_min_used": j_min}
    if j_min is None:
        out["status"] = "condition unverifiable: no J_min declared and no ground truth"
        out["detected_edges"] = None
        return out
    if not j_min > bound:
        out["status"] = "condition not met"
        out["detected_edges"] = None
        return out
    out["status"] = "ok"
    out["detected_edges"] = (np.nonzero(dist > tau)[0] + 1).tolist()
    return out


def largest_gap_rule(dist):
    """Threshold in the middle of the largest gap of the sorted consecutive distances."""
    s = np.sort(dist)
    gaps = np.diff(s)
    g = int(np.argmax(gaps))
    thr = 0.5 * (s[g] + s[g + 1])
    return {"rule": "largest_gap", "threshold": float(thr), "gap_low": float(s[g]), "gap_high": float(s[g + 1]),
            "detected_edges": (np.nonzero(dist > thr)[0] + 1).tolist()}


def compare_with_truth(detected, truth_reset, n_edges):
    if detected is None:
        return None
    d = set(detected)
    t = set(truth_reset)
    return {"n_true_resets": len(t), "n_detected": len(d), "true_positive": len(d & t),
            "missed": sorted(t - d), "false_positive": sorted(d - t)[:50], "n_false_positive": len(d - t),
            "exact": d == t}


def cmd_detect(args) -> int:
    X, T = load_lift(Path(args.positions), Path(args.tangents), args.stride)
    C = 0.0 if args.position_only else args.C
    dist, pos, direc = consecutive_dc(X, T, C)
    reset_classes = set(args.reset_classes.split(","))
    truth = None
    j_min = args.j_min
    gt = {}
    if args.edges:
        rows = read_edges(Path(args.edges))
        if len(rows) != len(dist):
            raise SystemExit(f"edge-class file has {len(rows)} edges, lift has {len(dist)} after stride")
        truth = [i for (i, j, c, s) in rows if c in reset_classes]
        flow = np.array([c in ("flow", "cylinder") for (i, j, c, s) in rows])
        reset = np.array([c in reset_classes for (i, j, c, s) in rows])
        gt = {
            "reset_classes": sorted(reset_classes),
            "n_reset_edges": int(reset.sum()),
            "min_consecutive_dist_reset_edges": float(dist[reset].min()) if reset.any() else None,
            "max_consecutive_dist_flow_cylinder_edges": float(dist[flow].max()) if flow.any() else None,
        }
        tau = args.V * args.dt + 2.0 * args.sigma
        if flow.any() and dist[flow].max() > tau:
            gt["declared_bounds_contradicted"] = "a flow or cylinder edge exceeds tau = V dt + 2 sigma: V, dt or sigma is wrong"
        if reset.any() and dist[reset].min() <= tau:
            # possible only with a declared --j-min: under the declared bounds every reset edge exceeds tau
            gt["declared_bounds_contradicted"] = "a reset edge does not exceed tau = V dt + 2 sigma: the declared J_min, V, dt or sigma is wrong"
        if j_min is None and reset.any():
            # the consecutive distance across a reset is at most J + V dt + 2 sigma, so this is a lower bound for J_min
            j_min = float(dist[reset].min()) - args.V * args.dt - 2.0 * args.sigma
            gt["J_min_lower_bound_from_truth"] = j_min
    fixed = fixed_threshold_rule(dist, args.V, args.dt, args.sigma, j_min)
    if "declared_bounds_contradicted" in gt:
        fixed["status"] = "condition not met: declared bounds contradicted by ground truth"
        fixed["detected_edges"] = None
    gap = largest_gap_rule(dist)
    out = {"positions": args.positions, "tangents": args.tangents, "stride": args.stride, "C": C,
           "n_edges": int(len(dist)), "consecutive_min": float(dist.min()), "consecutive_median": float(np.median(dist)),
           "consecutive_max": float(dist.max()), "ground_truth": gt, "fixed_threshold": fixed, "largest_gap": gap}
    if truth is not None:
        out["fixed_threshold_vs_truth"] = compare_with_truth(fixed["detected_edges"], truth, len(dist))
        out["largest_gap_vs_truth"] = compare_with_truth(gap["detected_edges"], truth, len(dist))
    prefix = Path(args.out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    slim = json.loads(json.dumps(out))
    for key in ("fixed_threshold", "largest_gap"):
        det = slim[key]["detected_edges"]
        slim[key]["n_detected"] = None if det is None else len(det)
    Path(str(prefix) + "_detection.json").write_text(json.dumps(slim, indent=2))
    if fixed["detected_edges"] is not None:
        det = set(fixed["detected_edges"])
        # subclass left empty: T1 and T3 report every subclass as a group of its own, and a subclass shared by
        # all edges would appear as one group containing every edge. The provenance is in PREFIX_detection.json.
        rows = [(k, k, k + 1, "jump" if k in det else "flow", "") for k in range(1, len(dist) + 1)]
        write_edges(Path(str(prefix) + "_detected_edges.csv"), rows)
    print(json.dumps({k: slim[k] for k in ("n_edges", "consecutive_min", "consecutive_max")}))
    print("fixed threshold:", fixed["status"], "tau", fixed["tau"],
          "n_detected", None if fixed["detected_edges"] is None else len(fixed["detected_edges"]))
    print("largest gap: threshold", gap["threshold"], "n_detected", len(gap["detected_edges"]))
    if truth is not None:
        print("vs truth (fixed):", json.dumps(out["fixed_threshold_vs_truth"])[:400])
        print("vs truth (gap):", json.dumps(out["largest_gap_vs_truth"])[:400])
    return 0


# ----------------------------------------------------------------------------
# synthetic tests
# ----------------------------------------------------------------------------

def synthetic_curve(n_arcs: int, arc_len: int, V: float, dt: float, sizes, sigma: float, rng):
    """Planar curve: unit-speed motion along x in each arc; between arcs a reset moves the
    point by sizes[k % len(sizes)] along y (plus one flow step along x). Bounded uniform
    noise of radius sigma (Euclidean) per sample."""
    pts, truth = [], []
    p = np.zeros(2)
    idx = 0
    for a in range(n_arcs):
        for s in range(arc_len):
            pts.append(p.copy())
            idx += 1
            if s < arc_len - 1:
                p = p + np.array([V * dt, 0.0])
        if a < n_arcs - 1:
            p = p + np.array([V * dt, sizes[a % len(sizes)]])
            truth.append(idx)  # edge (idx, idx + 1), 1-based
    X = np.array(pts)
    if sigma > 0:
        ang = rng.uniform(0, 2 * np.pi, len(X))
        rad = sigma * np.sqrt(rng.uniform(0, 1, len(X)))
        X = X + np.stack([rad * np.cos(ang), rad * np.sin(ang)], axis=1)
    return X, truth


def cmd_synthetic(args) -> int:
    rng = np.random.default_rng(20261118)
    speed, dt = 1.0, 0.01
    V = 1.1 * speed  # declared bound on the speed, above the true speed 1
    cases = [
        {"name": "sizes_1_and_3_no_noise", "sizes": [1.0, 3.0], "sigma": 0.0},
        {"name": "sizes_1_and_3_noise_0p05", "sizes": [1.0, 3.0], "sigma": 0.05},
        {"name": "sizes_1_and_3_noise_0p3_condition_fails", "sizes": [1.0, 3.0], "sigma": 0.3},
        {"name": "equal_sizes_2_no_noise", "sizes": [2.0], "sigma": 0.0},
    ]
    results = []
    for c in cases:
        X, truth = synthetic_curve(12, 40, speed, dt, c["sizes"], c["sigma"], rng)
        dist = np.linalg.norm(np.diff(X, axis=0), axis=1)
        # the reset displacement is the y shift; the smallest is min(sizes)
        j_min = min(c["sizes"])
        fixed = fixed_threshold_rule(dist, V, dt, c["sigma"], j_min)
        gap = largest_gap_rule(dist)
        res = {"case": c["name"], "sizes": c["sizes"], "sigma": c["sigma"], "V": V, "dt": dt,
               "n_true_resets": len(truth),
               "fixed_threshold_status": fixed["status"], "tau": fixed["tau"],
               "validity_bound": fixed["validity_bound_2Vdt_plus_4sigma"], "J_min": j_min,
               "fixed_threshold_vs_truth": compare_with_truth(fixed["detected_edges"], truth, len(dist)),
               "largest_gap_threshold": gap["threshold"],
               "largest_gap_vs_truth": compare_with_truth(gap["detected_edges"], truth, len(dist)),
               "max_flow_dist": float(np.max(np.delete(dist, np.array(truth) - 1)))}
        results.append(res)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "synthetic_detection_tests.json").write_text(json.dumps(results, indent=2))
    ok = True
    for r in results:
        ft = r["fixed_threshold_vs_truth"]
        lg = r["largest_gap_vs_truth"]
        print(f"{r['case']}: fixed[{r['fixed_threshold_status']}] "
              f"{'exact' if ft and ft['exact'] else ('no detection' if ft is None else 'WRONG')}; "
              f"largest-gap thr={r['largest_gap_threshold']:.3f} found {lg['true_positive']}/{lg['n_true_resets']} "
              f"missed {len(lg['missed'])} fp {lg['n_false_positive']}")
    # expectations
    r0, r1, r2, r3 = results
    ok &= r0["fixed_threshold_vs_truth"]["exact"] and len(r0["largest_gap_vs_truth"]["missed"]) > 0
    ok &= r1["fixed_threshold_vs_truth"]["exact"] and len(r1["largest_gap_vs_truth"]["missed"]) > 0
    ok &= r2["fixed_threshold_status"] == "condition not met"
    ok &= r3["fixed_threshold_vs_truth"]["exact"]
    print("expectations met:", bool(ok))
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("chyll-tags")
    p.add_argument("--system", choices=("rimless", "compass"), required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--stored-lift", type=Path, default=None, help="stored <base>.npy, to validate the tags")
    p.add_argument("--n-impacts", type=int, required=True)
    p.add_argument("--n-s", type=int, default=50)
    p.add_argument("--max-time", type=float, required=True)
    p.add_argument("--max-step", type=float, default=0.01)
    p.add_argument("--phi", type=float, default=0.07)
    p.add_argument("--ic-offset", default="-0.27,0.27,-0.38,-1.09")
    p.add_argument("--skip-encode", action="store_true")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_chyll_tags)

    p = sub.add_parser("npz-tags")
    p.add_argument("--npz", required=True)
    p.add_argument("--kind-key", default="kind")
    p.add_argument("--piece-key", default="piece")
    p.add_argument("--kind-map", default="0:arc,1:cylinder,2:corner_fill")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_npz_tags)

    p = sub.add_parser("classify")
    p.add_argument("--tags", required=True)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_classify)

    p = sub.add_parser("detect")
    p.add_argument("--positions", required=True)
    p.add_argument("--tangents", required=True)
    p.add_argument("--C", type=float, required=True)
    p.add_argument("--position-only", action="store_true")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--V", type=float, required=True, help="bound on the flow speed in the metric used")
    p.add_argument("--dt", type=float, required=True, help="sampling step (after the stride)")
    p.add_argument("--sigma", type=float, required=True, help="bound on the noise per sample")
    p.add_argument("--j-min", type=float, default=None, help="declared smallest reset jump")
    p.add_argument("--edges", default=None, help="ground-truth edge-class CSV (optional)")
    p.add_argument("--reset-classes", default="jump")
    p.add_argument("--out-prefix", required=True)
    p.set_defaults(func=cmd_detect)

    p = sub.add_parser("synthetic-test")
    p.add_argument("--out-dir", required=True)
    p.set_defaults(func=cmd_synthetic)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
