"""T4. Curve hypothesis audit of one signature run, from a run descriptor (JSON).

Runs, in this order and one process at a time: the ground-truth tags and edge classes (T2,
in this process), the consecutive-distance report (T1, Julia) and the three signature modes
(T3, Julia). Writes everything to <out-root>/<label>/ and never into the folder of the run.

    python run_audit.py --descriptor run.json --out-root DIR [--skip-t3] [--force]

Descriptor keys (paths absolute):
  label            folder name of this audit
  positions        <base>_positions.csv of the lift used by the run
  tangents         <base>_tangents.csv
  boxsize, sb_radius, stride, r_max     as in the run's metadata
  report_radii     radii at which results of the run are reported (list)
  stored_dir, stored_prefix             the run's outputs; the tool reads
                   <prefix>_rank_heatmap_rank0.csv (radius grid), <prefix>_segment_starts.csv
                   and <prefix>_birth_summary.csv; override with stored_heatmap,
                   stored_starts, stored_births
  field            prime (default 2, the package default)
  ground_truth     one of
                   {"type": "chyll-tags", "system": "rimless"|"compass", "model": ..., "config": ...,
                    "stored_lift": <base>.npy, "n_impacts": ..., "n_s": ..., "max_time": ...,
                    "max_step": ..., "phi": ..., "ic_offset": "..."}
                   {"type": "npz", "npz": ..., "kind_key": "kind", "piece_key": "piece",
                    "kind_map": "0:arc,1:cylinder,2:corner_fill"}
                   {"type": "tags_csv", "path": ...}          (tags before the stride)
                   {"type": "edges_csv", "path": ...}         (edge classes after the stride)
                   {"type": "detect", "V": ..., "dt": ..., "sigma": ..., "j_min": ...}
                   {"type": "none"}                           (split mode is then skipped)
  optional: edge_max, ext_r_max, ext_subdivisions, modes, package_check, tri_samples,
            tri_radii, lengths, max_runs, detect (V, dt, sigma, j_min, reset_classes: run the
            detection rules too and compare them with the ground truth)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import edge_classes as ec  # noqa: E402

JULIA = "/home/bernardo/.juliaup/bin/julia"
JULIA_PROJECT = str(CODE_ROOT / "period_doubling" / "julia")


def run_julia(script: str, args: list[str], log: Path) -> float:
    env = dict(os.environ, JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t0 = time.time()
    with open(log, "w") as fh:
        proc = subprocess.run([JULIA, f"--project={JULIA_PROJECT}", str(HERE / script), *args],
                              stdout=fh, stderr=subprocess.STDOUT, env=env, cwd="/tmp")
    if proc.returncode != 0:
        raise SystemExit(f"{script} failed, see {log}")
    return time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--descriptor", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--skip-t3", action="store_true")
    ap.add_argument("--force", action="store_true", help="allow an existing output folder")
    a = ap.parse_args()
    D = json.loads(Path(a.descriptor).read_text())
    out = Path(a.out_root).resolve() / D["label"]
    stored_dir = Path(D["stored_dir"]).resolve()
    if out == stored_dir or stored_dir in out.parents:
        raise SystemExit("refusing to write inside the folder of the run")
    if out.exists() and any(out.iterdir()) and not a.force:
        raise SystemExit(f"{out} exists and is not empty (use --force to add to it)")
    out.mkdir(parents=True, exist_ok=True)
    (out / "descriptor.json").write_text(json.dumps(D, indent=2))

    pref = D.get("stored_prefix", "")
    heat = D.get("stored_heatmap", str(stored_dir / f"{pref}_rank_heatmap_rank0.csv"))
    starts = D.get("stored_starts", str(stored_dir / f"{pref}_segment_starts.csv"))
    births = D.get("stored_births", str(stored_dir / f"{pref}_birth_summary.csv"))
    stride = int(D.get("stride", 1))
    rr = ",".join(str(r) for r in D["report_radii"])
    timings = {}
    det_status = None

    # ---------------- T2: ground truth ----------------
    gt = D.get("ground_truth", {"type": "none"})
    tags = out / "tags.csv"
    edges = out / f"edges_stride{stride}.csv"
    t0 = time.time()
    if gt["type"] == "chyll-tags":
        ns = SimpleNamespace(system=gt["system"], model=Path(gt["model"]), config=Path(gt["config"]),
                             stored_lift=Path(gt["stored_lift"]) if gt.get("stored_lift") else None,
                             n_impacts=int(gt["n_impacts"]), n_s=int(gt.get("n_s", 50)), max_time=float(gt["max_time"]),
                             max_step=float(gt.get("max_step", 0.01)), phi=float(gt.get("phi", 0.07)),
                             ic_offset=gt.get("ic_offset", "-0.27,0.27,-0.38,-1.09"), skip_encode=bool(gt.get("skip_encode", False)),
                             out=str(tags))
        if ec.cmd_chyll_tags(ns) != 0:
            raise SystemExit("ground-truth tags do not match the lift")
    elif gt["type"] == "npz":
        ec.cmd_npz_tags(SimpleNamespace(npz=gt["npz"], kind_key=gt.get("kind_key", "kind"), piece_key=gt.get("piece_key", "piece"),
                                        kind_map=gt.get("kind_map", "0:arc,1:cylinder,2:corner_fill"), out=str(tags)))
    elif gt["type"] == "tags_csv":
        tags = Path(gt["path"])
    if gt["type"] in ("chyll-tags", "npz", "tags_csv"):
        ec.cmd_classify(SimpleNamespace(tags=str(tags), stride=stride, out=str(edges)))
    elif gt["type"] == "edges_csv":
        edges = Path(gt["path"])
    elif gt["type"] == "detect":
        pre = out / "detection"
        ec.cmd_detect(SimpleNamespace(positions=D["positions"], tangents=D["tangents"], C=float(D["boxsize"]) * float(D["sb_radius"]),
                                      position_only=bool(gt.get("position_only", False)), stride=stride, V=float(gt["V"]), dt=float(gt["dt"]),
                                      sigma=float(gt["sigma"]), j_min=gt.get("j_min"), edges=None,
                                      reset_classes=gt.get("reset_classes", "jump"), out_prefix=str(pre)))
        det = Path(str(pre) + "_detected_edges.csv")
        # use the detected classes only if this run's detection succeeded (the JSON is rewritten on every
        # run, while a _detected_edges.csv left by an earlier run with --force could be stale)
        status = json.loads(Path(str(pre) + "_detection.json").read_text())["fixed_threshold"]["status"]
        edges = det if (status == "ok" and det.exists()) else None
        det_status = status
        if edges is None:
            print(f"fixed threshold detection: {status}; no edge classes, mode split skipped")
    else:
        edges = None
    if "detect" in D and edges is not None and gt["type"] != "detect":
        g = D["detect"]
        ec.cmd_detect(SimpleNamespace(positions=D["positions"], tangents=D["tangents"], C=float(D["boxsize"]) * float(D["sb_radius"]),
                                      position_only=bool(g.get("position_only", False)), stride=stride, V=float(g["V"]), dt=float(g["dt"]),
                                      sigma=float(g["sigma"]), j_min=g.get("j_min"), edges=str(edges),
                                      reset_classes=g.get("reset_classes", "jump"), out_prefix=str(out / "detection")))
    timings["T2"] = time.time() - t0

    # ---------------- T1 ----------------
    t1 = out / "T1"
    args = ["--positions", D["positions"], "--tangents", D["tangents"], "--boxsize", str(D["boxsize"]),
            "--sb-radius", str(D["sb_radius"]), "--stride", str(stride), "--report-radii", rr,
            "--grid-heatmap", heat, "--starts", starts, "--out-dir", str(t1), "--label", D["label"]]
    if edges is not None:
        args += ["--edges", str(edges)]
    timings["T1"] = run_julia("consecutive_report.jl", args, out / "T1.log")

    # ---------------- T3 ----------------
    if not a.skip_t3:
        t3 = out / "T3"
        modes = D.get("modes", "curve,split,cloud")
        if edges is None:
            modes = ",".join(m for m in modes.split(",") if m != "split")
        args = ["--positions", D["positions"], "--tangents", D["tangents"], "--boxsize", str(D["boxsize"]),
                "--sb-radius", str(D["sb_radius"]), "--stride", str(stride), "--r-max", str(D["r_max"]),
                "--grid-heatmap", heat, "--report-radii", rr, "--starts", starts, "--modes", modes,
                "--field", str(D.get("field", 2)), "--package-check", str(D.get("package_check", 20)),
                "--tri-samples", str(D.get("tri_samples", 1000)), "--out-dir", str(t3), "--label", D["label"]]
        if edges is not None:
            args += ["--edges", str(edges)]
        if Path(births).exists():
            args += ["--stored-births", births]
        for key, flag in (("edge_maps", "--edge-maps"), ("edge_max", "--edge-max"), ("ext_r_max", "--ext-r-max"), ("ext_subdivisions", "--ext-subdivisions"),
                          ("lengths", "--lengths"), ("max_runs", "--max-runs"), ("max_rank", "--max-rank")):
            if key in D:
                args += [flag, str(D[key])]
        if "tri_radii" in D:
            args += ["--tri-radii", ",".join(str(r) for r in D["tri_radii"])]
        timings["T3"] = run_julia("signature_modes.jl", args, out / "T3.log")

    # ---------------- summary ----------------
    s1 = json.loads((t1 / "consecutive_summary.json").read_text())
    summary = {"label": D["label"], "descriptor": D, "timings_s": timings, "T1": s1, "detection_status": det_status}
    lines = [f"Curve hypothesis audit: {D['label']}",
             f"lift {D['positions']}",
             f"C = {s1['C']}, stride {stride}, {s1['n_samples']} samples, {s1['n_consecutive_pairs']} consecutive pairs",
             f"largest consecutive d_C = {s1['max_consecutive_distance_package']:.6g} (min {s1['consecutive_d_C_min']:.6g}, median {s1['consecutive_d_C_median']:.6g})"]
    if det_status is not None:
        lines.append(f"edge classes from the fixed threshold rule: {det_status}")
    for c, st in sorted(s1["per_class"].items()):
        lines.append(f"  {c}: n = {st['n_edges']}, max d_C = {st['d_C_max']:.6g} (position {st['position_part_at_argmax']:.6g}, C*direction {st['direction_part_at_argmax']:.6g})")
    for r, st in sorted(s1["reported_radii"].items(), key=lambda kv: float(kv[0])):
        flag = "BELOW THE BOUND" if st["below_bound"] else "above the bound"
        lines.append(f"  reported r = {r}: {st['package_violations']} of {st['n_consecutive_pairs']} consecutive pairs have d_C >= r, per class {st['per_class']}; {flag}")
    lines.append(f"  smallest stored grid radius above the bound: {s1['smallest_grid_radius_above_bound']}")
    if not a.skip_t3:
        s3 = json.loads((out / "T3" / "modes_summary.json").read_text())
        summary["T3"] = {k: s3[k] for k in s3 if k not in ("repair_stats",)}
        summary["T3"]["repair_stats"] = s3["repair_stats"]
        v = s3.get("validation", {})
        if "curve_vs_stored_births" in v:
            c = v["curve_vs_stored_births"]
            lines.append(f"mode curve vs stored births: {c['n_identical_births']} of {c['n_segments']} segments identical; heatmap cells differing {c['heatmap_cells_with_different_rank_counts']} of {c['heatmap_cells_compared']}")
        if "package_direct" in v:
            p = v["package_direct"]
            lines.append(f"package rerun on {p['n_checked']} segments: equals stored {p['n_package_equals_stored']}, equals mode curve {p['n_package_equals_curve_mode']}")
        for key, tab in sorted(s3["rank_counts_at_report_radii_by_length(rank0..max_rank)"].items()):
            Ls = sorted(tab, key=int)
            lines.append(f"  {key}: rank counts (rank0..) at the longest length {Ls[-1]}: {tab[Ls[-1]]}; first length with any rank >= 1: "
                         f"{next((L for L in Ls if sum(tab[L][1:]) > 0), None)}")
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2))
    (out / "audit_summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
