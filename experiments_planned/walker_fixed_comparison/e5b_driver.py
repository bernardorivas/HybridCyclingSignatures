#!/usr/bin/env python3
"""E5b walker runs (encoder-only ablation) in comparison spaces fixed before the data.

Rules: PROTOCOL.md of walker_fixed_comparison_2026-11-18, applied unchanged; application:
outputs/walker_fixed_comparison_E5b_2026-11-19/PROTOCOL_E5b.md.

This driver imports e5_driver.py and the protocol modules unmodified and redirects only their globals:
e5_driver.run_spec is replaced by run_spec below (E5b runs and the E5 validation runs, with roots in the E5b output
folder), and the orbit files are read from the E5 output folder after a SHA-256 check. The box comparison is a
reimplementation of e5_driver.stage_box with the box-cover table and the output file name as parameters (and the
per-segment quantities computed once per segment instead of once per threshold). The validation stage checks it
against the E5 file of the same run.

Stages (run from code/, single-threaded, each refuses to overwrite its outputs):
  shacheck                  SHA-256 of the E5 orbit files against the digests of PROTOCOL_E5b.md
  reference  <runs|val|all> encode the E5 dense samples by each checkpoint, directions, thinning, phase (Step 1)
  [e5_run_barcodes.sh]      Cech and Rips barcodes over F_2 and F_43 (Step 2), unmodified, root given on its command line
  select     <runs>         R by both rules, checks, Y.json with a timestamp (Step 2)
  prepare    <runs>         reads Y.json, then the stored lift (Step 3)
  [e5_run_gcd.sh]           segment_gcd.jl, unmodified
  summarize  <runs>         counts, onsets, index histograms (Step 3)
  box        <runs>         per-segment comparison with the box covers of the run
  checks     <runs>         second gcd implementation and edge subdivision check at the cited threshold
  bridge     <runs>         set-level closing defect of the encoded loop on the dense samples (as the E5 review measured it)
  validate                  compare validation/<run> with walker_fixed_comparison_E5_2026-11-19/runs/<run> and the review
Run names: val_gpu_rimless_seed1, val_gpu_phi007_seed1 (E5 runs recomputed into validation/), and <arm>_<exp>_seed<k>
with arm spec|e5_weights, exp rimless|phi007, k 1..5.
"""
from __future__ import annotations

import bisect
import csv
import datetime as _dt
import filecmp
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_segments as AS  # noqa: E402
import build_reference as BR  # noqa: E402
import common as CM  # noqa: E402
import e5_driver as D5  # noqa: E402

PLANNED = HERE.parent
OUT = PLANNED / "outputs" / "walker_fixed_comparison_E5b_2026-11-19"
E5OUT = PLANNED / "outputs" / "walker_fixed_comparison_E5_2026-11-19"
E5B = PLANNED / "outputs" / "multiseed_encoder_only_2026-11-17"
FINB = PLANNED / "outputs" / "curve_hypothesis_audit_2026-11-18" / "E5b_final_2026-11-19"
ORBIT_SHA = {
    "compass.npz": "7450cb49597c0612519b02cfed405ceea16eca0d23cfc3dacbeb230b93df43fe",
    "compass_meta.json": "b821cb0b81ad085413480c291a3157ac22650cc9349dd10fc72b7217cbe58a36",
    "rimless.npz": "27dd2d9cd8b48bf9c0442818dc22359931b4bb423ad1091ef7ea508b8b24a9d1",
    "rimless_meta.json": "41cff097168da9a4b820e15f5e9e8c95d423ed42fb8cb2b9534f2ad03dfdc952",
}
ARMS = ("spec", "e5_weights")
E5B_RUNS = [f"{arm}_{exp}_seed{k}" for arm in ARMS for exp in ("rimless", "phi007") for k in range(1, 6)]
VAL_RUNS = ["val_gpu_rimless_seed1", "val_gpu_phi007_seed1"]
_ORIG_RUN_SPEC = D5.run_spec
now = D5.now


def run_spec(run: str) -> dict:
    if run.startswith("val_"):
        spec = dict(_ORIG_RUN_SPEC(run[4:]))  # the E5 spec of that run (lift, checkpoint, E5 box covers)
        spec["run"] = run
        spec["root"] = OUT / "validation"
        spec["box_out"] = "box_comparison_E5.json"
        return spec
    arm, exp, seed = run.rsplit("_", 2)
    assert arm in ARMS and exp in ("rimless", "phi007"), run
    k = int(seed.replace("seed", ""))
    sd = E5B / arm / exp / f"seed_{k:03d}"
    system = "rimless" if exp == "rimless" else "compass"
    ckpt = sd / ("phase_b" if exp == "rimless" else "run")
    base = f"rimless_seed_{k:03d}" if exp == "rimless" else f"compass_phi007_seed_{k:03d}"
    fin = FINB / f"encoder_only_{arm}" / exp / f"seed_{k:03d}"
    box = {"E5b_box_F43_cloud": fin / "F43" / "births_cloud_corrected.csv",
           "E5b_box_F2_cloud": fin / "F2" / "births_cloud_corrected.csv",
           "E5b_package_F2_stored": sd / "lift" / f"subsegments_{base}_birth_summary.csv"}
    return {"run": run, "name": run, "root": OUT / "runs", "system": system, "arm": arm, "exp": exp, "seed": k,
            "model": ckpt / "model.pt", "config": ckpt / "config.json", "lift_dir": sd / "lift", "base": base,
            "prefix": f"subsegments_{base}", "cited": D5.CITED[system], "box_F2": box["E5b_box_F2_cloud"], "box": box,
            "fin_dir": fin, "box_out": "box_comparison_E5b.json"}


# Redirection of e5_driver: its stages look run_spec up in their module namespace. D5.OUT stays the E5 folder,
# which those stages use only to read the orbit files (stage_reference); validate and orbits of D5 are never called.
D5.run_spec = run_spec


def expand(args):
    out = []
    for a in args:
        out += E5B_RUNS if a == "all" else VAL_RUNS if a == "val" else [a]
    return out


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def stage_shacheck(quiet=False):
    res = {f: sha(E5OUT / "orbits" / f) for f in ORBIT_SHA}
    bad = {f: v for f, v in res.items() if v != ORBIT_SHA[f]}
    if bad:
        raise RuntimeError(f"orbit files changed: {bad}")
    if not quiet:
        print("orbit SHA-256 as in PROTOCOL_E5b.md:", json.dumps(res))
    return res


def stage_reference(run):
    stage_shacheck(quiet=True)
    D5.stage_reference(run)
    spec = run_spec(run)
    # record the orbit digests next to the reference (new file; the protocol's reference_meta.json is unchanged)
    with open(spec["root"] / spec["name"] / "reference" / "orbit_sha256.json", "x") as fh:
        json.dump({"checked": now(), "orbit_dir": str(E5OUT / "orbits"), "sha256": stage_shacheck(quiet=True)}, fh, indent=1)


# ---------------------------------------------------------------- box comparison


def box_edge_max(spec):
    edge_max = {}
    for key, path in spec["box"].items():
        if "_box_" in key:
            ms = json.load(open(Path(path).parent / "modes_summary.json"))
            edge_max[key] = float(ms["edge_max"])
        elif key.endswith("package_F2_stored"):
            md = open(Path(path).parent / f"{spec['prefix']}_metadata.txt").read()
            rmax = [ln for ln in md.splitlines() if ln.startswith("r_max=")]
            edge_max[key] = float(rmax[0].split("=")[1])
        else:
            edge_max[key] = 0.5 if "compass" in spec["name"] else 0.3
    return edge_max


def stage_box(run):
    """Per-segment comparison of the fixed-space rank (F_43 and F_2) with the box covers of the run at every grid
    threshold and the cited one, on admissible segments, where the box cover's births are recorded (t <= its edge
    maximum). Same counts and output layout as e5_driver.stage_box."""
    spec = run_spec(run)
    base = D5.point_modules(spec) / "analysis"
    if not D5.ranks_possible(spec):
        print(f"{run}: no rule with passed checks, no box comparison")
        return
    out = base / spec["box_out"]
    if out.exists():
        raise FileExistsError(out)
    meta = json.load(open(base / "prepare_meta.json"))
    ps = np.load(base / "per_sample.npz")
    summ = json.load(open(base / "summary.json"))
    _, _, segs = AS.load_lift(spec["name"])
    edge_max = box_edge_max(spec)
    boxes = {k: D5.read_box(p, edge_max[k]) for k, p in spec["box"].items()}
    result = {"run": run, "written": now(), "edge_max": edge_max, "rules": {}}
    for rule in AS.RULES:
        if "tmax" not in meta["rules"][rule]:
            result["rules"][rule] = {"status": meta["rules"][rule].get("status")}
            continue
        R = meta["rules"][rule]["R"]
        rows = list(csv.DictReader(open(base / rule / "gcd.csv")))
        pre = []
        for (s, l, ri, sub), row in zip(segs, rows):
            if not sub:
                continue
            idx = slice(s - 1, s - 1 + l)
            a_in = 2 * (R - ps["Dmin"][idx].max())
            a_edge = ps["dstar"][idx].min() - R
            ch = AS.parse_changes(row["changes"])
            assert all(x[0] <= y[0] for x, y in zip(ch, ch[1:])), (run, s, l)  # g_at reads the changes in increasing t
            pre.append((l, ri, a_in, a_edge, [tt for tt, _ in ch], [gg for _, gg in ch]))
        per_t = {}
        for t in [float(x) for x in summ["rules"][rule]["per_t"]]:
            ours = []
            for l, ri, a_in, a_edge, ts, gs in pre:
                adm = (t < a_in) and (t <= a_edge)
                if not adm:
                    ours.append(None)
                    continue
                j = bisect.bisect_right(ts, t)
                g = gs[j - 1] if j > 0 else 0
                ours.append((AS.rank_one(g, 43), AS.rank_one(g, 2)))
            cell = {}
            for key, box in boxes.items():
                if t > edge_max[key] + 1e-12:
                    cell[key] = "t above the box cover's recorded edge maximum"
                    continue
                c = {"admissible": 0, "agree_F43": 0, "ours1_box0_F43": 0, "ours0_box1_F43": 0,
                     "agree_F2": 0, "box_rank_one_all": 0, "box_rank_one_on_admissible": 0, "ours_F43_rank_one": 0}
                for (l, ri, *_), o in zip(pre, ours):
                    theirs = box[(l, ri)] <= t
                    c["box_rank_one_all"] += theirs
                    if o is None:
                        continue
                    o43, o2 = o
                    c["admissible"] += 1
                    c["ours_F43_rank_one"] += o43
                    c["box_rank_one_on_admissible"] += theirs
                    c["agree_F43"] += o43 == theirs
                    c["agree_F2"] += o2 == theirs
                    c["ours1_box0_F43"] += o43 and not theirs
                    c["ours0_box1_F43"] += theirs and not o43
                cell[key] = c
            per_t[str(t)] = cell
        result["rules"][rule] = {"R": R, "per_t": per_t}
    with open(out, "x") as fh:
        json.dump(result, fh, indent=1)
    for rule, info in result["rules"].items():
        if "per_t" in info:
            print(run, rule, json.dumps(info["per_t"].get(str(spec["cited"]))))


# ---------------------------------------------------------------- set-level closing defect


def bridge_measure(Z, U, pc, C=BR.C_METRIC):
    """The quantities of e5_review_bridge_tail.py on dense encoded samples (same formulas)."""
    arc, br = np.flatnonzero(pc == 0), np.flatnonzero(pc == 1)
    s = np.arange(len(br)) / (len(br) - 1)
    dpos = np.linalg.norm(Z[br] - Z[arc[0]], axis=1)
    ddc = np.maximum(dpos, C * np.linalg.norm(U[br] - U[arc[0]], axis=1))
    i = int(dpos.argmin())
    rest = np.r_[arc, br[:i + 1]]

    def dc_to(idx, q):
        return np.maximum(np.linalg.norm(Z[idx] - Z[q], axis=1), C * np.linalg.norm(U[idx] - U[q], axis=1))

    tail = br[i:]
    tail_dc = np.array([dc_to(rest, q).min() for q in tail])
    tail_pos = np.array([np.linalg.norm(Z[rest] - Z[q], axis=1).min() for q in tail])
    da = dc_to(arc, br[-1])
    k = int(da.argmin())
    return {"gap_s1_position": float(dpos[-1]), "closest_position": float(dpos[i]), "s_closest_position": float(s[i]),
            "closest_dC": float(ddc.min()), "s_closest_dC": float(s[ddc.argmin()]),
            "tail_max_dC_to_rest_of_loop": float(tail_dc.max()), "tail_max_position_to_rest_of_loop": float(tail_pos.max()),
            "E_g1_nearest_arc_dC": float(da[k]), "E_g1_nearest_arc_position": float(np.linalg.norm(Z[arc[k]] - Z[br[-1]])),
            "E_g1_nearest_arc_time": float(k * 1e-3), "arc_period": float((len(arc) - 1) * 1e-3)}


def stage_bridge(run):
    spec = run_spec(run)
    out = spec["root"] / spec["name"] / "bridge_tail.json"
    if out.exists():
        raise FileExistsError(out)
    stage_shacheck(quiet=True)
    z0 = np.load(E5OUT / "orbits" / f"{spec['system']}.npz")
    x_all, piece = z0["x_all"], z0["piece"]
    nets = BR.load_nets(spec["model"], spec["config"])
    Z = BR.exporter.model_call(nets.encoder, x_all).astype(np.float64)
    tags = [("arc" if p == 0 else "bridge", 0) for p in piece]
    U, _ = BR.exporter.tag_aware_finite_difference_tangents(Z, tags, BR.TANGENT_EPS)
    res = {"run": run, "written": now(), "checkpoint": str(spec["model"]), "dense_samples": int(len(Z)),
           "definition": "e5_review_bridge_tail.py on the E5 dense relaxed samples (arc dt 1e-3, s step 1e-3), "
                         "tag-aware forward finite-difference directions, C = 0.3",
           **bridge_measure(Z, U, piece)}
    with open(out, "x") as fh:
        json.dump(res, fh, indent=1)
    print(run, json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in res.items() if a not in ("definition", "checkpoint")}))


# ---------------------------------------------------------------- validation against the E5 runs


def stage_validate(second=False):
    """second=True (stage validate2, added 13:58 after the first report): the box comparison files are compared
    without their "run" label as well, since stage_box records the driver's run name (val_<run>) there, while
    e5_driver.stage_box recorded <run>. The first report (validation_report.json) is kept unchanged."""
    out = OUT / "validation" / ("validation_report_2.json" if second else "validation_report.json")
    if out.exists():
        raise FileExistsError(out)
    report = {"written": now(), "orbit_sha256": stage_shacheck(quiet=True), "runs": {}}
    review_bt = json.load(open(E5OUT / "review_2026-11-19" / "bridge_tail.json"))
    for run in VAL_RUNS:
        name = run[4:]
        a, b = E5OUT / "runs" / name, OUT / "validation" / name
        res = {}
        za, zb = np.load(a / "reference/reference.npz"), np.load(b / "reference/reference.npz")
        res["reference.npz arrays identical"] = {k: bool(np.array_equal(za[k], zb[k])) for k in za.files}
        res["reference.npz same keys"] = sorted(za.files) == sorted(zb.files)
        res["reference_meta.json identical without timestamps"] = D5.strip_times(json.load(open(a / "reference/reference_meta.json"))) == D5.strip_times(json.load(open(b / "reference/reference_meta.json")))
        files = ["reference/reference_points.csv", "reference/reference_phase.csv", "reference/dstar_reference.npy",
                 "barcodes/cech_F2_Rcap1.csv", "barcodes/cech_F43_Rcap1.csv", "barcodes/rips_F2_Rcap1.csv",
                 "barcodes/rips_F43_Rcap1.csv", "analysis/lift_points.csv", "analysis/segments.csv",
                 "analysis/primary/f.csv", "analysis/secondary/f.csv", "analysis/primary/gcd.csv",
                 "analysis/secondary/gcd.csv", "analysis/counts.csv",
                 "analysis/primary/gcd_check.json", "analysis/secondary/gcd_check.json",
                 "analysis/primary/edge_check.json", "analysis/secondary/edge_check.json"]
        res["files byte-identical"] = {f: (filecmp.cmp(a / f, b / f, shallow=False) if (a / f).exists() and (b / f).exists()
                                           else f"missing: {(a / f).exists()}, {(b / f).exists()}") for f in files}
        pa, pb = np.load(a / "analysis/per_sample.npz"), np.load(b / "analysis/per_sample.npz")
        res["per_sample.npz arrays identical"] = {k: bool(np.array_equal(pa[k], pb[k])) for k in pa.files}
        for f in ("Y.json", "analysis/prepare_meta.json", "analysis/summary.json", "analysis/box_comparison_E5.json"):
            res[f"{f} identical without timestamps"] = D5.strip_times(json.load(open(a / f))) == D5.strip_times(json.load(open(b / f)))
        if second:
            ja, jb = (D5.strip_times(json.load(open(x / "analysis/box_comparison_E5.json"))) for x in (a, b))
            res["analysis/box_comparison_E5.json run labels"] = f"{ja.pop('run')} (E5), {jb.pop('run')} (this driver)"
            del res["analysis/box_comparison_E5.json identical without timestamps"]
            res["analysis/box_comparison_E5.json identical without timestamps and run label"] = ja == jb
        # set-level closing defect: the review used its own dense samples (inputs equal to 4.9e-13), so compare to 1e-6
        mine = json.load(open(b / "bridge_tail.json"))
        rev = review_bt[name]
        diffs = {k: abs(mine[k] - rev[k]) for k in rev}
        res["bridge_tail max abs difference to the review"] = max(diffs.values())
        res["bridge_tail agrees with the review to 1e-6"] = all(v <= 1e-6 for v in diffs.values())
        flat = []

        def walk(x):
            if isinstance(x, dict):
                for v in x.values():
                    walk(v)
            elif isinstance(x, bool) or isinstance(x, str):
                flat.append(x)
        walk({k: v for k, v in res.items() if k not in ("bridge_tail max abs difference to the review",
                                                        "analysis/box_comparison_E5.json run labels")})
        res["all_identical"] = all(v is True for v in flat)
        report["runs"][run] = res
        print(run, "all identical:", res["all_identical"], "bridge max diff", res["bridge_tail max abs difference to the review"])
        if not res["all_identical"]:
            print(json.dumps(res, indent=1))
    with open(out, "x") as fh:
        json.dump(report, fh, indent=1)


def main(argv):
    stage = argv[1]
    if stage == "shacheck":
        return stage_shacheck()
    if stage == "validate":
        return stage_validate()
    if stage == "validate2":
        return stage_validate(second=True)
    fn = {"reference": stage_reference, "select": D5.stage_select, "prepare": D5.stage_prepare,
          "summarize": D5.stage_summarize, "box": stage_box, "checks": D5.stage_checks, "bridge": stage_bridge}[stage]
    for run in expand(argv[2:]):
        print(f"== {stage} {run} {now()}", flush=True)
        fn(run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
