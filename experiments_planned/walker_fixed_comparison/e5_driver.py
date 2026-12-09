#!/usr/bin/env python3
"""E5 walker runs in comparison spaces fixed before the data (rules: PROTOCOL.md of walker_fixed_comparison_2026-11-18,
applied unchanged; application: outputs/walker_fixed_comparison_E5_2026-11-19/PROTOCOL_E5.md).

The protocol's own functions are imported unmodified (build_reference, common, select_R, analyze_segments,
check_gcd, check_edges); only their output roots and input tables are redirected per run, by setting module globals.

Stages (run from code/, single-threaded, each refuses to overwrite its outputs):
  orbits                     exact periodic orbits and dense relaxed samples, once per system
  reference  <runs|all|val>  encode the dense samples by each checkpoint, directions, thinning, phase (Step 1)
  [e5_run_barcodes.sh]       Cech and Rips barcodes over F_2 and F_43 (Step 2)
  select     <runs>          R by the primary and secondary rule, checks, Y.json with a timestamp (Step 2)
  prepare    <runs>          reads Y.json, then the stored lift; per-sample inputs and phase map (Step 3)
  [e5_run_gcd.sh]            segment_gcd.jl
  summarize  <runs>          counts, onsets, index histograms (Step 3)
  box        <runs>          per-segment comparison with the E5 box covers (E5 runs only)
  checks     <runs>          second gcd implementation and edge subdivision check at the cited threshold
  validate                   compare validation/<run> with the archived walker_fixed_comparison_2026-11-18/<run>
Run names: val_rimless_diff, val_compass_diff, and <lane>_<exp>_seed<k> with lane gpu|cpu, exp rimless|phi007, k 1..5.
"""
from __future__ import annotations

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
import select_R as SR  # noqa: E402

PLANNED = HERE.parent
CODE = PLANNED.parent
OUT = PLANNED / "outputs" / "walker_fixed_comparison_E5_2026-11-19"
ARCH = PLANNED / "outputs" / "walker_fixed_comparison_2026-11-18"
FIN = PLANNED / "outputs" / "curve_hypothesis_audit_2026-11-18" / "E5_final_2026-11-19"
LANES = {"gpu": PLANNED / "outputs" / "multiseed_matched_2026-11-17",
         "cpu": PLANNED / "outputs" / "multiseed_matched_cpu_2026-11-17"}
CITED = {"rimless": 0.275, "compass": 0.435}


def now():
    return _dt.datetime.now().astimezone().isoformat(timespec="microseconds")


def run_spec(run: str) -> dict:
    if run.startswith("val_"):
        arch = run[4:]
        system = "rimless" if arch.startswith("rimless") else "compass"
        d, base, prefix = AS.STORED[arch]
        return {"run": run, "name": arch, "root": OUT / "validation", "system": system,
                "model": BR.SYSTEMS[system]["model"], "config": BR.SYSTEMS[system]["config"],
                "lift_dir": d, "base": base, "prefix": prefix, "cited": AS.CITED[arch],
                "box_F2": AS.BOX_BIRTHS[arch], "box": {"archived_box_F2": AS.BOX_BIRTHS[arch]}}
    lane, exp, seed = run.split("_")
    k = int(seed.replace("seed", ""))
    sd = LANES[lane] / exp / f"seed_{k:03d}"
    system = "rimless" if exp == "rimless" else "compass"
    ckpt = sd / ("phase_b" if exp == "rimless" else "run")
    base = f"rimless_seed_{k:03d}" if exp == "rimless" else f"compass_phi007_seed_{k:03d}"
    fin = FIN / f"matched_{lane}" / exp / f"seed_{k:03d}"
    box = {"E5_box_F43_cloud": fin / "F43" / "births_cloud_corrected.csv",
           "E5_box_F2_cloud": fin / "F2" / "births_cloud_corrected.csv",
           "E5_package_F2_stored": sd / "lift" / f"subsegments_{base}_birth_summary.csv"}
    return {"run": run, "name": run, "root": OUT / "runs", "system": system, "lane": lane, "exp": exp, "seed": k,
            "model": ckpt / "model.pt", "config": ckpt / "config.json", "lift_dir": sd / "lift", "base": base,
            "prefix": f"subsegments_{base}", "cited": CITED[system], "box_F2": box["E5_box_F2_cloud"], "box": box,
            "fin_dir": fin}


E5_RUNS = [f"{lane}_{exp}_seed{k}" for lane in ("gpu", "cpu") for exp in ("rimless", "phi007") for k in range(1, 6)]
VAL_RUNS = ["val_rimless_diff", "val_compass_diff"]


def expand(args):
    out = []
    for a in args:
        out += E5_RUNS if a == "all" else VAL_RUNS if a == "val" else [a]
    return out


def point_modules(spec):
    """Redirect the protocol modules to this run's root and inputs (module globals only)."""
    root, name = spec["root"], spec["name"]
    CM.OUT_ROOT = root
    SR.OUT_ROOT = root
    AS.OUT_ROOT = root
    AS.STORED = dict(AS.STORED)
    AS.STORED[name] = (spec["lift_dir"], spec["base"], spec["prefix"])
    AS.CITED = dict(AS.CITED)
    AS.CITED[name] = spec["cited"]
    AS.BOX_BIRTHS = dict(AS.BOX_BIRTHS)
    AS.BOX_BIRTHS[name] = spec["box_F2"]
    return root / name


# ---------------------------------------------------------------- Step 1


def stage_orbits():
    d = OUT / "orbits"
    d.mkdir(parents=True, exist_ok=True)
    for system in ("rimless", "compass"):
        if (d / f"{system}.npz").exists():
            raise FileExistsError(d / f"{system}.npz")
        started = now()
        if system == "rimless":
            orbit = BR.rimless_orbit(BR.RimlessWheel())
        else:
            orbit = BR.compass_orbit(BR.CompassGait(phi=BR.SYSTEMS["compass"]["phi"]), BR.SYSTEMS["compass"])
        x_all, piece, times, s_vals = BR.dense_relaxed(orbit)
        np.savez_compressed(d / f"{system}.npz", x_all=x_all, piece=piece, times=times, s_vals=s_vals)
        meta = {"system": system, "started": started, "finished": now(),
                "integrator": {"method": BR.METHOD, "rtol": BR.RTOL, "atol": BR.ATOL, "max_step": BR.MAX_STEP},
                "orbit": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in orbit.items() if k != "sol"}}
        with open(d / f"{system}_meta.json", "x") as fh:
            json.dump(meta, fh, indent=1)
        print(json.dumps({k: meta["orbit"].get(k) for k in ("closure_error", "tau", "multiplier", "multipliers_abs")}))


def stage_reference(run):
    spec = run_spec(run)
    out = spec["root"] / spec["name"] / "reference"
    if (out / "reference.npz").exists():
        raise FileExistsError(out / "reference.npz")
    out.mkdir(parents=True, exist_ok=True)
    started = now()
    z0 = np.load(OUT / "orbits" / f"{spec['system']}.npz")
    x_all, piece = z0["x_all"], z0["piece"]
    orbit_meta = json.load(open(OUT / "orbits" / f"{spec['system']}_meta.json"))
    nets = BR.load_nets(spec["model"], spec["config"])
    z = BR.exporter.model_call(nets.encoder, x_all).astype(np.float64)
    tags = [("arc" if p == 0 else "bridge", 0) for p in piece]
    u, tiny = BR.exporter.tag_aware_finite_difference_tangents(z, tags, BR.TANGENT_EPS)
    dC = BR.dC
    gap_pos = float(np.linalg.norm(z[-1] - z[0]))
    closing_dC = dC(z[-1], u[-1], z[0], u[0])
    i_guard = int(np.sum(piece == 0)) - 1
    guard_dC = dC(z[i_guard], u[i_guard], z[i_guard + 1], u[i_guard + 1])
    keep = BR.thin(z, u, piece)
    Q, Uq, pq = z[keep], u[keep], piece[keep]
    steps = np.array([dC(Q[i], Uq[i], Q[i + 1], Uq[i + 1]) for i in range(len(Q) - 1)] + [dC(Q[-1], Uq[-1], Q[0], Uq[0])])
    L = float(steps.sum())
    phase = np.concatenate([[0.0], np.cumsum(steps[:-1])]) / L
    np.savez_compressed(out / "reference.npz", Q=Q, U=Uq, piece=pq, phase=phase, steps=steps, dense_index=keep,
                        x_relaxed=x_all[keep])
    np.savetxt(out / "reference_points.csv", np.hstack([Q, Uq]), delimiter=" ")
    np.savetxt(out / "reference_phase.csv", phase)
    meta = {"run": spec["name"], "system": spec["system"], "direction_source": "diff", "started": started,
            "finished": now(), "checkpoint": str(spec["model"]), "config": str(spec["config"]),
            "orbit_file": str(OUT / "orbits" / f"{spec['system']}.npz"), "integrator": orbit_meta["integrator"],
            "orbit": orbit_meta["orbit"],
            "dense": {"arc_samples": int(np.sum(piece == 0)), "dt_arc": BR.DT_ARC, "bridge_samples": int(np.sum(piece == 1)),
                      "n_bridge_steps": BR.N_BRIDGE, "tiny_tangent_repairs": int(tiny)},
            "gluing_gap_position": gap_pos, "closing_edge_dC_dense": closing_dC, "guard_seam_dC_dense": guard_dC,
            "thinning": {"delta_ref": BR.DELTA_REF, "kept": int(len(Q)), "arc_kept": int(np.sum(pq == 0)),
                         "bridge_kept": int(np.sum(pq == 1))},
            "reference_steps": {"max": float(steps.max()), "argmax": int(steps.argmax()), "closing_edge": float(steps[-1]),
                                "max_excluding_closing": float(steps[:-1].max()), "median": float(np.median(steps))},
            "total_length_L": L, "C": BR.C_METRIC, "latent_dim": int(Q.shape[1])}
    with open(out / "reference_meta.json", "x") as fh:
        json.dump(meta, fh, indent=1)
    print(json.dumps({k: meta[k] for k in ("run", "thinning", "reference_steps", "gluing_gap_position", "latent_dim")}))


# ---------------------------------------------------------------- Step 2 and 3


def stage_select(run):
    spec = run_spec(run)
    point_modules(spec)
    r = SR.select(spec["name"])
    print(json.dumps({k: r.get(k) for k in ("run", "written", "R_P", "I", "R_primary", "R_secondary", "status")}))
    for key in ("checks_primary", "checks_secondary"):
        if key in r:
            print(key, json.dumps(r[key]))


def ranks_possible(spec):
    """False when Y.json has no interval or both rules failed their checks (protocol: no rank is computed)."""
    Y = json.load(open(spec["root"] / spec["name"] / "Y.json"))
    return Y.get("status") == "ok" and any(Y.get(f"checks_{r}", {}).get("passed") for r in AS.RULES)


def stage_prepare(run):
    spec = run_spec(run)
    base = point_modules(spec)
    Y = json.load(open(base / "Y.json"))
    if Y.get("status") != "ok":
        print(f"{run}: Y.json status {Y.get('status')!r}; no stored lift read, no ranks (protocol Step 2)")
        return base
    m = AS.prepare(spec["name"])
    assert m["Y_written"] < m["stored_lift_read"], (m["Y_written"], m["stored_lift_read"])
    print(json.dumps({k: m[k] for k in ("run", "Y_written", "stored_lift_read", "bound_h", "Dmin", "dstar_min")}))
    print(json.dumps(m["rules"]))
    return base


def stage_summarize(run):
    spec = run_spec(run)
    point_modules(spec)
    if not ranks_possible(spec):
        print(f"{run}: no rule with passed checks, nothing to summarize")
        return
    r = AS.summarize(spec["name"])
    for rule, info in r["rules"].items():
        c = info.get("per_t", {}).get(str(spec["cited"]))
        print(run, rule, info.get("R"), None if c is None else {k: c[k] for k in ("admissible", "F43_rank_one", "F2_rank_one", "F43_onset_all", "F43_onset_among_admissible")})


def read_box(path, edge_max):
    """First birth per (length, run_index), inf if none recorded up to edge_max."""
    out = {}
    for r in csv.DictReader(open(path)):
        births = [float(x) for x in r["births"].split(",") if x.strip()] if r["births"] else []
        out[(int(r["segment_length"]), int(r["run_index"]))] = min(births) if births else np.inf
    return out


def stage_box(run):
    """Per-segment comparison of the fixed-space rank (F_43 and F_2) with the E5 box covers at every grid threshold
    and the cited one, on admissible segments, where the box cover's births are recorded (t <= its edge maximum)."""
    spec = run_spec(run)
    base = point_modules(spec) / "analysis"
    if not ranks_possible(spec):
        print(f"{run}: no rule with passed checks, no box comparison")
        return
    meta = json.load(open(base / "prepare_meta.json"))
    ps = np.load(base / "per_sample.npz")
    summ = json.load(open(base / "summary.json"))
    _, _, segs = AS.load_lift(spec["name"])
    edge_max = {}
    for key, path in spec["box"].items():
        if key.startswith("E5_box"):
            ms = json.load(open(Path(path).parent / "modes_summary.json"))
            edge_max[key] = float(ms["edge_max"])
        elif key == "E5_package_F2_stored":
            md = open(Path(path).parent / f"{spec['prefix']}_metadata.txt").read()
            rmax = [ln for ln in md.splitlines() if ln.startswith("r_max=")]
            edge_max[key] = float(rmax[0].split("=")[1])
        else:
            edge_max[key] = 0.5 if "compass" in spec["name"] else 0.3
    boxes = {k: read_box(p, edge_max[k]) for k, p in spec["box"].items()}
    result = {"run": run, "written": now(), "edge_max": edge_max, "rules": {}}
    for rule in AS.RULES:
        if "tmax" not in meta["rules"][rule]:
            result["rules"][rule] = {"status": meta["rules"][rule].get("status")}
            continue
        R = meta["rules"][rule]["R"]
        rows = list(csv.DictReader(open(base / rule / "gcd.csv")))
        per_t = {}
        for t in [float(x) for x in summ["rules"][rule]["per_t"]]:
            cell = {}
            for key, box in boxes.items():
                if t > edge_max[key] + 1e-12:
                    cell[key] = "t above the box cover's recorded edge maximum"
                    continue
                c = {"admissible": 0, "agree_F43": 0, "ours1_box0_F43": 0, "ours0_box1_F43": 0,
                     "agree_F2": 0, "box_rank_one_all": 0, "box_rank_one_on_admissible": 0, "ours_F43_rank_one": 0}
                for (s, l, ri, sub), row in zip(segs, rows):
                    if not sub:
                        continue
                    theirs = box[(l, ri)] <= t
                    c["box_rank_one_all"] += theirs
                    idx = slice(s - 1, s - 1 + l)
                    adm = (t < 2 * (R - ps["Dmin"][idx].max())) and (t <= ps["dstar"][idx].min() - R)
                    if not adm:
                        continue
                    g = AS.g_at(AS.parse_changes(row["changes"]), t)
                    o43, o2 = AS.rank_one(g, 43), AS.rank_one(g, 2)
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
    with open(base / "box_comparison_E5.json", "x") as fh:
        json.dump(result, fh, indent=1)
    for rule, info in result["rules"].items():
        if "per_t" in info:
            print(run, rule, json.dumps(info["per_t"].get(str(spec["cited"]))))


def stage_checks(run):
    import check_edges as CE
    import check_gcd as CG
    spec = run_spec(run)
    point_modules(spec)
    if not ranks_possible(spec):
        print(f"{run}: no rule with passed checks, no checks")
        return
    CG.OUT_ROOT = spec["root"]
    CG.CITED = AS.CITED
    CE.OUT_ROOT = spec["root"]
    CE.CITED = AS.CITED
    CE.load_reference = CM.load_reference
    CG.main(["check_gcd", spec["name"]])
    for rule in AS.RULES:
        print(json.dumps(CE.check(spec["name"], rule)))


# ---------------------------------------------------------------- validation against the archived runs


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def strip_times(obj):
    if isinstance(obj, dict):
        return {k: strip_times(v) for k, v in obj.items() if k not in ("written", "summarized", "started", "finished",
                                                                       "stored_lift_read", "Y_written")}
    if isinstance(obj, list):
        return [strip_times(v) for v in obj]
    return obj


def stage_validate():
    report = {"written": now(), "runs": {}}
    for run in VAL_RUNS:
        name = run[4:]
        a, b = ARCH / name, OUT / "validation" / name
        res = {}
        za, zb = np.load(a / "reference/reference.npz"), np.load(b / "reference/reference.npz")
        res["reference.npz arrays identical"] = {k: bool(np.array_equal(za[k], zb[k])) for k in za.files}
        ma, mb = json.load(open(a / "reference/reference_meta.json")), json.load(open(b / "reference/reference_meta.json"))
        res["reference_meta orbit identical"] = strip_times(ma["orbit"]) == strip_times(mb["orbit"])
        for k in ("dense", "gluing_gap_position", "closing_edge_dC_dense", "guard_seam_dC_dense", "thinning",
                  "reference_steps", "total_length_L", "latent_dim"):
            res[f"reference_meta {k} identical"] = ma[k] == mb[k]
        files = ["reference/reference_points.csv", "reference/reference_phase.csv", "reference/dstar_reference.npy",
                 "barcodes/cech_F2_Rcap1.csv", "barcodes/cech_F43_Rcap1.csv", "barcodes/rips_F2_Rcap1.csv",
                 "barcodes/rips_F43_Rcap1.csv", "analysis/lift_points.csv", "analysis/segments.csv",
                 "analysis/primary/f.csv", "analysis/secondary/f.csv", "analysis/primary/gcd.csv",
                 "analysis/secondary/gcd.csv", "analysis/counts.csv"]
        res["files byte-identical"] = {f: (filecmp.cmp(a / f, b / f, shallow=False) if (a / f).exists() and (b / f).exists()
                                           else f"missing: {(a / f).exists()}, {(b / f).exists()}") for f in files}
        pa, pb = np.load(a / "analysis/per_sample.npz"), np.load(b / "analysis/per_sample.npz")
        res["per_sample.npz arrays identical"] = {k: bool(np.array_equal(pa[k], pb[k])) for k in pa.files}
        for f in ("Y.json", "analysis/prepare_meta.json", "analysis/summary.json"):
            res[f"{f} identical without timestamps"] = strip_times(json.load(open(a / f))) == strip_times(json.load(open(b / f)))
        flat = []

        def walk(x):
            if isinstance(x, dict):
                for v in x.values():
                    walk(v)
            else:
                flat.append(x)
        walk(res)
        res["all_identical"] = all(v is True for v in flat)
        report["runs"][run] = res
        print(run, "all identical:", res["all_identical"])
        if not res["all_identical"]:
            print(json.dumps(res, indent=1))
    with open(OUT / "validation" / "validation_report.json", "x") as fh:
        json.dump(report, fh, indent=1)


def main(argv):
    stage = argv[1]
    if stage == "orbits":
        return stage_orbits()
    if stage == "validate":
        return stage_validate()
    fn = {"reference": stage_reference, "select": stage_select, "prepare": stage_prepare, "summarize": stage_summarize,
          "box": stage_box, "checks": stage_checks}[stage]
    for run in expand(argv[2:]):
        print(f"== {stage} {run} {now()}", flush=True)
        fn(run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
