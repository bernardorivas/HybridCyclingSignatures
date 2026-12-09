"""Curve hypothesis audit, family E2 (exact-suspension control): run descriptors and reset detection.

For every signature run of experiment E2 (one cell directory with a *_metadata.txt under
outputs/exact_suspension_control_2026-11-17/<system>/<arm>/<cell>/) this script writes a run
descriptor for run_audit.py (T4) into families/E2_descriptors/<run>.json and the run queue
families/E2_descriptors/queue.txt, in priority order.

Ground truth of the edge classes:
  raw arms                the per-sample kind and piece arrays of the cell's .npz give the truth
                          (arc k to arc k+1 is a jump edge); the classes used by the audit come
                          from the fixed-threshold rule of T2 (edge_classes.py detect), run here
                          with declared V, dt, sigma and J_min, position-only metric, and compared
                          with the truth. Outputs in <out>/<run>/T2_detection/.
  exact-suspension arms   the cell's .npz (kind 0 arc, 1 bridge, 2 corner fill; piece).
  learned, stored lift    chyll-tags (exporter rerun and re-encoding, as for the archived runs).
  learned, re-exported    the tags written by the audit of the learned stored lift (same
                          simulated trajectory, same sample order).

Declared bounds of the detection rule (raw arms). The raw samples are the solver steps of
solve_ivp with max_step = 0.01 (prepare_rimless_lift.simulate_limit_cycle, exporter defaults), so
dt = 0.01 bounds the time between consecutive samples of an arc. V = 1.25 times the largest
|f(x)| of the model's vector field over the arc samples. sigma = 0: the states are simulated,
not measured, and written with 17 significant digits (the CSV equals the .npz exactly). J_min is
the smallest reset displacement |r(g) - g| of the model's reset map over the guard states of the
trajectory (the last sample of each arc); the script checks that r(g) equals the first sample of
the next arc. Detection is in the position metric |p - q| (the raw positions are (x, 0)), so the
rule does not depend on the cell's C.

    python E2_make_descriptors.py [--out-root DIR]
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent
CODE = TOOLS.parents[1]
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(CODE))
import edge_classes as ec  # noqa: E402

E2_ROOT = CODE / "experiments_planned" / "outputs" / "exact_suspension_control_2026-11-17"
DEFAULT_OUT = CODE / "experiments_planned" / "outputs" / "curve_hypothesis_audit_2026-11-18" / "E2"
DESC_DIR = HERE / "E2_descriptors"

ARCHIVED = {
    "rimless": {"system": "rimless",
                "model": str(CODE / "chyll_v2/runs/rimless_wheel_phaseB_finetune/model.pt"),
                "config": str(CODE / "chyll_v2/runs/rimless_wheel_phaseB_finetune/config.json"),
                "stored_lift": str(CODE / "chyll_v2/cycling_signature/data/rimless_wheel/continuous_lift_chyll_v2_phaseB.npy"),
                "n_impacts": 5, "n_s": 50, "max_time": 50.0, "max_step": 0.01},
    "compass": {"system": "compass",
                "model": str(CODE / "chyll_v2/runs/compass_gait_phi007/model.pt"),
                "config": str(CODE / "chyll_v2/runs/compass_gait_phi007/config.json"),
                "stored_lift": str(CODE / "chyll_v2/cycling_signature/data/compass_gait_phi007/continuous_lift_chyll_v2_compass.npy"),
                "n_impacts": 10, "n_s": 50, "max_time": 5.0, "max_step": 0.01, "phi": 0.07,
                "ic_offset": "-0.27,0.27,-0.38,-1.09"},
}
STD_RADIUS = {"rimless": 0.001, "compass": 0.05}
# extension of the radius grid above the bound for stored-parameter cells whose stored grid ends below it
EXT = {("rimless", "exact_suspension_finite_difference_directions", "stored_parameters"): (0.5, 101),
       ("rimless", "exact_suspension_exact_directions", "stored_parameters"): (0.5, 101),
       ("rimless", "exact_suspension_corner_filled", "stored_parameters"): (0.1, 101),
       ("rimless", "learned_stored_lift", "stored_parameters"): (0.3, 61),
       ("rimless", "learned_reexported_lift", "stored_parameters"): (0.3, 61),
       ("compass", "exact_suspension_finite_difference_directions", "stored_parameters"): (0.55, 111),
       ("compass", "exact_suspension_exact_directions", "stored_parameters"): (0.55, 111),
       ("compass", "raw", "boxsize_0p1"): (0.15, 31)}


def read_meta(path: Path) -> dict:
    out = {}
    for ln in path.read_text().splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def grid_values(heatmap: Path) -> list[str]:
    rows = heatmap.read_text().splitlines()[1:]
    return [r.split(",")[0] for r in rows if r.strip()]


def as_grid_string(r: float, grid: list[str]) -> str:
    """The grid's own spelling of r when r is a grid radius (so the rank counts births <= the stored radius)."""
    for g in grid:
        if abs(float(g) - r) <= 1e-12:
            return g
    return repr(float(r))


def priority(sysname: str, arm: str, cell: str) -> tuple:
    stored = cell == "stored_parameters"
    if arm == "raw" and (stored or (sysname == "compass" and cell == "boxsize_0p1")):
        tier = 0
    elif stored and arm in ("exact_suspension_finite_difference_directions", "exact_suspension_exact_directions",
                            "learned_stored_lift", "learned_reexported_lift"):
        tier = 1
    elif arm.startswith("exact_suspension_corner_filled") and (stored or cell == "boxsize_0p3"):
        tier = 2
    elif arm.startswith("exact_suspension_corner_filled") or arm == "exact_suspension_exact_directions_H0p25":
        tier = 3
    elif arm.startswith("exact_suspension"):
        tier = 4
    else:
        tier = 5
    order_arm = ["raw", "exact_suspension_finite_difference_directions", "exact_suspension_exact_directions",
                 "learned_stored_lift", "learned_reexported_lift", "exact_suspension_corner_filled",
                 "exact_suspension_corner_filled_H0p25", "exact_suspension_exact_directions_H0p25"]
    return (tier, 0 if sysname == "rimless" else 1, order_arm.index(arm) if arm in order_arm else 99, cell)


def model_for(sysname: str):
    if sysname == "rimless":
        from chyll_v2.chyll_v2.systems.rimless_wheel import RimlessWheel
        return RimlessWheel(), 2
    from chyll_v2.chyll_v2.systems.compass_gait import CompassGait
    return CompassGait(phi=0.07), 4


def raw_detection(sysname: str, cell_dir: Path, base: str, run_dir: Path, positions: str, tangents: str) -> dict:
    """Truth classes from the .npz and the fixed-threshold detection with declared bounds."""
    tdir = run_dir / "T2_detection"
    done = tdir / "detection_detection.json"
    if done.exists() and (tdir / "declared_bounds.json").exists():
        # reuse the detection of an earlier call (same inputs), so that rerunning this script does not rewrite it
        det = json.loads(done.read_text())
        status = det["fixed_threshold"]["status"]
        cmp = det.get("fixed_threshold_vs_truth")
        return {"status": status, "exact_vs_truth": bool(cmp and cmp.get("exact")),
                "detected_edges": str(tdir / "detection_detected_edges.csv") if status == "ok" else None,
                "truth_edges": str(tdir / "truth_edges_stride1.csv"), "declared": json.loads((tdir / "declared_bounds.json").read_text())}
    tdir.mkdir(parents=True, exist_ok=True)
    npz = cell_dir / f"{base}.npz"
    data = np.load(npz, allow_pickle=False)
    Xc = np.loadtxt(positions)
    if Xc.shape != data["positions"].shape or np.max(np.abs(Xc - data["positions"])) != 0.0:
        raise SystemExit(f"{npz}: positions differ from the CSV the run used")
    truth_tags = tdir / "truth_tags.csv"
    truth_edges = tdir / "truth_edges_stride1.csv"
    ec.cmd_npz_tags(SimpleNamespace(npz=str(npz), kind_key="kind", piece_key="piece",
                                    kind_map="0:arc,1:cylinder,2:corner_fill", out=str(truth_tags)))
    ec.cmd_classify(SimpleNamespace(tags=str(truth_tags), stride=1, out=str(truth_edges)))
    # declared bounds from the model
    system, sd = model_for(sysname)
    piece = data["piece"]
    X = Xc[:, :sd]
    speeds = np.array([np.linalg.norm(system.base_vector_field(x)) for x in X])
    V = 1.25 * float(speeds.max())
    dt = 0.01
    sigma = 0.0
    changes = np.nonzero(piece[1:] != piece[:-1])[0]   # 0-based k: edge (k, k+1) crosses a reset
    J, recon = [], []
    for k in changes:
        g = X[k]
        rg = np.asarray(system.reset_map(g), dtype=float)
        J.append(float(np.linalg.norm(rg - g)))
        recon.append(float(np.linalg.norm(rg - X[k + 1])))
    j_min = float(min(J))
    steps = np.linalg.norm(np.diff(Xc, axis=0), axis=1)
    same = piece[1:] == piece[:-1]
    declared = {"metric": "position |p - q| (position-only, C = 0)", "V": V,
                "V_definition": "1.25 * max over arc samples of |f(x)|, f = base_vector_field of the model",
                "max_speed_at_samples": float(speeds.max()), "dt": dt,
                "dt_definition": "solve_ivp max_step of the exporter defaults (upper bound on the sampling step)",
                "sigma": sigma, "sigma_definition": "simulated states, 17 significant digits; CSV equals the npz exactly",
                "J_min": j_min, "J_min_definition": "min over the resets of |r(g) - g|, model reset map at the last sample of each arc",
                "reset_displacements": J, "max_abs_r_of_g_minus_next_sample": float(max(recon)),
                "validity_bound_2Vdt_plus_4sigma": 2 * V * dt + 4 * sigma, "tau_Vdt_plus_2sigma": V * dt + 2 * sigma,
                "condition_J_min_gt_bound": bool(j_min > 2 * V * dt + 4 * sigma),
                "measured_max_flow_step": float(steps[same].max()), "measured_min_reset_step": float(steps[~same].min()),
                "n_resets_truth": int((~same).sum())}
    (tdir / "declared_bounds.json").write_text(json.dumps(declared, indent=2))
    pre = tdir / "detection"
    ec.cmd_detect(SimpleNamespace(positions=positions, tangents=tangents, C=0.0, position_only=True, stride=1,
                                  V=V, dt=dt, sigma=sigma, j_min=j_min, edges=str(truth_edges),
                                  reset_classes="jump", out_prefix=str(pre)))
    det = json.loads(Path(str(pre) + "_detection.json").read_text())
    status = det["fixed_threshold"]["status"]
    cmp = det.get("fixed_threshold_vs_truth")
    exact = bool(cmp and cmp.get("exact"))
    detected = Path(str(pre) + "_detected_edges.csv")
    return {"status": status, "exact_vs_truth": exact, "detected_edges": str(detected) if status == "ok" else None,
            "truth_edges": str(truth_edges), "declared": declared}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default=str(DEFAULT_OUT))
    a = ap.parse_args()
    out_root = Path(a.out_root)
    DESC_DIR.mkdir(parents=True, exist_ok=True)
    runs = []
    for meta_path in sorted(glob.glob(str(E2_ROOT / "*" / "*" / "*" / "subsegments_*_metadata.txt"))):
        cell_dir = Path(meta_path).parent
        cell, arm, sysdir = cell_dir.name, cell_dir.parent.name, cell_dir.parent.parent.name
        if arm in ("comparison_space_betti1_sweep",) or sysdir == "review":
            continue
        sysname = "rimless" if sysdir == "rimless" else "compass"
        m = read_meta(Path(meta_path))
        prefix = Path(meta_path).name[: -len("_metadata.txt")]
        npz_dir = cell_dir
        if (cell_dir / "cell.json").exists():
            cj = json.loads((cell_dir / "cell.json").read_text())
        else:
            # cells added by the E2 review (bridge height 0.25) have no cell.json: the lift is the one of the
            # beta_1 sweep folder (identical positions CSV), h and the window come from the review table
            base = m["base"]
            npz_dir = cell_dir.parents[1] / "comparison_space_betti1_sweep" / arm
            tab = E2_ROOT / "review" / "cell_table_with_consecutive_bound_final.csv"
            import csv
            row = next(r for r in csv.DictReader(open(tab)) if r["system"] == sysdir and r["arm"] == arm and r["cell"] == cell)
            lo, hi = [int(x) for x in row["window"].split(" to ")]
            fg = row["first_grid_radius_above_h"]
            cj = {"base": base, "longest_lengths": [lo, hi],
                  "parameters": {"h": float(row["h"]), "first_grid_radius_above_h": float(fg) if fg else None},
                  "source": f"{tab} (no cell.json); npz from {npz_dir}"}
        heat = cell_dir / f"{prefix}_rank_heatmap_rank0.csv"
        grid = grid_values(heat)
        r_max = float(m["r_max"])
        first_above = cj.get("parameters", {}).get("first_grid_radius_above_h")
        radii = {STD_RADIUS[sysname], float(m["eval_radius"]), r_max}
        if first_above is not None:
            radii.add(float(first_above))
        key = (sysname, arm, cell)
        if key in EXT:
            # first radius of the extended grid above the bound, so that the summary has a rank there
            e_max, e_n = EXT[key]
            h = float(cj["parameters"]["h"]) if "h" in cj.get("parameters", {}) else None
            if h is not None:
                ext = np.linspace(0.0, e_max, e_n)
                above = ext[ext > h]
                if len(above):
                    radii.add(float(above[0]))
        report = sorted(radii)
        run = f"{sysname}__{arm}__{cell}"
        D = {"label": run, "positions": m["positions"], "tangents": m["tangents"],
             "boxsize": float(m["boxsize"]), "sb_radius": int(float(m["sb_radius"])), "stride": 1, "r_max": r_max,
             "report_radii": [float(as_grid_string(r, grid)) for r in report],
             "stored_dir": str(cell_dir), "stored_prefix": prefix, "field": 2,
             "package_check": 20, "tri_samples": 1000}
        D["tri_radii"] = [r for r in D["report_radii"] if r > 0]
        if key in EXT:
            D["ext_r_max"], D["ext_subdivisions"] = EXT[key]
        pr = priority(sysname, arm, cell)
        # both edge maps for the headline runs and for cells whose consecutive flow or bridge steps can exceed the
        # boxsize (compass at boxsize 0.1: arc steps up to 0.134), where free consecutive edges of mode split go
        # through the branch of box distance >= 2; the literal map only elsewhere (T3 still reports the number of
        # edges whose annotation differs between the maps)
        D["edge_maps"] = "literal,corrected" if (pr[0] <= 2 or (sysname == "compass" and cell == "boxsize_0p1")) else "literal"
        if pr[0] > 2:
            D["tri_samples"] = 300
        e2_meta = {"system": sysdir, "arm": arm, "cell": cell, "samples": int(m["samples"]), "dimension": int(m["dim"]),
                   "beta1_Y_stored": int(m["beta1_Y"]), "C": float(m["C"]), "h_E2": cj.get("parameters", {}).get("h"),
                   "first_grid_radius_above_h_E2": first_above, "longest_lengths": cj.get("longest_lengths"),
                   "eval_radius": float(m["eval_radius"]), "n_runs": int(m["n_runs"]),
                   "segment_lengths": m["segment_lengths"], "r_subdivisions": int(m["r_subdivisions"]),
                   "max_rank_stored": int(m.get("max_rank", 1))}
        if arm == "raw":
            base = cj["base"]
            det = raw_detection(sysname, cell_dir, base, out_root / run, m["positions"], m["tangents"])
            e2_meta["detection"] = {k: det[k] for k in ("status", "exact_vs_truth", "truth_edges", "detected_edges")}
            if det["status"] == "ok" and det["exact_vs_truth"]:
                D["ground_truth"] = {"type": "edges_csv", "path": det["detected_edges"]}
                e2_meta["edge_classes_used"] = "fixed-threshold detection (equal to the truth)"
            else:
                D["ground_truth"] = {"type": "edges_csv", "path": det["truth_edges"]}
                e2_meta["edge_classes_used"] = "truth from the npz (detection " + det["status"] + ")"
        elif arm.startswith("exact_suspension"):
            D["ground_truth"] = {"type": "npz", "npz": str(npz_dir / f"{cj['base']}.npz"), "kind_key": "kind",
                                 "piece_key": "piece", "kind_map": "0:arc,1:cylinder,2:corner_fill"}
            data = np.load(npz_dir / f"{cj['base']}.npz", allow_pickle=False)
            Xc = np.loadtxt(m["positions"])
            if Xc.shape != data["positions"].shape or np.max(np.abs(Xc - data["positions"])) != 0.0:
                raise SystemExit(f"{cell_dir}: npz positions differ from the CSV the run used")
            e2_meta["edge_classes_used"] = "npz kind and piece arrays (construction)"
        elif arm == "learned_stored_lift":
            D["ground_truth"] = dict({"type": "chyll-tags"}, **ARCHIVED[sysname])
            e2_meta["edge_classes_used"] = "chyll-tags (exporter rerun and re-encoding)"
        elif arm == "learned_reexported_lift":
            D["ground_truth"] = {"type": "tags_csv", "path": str(out_root / f"{sysname}__learned_stored_lift__{cell}" / "tags.csv")}
            e2_meta["edge_classes_used"] = "tags of the learned stored lift audit (same trajectory and sample order)"
        else:
            raise SystemExit(f"unknown arm {arm}")
        D["e2"] = e2_meta
        (DESC_DIR / f"{run}.json").write_text(json.dumps(D, indent=2))
        runs.append((pr, run))
        # independent check (independent_checks.jl) of the T3 output, for the headline runs with beta_1(Y) > 0
        indep = DESC_DIR / f"{run}.indep.args"
        if pr[0] <= 2 and int(m["beta1_Y"]) > 0:
            gt = D["ground_truth"]
            edges = gt["path"] if gt["type"] == "edges_csv" else str(out_root / run / "edges_stride1.csv")
            args = ["--positions", D["positions"], "--tangents", D["tangents"], "--boxsize", str(D["boxsize"]),
                    "--sb-radius", str(D["sb_radius"]), "--stride", "1", "--r-max", str(r_max), "--r-pkg", str(r_max),
                    "--starts", str(cell_dir / f"{prefix}_segment_starts.csv"), "--edges", edges,
                    "--radii", ",".join(str(r) for r in D["report_radii"]), "--field", "2",
                    "--t3-dir", str(out_root / run / "T3"), "--t3-suffix", "_literal", "--n-segments", "30",
                    "--out", str(out_root / run / "independent_check.json")]
            indep.write_text("\n".join(args) + "\n")
        elif indep.exists():
            indep.unlink()
    runs.sort()
    # the re-exported learned runs need the tags of the stored-lift runs: keep them after those
    names = [r for _, r in runs]
    (DESC_DIR / "queue.txt").write_text("\n".join(names) + "\n")
    print(f"{len(names)} descriptors in {DESC_DIR}")
    for pr, r in runs:
        print(pr[0], r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
