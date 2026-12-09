"""Inputs of the curve hypothesis audit of E1 (integrate-and-fire benchmark).

For every case of the benchmark this script
1. rebuilds the per-sample ground-truth tags (arc or cylinder, period index) from the generator's own construction, regenerates the cloud with the generator functions (arms 0, 1, 2, 3, 4, 6) and records the largest deviation from the stored cloud, and writes the tags and the edge classes in the formats of edge_classes.py (T2), using its classify_edges;
2. for the raw arm (arm 1), runs the T2 detection (fixed threshold rule with its validity check, and the largest-gap rule for comparison) with V = 1, dt = h, sigma = 0 against the ground-truth jump edges, through edge_classes.cmd_detect, unchanged;
3. writes, for each stored signature run, the radii at which E1 reports a package result: the lower end of the predicted window read with the package radius as 2r (2 eps_upper) and as r (eps_upper), when the window is nonempty; the package first birth b when there is a bar; and r_max = 0.3 for the raw arm (the claim "no bar up to r_max").

Usage (from code/):
  .venv/bin/python experiments_planned/curve_hypothesis_audit/families/E1_prepare.py --e1-out <E1 output dir> --out-dir <audit dir>/E1/prep

Nothing is written outside --out-dir. The E1 folders are read only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
E1_CODE = AUDIT.parent / "integrate_fire_benchmark"
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(E1_CODE))

import edge_classes as t2  # noqa: E402
import integrate_fire as ifb  # noqa: E402

RUNS = {
    # run name: (signature dir under <e1-out>/signatures, case regex prefix set, stable-window space)
    "tube_main": ("tube_main", ("a0", "a2", "a3", "a5", "a6"), "tube"),
    "tube_noise": ("tube_noise", ("a4",), "tube"),
    "tube_raw": ("tube_raw", ("a1",), "tube"),
    "ideal_main": ("ideal_main", ("a0", "a1", "a2", "a3", "a5", "a6"), "ideal"),
    "tube_unscaled_main": ("tube_unscaled_main", ("a0", "a2", "a3", "a5", "a6"), "tube"),
}


def read_csv(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def tags_for_case(c, n_samples):
    """Per-sample (piece_kind, piece_id) from the generator's construction (generate_clouds.py, integrate_fire.py)."""
    arm = int(c["arm"])
    kinds, ids = [], []
    if arm in (0, 2, 4, 5, 6):
        # t_k = k * 2 / N, k = 0..3N-1; t mod 2 in [0, 1) is the flow interval, [1, 2) the cylinder (t = 1 is s = 0 of the cylinder, as relaxed_point)
        N = int(c["N"])
        for k in range(n_samples):
            kinds.append("arc" if (k % N) < N // 2 else "cylinder")
            ids.append(k // N)
    elif arm == 1:
        N = int(c["N"])
        n_flow = N // 2
        for k in range(n_samples):
            kinds.append("arc")
            ids.append(k // n_flow)
    elif arm == 3:
        h, eta, m = float(c["h"]), float(c["eta"]), int(c["m"])
        k_max = int(math.floor((1.0 - eta) / h + 1e-9))
        n_flow = k_max + 1
        if (1.0 - eta) - h * k_max > 1e-9:
            n_flow += 1
        per = n_flow + m + 1
        for k in range(n_samples):
            kinds.append("arc" if (k % per) < n_flow else "cylinder")
            ids.append(k // per)
    else:
        raise ValueError(arm)
    return kinds, np.array(ids, dtype=np.int64)


def regenerate(c):
    """The cloud of arms 0, 1, 2, 3, 4, 6 with the generator functions; None for arm 5 (needs the model)."""
    arm = int(c["arm"])
    n_periods = 3
    if arm == 0:
        return ifb.suspended_samples(int(c["N"]), n_periods)[0]
    if arm == 1:
        return ifb.raw_samples(int(c["N"]), n_periods, c["variant"] == "differences across")[0]
    if arm == 2:
        return ifb.suspended_samples(int(c["N"]), n_periods, exact_directions=True)[0]
    if arm == 6:
        return ifb.suspended_samples(int(c["N"]), n_periods, exact_directions=False)[0]
    if arm == 3:
        bridge = "retraction" if c["variant"] == "cylinder mesh" else c["variant"]
        return ifb.event_localized_samples(float(c["h"]), float(c["eta"]), int(c["m"]), bridge, n_periods)[0]
    if arm == 4:
        return ifb.noisy_samples(int(c["N"]), n_periods, float(c["sigma"]), seed=int(c["seed"]))[0]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--e1-out", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    e1 = Path(args.e1_out)
    out = Path(args.out_dir)
    for sub in ("tags", "edges", "detection", "radii"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    cases = read_csv(e1 / "cases.csv")
    C = json.loads((e1 / "config.json").read_text())["C"]

    report = {"C": C, "cases": {}}
    for c in cases:
        name = c["case"]
        P = ifb.read_lift(str(e1 / "clouds"), name)
        n = len(P)
        assert n == int(c["n_samples"]), name
        kinds, ids = tags_for_case(c, n)
        t2.write_tags(out / "tags" / f"{name}_tags.csv", kinds, ids)
        rows = t2.classify_edges(kinds, ids, 1)
        t2.write_edges(out / "edges" / f"{name}_edges.csv", rows)
        counts = {}
        for r in rows:
            counts[r[3]] = counts.get(r[3], 0) + 1
            if r[4]:
                counts[r[4]] = counts.get(r[4], 0) + 1
        Q = regenerate(c)
        dev = None if Q is None else float(np.max(np.abs(Q - P)))
        report["cases"][name] = {"arm": int(c["arm"]), "n_samples": n, "edge_class_counts": counts,
                                 "max_abs_dev_regenerated_vs_stored": dev}
        if int(c["arm"]) == 1:
            h = float(c["h"])
            ns = Namespace(positions=str(e1 / "clouds" / f"{name}_positions.csv"),
                           tangents=str(e1 / "clouds" / f"{name}_tangents.csv"),
                           C=C, position_only=False, stride=1, V=1.0, dt=h, sigma=0.0, j_min=None,
                           edges=str(out / "edges" / f"{name}_edges.csv"), reset_classes="jump",
                           out_prefix=str(out / "detection" / name))
            t2.cmd_detect(ns)
            det = json.loads((out / "detection" / f"{name}_detection.json").read_text())
            report["cases"][name]["detection"] = {
                "fixed_threshold_status": det["fixed_threshold"]["status"],
                "tau": det["fixed_threshold"]["tau"],
                "validity_bound_2Vdt_plus_4sigma": det["fixed_threshold"]["validity_bound_2Vdt_plus_4sigma"],
                "J_min_lower_bound_from_truth": det["ground_truth"].get("J_min_lower_bound_from_truth"),
                "min_reset_edge_d_C": det["ground_truth"].get("min_consecutive_dist_reset_edges"),
                "max_flow_edge_d_C": det["ground_truth"].get("max_consecutive_dist_flow_cylinder_edges"),
                "fixed_threshold_vs_truth": det.get("fixed_threshold_vs_truth"),
                "largest_gap_threshold": det["largest_gap"]["threshold"],
                "largest_gap_vs_truth": det.get("largest_gap_vs_truth"),
            }

    # reported radii per stored run
    sw = {sp: {(r["case"], r["segment_id"]): r for r in read_csv(e1 / "analysis_reviewed" / f"stable_window_{sp}.csv")}
          for sp in ("tube", "ideal")}
    radii_counts = {}
    for run, (sigdir, prefixes, space) in RUNS.items():
        sig = read_csv(e1 / "signatures" / sigdir / "signatures.csv")
        lines = []
        for s in sig:
            key = (s["case"], s["segment_id"])
            if not s["case"].startswith(prefixes):
                continue
            w = sw[space].get(key)
            assert w is not None, key
            if w["corollary_applies"] == "True":
                eu = float(w["eps_upper"])
                lines.append((key[0], key[1], "window_lo_pkg2r", repr(2.0 * eu)))
                lines.append((key[0], key[1], "window_lo_pkgr", repr(eu)))
            if s["first_birth"] != "":
                lines.append((key[0], key[1], "first_birth", s["first_birth"]))
            if s["case"].startswith("a1"):
                lines.append((key[0], key[1], "r_max", "0.3"))
        with open(out / "radii" / f"{run}_radii.csv", "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["case", "segment_id", "label", "radius"])
            wr.writerows(lines)
        radii_counts[run] = len(lines)
    report["radii_rows"] = radii_counts
    (out / "prepare_report.json").write_text(json.dumps(report, indent=2))
    devs = [v["max_abs_dev_regenerated_vs_stored"] for v in report["cases"].values() if v["max_abs_dev_regenerated_vs_stored"] is not None]
    print(f"{len(cases)} cases; regenerated {len(devs)}, largest deviation {max(devs):.3g}; radii rows {radii_counts}")
    for name, v in report["cases"].items():
        if "detection" in v:
            d = v["detection"]
            ft = d["fixed_threshold_vs_truth"]
            lg = d["largest_gap_vs_truth"]
            print(f"{name}: fixed [{d['fixed_threshold_status']}] {'' if ft is None else ('exact' if ft['exact'] else 'NOT exact')}; "
                  f"largest gap thr {d['largest_gap_threshold']:.4f} found {lg['true_positive']}/{lg['n_true_resets']} fp {lg['n_false_positive']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
