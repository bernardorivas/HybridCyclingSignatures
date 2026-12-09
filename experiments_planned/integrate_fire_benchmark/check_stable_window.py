#!/usr/bin/env python
"""Stable-window check of every (case, segment) in one cubical comparison space.

For a cloud segment P with eps = d_H(A, P), Corollary "Stable-window recovery" gives Cyc_r(P, Y) = Cyc_r(A, Y) = H_1(Y) for eps <= r and r + eps < R, with R = min(r_0(Y; A), r_0(Y; P)). This script measures r_0(Y; A) and r_0(Y; P) from the box list written by the Julia driver, and compares the predicted window with two observed rank functions: the exact Cech rank (offset radius r) and the rank of CyclingSignatures.jl (its radius is the length at which an edge enters).

Usage (from code/):
  .venv/bin/python experiments_planned/integrate_fire_benchmark/check_stable_window.py --out-dir <dir> --space-name tube --signature-dirs tube_main,tube_noise,tube_raw

Outputs: <dir>/<analysis-dir>/stable_window_<space>.csv, <dir>/<analysis-dir>/comparison_space_<space>.json, <dir>/<analysis-dir>/tables_<space>.md. The default of --analysis-dir is analysis; hausdorff.csv is read from the same directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os

import numpy as np

import integrate_fire as ifb


def read_table(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fnum(value, digits=4):
    if value is None or value == "":
        return ""
    value = float(value)
    if math.isinf(value):
        return "none"
    return f"{value:.{digits}g}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--space-name", required=True)
    ap.add_argument("--signature-dirs", required=True)
    ap.add_argument("--table-segment", default="a1.00")
    ap.add_argument("--analysis-dir", default="analysis", help="subdirectory of --out-dir with hausdorff.csv; it receives the outputs")
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    analysis = os.path.join(out, args.analysis_dir)
    with open(os.path.join(out, "config.json")) as fh:
        config = json.load(fh)
    C, boxsize, sb_radius = config["C"], config["boxsize"], config["sb_radius"]

    sig_dirs = [os.path.join(out, "signatures", d) for d in args.signature_dirs.split(",")]
    boxes = np.loadtxt(os.path.join(sig_dirs[0], "boxes.csv"), delimiter=",", dtype=int, ndmin=2)
    space_info = {}
    signatures = {}
    for d in sig_dirs:
        other = np.loadtxt(os.path.join(d, "boxes.csv"), delimiter=",", dtype=int, ndmin=2)
        assert other.shape == boxes.shape and (other == boxes).all(), "signature directories use different comparison spaces"
        with open(os.path.join(d, "comparison_space.txt")) as fh:
            info = dict(line.strip().split("=", 1) for line in fh if "=" in line)
        space_info.setdefault("beta1_Y", int(info["beta1_Y"]))
        space_info.setdefault("r_max", float(info["r_max"]))
        space_info.setdefault("field", info["field"])
        assert space_info["beta1_Y"] == int(info["beta1_Y"])
        for row in read_table(os.path.join(d, "signatures.csv")):
            signatures[(row["case"], row["segment_id"])] = row

    n_dense = 20000
    dense = ifb.ideal_trace(n_dense)
    delta = ifb.ideal_trace_discretization_error(n_dense, C)
    d_dense = ifb.distance_to_complement(dense, boxes, boxsize, sb_radius, C)
    r0_A = float(d_dense.min())
    space_info.update(
        space=args.space_name, n_boxes=int(len(boxes)), boxsize=boxsize, sb_radius=sb_radius, C=C,
        r0_A=r0_A, r0_A_lower=r0_A - delta, r0_A_dense_points=n_dense, r0_A_discretization_error=delta,
        t_min_clearance=float(ifb.PERIOD * np.argmin(d_dense) / n_dense),
        origin_distance_to_position_boxes=ifb.origin_distance_to_position_boxes(boxes, boxsize),
    )
    with open(os.path.join(analysis, f"comparison_space_{args.space_name}.json"), "w") as fh:
        json.dump(space_info, fh, indent=2)
    print(json.dumps(space_info, indent=2))

    cases = {c["case"]: c for c in read_table(os.path.join(out, "cases.csv"))}
    hausdorff = read_table(os.path.join(analysis, "hausdorff.csv"))
    rows = []
    cloud_cache = {}
    for h in hausdorff:
        key = (h["case"], h["segment_id"])
        if key not in signatures:
            continue
        sig = signatures[key]
        if h["case"] not in cloud_cache:
            cloud_cache = {h["case"]: ifb.read_lift(os.path.join(out, "clouds"), h["case"])}
        cloud = cloud_cache[h["case"]]
        P = cloud[int(h["start"]) - 1:int(h["start"]) - 1 + int(h["length"])]
        r0_P = float(ifb.distance_to_complement(P, boxes, boxsize, sb_radius, C).min())
        eps, eps_upper = float(h["eps"]), float(h["eps_upper"])
        R = min(space_info["r0_A_lower"], r0_P)
        lo, hi = eps_upper, R - eps_upper
        valid = lo < hi
        cech = float(h["cech_onset_F2"])
        cech_admissible = cech < r0_P
        birth = float(sig["first_birth"]) if sig["first_birth"] else math.inf
        error = sig["error"]

        def verdict(onset):
            if not valid:
                return "window empty"
            return "yes" if onset <= lo else "no"

        rows.append(dict(
            case=h["case"], segment_id=h["segment_id"], arm=cases[h["case"]]["arm"], start=h["start"], length=h["length"], fraction=h["fraction"],
            eps=eps, eps_upper=eps_upper, r0_A=space_info["r0_A_lower"], r0_P=r0_P, R=R,
            window_lo=lo if valid else "", window_hi=hi if valid else "", corollary_applies=valid,
            cech_onset_F2=cech, cech_onset_Q=float(h["cech_onset_Q"]), cech_onset_admissible=cech_admissible,
            package_first_birth=birth, package_n_bars=sig["n_bars"], package_points_outside_Y=sig["n_points_outside_Y"], package_error=error,
            agreement_cech=verdict(cech), agreement_package_radius_2r=verdict(0.5 * birth) if not error else "package error",
            agreement_package_radius_r=verdict(birth) if not error else "package error",
        ))
    fields = list(rows[0].keys())
    with open(os.path.join(analysis, f"stable_window_{args.space_name}.csv"), "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    # Markdown tables for one segment per case.
    arm_titles = {
        "0": "Reference: dense sampling of A", "1": "Arm 1: raw discontinuous samples", "2": "Arm 2: exact suspended samples, exact directions",
        "3": "Arm 3: event-localized suspended samples", "4": "Arm 4: noisy samples, finite-difference directions",
        "5": "Arm 5: learned representation", "6": "Arm 6: exact suspended samples, finite-difference directions",
    }
    lines = [f"Comparison space `{args.space_name}`: {space_info['n_boxes']} boxes, beta_1(Y) = {space_info['beta1_Y']}, r_0(Y; A) in [{space_info['r0_A_lower']:.5f}, {space_info['r0_A']:.5f}], package r_max = {space_info['r_max']}, field {space_info['field']}. Segment `{args.table_segment}`.", ""]
    for arm in ("0", "1", "2", "6", "3", "4", "5"):
        sel = [r for r in rows if r["arm"] == arm and r["segment_id"] == args.table_segment]
        if not sel:
            continue
        lines += [f"**{arm_titles[arm]}**", "", "| case | parameters | eps | r_0(Y;P) | predicted window [eps, R - eps) | Cech onset | package first birth b | outside Y | Cech | package at b/2 | package at b |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in sel:
            c = cases[r["case"]]
            params = ", ".join(f"{k}={fnum(c[k])}" for k in ("h", "m", "eta", "sigma") if c[k] != "")
            params += f", {c['directions']}"
            if arm in ("3", "5", "1"):
                params += f", {c['variant']}"
            window = f"[{fnum(r['window_lo'])}, {fnum(r['window_hi'])})" if r["corollary_applies"] else "empty"
            birth = fnum(r["package_first_birth"]) if not r["package_error"] else "error"
            lines.append(f"| `{r['case']}` | {params} | {fnum(r['eps_upper'])} | {fnum(r['r0_P'])} | {window} | {fnum(r['cech_onset_F2'])} | {birth} | {r['package_points_outside_Y']}/{r['length']} | {r['agreement_cech']} | {r['agreement_package_radius_2r']} | {r['agreement_package_radius_r']} |")
        lines.append("")
    with open(os.path.join(analysis, f"tables_{args.space_name}.md"), "w") as fh:
        fh.write("\n".join(lines))
    n_valid = sum(r["corollary_applies"] for r in rows)
    print(f"{len(rows)} rows, corollary applies in {n_valid}; Cech agreement counts:", {v: sum(r['agreement_cech'] == v for r in rows) for v in ('yes', 'no', 'window empty')})
    print("package (radius = 2r) agreement counts:", {v: sum(r['agreement_package_radius_2r'] == v for r in rows) for v in ('yes', 'no', 'window empty', 'package error')})
    print("package (radius = r) agreement counts:", {v: sum(r['agreement_package_radius_r'] == v for r in rows) for v in ('yes', 'no', 'window empty', 'package error')})


if __name__ == "__main__":
    main()
