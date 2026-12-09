#!/usr/bin/env python3
"""Runs T1 (consecutive_report.jl, unchanged) on every lift of the E4 signature runs, one Julia process at a time.

For each lift and each metric constant C used by E4 (C = 1 for all lifts, C = 0.2 for the spacing-0.005 lifts of periods 1, 2 and 4) the reported radii are collected from the stored E4 outputs: every stored birth of the trajectory (births.csv, all boxsizes and fields), every stored integer-bar birth up to 0.1 (integer_bars.csv), and for the tiled subsegment lifts the two reported thresholds 0.04 and 0.15 and every positive stored birth up to 0.15. The radius grid passed to T1 is the stored E4 grid of boxsize 0.45 (201 radii on [0, min(0.45, C)]); the per-boxsize grids are evaluated later from consecutive_distances.csv.

Outputs: E4/lifts/<lift>/T1_C<c>/ (T1 files) and report_radii_C<c>.txt.
"""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
JL = ["/home/bernardo/.juliaup/bin/julia", f"--project={CODE}/period_doubling/julia"]
AUD = CODE / "experiments_planned/curve_hypothesis_audit"
E4 = CODE / "experiments_planned/outputs/period_family_common_tube_2026-11-17"
OUT = CODE / "experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E4/lifts"

# lift label -> (positions/tangents base path, list of (C tag, C, [(births csv, integer csv, trajectory)]))
L005 = E4 / "lifts_spacing0p005"
L01 = E4 / "lifts_spacing0p01_period8"
S1 = E4 / "signatures_C1"
S02 = E4 / "signatures_C0p2"


def sig(prefix_dir, prefix, traj):
    return (prefix_dir / f"{prefix}_births.csv", prefix_dir / f"{prefix}_integer_bars.csv", traj)


LIFTS = {
    "spacing0p005__compass_slope4p00_period1_orbit_corner_filled": (L005 / "compass_slope4p00_period1_orbit_corner_filled", [
        ("C1", 1.0, [sig(S1, "slope4p00_period1", "period1"), sig(S1, "slope4p00_period1_more_boxsizes", "period1")]),
        ("C0p2", 0.2, [sig(S02, "slope4p00_period1", "period1")])]),
    "spacing0p005__compass_slope4p75_period1_orbit_corner_filled": (L005 / "compass_slope4p75_period1_orbit_corner_filled", [
        ("C1", 1.0, [sig(S1, "slope4p75_period2", "period1")]),
        ("C0p2", 0.2, [sig(S02, "slope4p75_period2", "period1")])]),
    "spacing0p005__compass_slope4p75_period2_orbit_corner_filled": (L005 / "compass_slope4p75_period2_orbit_corner_filled", [
        ("C1", 1.0, [sig(S1, "slope4p75_period2", "daughter")]),
        ("C0p2", 0.2, [sig(S02, "slope4p75_period2", "daughter")])]),
    "spacing0p005__compass_slope5p00_period1_orbit_corner_filled": (L005 / "compass_slope5p00_period1_orbit_corner_filled", [
        ("C1", 1.0, [sig(S1, "slope5p00_period4", "period1")]),
        ("C0p2", 0.2, [sig(S02, "slope5p00_period4", "period1")])]),
    "spacing0p005__compass_slope5p00_period4_orbit_corner_filled": (L005 / "compass_slope5p00_period4_orbit_corner_filled", [
        ("C1", 1.0, [sig(S1, "slope5p00_period4", "daughter")]),
        ("C0p2", 0.2, [sig(S02, "slope5p00_period4", "daughter")])]),
    "spacing0p01_period8__compass_slope5p02_period1_orbit_corner_filled": (L01 / "compass_slope5p02_period1_orbit_corner_filled", [
        ("C1", 1.0, [sig(S1, "slope5p02_period8", "period1")])]),
    "spacing0p01_period8__compass_slope5p02_period8_orbit_corner_filled": (L01 / "compass_slope5p02_period8_orbit_corner_filled", [
        ("C1", 1.0, [sig(S1, "slope5p02_period8", "daughter")])]),
}
TILED = {
    "tiled_spacing0p02__compass_slope4p75_period2_orbit_8_periods": (E4 / "tiled_lifts_spacing0p02/compass_slope4p75_period2_orbit_8_periods", E4 / "subsegments_C1/slope4p75_period2_subsegments.csv"),
    "tiled_spacing0p02__compass_slope5p00_period4_orbit_5_periods": (E4 / "tiled_lifts_spacing0p02/compass_slope5p00_period4_orbit_5_periods", E4 / "subsegments_C1/slope5p00_period4_subsegments.csv"),
}


def births_of(path, traj):
    out = set()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["trajectory"] != traj or not r["births"]:
                continue
            out.update(float(x) for x in r["births"].split(";"))
    return out


def int_births_of(path, traj, cap=0.1):
    out = set()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["trajectory"] == traj and float(r["birth"]) <= cap:
                out.add(float(r["birth"]))
    return out


def run_t1(label, base, ctag, C, radii, grid_rmax):
    d = OUT / label
    out = d / f"T1_{ctag}"
    if out.exists():
        print(f"exists, skipped: {out}", flush=True)
        return 0
    rr = ",".join(repr(r) for r in sorted(radii))
    (d / f"report_radii_{ctag}.txt").write_text(rr + "\n")
    cmd = JL + [str(AUD / "consecutive_report.jl"), "--positions", f"{base}_positions.csv", "--tangents", f"{base}_tangents.csv",
                "--boxsize", "0.45", "--sb-radius", "1", "--C", str(C), "--stride", "1", "--report-radii", rr,
                "--r-max", str(grid_rmax), "--r-subdivisions", "201", "--edges", str(d / "edges_stride1.csv"),
                "--out-dir", str(out), "--label", f"{label}_{ctag}"]
    print(" ".join(cmd[:3]), "...", label, ctag, flush=True)
    return subprocess.call(cmd)


def main() -> int:
    os.environ["JULIA_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    rc = 0
    for label, (base, specs) in LIFTS.items():
        for ctag, C, files in specs:
            radii = set()
            for bfile, ifile, traj in files:
                radii |= births_of(bfile, traj)
                radii |= int_births_of(ifile, traj)
            rc |= run_t1(label, base, ctag, C, radii, min(0.45, C))
    for label, (base, subseg) in TILED.items():
        radii = {0.04, 0.15}
        with open(subseg) as fh:
            for r in csv.DictReader(fh):
                if r["births"]:
                    radii.update(float(x) for x in r["births"].split(";") if 0 < float(x) <= 0.15)
        rc |= run_t1(label, base, "C1", 1.0, radii, 0.45)
    print("exit code", rc)
    return rc


if __name__ == "__main__":
    sys.exit(main())
