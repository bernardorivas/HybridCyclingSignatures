#!/usr/bin/env python
"""Markdown tables of the Hausdorff errors against h, m, eta, and sigma, and of the learned arm, on the full-cycle segment.

Usage (from code/):
  .venv/bin/python experiments_planned/integrate_fire_benchmark/write_error_tables.py --out-dir <dir> [--analysis-dir analysis]

Reads <dir>/cases.csv, <dir>/config.json, <dir>/<analysis-dir>/hausdorff.csv and hausdorff_secondary_C.csv. Writes <dir>/<analysis-dir>/tables_errors.md. Every entry is the computed lower value eps of d_H(A, P); the upper value adds the discretization error stored in the column discretization_error.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os

RHO = 1.0 / math.pi
SEGMENT = "a1.00"


def read_table(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def fmt(value):
    return f"{float(value):.4g}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--analysis-dir", default="analysis")
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    analysis = os.path.join(out, args.analysis_dir)
    with open(os.path.join(out, "config.json")) as fh:
        config = json.load(fh)
    C = config["C"]
    lip = max(1.0, math.pi * C)
    cases = {c["case"]: c for c in read_table(os.path.join(out, "cases.csv"))}
    haus = {h["case"]: h for h in read_table(os.path.join(analysis, "hausdorff.csv")) if h["segment_id"] == SEGMENT}
    second = {h["case"]: h for h in read_table(os.path.join(analysis, "hausdorff_secondary_C.csv"))}
    delta = float(next(iter(haus.values()))["discretization_error"])
    lines = [f"Full-cycle segment `{SEGMENT}`, computed lower value of d_H(A, P), C = {C:.6g} unless stated. Discretization error of the distance from A to a cloud: {delta:.3g}.", ""]

    lines += ["**Against h**", ""]
    rows = []
    for N in config["N_list"]:
        h = 2.0 / N
        tag = f"N{N:04d}"
        rows.append([str(N), fmt(h)] + [fmt(haus[c]["eps"]) for c in (f"a1_raw_within_{tag}", f"a1_raw_across_{tag}", f"a2_exact_{tag}", f"a6_fd_{tag}", f"a5_fd_{tag}", f"a5_field_{tag}")]
                    + [fmt(haus[f"a5_fd_{tag}"]["eps_learned_trace_filled"]), fmt(haus[f"a5_field_{tag}"]["eps_learned_trace_filled"]), fmt(0.5 * lip * h), fmt(h), fmt(2.0 * C * math.pi * h), fmt(second[f"a2_exact_{tag}"]["eps"]), fmt(second[f"a6_fd_{tag}"]["eps"])])
    lines += table(["N", "h", "raw within", "raw across", "exact dirs", "FD dirs", "learned FD vs A", "learned field vs A", "learned FD vs own trace", "learned field vs own trace", "max{1, pi C} h/2", "V h", "2CAh/v_min", "exact dirs, C=0.1", "FD dirs, C=0.1"], rows)

    lines += ["**Against m** (retraction applied, eta = 0)", ""]
    rows = [[str(m), fmt(haus[f"a3_cylinder_m{m:04d}"]["eps"]), fmt(0.5 * lip / m), fmt(2.0 * RHO * math.sin(math.pi / (4.0 * m)))] for m in config["m_list"]]
    lines += table(["m", "eps", "max{1, pi C} ell/(2m)", "2 rho sin(pi/(4m))"], rows)

    lines += [f"**Against eta** (m = {config['event_m']})", ""]
    rows = []
    for eta in config["eta_list"]:
        tag = f"{eta:.3f}".replace(".", "p")
        rows.append([fmt(eta)] + [fmt(haus[f"a3_{b}_eta{tag}"]["eps"]) for b in ("retraction", "rotation", "translation")] + [fmt(2.0 * RHO * math.sin(math.pi * eta / 4.0)), fmt(lip * (eta + 0.5 / config["event_m"]))])
    lines += table(["eta", "retraction", "rotated bridge", "translated bridge", "2 rho sin(pi eta/4)", "max{1, pi C}(eta + ell/(2m))"], rows)

    lines += ["**Noise** (bound = noise-free upper value + max{sigma, 4 C sigma / c_h}, c_h = 2 rho sin(pi h/2) the chord of one step)", ""]
    header = ["sigma"]
    for N in config["noise_N"]:
        header += [f"eps, h={2.0 / N:.4g}", "4 C sigma/c_h", "bound"]
    rows = []
    for sigma in config["sigma_list"]:
        tag = f"{sigma:.4f}".replace(".", "p")
        row = [fmt(sigma)]
        for N in config["noise_N"]:
            chord = 2.0 * RHO * math.sin(math.pi / N)
            clean = float(haus[f"a6_fd_N{N:04d}"]["eps_upper"])
            term = 4.0 * C * sigma / chord
            row += [fmt(haus[f"a4_noise_N{N:04d}_sigma{tag}"]["eps"]), fmt(term), fmt(clean + max(sigma, term))]
        rows.append(row)
    lines += table(header, rows)
    lines += ["Noise-free values (finite differences): " + ", ".join(f"{fmt(haus[f'a6_fd_N{N:04d}']['eps'])} at h={2.0 / N:.4g}" for N in config["noise_N"]) + ".", ""]

    prefixes = sorted({c.split("_")[0] for c, v in cases.items() if v["arm"] == "5"})
    for prefix in prefixes:
        checkpoint = next(v["variant"] for c, v in cases.items() if c.startswith(prefix + "_"))
        lines += [f"**Learned arm, `{checkpoint}`** (own trace: the trace of the learned map; filled: with the arcs of directions at the two seams)", ""]
        rows = []
        for N in config["N_list"]:
            tag = f"N{N:04d}"
            row = [str(N)] + [fmt(haus[f"{prefix}_{d}_{tag}"]["eps"]) for d in ("fd", "field", "autodiff")]
            for d in ("fd", "field", "autodiff"):
                row += [fmt(haus[f"{prefix}_{d}_{tag}"]["eps_learned_trace_filled"]), fmt(haus[f"{prefix}_{d}_{tag}"]["eps_learned_trace_plain"])]
            rows.append(row)
        lines += table(["N", "FD vs A", "field vs A", "autodiff vs A", "FD vs own trace, filled", "FD vs own trace, not filled", "field vs own trace, filled", "field vs own trace, not filled", "autodiff vs own trace, filled", "autodiff vs own trace, not filled"], rows)

    path = os.path.join(analysis, "tables_errors.md")
    with open(path, "w") as fh:
        fh.write("\n".join(lines))
    print("wrote", path)


if __name__ == "__main__":
    main()
