#!/usr/bin/env python3
"""Collect the outputs of steps A to E into Markdown tables and one JSON file.

Reads only files written by the other scripts of this folder. Every number in the tables is copied from one of those files.
"""
from __future__ import annotations

import argparse
import csv
import json
from math import gcd
from pathlib import Path

import numpy as np

CODE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ROOT = CODE_ROOT / "experiments_planned" / "outputs" / "period_family_common_tube_2026-11-17"
SLOPE_TAG = {"period1": "slope4p00", "period2": "slope4p75", "period4": "slope5p00", "period8": "slope5p02", "chaos": "slope5p20"}
PERIOD = {"period1": 1, "period2": 2, "period4": 4, "period8": 8}


def read_csv(path: Path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def fmt(x, digits=6):
    if x is None:
        return "n/a"
    return f"{float(x):.{digits}g}"


def orbit_table(root: Path) -> list:
    rows = read_csv(root / "orbits" / "orbit_table.csv")
    lines = ["| regime | slope (deg) | orbit | period T (s) | stored T (s) | closure error | guard residual | multipliers of the Poincare map (m-th iterate for the period-m orbit) |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        stored = r["stored_period"] if r["stored_period"] not in ("", "None") else "n/a"
        lines.append(
            f"| {r['regime']} | {float(r['phi_deg']):.2f} | {r['orbit']} | {float(r['period']):.9f} | {stored} | {float(r['closure_error_state']):.2e} | {float(r['guard_residual_max']):.1e} | {r['multipliers']} |"
        )
    return lines


def archive_bounds(root: Path) -> dict:
    out = {}
    for r in read_csv(root / "archive_resolution_bounds" / "archive_resolution_bounds.csv"):
        out[(r["dataset"], r["regime"], r["corner_filling"], int(r["stride"]), float(r["C"]))] = (float(r["h"]), r["pair_kinds"])
    return out


def separation_tables(root: Path, sep_dirs: dict, lift_dirs: dict, bounds: dict) -> tuple:
    """Separation against resolution. ``sep_dirs[regime]`` is the strand-separation folder used for that regime."""
    summary = {}
    head = (
        "| regime | min strand separation s | s/2 | min odd-lag separation | data, no fill, stride 1 / 2 | data, corner filled, stride 1 / 2 | data_fine, no fill, stride 1 / 2 | data_fine, corner filled, stride 1 / 2 | dense lift |"
    )
    lines = {}
    for c in (1.0, 0.2):
        lines[c] = [head, "|---|---|---|---|---|---|---|---|---|"]
    level_lines = ["| regime | C | level (lags) | min | 5% | median | max | where the minimum is attained |", "|---|---|---|---|---|---|---|---|"]
    directed_lines = ["| regime | C | sup over A of d(a, Gamma_1) | attained at | sup over Gamma_1 of d(y, A) | median d(a, Gamma_1) | winding number | largest phase step |", "|---|---|---|---|---|---|---|---|"]
    kind_names = {0: "arc", 1: "bridge", 2: "corner"}
    window_lines = ["| regime | C | sampling | h | h < s (threshold window h <= t < s) | h < s/2 (window h <= r < s/2) | h < min odd-lag separation |", "|---|---|---|---|---|---|---|"]
    for regime, sep_dir in sep_dirs.items():
        path = root / sep_dir / f"strand_separation_{regime}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        with np.load(path.with_suffix(".npz")) as z:
            per_sample = {key: z[key] for key in z.files if key.startswith("dist_daughter_to_period1") or key in ("phase", "kind")}
        lift_summary = json.loads((root / lift_dirs[regime] / "lift_summary.json").read_text())
        dense = next(r for r in lift_summary if r["regime"] == regime and r["orbit"] != "period1" and r["variant"] == "corner_filled")
        summary[regime] = {"source": str(path), "m": data["m"]}
        for c in (1.0, 0.2, 0.0):
            tag = f"C{c}"
            s = data[f"min_strand_separation_{tag}"]
            odd = data[f"min_odd_lag_separation_{tag}"]
            summary[regime][tag] = {
                "min_strand_separation": s,
                "min_odd_lag_separation": odd,
                "levels": {lvl: v["q000"] for lvl, v in data[f"level_{tag}"].items()},
                "sup_daughter_to_period1": data[f"sup_daughter_to_period1_{tag}"],
                "sup_period1_to_daughter": data[f"sup_period1_to_daughter_{tag}"],
                "winding_number": data[f"winding_number_{tag}"],
            }
            label_c = "0 (position only)" if c == 0 else fmt(c, 3)
            i_sup = int(np.argmax(per_sample[f"dist_daughter_to_period1_{tag}"]))
            where_sup = f"{kind_names[int(per_sample['kind'][i_sup])]} sample at phase {per_sample['phase'][i_sup]:.4f}"
            directed_lines.append(
                f"| {regime} | {label_c} | {fmt(data[f'sup_daughter_to_period1_{tag}'])} | {where_sup} | {fmt(data[f'sup_period1_to_daughter_{tag}'])} | {fmt(data[f'daughter_to_period1_distribution_{tag}']['q050'])} | {data[f'winding_number_{tag}']:.6f} | {fmt(data[f'winding_max_phase_step_{tag}'], 3)} |"
            )
            for lvl, v in data[f"level_{tag}"].items():
                lags = v["lags"]
                k0 = min(lags, key=lambda k: data[f"lag_{tag}"][str(k)]["q000"])
                where = data[f"lag_{tag}"][str(k0)]
                level_lines.append(
                    f"| {regime} | {label_c} | {lvl} ({', '.join(map(str, lags))}) | {fmt(v['q000'])} | {fmt(v['q005'])} | {fmt(v['q050'])} | {fmt(v['q100'])} | lag {k0}, {where['argmin_kind']} sample at phase {where['argmin_phase']:.4f} |"
                )
            if c == 0.0:
                continue
            cells = []
            samplings = []
            for dataset in ("data", "data_fine"):
                for fill in ("no", "yes"):
                    h1 = bounds[(dataset, regime, fill, 1, c)][0]
                    h2 = bounds[(dataset, regime, fill, 2, c)][0]
                    cells.append(f"{fmt(h1, 4)} / {fmt(h2, 4)}")
                    name = f"{dataset}, {'corner filled' if fill == 'yes' else 'no fill'}"
                    samplings += [(f"{name}, stride 1", h1), (f"{name}, stride 2", h2)]
            h_dense = dense["h_C1"] if c == 1.0 else dense["h_C0p2"]
            samplings.append((f"dense lift, spacing {dense['h_C1']:.3g}", h_dense))
            lines[c].append(f"| {regime} | {fmt(s)} | {fmt(s / 2)} | {fmt(odd)} | " + " | ".join(cells) + f" | {fmt(h_dense, 4)} |")
            for name, h in samplings:
                window_lines.append(f"| {regime} | {fmt(c, 3)} | {name} | {fmt(h, 4)} | {'yes' if h < s else 'no'} | {'yes' if h < s / 2 else 'no'} | {'yes' if h < odd else 'no'} |")
    return lines, level_lines, directed_lines, window_lines, summary


def tube_tables(root: Path, sig_dir: str, prefixes: dict, lift_counts: dict) -> tuple:
    lines = [
        "| regime | boxsize | beta_1(Y_1) | daughter samples in Y_1 | beta_1(Y_U) | r_max | integer class of the daughter loop | integer class of the period-1 loop | F_2 onset | F_43 onset | F_3 onset | F_43 vector, daughter / period 1 | period-1 loop onset (F_2, F_43, F_3) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    bars_lines = ["| regime | boxsize | birth t | index gap j - i | lag (index gap times m / N) | integer class |", "|---|---|---|---|---|---|"]
    summary = {}
    for regime, prefix_list in prefixes.items():
        m = PERIOD[regime]
        for prefix in prefix_list:
            tube_path = root / sig_dir / f"{prefix}_tube.csv"
            if not tube_path.exists():
                continue
            tube = read_csv(tube_path)
            births_path = root / sig_dir / f"{prefix}_births.csv"
            tube_only = (not births_path.exists()) or len(read_csv(births_path)) == 0
            births = [] if tube_only else read_csv(births_path)
            bars = [] if tube_only else read_csv(root / sig_dir / f"{prefix}_integer_bars.csv")
            for t in tube:
                b = t["boxsize"]
                if t["beta1_union_tube"] == "NA":
                    lines.append(f"| {regime} | {b} | skipped (too many boxes: {t['n_boxes_union']}) | | | | | | | | | | |")
                    continue
                if tube_only:
                    cover = f"{t['daughter_samples_covered']}/{t['daughter_samples']}" if m > 1 else "n/a"
                    lines.append(f"| {regime} | {b} | {t['beta1_period1_tube']} | {cover} | {t['beta1_union_tube']} | signatures not computed | | | | | | | |")
                    continue
                sel = [r for r in births if r["boxsize"] == b and r["admissible"] == "true"]
                onset = {}
                vector = {}
                for r in sel:
                    key = (r["trajectory"], r["field"])
                    values = [float(v) for v in r["births"].split(";") if v]
                    onset[key] = values[0] if values else None
                    # Independent vectors are separated by "|" in the CSV; a table cell cannot contain that character.
                    vector[key] = r["cycling_vectors"].replace("|", " and ")
                r_max = sel[0]["r_max"] if sel else "n/a"
                bsel = [r for r in bars if r["boxsize"] == b and r["admissible"] == "true"]

                def loop_class(name):
                    cand = [r for r in bsel if r["trajectory"] == name]
                    if not cand:
                        return "n/a"
                    full = max(cand, key=lambda r: int(r["index_gap"]))
                    return full["annotation"]

                traj = "daughter" if m > 1 else "period1"
                cover = f"{t['daughter_samples_covered']}/{t['daughter_samples']}" if m > 1 else "n/a"

                def o(name, field):
                    v = onset.get((name, field))
                    return fmt(v) if v is not None else "none"

                wide = int(t["beta1_union_tube"]) > 4
                class_a = "n/a" if m == 1 else (f"vector of length {t['beta1_union_tube']}" if wide else loop_class(traj))
                class_1 = f"vector of length {t['beta1_union_tube']}" if wide else loop_class("period1")
                vectors = "omitted" if wide else f"{vector.get((traj, 'F43'), '')} / {vector.get(('period1', 'F43'), '')}"
                lines.append(
                    f"| {regime} | {b} | {t['beta1_period1_tube']} | {cover} | {t['beta1_union_tube']} | {r_max} | {class_a} | {class_1} | "
                    f"{o(traj, 'F2')} | {o(traj, 'F43')} | {o(traj, 'F3')} | {vectors} | {o('period1', 'F2')}, {o('period1', 'F43')}, {o('period1', 'F3')} |"
                )
                if t["beta1_union_tube"] == "1":
                    n = lift_counts.get((regime, traj))
                    entry = {"boxsize": float(b), "r_max": float(r_max), "onset": {f"{k[0]}_{k[1]}": v for k, v in onset.items()}, "bars": []}
                    g = 0
                    index_steps = []
                    unit = None
                    p1 = [r for r in bsel if r["trajectory"] == "period1"]
                    if p1:
                        unit = abs(int(max(p1, key=lambda r: int(r["index_gap"]))["annotation"]))
                    for r in sorted([r for r in bsel if r["trajectory"] == traj], key=lambda r: float(r["birth"])):
                        a = int(r["annotation"])
                        lag = int(r["index_gap"]) * m / n if n else float("nan")
                        bars_lines.append(f"| {regime} | {b} | {fmt(r['birth'])} | {r['index_gap']} | {lag:.3f} | {a} |")
                        entry["bars"].append({"birth": float(r["birth"]), "index_gap": int(r["index_gap"]), "lag": lag, "annotation": a})
                        new_g = gcd(g, abs(a))
                        if new_g != g:
                            index_steps.append((float(r["birth"]), new_g))
                        g = new_g
                    entry["gcd_steps"] = index_steps
                    entry["period1_class_abs"] = unit
                    summary.setdefault(regime, []).append(entry)
    return lines, bars_lines, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out-name", default="tables")
    parser.add_argument("--out-dir", type=Path, default=None, help="default: --root")
    parser.add_argument("--regimes", default="period1,period2,period4,period8")
    args = parser.parse_args()
    root = args.root
    regimes = [r.strip() for r in args.regimes.split(",")]
    out_dir = args.out_dir if args.out_dir is not None else root
    out_dir.mkdir(parents=True, exist_ok=True)
    out_md = out_dir / f"{args.out_name}.md"
    out_json = out_dir / f"{args.out_name}.json"
    for p in (out_md, out_json):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")

    md = ["# Period family in a common tube: tables", "", "## Orbits", ""]
    md += orbit_table(root)

    bounds = archive_bounds(root)
    sep_dirs = {r: "strand_separation_spacing0p001_band0p1" for r in regimes if r != "period1"}
    lift_dirs = {r: "lifts_spacing0p001" for r in regimes if r != "period1"}
    sep_lines, level_lines, directed_lines, window_lines, sep_summary = separation_tables(root, sep_dirs, lift_dirs, bounds)
    for c in (1.0, 0.2):
        md += ["", f"## Strand separation against the curve-resolution bound h, C = {c:g}", "", "Columns 5 to 9 are h (maximum consecutive d_C distance) of each sampling.", ""]
        md += sep_lines[c]
    md += ["", "## Windows", ""] + window_lines
    md += ["", "## Strand separation by level", "", "Level = 2-adic valuation of the lag. The lag m/2 joins the finest sub-strands and odd lags (level 0) join the coarsest ones.", ""] + level_lines
    md += ["", "## Directed distances to the period-1 lift and winding number", ""] + directed_lines

    md += ["", "## Period-1 orbit archive bounds (regime period1 has no daughter)", "", "| dataset | corner filling | stride | C | h | pair |", "|---|---|---|---|---|---|"]
    for key, (h, kinds) in bounds.items():
        if key[1] == "period1":
            md.append(f"| {key[0]} | {key[2]} | {key[3]} | {key[4]:g} | {fmt(h, 5)} | {kinds} |")

    lift_counts = {}
    for folder in ("lifts_spacing0p005", "lifts_spacing0p005_period8", "lifts_spacing0p01_period8"):
        path = root / folder / "lift_summary.json"
        if path.exists():
            for r in json.loads(path.read_text()):
                if r["variant"] == "corner_filled":
                    lift_counts[(folder, r["regime"], "period1" if r["orbit"] == "period1" else "daughter")] = r["n_samples"]
    tube_summary = {}
    for sig_dir, title in (("signatures_C1", "C = 1"), ("signatures_C0p2", "C = 0.2")):
        if not (root / sig_dir).exists():
            continue
        prefixes = {r: [f"{SLOPE_TAG[r]}_{r}"] for r in regimes}
        prefixes["period1"].append("slope4p00_period1_more_boxsizes")
        if "period8" in prefixes:
            prefixes["period8"].append("slope5p02_period8_tube_only")
        counts = {}
        for r in regimes:
            folder = "lifts_spacing0p005"
            if r == "period8":
                folder = "lifts_spacing0p01_period8"
            for kind in ("period1", "daughter"):
                if (folder, r, kind) in lift_counts:
                    counts[(r, kind)] = lift_counts[(folder, r, kind)]
        lines, bars_lines, summary = tube_tables(root, sig_dir, prefixes, counts)
        tube_summary[sig_dir] = summary
        md += ["", f"## Common tube and cycling rank, {title}", "", "Y_1 is built from the period-1 lift, Y_U from the union with the daughter lift. Onsets are distance thresholds t (first birth of the signature over that field in Y_U); none means rank 0 up to r_max.", ""] + lines
        md += ["", f"## Integer classes of the components of the distance-matrix sublevel set at r_max, {title}, boxsizes with beta_1(Y_U) = 1", ""] + bars_lines

    out_md.write_text("\n".join(md) + "\n")
    out_json.write_text(json.dumps({"separation": sep_summary, "tube": tube_summary}, indent=1))
    print(f"wrote {out_md} and {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
