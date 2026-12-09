#!/usr/bin/env python3
"""Figures for the period family in a common tube.

rank_vs_threshold_<C>.png      cycling rank against the distance threshold t, one row per regime and one column per field, in Y_U at the smallest boxsize of the scan with beta_1(Y_U) = 1
orbits.png                     the period-m orbit and the period-1 orbit at the same slope, two state projections per regime
strand_separation.png          per-sample strand separation by level along the period-m lift

Colors are from the Okabe-Ito palette, as in the other figures of the repository.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import compass_model as cm

DEFAULT_ROOT = cm.CODE_ROOT / "experiments_planned" / "outputs" / "period_family_common_tube_2026-11-17"
BLUE, VERMILLION, GREEN, GRAY, INK = "#0072B2", "#D55E00", "#009E73", "#8a8a8a", "#222222"
SLOPE_TAG = {"period1": "slope4p00", "period2": "slope4p75", "period4": "slope5p00", "period8": "slope5p02"}
SLOPE = {"period1": 4.00, "period2": 4.75, "period4": 5.00, "period8": 5.02}
PERIOD = {"period1": 1, "period2": 2, "period4": 4, "period8": 8}

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "axes.edgecolor": "#555555",
        "savefig.dpi": 200,
        "figure.facecolor": "white",
    }
)


def read_csv(path: Path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


def step_curve(births, t_lo, t_hi):
    births = sorted(b for b in births if b <= t_hi)
    xs, ys = [t_lo], [sum(1 for b in births if b <= t_lo)]
    for b in births:
        if b <= t_lo:
            continue
        xs += [b, b]
        ys += [ys[-1], ys[-1] + 1]
    xs.append(t_hi)
    ys.append(ys[-1])
    return xs, ys


def plot_rank(root: Path, sig_dir: str, regimes, sep: dict, out: Path, c_label: str):
    fields = ("F2", "F43", "F3")
    available = [r for r in regimes if (root / sig_dir / f"{SLOPE_TAG[r]}_{r}_tube.csv").exists()]
    if not available:
        return
    fig, axes = plt.subplots(len(available), 3, figsize=(7.2, 1.55 * len(available) + 0.5), squeeze=False, sharex=True, sharey=True)
    for i, regime in enumerate(available):
        prefix = f"{SLOPE_TAG[regime]}_{regime}"
        tube = read_csv(root / sig_dir / f"{prefix}_tube.csv")
        births = read_csv(root / sig_dir / f"{prefix}_births.csv")
        ones = [t for t in tube if t["beta1_union_tube"] == "1"]
        if not ones:
            for ax in axes[i]:
                ax.text(0.5, 0.5, "no boxsize with beta_1 = 1", transform=ax.transAxes, ha="center", color=INK)
            continue
        b = min(ones, key=lambda t: float(t["boxsize"]))["boxsize"]
        rows = [r for r in births if r["boxsize"] == b and r["admissible"] == "true"]
        r_max = float(rows[0]["r_max"])
        for j, field in enumerate(fields):
            ax = axes[i, j]
            for name, color, style, label in (("daughter", BLUE, "-", f"period {PERIOD[regime]}"), ("period1", VERMILLION, (0, (4, 2)), "period 1")):
                sel = [r for r in rows if r["trajectory"] == name and r["field"] == field]
                if not sel:
                    continue
                values = [float(v) for v in sel[0]["births"].split(";") if v]
                xs, ys = step_curve(values, 2e-3, r_max)
                ax.plot(xs, ys, color=color, linestyle=style, linewidth=1.6, label=label)
            if regime in sep:
                marks = [(sep[regime]["min_strand_separation"], "s"), (sep[regime]["min_odd_lag_separation"], "s odd")]
                if abs(marks[0][0] - marks[1][0]) < 1e-12:
                    marks = marks[:1]
                for value, text in marks:
                    ax.axvline(value, color=GRAY, linewidth=0.7, zorder=0)
                    if j == 0:
                        ax.text(value, 1.08, text, color=INK, ha="center", va="bottom", fontsize=6.5, transform=ax.get_xaxis_transform())
            ax.set_xscale("log")
            ax.set_ylim(-0.15, 1.3)
            ax.set_yticks([0, 1])
            if i == 0:
                ax.set_title(field.replace("F", "F_"), fontsize=8, pad=12)
            if j == 0:
                ax.set_ylabel(f"{SLOPE[regime]:.2f} deg\nb = {b}\nrank", fontsize=7)
            if i == len(available) - 1:
                ax.set_xlabel("distance threshold t")
        handles, labels = axes[i, 0].get_legend_handles_labels()
        axes[i, 2].legend(handles, labels, frameon=False, fontsize=6.5, loc="lower right", handlelength=2.4)
    fig.suptitle(f"Cycling rank in the common tube, {c_label}", fontsize=8.5, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def plot_orbits(root: Path, regimes, out: Path):
    data = json.loads((root / "orbits" / "orbits.json").read_text())
    fig, axes = plt.subplots(len(regimes), 2, figsize=(6.4, 2.1 * len(regimes)), squeeze=False)
    projections = ((0, 2, "theta_ns", "dtheta_ns"), (1, 3, "theta_s", "dtheta_s"))
    for i, regime in enumerate(regimes):
        entry = data["regimes"][regime]
        phi = entry["phi"]
        series = [("period1_orbit", VERMILLION, "period 1", 1.0)]
        if "daughter_orbit" in entry:
            series.insert(0, ("daughter_orbit", BLUE, f"period {entry['daughter_orbit']['m']}", 1.2))
        for key, color, label, width in series:
            record = entry[key]
            arcs = cm.orbit_arcs(np.array(record["y_star"]), phi, record["m"])
            for k, arc in enumerate(arcs):
                t = np.linspace(0.0, arc["tau"], 400)
                x = arc["sol"](t)
                nxt = arcs[(k + 1) % len(arcs)]["x_plus"]
                for j, (a, b, _, _) in enumerate(projections):
                    axes[i, j].plot(x[a], x[b], color=color, linewidth=width, label=label if k == 0 else None)
                    axes[i, j].plot([arc["x_minus"][a], nxt[a]], [arc["x_minus"][b], nxt[b]], color=color, linewidth=0.5, linestyle=(0, (1, 2)))
        for j, (_, _, xl, yl) in enumerate(projections):
            axes[i, j].set_xlabel(xl)
            axes[i, j].set_ylabel(yl)
        axes[i, 0].set_title(f"{entry['phi_deg']:.2f} deg", fontsize=8, loc="left")
        axes[i, 1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def plot_separation(root: Path, sep_dir: str, regimes, bounds: dict, out: Path):
    available = [r for r in regimes if r != "period1" and (root / sep_dir / f"strand_separation_{r}.npz").exists()]
    if not available:
        return
    fig, axes = plt.subplots(len(available), 1, figsize=(6.8, 1.9 * len(available) + 0.3), squeeze=False)
    colors = (BLUE, VERMILLION, GREEN)
    for i, regime in enumerate(available):
        m = PERIOD[regime]
        ax = axes[i, 0]
        with np.load(root / sep_dir / f"strand_separation_{regime}.npz") as z:
            phase = z["phase"]
            lag = z["lag_distance_C1.0"]
        levels = sorted({(k & -k).bit_length() - 1 for k in range(1, m)}, reverse=True)
        step = max(1, len(phase) // 6000)
        for color, level in zip(colors, levels):
            lags = [k for k in range(1, m) if (k & -k).bit_length() - 1 == level]
            values = np.min(lag[:, lags], axis=1)
            name = "odd lags" if level == 0 else f"{'lag' if len(lags) == 1 else 'lags'} {', '.join(map(str, lags))}"
            ax.plot(phase[::step], values[::step], color=color, linewidth=0.9, label=name)
        for key, text in ((("data", regime, "yes", 1, 1.0), "h, dt = 0.02"), (("data_fine", regime, "yes", 1, 1.0), "h, dt = 0.005")):
            if key in bounds:
                ax.axhline(bounds[key], color=GRAY, linewidth=0.7, zorder=0)
                ax.text(m * 1.005, bounds[key], text, color=INK, fontsize=6.5, va="center")
        ax.set_yscale("log")
        ax.set_xlim(0, m)
        ax.set_ylabel(f"{SLOPE[regime]:.2f} deg\nseparation")
        ax.legend(frameon=False, fontsize=6.5, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.22))
    axes[-1, 0].set_xlabel("phase along the period-m lift (strides)")
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--fig-dir", type=Path, required=True)
    parser.add_argument("--regimes", default="period1,period2,period4,period8")
    parser.add_argument("--separation-dir", default="strand_separation_spacing0p001_band0p1")
    args = parser.parse_args()
    regimes = [r.strip() for r in args.regimes.split(",")]
    args.fig_dir.mkdir(parents=True, exist_ok=True)
    targets = [args.fig_dir / name for name in ("rank_vs_threshold_C1.png", "rank_vs_threshold_C0p2.png", "orbits.png", "strand_separation.png")]
    # Existing figures are kept: a figure is drawn only if its file is missing.
    missing = [not path.exists() for path in targets]

    bounds = {}
    path = args.root / "archive_resolution_bounds" / "archive_resolution_bounds.csv"
    if path.exists():
        for r in read_csv(path):
            bounds[(r["dataset"], r["regime"], r["corner_filling"], int(r["stride"]), float(r["C"]))] = float(r["h"])
    for sig_dir, c_tag, c_label, out in (("signatures_C1", "C1.0", "C = 1", targets[0]), ("signatures_C0p2", "C0.2", "C = 0.2", targets[1])):
        if out.exists():
            continue
        sep = {}
        for regime in regimes:
            p = args.root / args.separation_dir / f"strand_separation_{regime}.json"
            if p.exists():
                d = json.loads(p.read_text())
                if f"min_strand_separation_{c_tag}" in d:
                    sep[regime] = {"min_strand_separation": d[f"min_strand_separation_{c_tag}"], "min_odd_lag_separation": d[f"min_odd_lag_separation_{c_tag}"]}
        if (args.root / sig_dir).exists():
            plot_rank(args.root, sig_dir, regimes, sep, out, c_label)
    if missing[2]:
        plot_orbits(args.root, regimes, targets[2])
    if missing[3]:
        plot_separation(args.root, args.separation_dir, regimes, bounds, targets[3])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
