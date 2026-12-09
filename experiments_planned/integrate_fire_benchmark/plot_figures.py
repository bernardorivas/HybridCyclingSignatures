#!/usr/bin/env python
"""Figures of the integrate-and-fire benchmark.

Usage (from code/):
  .venv/bin/python experiments_planned/integrate_fire_benchmark/plot_figures.py --out-dir <dir> [--space-name tube] [--analysis-dir analysis] [--figures-dir figures]

Writes <dir>/<figures-dir>/{error_curves,error_curves_secondary_C,rank_one_intervals,rank_one_intervals_segment_lengths,clouds}.{pdf,png}. Panels carry a letter only; the note that reports the figures lists what each panel shows.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import integrate_fire as ifb

BLUE, VERMILLION, GREEN, ORANGE, SKY, PURPLE, BLACK, GRAY = "#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7", "#000000", "#7F7F7F"
STYLE = {
    "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 7.5, "legend.frameon": False, "axes.linewidth": 0.8, "lines.linewidth": 1.3, "lines.markersize": 4.5,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight",
}


def read_table(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


FIGURES_DIR = "figures"
ANALYSIS_DIR = "analysis"


def save(fig, out, name):
    os.makedirs(os.path.join(out, FIGURES_DIR), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, FIGURES_DIR, f"{name}.{ext}"))
    plt.close(fig)


def panel_letter(ax, k):
    ax.text(0.02, 1.02, f"({chr(ord('a') + k)})", transform=ax.transAxes, fontsize=8, va="bottom")


def error_curves(out, cases, haus, haus2, C):
    key = {(h["case"], h["segment_id"]): h for h in haus}
    lip = max(1.0, math.pi * C)  # Lipschitz constant of t -> (z(t), u(t)) into (Z_C, d_C)

    def series(arm, select=lambda c: True, x="h", y="eps", seg="a1.00"):
        pts = [(float(c[x]), float(key[(c["case"], seg)][y])) for c in cases if c["arm"] == arm and select(c) and key[(c["case"], seg)][y] != ""]
        pts.sort()
        return np.array(pts).T

    fig, axes = plt.subplots(1, 3, figsize=(10.2, 4.6))
    below = dict(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    for k, ax in enumerate(axes):
        panel_letter(ax, k)
    ax = axes[0]
    hh = np.array([2.0 / 512, 0.25])
    ax.plot(hh, 2.0 * C * ifb.ACCELERATION * hh / ifb.SPEED, color=GRAY, ls="--", lw=0.9, label=r"$2CAh/v_{\min}$")
    ax.plot(hh, ifb.SPEED * hh, color=GRAY, ls="-", lw=0.9, label=r"$Vh$")
    ax.plot(hh, 0.5 * lip * hh, color=GRAY, ls=":", lw=0.9, label=r"$\max\{V, CA/v_{\min}\}\,h/2$")
    for arm, sel, y, color, marker, label in [
        ("1", lambda c: c["variant"] == "differences within", "eps", BLACK, "x", "raw, within-arc differences"),
        ("2", lambda c: True, "eps", BLUE, "o", "suspended, exact directions"),
        ("6", lambda c: True, "eps", VERMILLION, "s", "suspended, finite differences"),
        ("5", lambda c: c["variant"] == "model.pt" and c["directions"] == "fd", "eps", GREEN, "^", "learned, finite differences"),
        ("5", lambda c: c["variant"] == "model.pt" and c["directions"] == "field", "eps", ORANGE, "v", "learned, field directions"),
    ]:
        xs, ys = series(arm, sel, y=y)
        ax.plot(xs, ys, color=color, marker=marker, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"mesh $h$")
    ax.set_ylabel(r"$d_H(A, P)$")
    ax.legend(**below)

    ax = axes[1]
    xs, ys = series("3", lambda c: c["variant"] == "cylinder mesh", x="m")
    mm = np.array([1.0, 128.0])
    ax.plot(mm, lip / (2.0 * mm), color=GRAY, ls="--", lw=0.9, label=r"$\max\{1, \pi C\}\,\ell/(2m)$")
    ax.axhline(0.5 * lip / 128.0, color=GRAY, ls=":", lw=0.9, label=r"flow mesh, $\max\{1, \pi C\}\,h/2$")
    ax.plot(xs, ys, color=BLUE, marker="o", label="exact cylinder, $m$ intervals")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel(r"cylinder intervals $m$")
    ax.set_ylabel(r"$d_H(A, P)$")
    ax.legend(**below)

    ax = axes[2]
    ee = np.array([0.005, 0.16])
    ax.plot(ee, lip * (ee + 1.0 / (2 * 128)), color=GRAY, ls="--", lw=0.9, label=r"$\max\{1, \pi C\}(\eta + \ell/(2m))$")
    ax.plot(ee, 0.5 * lip * ee, color=GRAY, ls="-.", lw=0.9, label=r"$\max\{1, \pi C\}\,\eta/2$")
    ax.axhline(lip / (2 * 128), color=GRAY, ls=":", lw=0.9, label=r"$L_G\omega_R(\eta) + \ell/(2m)$, $\omega_R = 0$")
    for variant, color, marker, label in [("retraction", BLUE, "o", "retraction applied"), ("rotation", GREEN, "^", r"no retraction, $E(x,s)=\rho e(\pi(x+s))$"), ("translation", VERMILLION, "s", r"no retraction, $E(x,s)=\bar E(1,s)+\bar E(x)-\bar E(1)$")]:
        xs, ys = series("3", lambda c, v=variant: c["variant"] == v and float(c["eta"]) > 0, x="eta")
        ax.plot(xs, ys, color=color, marker=marker, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"event error $\eta$")
    ax.set_ylabel(r"$d_H(A, P)$")
    ax.legend(**below)
    fig.tight_layout()
    save(fig, out, "error_curves")

    # Second tangent weight: suspended samples only.
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    C2 = float(haus2[0]["C"])
    key2 = {h["case"]: float(h["eps"]) for h in haus2}
    ax.plot(hh, np.maximum(ifb.SPEED * hh, 2.0 * C2 * ifb.ACCELERATION * hh / ifb.SPEED), color=GRAY, ls="--", lw=0.9, label=r"$\max\{Vh, 2CAh/v_{\min}\}$")
    ax.plot(hh, 0.5 * max(1.0, math.pi * C2) * hh, color=GRAY, ls=":", lw=0.9, label=r"$\max\{V, CA/v_{\min}\}\,h/2$")
    for arm, color, marker, label in [("2", BLUE, "o", "exact directions"), ("6", VERMILLION, "s", "finite differences")]:
        pts = sorted((float(c["h"]), key2[c["case"]]) for c in cases if c["arm"] == arm)
        xs, ys = np.array(pts).T
        ax.plot(xs, ys, color=color, marker=marker, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"mesh $h$")
    ax.set_ylabel(rf"$d_H(A, P)$, $C = {C2}$")
    ax.legend(loc="lower right")
    save(fig, out, "error_curves_secondary_C")


def interval_panel(ax, rows, labels, r_max):
    """One row per case: predicted window (shaded) and the rank-one intervals of the three observed rank functions."""
    x_min = 1e-3
    for i, (r, label) in enumerate(zip(rows, labels)):
        y = len(rows) - 1 - i
        if r["corollary_applies"] == "True":
            ax.fill_between([float(r["window_lo"]), float(r["window_hi"])], y - 0.42, y + 0.42, color=SKY, alpha=0.45, lw=0)
        r0p = float(r["r0_P"])
        cech = float(r["cech_onset_F2"])
        if math.isfinite(cech) and cech < r0p:
            ax.plot([max(cech, x_min), r0p], [y + 0.24, y + 0.24], color=BLUE, lw=1.6, solid_capstyle="butt")
            ax.plot([max(cech, x_min)], [y + 0.24], color=BLUE, marker="o", ms=3.5)
        if not r["package_error"] and math.isfinite(float(r["package_first_birth"])):
            b = float(r["package_first_birth"])
            ax.plot([max(0.5 * b, x_min), 0.5 * r_max], [y, y], color=VERMILLION, lw=1.6, solid_capstyle="butt")
            ax.plot([max(0.5 * b, x_min)], [y], color=VERMILLION, marker="<" if 0.5 * b < x_min else "s", ms=3.5)
            ax.plot([max(b, x_min), r_max], [y - 0.24, y - 0.24], color=ORANGE, lw=1.6, solid_capstyle="butt")
            ax.plot([max(b, x_min)], [y - 0.24], color=ORANGE, marker="<" if b < x_min else "D", ms=3.2)
        ax.plot([float(r["eps_upper"])], [y + 0.42], color=BLACK, marker="|", ms=5, mew=1.0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(list(reversed(labels)), fontsize=7)
    ax.set_xscale("log")
    ax.set_xlim(x_min, 0.7)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.tick_params(axis="y", length=0)


def legend_handles():
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    return [
        Patch(color=SKY, alpha=0.45, label=r"predicted window $[\varepsilon, R-\varepsilon)$"),
        Line2D([], [], color=BLACK, marker="|", ls="", label=r"$\varepsilon = d_H(A,P)$"),
        Line2D([], [], color=BLUE, marker="o", ms=3.5, label="exact Cech rank one"),
        Line2D([], [], color=VERMILLION, marker="s", ms=3.5, label="package rank one, radius read as $2r$"),
        Line2D([], [], color=ORANGE, marker="D", ms=3.2, label="package rank one, radius read as $r$"),
    ]


def rank_one_intervals(out, cases, window, r_max):
    case_info = {c["case"]: c for c in cases}
    sel = {}
    for r in window:
        if r["segment_id"] == "a1.00":
            sel[r["case"]] = r
    panels = [
        ("raw, within-arc differences", [c for c in sel if c.startswith("a1_raw_within")], lambda c: f"h={float(c['h']):.3g}"),
        ("suspended, exact directions", [c for c in sel if c.startswith("a2_")], lambda c: f"h={float(c['h']):.3g}"),
        ("event error, bridge translated", [c for c in sel if c.startswith("a3_translation")], lambda c: f"$\\eta$={float(c['eta']):.3g}"),
        ("noise, h=0.0078", [c for c in sel if c.startswith("a4_noise_N0256")], lambda c: f"$\\sigma$={float(c['sigma']):.3g}"),
        ("learned, finite differences", [c for c in sel if c.startswith("a5_fd")], lambda c: f"h={float(c['h']):.3g}"),
        ("suspended, finite differences", [c for c in sel if c.startswith("a6_")], lambda c: f"h={float(c['h']):.3g}"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.4))
    for k, (ax, (tag, names, labeler)) in enumerate(zip(axes.ravel(), panels)):
        rows = [sel[n] for n in names]
        interval_panel(ax, rows, [labeler(case_info[n]) for n in names], r_max)
        panel_letter(ax, k)
    for ax in axes[1]:
        ax.set_xlabel(r"offset radius $r$")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, "rank_one_intervals")

    # A few segment lengths for three cases.
    chosen = ["a2_exact_N0064", "a6_fd_N0064", "a5early_fd_N0064"]
    by = {(r["case"], r["segment_id"]): r for r in window}
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9))
    for k, (ax, name) in enumerate(zip(axes, chosen)):
        segs = [s for s in ("a0.50", "a0.75", "a1.00", "a1.25", "a2.00", "b1.00") if (name, s) in by]
        rows = [by[(name, s)] for s in segs]
        labels = [f"{s[1:]} periods" + (", shifted start" if s[0] == "b" else "") for s in segs]
        interval_panel(ax, rows, labels, r_max)
        panel_letter(ax, k)
        ax.set_xlabel(r"offset radius $r$")
    fig.legend(handles=legend_handles(), loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, out, "rank_one_intervals_segment_lengths")


def clouds(out, cases):
    case_info = {c["case"]: c for c in cases}
    panels = [
        ("a1_raw_across_N0032", "raw, differences across the reset"),
        ("a2_exact_N0032", "suspended, exact directions"),
        ("a3_translation_eta0p080", "event error 0.08, bridge translated"),
        ("a4_noise_N0064_sigma0p0160", "noise 0.016"),
        ("a5early_fd_N0032", "learned (Adam step 1000), finite differences"),
        ("a6_fd_N0016", "suspended, finite differences"),
    ]
    dense = ifb.ideal_trace(400)
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4))
    for k, (ax, (name, tag)) in enumerate(zip(axes.ravel(), panels)):
        n_per = int(case_info[name]["n_per_period"])
        P = ifb.read_lift(os.path.join(out, "clouds"), name)[:n_per]
        step = max(1, len(P) // 40)
        dense_cloud = len(P) > 80
        ax.plot(np.append(dense[:, 0], dense[0, 0]), np.append(dense[:, 1], dense[0, 1]), color="0.75", lw=1.0)
        ax.plot(P[:, 0], P[:, 1], ls="", marker="o", ms=1.0 if dense_cloud else 2.4, color=BLUE)
        ax.quiver(P[::step, 0], P[::step, 1], P[::step, 2], P[::step, 3], color=VERMILLION, angles="xy", scale_units="xy", scale=11, width=0.005, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlim(-0.47, 0.47)
        ax.set_ylim(-0.47, 0.47)
        panel_letter(ax, k)
    for ax in axes[1]:
        ax.set_xlabel(r"$z_1$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$z_2$")
    fig.tight_layout()
    save(fig, out, "clouds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--space-name", default="tube")
    ap.add_argument("--analysis-dir", default="analysis", help="subdirectory of --out-dir with the analysis tables")
    ap.add_argument("--figures-dir", default="figures", help="subdirectory of --out-dir that receives the figures")
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    global FIGURES_DIR, ANALYSIS_DIR
    FIGURES_DIR, ANALYSIS_DIR = args.figures_dir, args.analysis_dir
    plt.rcParams.update(STYLE)
    with open(os.path.join(out, "config.json")) as fh:
        config = json.load(fh)
    cases = read_table(os.path.join(out, "cases.csv"))
    haus = read_table(os.path.join(out, ANALYSIS_DIR, "hausdorff.csv"))
    haus2 = read_table(os.path.join(out, ANALYSIS_DIR, "hausdorff_secondary_C.csv"))
    error_curves(out, cases, haus, haus2, config["C"])
    clouds(out, cases)
    window_path = os.path.join(out, ANALYSIS_DIR, f"stable_window_{args.space_name}.csv")
    if os.path.exists(window_path):
        with open(os.path.join(out, ANALYSIS_DIR, f"comparison_space_{args.space_name}.json")) as fh:
            r_max = json.load(fh)["r_max"]
        rank_one_intervals(out, cases, read_table(window_path), r_max)
    print("figures written to", os.path.join(out, FIGURES_DIR))


if __name__ == "__main__":
    main()
