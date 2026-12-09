#!/usr/bin/env python3
"""Rank against the distance threshold t in the common tube, as in ``plot_period_family.py``, with the thresholds below the consecutive-distance bound shaded.

The package joins consecutive samples at every threshold (``curve_cycle`` in ``distance-matrix-persistence.jl``), so a rank at a threshold t below the largest consecutive d_C distance h of the lift depends on chord-filled consecutive edges. The shaded band is t < h, with h the larger of the closed consecutive bounds of the daughter lift and of the period-1 lift (from the ``*_metadata.txt`` of each signature run). Writes new files only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import plot_period_family as ppf  # noqa: E402


def consecutive_bound(root: Path, sig_dir: str, prefix: str) -> float:
    values = []
    for line in (root / sig_dir / f"{prefix}_metadata.txt").read_text().splitlines():
        if line.startswith("h_"):
            values.append(float(line.split("=", 1)[1]))
    return max(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ppf.DEFAULT_ROOT)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--separation-dir", default="strand_separation_spacing0p001_band0p1")
    args = parser.parse_args()
    regimes = ["period1", "period2", "period4", "period8"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fields = ("F2", "F43", "F3")
    for sig_dir, c_tag, c_label, name in (("signatures_C1", "C1.0", "C = 1", "rank_vs_threshold_C1_consecutive_bound.png"), ("signatures_C0p2", "C0.2", "C = 0.2", "rank_vs_threshold_C0p2_consecutive_bound.png")):
        out = args.out_dir / name
        if out.exists():
            raise FileExistsError(f"refusing to overwrite {out}")
        available = [r for r in regimes if (args.root / sig_dir / f"{ppf.SLOPE_TAG[r]}_{r}_tube.csv").exists()]
        fig, axes = plt.subplots(len(available), 3, figsize=(7.2, 1.55 * len(available) + 0.5), squeeze=False, sharex=True, sharey=True)
        for i, regime in enumerate(available):
            prefix = f"{ppf.SLOPE_TAG[regime]}_{regime}"
            tube = ppf.read_csv(args.root / sig_dir / f"{prefix}_tube.csv")
            births = ppf.read_csv(args.root / sig_dir / f"{prefix}_births.csv")
            ones = [t for t in tube if t["beta1_union_tube"] == "1"]
            b = min(ones, key=lambda t: float(t["boxsize"]))["boxsize"]
            rows = [r for r in births if r["boxsize"] == b and r["admissible"] == "true"]
            r_max = float(rows[0]["r_max"])
            h = consecutive_bound(args.root, sig_dir, prefix)
            sep = None
            p = args.root / args.separation_dir / f"strand_separation_{regime}.json"
            if p.exists():
                d = json.loads(p.read_text())
                if f"min_strand_separation_{c_tag}" in d:
                    sep = [(d[f"min_strand_separation_{c_tag}"], "s"), (d[f"min_odd_lag_separation_{c_tag}"], "s odd")]
                    if abs(sep[0][0] - sep[1][0]) < 1e-12:
                        sep = sep[:1]
            for j, field in enumerate(fields):
                ax = axes[i, j]
                ax.axvspan(1e-4, h, color=ppf.GRAY, alpha=0.18, linewidth=0, zorder=0)
                for trajectory, color, style, label in (("daughter", ppf.BLUE, "-", f"period {ppf.PERIOD[regime]}"), ("period1", ppf.VERMILLION, (0, (4, 2)), "period 1")):
                    sel = [r for r in rows if r["trajectory"] == trajectory and r["field"] == field]
                    if not sel:
                        continue
                    values = [float(v) for v in sel[0]["births"].split(";") if v]
                    xs, ys = ppf.step_curve(values, 5e-4, r_max)
                    ax.plot(xs, ys, color=color, linestyle=style, linewidth=1.6, label=label)
                for value, text in sep or []:
                    ax.axvline(value, color=ppf.GRAY, linewidth=0.7, zorder=0)
                    if j == 0:
                        ax.text(value, 1.08, text, color=ppf.INK, ha="center", va="bottom", fontsize=6.5, transform=ax.get_xaxis_transform())
                if j == 0:
                    ax.text(h, -0.12, "h", color=ppf.INK, ha="right", va="bottom", fontsize=6.5)
                ax.set_xscale("log")
                ax.set_xlim(5e-4, 1.2)
                ax.set_ylim(-0.15, 1.3)
                ax.set_yticks([0, 1])
                if i == 0:
                    ax.set_title(field.replace("F", "F_"), fontsize=8, pad=12)
                if j == 0:
                    ax.set_ylabel(f"{ppf.SLOPE[regime]:.2f} deg\nb = {b}\nrank", fontsize=7)
                if i == len(available) - 1:
                    ax.set_xlabel("distance threshold t (shaded: t < h)")
            handles, labels = axes[i, 0].get_legend_handles_labels()
            axes[i, 2].legend(handles, labels, frameon=False, fontsize=6.5, loc="lower right", handlelength=2.4)
        fig.suptitle(f"Cycling rank in the common tube, {c_label}", fontsize=8.5, y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.98))
        fig.savefig(out)
        plt.close(fig)
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
