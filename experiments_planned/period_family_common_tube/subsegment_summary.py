#!/usr/bin/env python3
"""Summary of the subsegment runs of ``subsegment_rank_common_tube.jl``.

For each regime, field and fixed threshold t, the number of runs with cycling rank at least 1 (a birth at or below t) is tabulated against the target physical duration. The thresholds are fixed in advance: 0.04, which lies above the curve-resolution bound 0.02 of the tiled lifts and below the smallest odd-lag strand separation of periods 2 and 4, and 0.15, which lies above it.

Outputs: subsegment_summary.csv, subsegment_summary.md and subsegment_rank_vs_duration.png in --out-dir.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import compass_model as cm

DEFAULT_ROOT = cm.CODE_ROOT / "experiments_planned" / "outputs" / "period_family_common_tube_2026-11-17"
BLUE, VERMILLION, INK = "#0072B2", "#D55E00", "#222222"
THRESHOLDS = (0.04, 0.15)
RUNS = (("period2", "slope4p75_period2", 4.75, 2), ("period4", "slope5p00_period4", 5.00, 4))

plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "savefig.dpi": 200})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--subsegment-dir", default="subsegments_C1")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    out_dir = args.out_dir or (args.root / args.subsegment_dir)
    targets = [out_dir / "subsegment_summary.csv", out_dir / "subsegment_summary.md", out_dir / "subsegment_rank_vs_duration.png"]
    for path in targets:
        if path.exists():
            raise FileExistsError(f"refusing to overwrite {path}")

    rows_out = []
    available = []
    for regime, prefix, slope, m in RUNS:
        path = args.root / args.subsegment_dir / f"{prefix}_subsegments.csv"
        if not path.exists():
            continue
        with open(path, newline="") as handle:
            rows = list(csv.DictReader(handle))
        counts = defaultdict(lambda: [0, 0])
        meta = rows[0]
        for r in rows:
            births = [float(v) for v in r["births"].split(";") if v]
            for t in THRESHOLDS:
                key = (float(r["target_duration"]), r["field"], t)
                counts[key][1] += 1
                counts[key][0] += int(any(b <= t for b in births))
        available.append((regime, slope, m, counts, meta))
        for (duration, field, t), (hit, total) in sorted(counts.items()):
            rows_out.append({"regime": regime, "slope_deg": slope, "boxsize": meta["boxsize"], "beta1_Y": meta["beta1_Y"], "h": meta["h"], "field": field, "threshold": t, "target_duration": duration, "runs_with_rank_ge_1": hit, "runs": total})
    if not rows_out:
        print("no subsegment output found")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(targets[0], "x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    md = ["| regime | threshold t | field | runs with rank >= 1 out of the runs, by target duration 0.5, 1.0, ..., 8.0 s |", "|---|---|---|---|"]
    fig, axes = plt.subplots(len(available), len(THRESHOLDS), figsize=(6.6, 1.9 * len(available) + 0.4), squeeze=False, sharex=True, sharey=True)
    for i, (regime, slope, m, counts, meta) in enumerate(available):
        durations = sorted({k[0] for k in counts})
        for j, t in enumerate(THRESHOLDS):
            ax = axes[i, j]
            for field, color, style in (("F2", BLUE, "-"), ("F43", VERMILLION, (0, (4, 2)))):
                fraction = [counts[(d, field, t)][0] / counts[(d, field, t)][1] for d in durations]
                ax.plot(durations, fraction, color=color, linestyle=style, linewidth=1.6, marker="o", markersize=3, label=field.replace("F", "F_"))
                md.append(f"| {regime} | {t} | {field} | " + ", ".join(f"{counts[(d, field, t)][0]}/{counts[(d, field, t)][1]}" for d in durations) + " |")
            ax.set_ylim(-0.08, 1.12)
            ax.set_yticks([0, 0.5, 1])
            if i == 0:
                ax.set_title(f"t = {t}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{slope:.2f} deg, period {m}\nfraction with rank >= 1", fontsize=7)
            if i == len(available) - 1:
                ax.set_xlabel("physical duration (s)")
        axes[i, -1].legend(frameon=False, fontsize=6.5, loc="center right")
    fig.tight_layout()
    fig.savefig(targets[2])
    plt.close(fig)
    targets[1].write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"wrote {targets[0]}, {targets[1]}, {targets[2]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
