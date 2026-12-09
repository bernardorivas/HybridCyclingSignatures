"""Two E1 counts from stored outputs: (1) audit categories of the segments that lose their package bar when positions are passed in the original unit, (2) package bars of the raw arm with differences within arcs against the segments that contain a reset edge.

Reads the stored E1 signature files (tube_main: positions in box units; tube_unscaled_main: positions in the original
unit, box size 0.04, so comparison-space.jl:434 applies) and the curve-hypothesis audit rows of tube_main at the label
first_birth (category with the literal map, bound = largest consecutive d_C of the segment). Prints the counts.

Usage: python e1_lost_bars_categories.py <code dir>
"""
import collections
import csv
import sys
from pathlib import Path

code = Path(sys.argv[1])
sig = code / "experiments_planned/outputs/integrate_fire_benchmark_2026-11-17/signatures"
aud = code / "experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E1/tube_main/audit_rows.csv"


def bars(run):
    with open(sig / run / "signatures.csv") as f:
        return {(r["case"], r["segment_id"]): int(r["n_bars"]) for r in csv.DictReader(f)}


a, b = bars("tube_main"), bars("tube_unscaled_main")
lost = {k for k in a if a[k] > 0 and b.get(k, 0) == 0}
gained = {k for k in b if b[k] > 0 and a.get(k, 0) == 0}
print(f"segments: {len(a)} (box units), {len(b)} (original unit); with a bar: {sum(v > 0 for v in a.values())} and {sum(v > 0 for v in b.values())}; lost: {len(lost)}, gained: {len(gained)}")
with open(aud) as f:
    rows = [r for r in csv.DictReader(f) if r["label"] == "first_birth" and (r["case"], r["segment_id"]) in lost]
print(f"audit rows of the lost bars: {len(rows)}")
for cat, n in sorted(collections.Counter(r["category_literal"] for r in rows).items()):
    sel = [r for r in rows if r["category_literal"] == cat]
    bd = [float(r["bound_segment"]) for r in sel]
    th = [float(r["radius"]) for r in sel]
    print(f"category {cat}: {n} segments, threshold (first birth) {min(th):.4g} to {max(th):.4g}, bound {min(bd):.4g} to {max(bd):.4g}")
print("cases:", dict(collections.Counter(r["case"].split("_N")[0] for r in rows)))

# Raw arm with differences within arcs: package bars against the segments that contain a reset edge.
# Each arc has N/2 flow samples, so the reset edges are (k, k + 1) for k a multiple of N/2.
out = code / "experiments_planned/outputs/integrate_fire_benchmark_2026-11-17"
with open(out / "segments.csv") as f:
    seg = {(r["case"], r["segment_id"]): (int(r["start"]), int(r["length"])) for r in csv.DictReader(f)}
with open(sig / "tube_raw" / "signatures.csv") as f:
    raw = [r for r in csv.DictReader(f) if "within" in r["case"]]
print("raw arm, differences within arcs (tube_raw):")
for N in (8, 16, 32, 64, 128, 256, 512):
    case = f"a1_raw_within_N{N:04d}"
    rows = [r for r in raw if r["case"] == case]

    def has_reset(r):
        st, L = seg[(case, r["segment_id"])]
        return any(st <= k and k + 1 <= st + L - 1 for k in range(N // 2, st + L, N // 2))

    nb = [int(r["n_bars"]) > 0 for r in rows]
    print(f"  N = {N}: {len(rows)} segments, {sum(has_reset(r) for r in rows)} contain a reset edge, {sum(nb)} have a bar, {sum(has_reset(r) and b for r, b in zip(rows, nb))} both")
