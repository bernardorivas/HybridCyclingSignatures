"""Counts the consecutive edges whose chain called fix_edge, under the package's edge map (literal) and with positions
divided by the box size (corrected), from the T3 outputs consecutive_edge_vectors.csv of the curve-hypothesis audit
(archived headline lifts and E2). Also counts, for the E2 raw runs, the jump edges in the branch of comparison-space.jl
line 434 and how the two maps treat them.

Usage: python fix_edge_counts.py <code dir>
"""
import csv
import glob
import sys
from pathlib import Path

aud = Path(sys.argv[1]) / "experiments_planned/outputs/curve_hypothesis_audit_2026-11-18"
for fam in ("archived", "E2"):
    files = sorted(glob.glob(str(aud / fam / "*" / "T3" / "consecutive_edge_vectors.csv")))
    n = lit = cor = 0
    for f in files:
        with open(f) as fh:
            for r in csv.DictReader(fh):
                n += 1
                lit += int(r["n_fix_literal"] or 0) > 0
                cor += int(r["n_fix_corrected"] or 0) > 0
    print(f"{fam}: {len(files)} T3 outputs, {n} consecutive edges, fix_edge called: literal {lit}, corrected {cor}")
    print("  runs:", ", ".join(Path(f).parts[-3] for f in files if fam == "archived" or "corrected" in f))
print("E2 raw runs, jump edges:")
for f in sorted(glob.glob(str(aud / "E2" / "*__raw__*" / "T3" / "consecutive_edge_vectors.csv"))):
    with open(f) as fh:
        J = [r for r in csv.DictReader(fh) if r["class"] == "jump"]
    sb = [r for r in J if r["sb_branch"] == "true"]
    print(f"  {Path(f).parts[-3]}: {len(J)} jumps, {len(sb)} at box distance >= 2; literal: path {sum(r['boundary_ok_literal'] == 'true' for r in sb)}, "
          f"all boxes dropped {sum(r['n_boxes_literal'] == r['n_dropped_literal'] for r in sb)}; corrected: mapped {sum(r['mapped_corrected'] == 'true' for r in sb)}, fix_edge called {sum(int(r['n_fix_corrected'] or 0) > 0 for r in sb)}")
