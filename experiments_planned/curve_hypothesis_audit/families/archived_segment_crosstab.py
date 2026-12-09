"""Per-segment cross-tabulation for the archived family (curve hypothesis audit).

For every run folder under --out-root that has T1 outputs, and every reported radius r of its descriptor,
counts the stored segments by (stored rank at r >= 1 or not) x (segment contains a consecutive pair with
d_C >= r or not). A segment s:s+L-1 uses the consecutive pairs s..s+L-2 (after the stride), as in T1. The
stored rank at r is the number of stored births <= r (CyclingSignatures.dimension). Inputs: the run's
T1/consecutive_distances.csv, the stored *_segment_starts.csv and *_birth_summary.csv. For a segment with
no violating pair the curve hypothesis holds inside the segment at that radius; for a rank >= 1 segment
that has a violating pair, the result may depend on a consecutive edge longer than r.

    python archived_segment_crosstab.py --out-root <.../archived>

Writes <out-root>/segment_crosstab.csv (one row per run, radius and stored length) and
<out-root>/segment_crosstab_totals.csv (one row per run and radius, summed over lengths), plus the same
split by the class of the violating pairs (any violating pair of class jump or seam, or only flow and
cylinder pairs).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()
    root = Path(a.out_root)
    rows, totals = [], []
    for rd in sorted(p for p in root.iterdir() if p.is_dir() and (p / "T1" / "consecutive_distances.csv").exists()):
        D = json.loads((rd / "descriptor.json").read_text())
        sd = Path(D["stored_dir"]); pre = D["stored_prefix"]
        dc, cl = [], []
        with open(rd / "T1" / "consecutive_distances.csv") as fh:
            for row in csv.DictReader(fh):
                dc.append(float(row["d_C"])); cl.append(row["class"])
        dc = np.array(dc); reset_like = np.array([c in ("jump", "seam") for c in cl])
        starts = {}
        with open(sd / f"{pre}_segment_starts.csv") as fh:
            for row in csv.DictReader(fh):
                starts[(int(row["segment_length"]), int(row["run_index"]))] = int(row["start_index"])
        births = {}
        with open(sd / f"{pre}_birth_summary.csv") as fh:
            for row in csv.DictReader(fh):
                b = row["births"].strip().strip('"')
                births[(int(row["segment_length"]), int(row["run_index"]))] = [float(x) for x in b.split(";")] if b else []
        lens = sorted({L for (L, _) in starts})
        by_len = {L: [(run, s) for (LL, run), s in sorted(starts.items()) if LL == L] for L in lens}
        for r in D["report_radii"]:
            viol = dc >= r
            cv = np.r_[0, np.cumsum(viol)]
            cr = np.r_[0, np.cumsum(viol & reset_like)]
            tot = {"run": rd.name, "radius": r, "n_segments": 0, "rank_ge1": 0, "rank_ge1_with_violation": 0,
                   "rank_ge1_without_violation": 0, "rank_ge1_with_jump_or_seam_violation": 0,
                   "rank0_with_violation": 0, "rank0_without_violation": 0}
            for L in lens:
                c = dict(n=0, r1v=0, r1n=0, r1js=0, r0v=0, r0n=0)
                for run, s in by_len[L]:
                    if (L, run) not in births:
                        continue
                    rk = sum(1 for b in births[(L, run)] if b <= r)
                    # pairs s..s+L-2 (1-based) are entries s-1..s+L-3 of dc
                    has = cv[s + L - 2] - cv[s - 1] > 0
                    has_js = cr[s + L - 2] - cr[s - 1] > 0
                    c["n"] += 1
                    if rk >= 1:
                        c["r1v" if has else "r1n"] += 1
                        c["r1js"] += int(has_js)
                    else:
                        c["r0v" if has else "r0n"] += 1
                rows.append({"run": rd.name, "radius": r, "segment_length": L, "n_segments": c["n"],
                             "rank_ge1_with_violation": c["r1v"], "rank_ge1_without_violation": c["r1n"],
                             "rank_ge1_with_jump_or_seam_violation": c["r1js"],
                             "rank0_with_violation": c["r0v"], "rank0_without_violation": c["r0n"]})
                tot["n_segments"] += c["n"]; tot["rank_ge1"] += c["r1v"] + c["r1n"]
                tot["rank_ge1_with_violation"] += c["r1v"]; tot["rank_ge1_without_violation"] += c["r1n"]
                tot["rank_ge1_with_jump_or_seam_violation"] += c["r1js"]
                tot["rank0_with_violation"] += c["r0v"]; tot["rank0_without_violation"] += c["r0n"]
            totals.append(tot)
    for name, data in (("segment_crosstab.csv", rows), ("segment_crosstab_totals.csv", totals)):
        with open(root / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    for t in totals:
        print(json.dumps(t))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
