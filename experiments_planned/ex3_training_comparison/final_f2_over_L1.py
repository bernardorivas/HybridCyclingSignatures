"""F2_over_L1 with both lengths of the period-1 lift (2026-11-19). Reads ``topology.json`` files, writes one CSV.

``analyze.py`` divides the F_2 threshold by ``period1_lift.length``, the d_C length of the closed corner-filled
period-1 lift, and reports it for per-slope tubes only. Since 2026-11-18 19:52 the primary length is the fine length
of the period-1 lift without corner samples, the length that defines the spacing: ``delta = L_1 / SAMPLES_PER_STRIDE``
(``ex3_topology.build_lift`` with m = 1, ``fine_length``), so ``L_1 = delta * SAMPLES_PER_STRIDE``. Every daughter
lift is built with the delta of the period-1 lift of its set, slope and C, so the row's ``delta`` gives L_1. Both ratios
are reported, per-slope and shared tubes, each also relative to the same ratio of the exact suspension at the same C
(from the ``exact`` set of the same file, per-slope tube). A shared-tube row takes the corner-filled length from the
per-slope block of the same set, C and slope (the same period-1 lift: same encoder, orbit, C and rules).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis-dir", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    rows = []
    for d in a.analysis_dir:
        topo = json.loads((d / "topology.json").read_text())
        spp = json.loads((d / "analysis.json").read_text())["rules"]["SAMPLES_PER_STRIDE"]
        exact = {}
        if "exact" in topo:
            for C, cres in topo["exact"]["C"].items():
                for lab, v in cres["per_slope"].items():
                    if "error" in v or v["daughter"]["F2_threshold"] is None:
                        continue
                    t = v["daughter"]["F2_threshold"]
                    exact[(C, lab)] = {"no_corner": t / (v["period1_lift"]["delta"] * spp),
                                       "corner_filled": t / v["period1_lift"]["length"]}
        for name, res in topo.items():
            for C, cres in res["C"].items():
                blocks = [("per_slope", lab, v.get("daughter"), v) for lab, v in cres["per_slope"].items()]
                sh = cres.get("shared") or {}
                for lab, rd in (sh.get("daughter") or {}).items():
                    blocks.append(("shared", lab, rd, cres["per_slope"].get(lab, {})))
                for tube, lab, rd, ps in blocks:
                    if rd is None or "error" in ps:
                        rows.append({"analysis_dir": str(d), "set": name, "C": C, "tube": tube, "slope": lab,
                                     "error": ps.get("error", "no daughter")})
                        continue
                    p1 = ps["period1_lift"]
                    if abs(p1["delta"] - rd["delta"]) > 1e-15:
                        raise SystemExit(f"delta mismatch in {name} {C} {tube} {lab}")
                    L_nc = rd["delta"] * spp
                    L_cf = p1["length"]
                    t = rd["F2_threshold"]
                    row = {"analysis_dir": str(d), "set": name, "arm": res["arm"], "C": C, "tube": tube, "slope": lab,
                           "h": rd["h"], "F2_threshold_t": t, "F2_category": ("(a)" if t is not None and t >= rd["h"]
                                                                               else ("(b-cloud)" if t is not None else None)),
                           "L1_no_corner": L_nc, "L1_corner_filled": L_cf, "L1_ratio_corner_over_no_corner": L_cf / L_nc,
                           "F2_over_L1_no_corner": None if t is None else t / L_nc,
                           "F2_over_L1_corner_filled": None if t is None else t / L_cf}
                    ref = exact.get((C, lab))
                    if ref and t is not None:
                        row["relative_to_exact_no_corner"] = row["F2_over_L1_no_corner"] / ref["no_corner"]
                        row["relative_to_exact_corner_filled"] = row["F2_over_L1_corner_filled"] / ref["corner_filled"]
                    rows.append(row)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
