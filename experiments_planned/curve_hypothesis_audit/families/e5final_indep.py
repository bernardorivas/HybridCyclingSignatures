"""E5 final (2026-11-19): independent_checks.jl (breadth-first forests, no union-find, no cha_common.jl)
against the field reruns of e5final_driver.py, corrected edge map, on 30 stored segments at the lengths where
the counts move, at the thresholds of the rerun. The package comparison in independent_checks.jl uses the
literal map, so on lifts whose annotations differ between the maps (phi_3) curve_vs_package can differ by design.

    python e5final_indep.py run LANE EXP SEED FIELD
    python e5final_indep.py lane        the fixed list below, one process at a time
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5final_driver as D  # noqa: E402

LENGTHS = {"rimless": "170,180,190,200", "phi007": "110,120,130,140", "phi_3": "20,40,60"}
# one run per experiment and lane with the smallest margin above the bound or an outlying onset, over F_43,
# and one of them over F_3
JOBS = [("matched_cpu", "rimless", 2, 43), ("matched_gpu", "rimless", 5, 43), ("matched_gpu", "phi007", 3, 43),
        ("matched_cpu", "phi007", 4, 43), ("matched_cpu", "phi_3", 5, 43), ("matched_gpu", "phi_3", 4, 43),
        ("matched_cpu", "phi007", 4, 3)]


def run(lane: str, exp: str, seed: int, field: int) -> str:
    I = D.run_info(lane, exp, seed)
    d = D.run_dir(lane, exp, seed)
    t3 = d / f"F{field}"
    if not (t3 / "modes_summary.json").exists():
        return "rerun missing"
    out = d / f"independent_check_F{field}.json"
    if out.exists():
        return "done"
    edges = Path(I["watch_dir"]) / "audit" / "edges_stride1.csv"
    args = ["--positions", I["positions"], "--tangents", I["tangents"], "--boxsize", str(I["boxsize"]),
            "--sb-radius", str(I["sb_radius"]), "--stride", str(I["stride"]), "--r-max", str(I["r_max"]),
            "--r-pkg", repr(max(I["radii"])), "--starts", I["starts"], "--radii", ",".join(repr(r) for r in I["radii"]),
            "--field", str(field), "--modes", "curve,cloud", "--edge-map", "corrected", "--t3-dir", str(t3),
            "--t3-suffix", "_corrected", "--n-segments", "30", "--seed", "7", "--lengths", LENGTHS[exp], "--out", str(out)]
    if edges.exists():
        args += ["--edges", str(edges)]
    log = d / f"independent_check_F{field}.log"
    secs = D.julia(D.TOOLS / "independent_checks.jl", args, log)
    return f"finished in {secs:.0f} s"


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        print(run(a[1], a[2], int(a[3]), int(a[4])))
    elif a[:1] == ["lane"]:
        for job in JOBS:
            try:
                msg = run(*job)
            except Exception as e:
                msg = f"ERROR {type(e).__name__}: {e}"
            print(f"[{time.strftime('%F %T')}] {job}: {msg}", flush=True)
        print(f"[{time.strftime('%F %T')}] === indep done", flush=True)
    else:
        raise SystemExit(__doc__)
