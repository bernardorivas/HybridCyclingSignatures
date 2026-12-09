"""Runs dec_cover_ex3_larger_cover.jl on the runs of rule.json, one at a time, for one set (coarse or fine).

Before each run it waits until MemAvailable is at least --min-free-gb, so that at least 3 GB stay
free after the launch. Each run writes into <out-root>/<label>/ (refused if it exists and is not
empty) and logs to <out-root>/<label>.log.

python dec_cover_ex3_run.py --rule <out-root>/rule.json --set coarse --out-root <out-root>
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
JULIA = ["/home/bernardo/.juliaup/bin/julia", f"--project={CODE}/period_doubling/julia"]
DRIVER = HERE / "dec_cover_ex3_larger_cover.jl"


def mem_available_gb() -> float:
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1048576
    return 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", required=True)
    ap.add_argument("--set", required=True, choices=["coarse", "fine"])
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--min-free-gb", type=float, default=5.5)
    ap.add_argument("--package-check", type=int, default=12)
    ap.add_argument("--tri-samples", type=int, default=1000)
    a = ap.parse_args()
    rule = json.load(open(a.rule))
    root = Path(a.out_root)
    env = dict(os.environ, JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    status = []
    for r in rule["runs"]:
        if r["set"] != a.set:
            continue
        out = root / r["label"]
        if out.exists() and any(out.iterdir()):
            print(f"skip {r['label']}: {out} exists and is not empty", flush=True)
            continue
        while mem_available_gb() < a.min_free_gb:
            print(f"{time.strftime('%H:%M:%S')} waiting for memory ({mem_available_gb():.1f} GB available)", flush=True)
            time.sleep(60)
        cmd = JULIA + [str(DRIVER),
            "--positions", r["positions"], "--tangents", r["tangents"], "--stride", str(r["stride"]),
            "--C", repr(r["C"]), "--boxsize", repr(r["boxsize"]), "--sb-radius", str(r["sb_radius"]),
            "--grid-step", repr(r["grid_step"]), "--grid-max", repr(r["grid_max"]), "--h-expected", repr(r["h"]),
            "--report-thresholds", ",".join(repr(t) for t in r["report_thresholds"]),
            "--starts", r["starts"], "--edges", r["edges"], "--fields", "3,2",
            "--package-check", str(a.package_check), "--tri-samples", str(a.tri_samples),
            "--out-dir", str(out), "--label", r["label"]]
        t0 = time.time()
        print(f"{time.strftime('%H:%M:%S')} start {r['label']} (box size {r['boxsize']}, C {r['C']}, {mem_available_gb():.1f} GB available)", flush=True)
        with open(root / f"{r['label']}.log", "w") as log:
            log.write(" ".join(cmd) + "\n"); log.flush()
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        dt = time.time() - t0
        print(f"{time.strftime('%H:%M:%S')} end {r['label']} rc={rc} ({dt:.0f} s)", flush=True)
        status.append({"label": r["label"], "returncode": rc, "seconds": round(dt, 1)})
    with open(root / f"status_{a.set}.json", "w") as fh:
        json.dump(status, fh, indent=1)
    return 0 if all(s["returncode"] == 0 for s in status) else 1


if __name__ == "__main__":
    sys.exit(main())
