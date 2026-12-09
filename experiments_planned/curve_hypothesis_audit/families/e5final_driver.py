"""E5 final (2026-11-19): the E5 signature runs above the bound over F_2, F_3 and F_43.

For every lane (matched_gpu, matched_cpu), experiment (rimless, phi007, phi_3) and seed 1..5, in the stored
box cover of the run (positions, tangents, box size, sb_radius, stride 1, r_max of the run) and with the
stored segment starts, recompute the rank-one counts by length with the audit tools, unmodified:
signature_modes.jl (rimless, phi007) or the windowed copy E5_signature_modes_window.jl (phi_3, as the
watcher did), modes curve and cloud, corrected edge map, at the fields F_2, F_43, F_3, and beta_1(Y) over
F_2, F_3, F_43 with fu_prime_betti.jl.

Rules fixed before any rank was computed (2026-11-19):
- thresholds t (package threshold; offset radius r = t/2, bound h/2): the first grid threshold above the
  bound that the watcher audited (status.json, results.first_radius_above_bound), and the thresholds cited
  for the archived results where they are above the run's bound: rimless t = 0.275, compass phi = 0.07
  t = 0.28 and t = 0.435. phi_3: the watcher's threshold only (its stored grid ends at 0.45, below every bound).
- grids: the stored grid of the run (--grid-heatmap); rimless adds [0, 0.3] in steps of 0.005, phi_3 the
  watcher's ext grid of the same run.
- F_2 is validated against the watcher's F_2 outputs of the same run (births per segment of curve_corrected
  and cloud_corrected up to the common edge maximum, and counts at the threshold), see e5final_summarize.py.
- 95-percent onset: smallest length with at least 95 percent of the segments at rank one.

    python e5final_driver.py jobs                     list the jobs and their state
    python e5final_driver.py t3 LANE EXP SEED FIELD   one T3 run
    python e5final_driver.py betti LANE EXP SEED      beta_1(Y) over F_2, F_3, F_43
    python e5final_driver.py lane A|B                 the sequence of one lane (one tmux session each)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
TOOLS = HERE.parent
OUTPUTS = CODE / "experiments_planned/outputs"
WATCH = OUTPUTS / "curve_hypothesis_audit_2026-11-18/E5"
OUT = OUTPUTS / "curve_hypothesis_audit_2026-11-18/E5_final_2026-11-19"
ROOTS = {"matched_gpu": OUTPUTS / "multiseed_matched_2026-11-17", "matched_cpu": OUTPUTS / "multiseed_matched_cpu_2026-11-17"}
JULIA = "/home/bernardo/.juliaup/bin/julia"
JULIA_PROJECT = str(CODE / "period_doubling/julia")
EXPS = ("rimless", "phi007", "phi_3")
SEEDS = (1, 2, 3, 4, 5)
FIELDS = (2, 43, 3)
CITED = {"rimless": [0.275], "phi007": [0.28, 0.435], "phi_3": []}
MIN_GB = 3.0


def mem_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576
    return 0.0


def wait_mem() -> None:
    while mem_gb() < MIN_GB:
        print(f"[{time.strftime('%F %T')}] waiting: {mem_gb():.1f} GB available", flush=True)
        time.sleep(60)


def run_info(lane: str, exp: str, seed: int) -> dict:
    """Inputs of one run: the plan record of its signature stage and the watcher's descriptor and status."""
    plan = json.loads((ROOTS[lane] / "matched-plan.json").read_text())
    st = next(s for s in plan["plan"] if s["experiment"] == exp and s["seed"] == seed and s["stage"] == "signature")
    argv = st["argv"]
    dd = Path(argv[argv.index("--data-dir") + 1])
    base = argv[argv.index("--base") + 1]
    wdir = WATCH / lane / exp / f"seed_{seed:03d}"
    status = json.loads((wdir / "status.json").read_text()) if (wdir / "status.json").exists() else None
    if status is None or status.get("status") != "done":
        return {"ready": False, "lane": lane, "exp": exp, "seed": seed}
    D = json.loads((wdir / "descriptor.json").read_text())
    res = status["results"]
    bound = float(res["bound"])
    first = float(res["first_radius_above_bound"]["radius"])
    radii = [first] + [t for t in CITED[exp] if t > bound and abs(t - first) > 1e-12]
    pref = dd / f"subsegments_{base}"
    info = {"ready": True, "lane": lane, "exp": exp, "seed": seed, "data_dir": str(dd), "base": base,
            "positions": D["positions"], "tangents": D["tangents"], "boxsize": D["boxsize"], "sb_radius": D["sb_radius"],
            "stride": D.get("stride", 1), "r_max": D["r_max"], "heat0": f"{pref}_rank_heatmap_rank0.csv",
            "starts": f"{pref}_segment_starts.csv", "bound": bound, "first": first, "radii": radii,
            "cited_below_bound": [t for t in CITED[exp] if t <= bound], "variant": status["t3_variant"],
            "watch_dir": str(wdir), "watch_t3": status["t3_dir"], "window": status.get("pair_counts", {}).get("window")}
    if exp == "rimless":
        info["ext"] = (0.3, 61)
    elif "ext_r_max" in D:
        info["ext"] = (D["ext_r_max"], D["ext_subdivisions"])
    return info


def julia(script: Path, args: list[str], log: Path) -> float:
    env = dict(os.environ, JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    wait_mem()
    t0 = time.time()
    with open(log, "x") as fh:
        proc = subprocess.run([JULIA, f"--project={JULIA_PROJECT}", str(script), *args], stdout=fh,
                              stderr=subprocess.STDOUT, env=env, cwd="/tmp")
    if proc.returncode != 0:
        raise RuntimeError(f"{script.name} failed (exit {proc.returncode}), see {log}")
    return time.time() - t0


def run_dir(lane: str, exp: str, seed: int) -> Path:
    return OUT / lane / exp / f"seed_{seed:03d}"


def cmd_t3(lane: str, exp: str, seed: int, field: int) -> str:
    I = run_info(lane, exp, seed)
    if not I["ready"]:
        return "not ready"
    d = run_dir(lane, exp, seed)
    out = d / f"F{field}"
    if (out / "modes_summary.json").exists():
        return "done"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists, is not empty and has no modes_summary.json; not overwritten")
    d.mkdir(parents=True, exist_ok=True)
    (d / "inputs.json").write_text(json.dumps(I, indent=1)) if not (d / "inputs.json").exists() else None
    args = ["--positions", I["positions"], "--tangents", I["tangents"], "--boxsize", str(I["boxsize"]),
            "--sb-radius", str(I["sb_radius"]), "--stride", str(I["stride"]), "--r-max", str(I["r_max"]),
            "--grid-heatmap", I["heat0"], "--report-radii", ",".join(repr(r) for r in I["radii"]), "--starts", I["starts"],
            "--modes", "curve,cloud", "--edge-maps", "corrected", "--field", str(field), "--package-check", "0",
            "--tri-samples", "500", "--tri-radii", repr(I["first"]), "--out-dir", str(out),
            "--label", f"{lane}_{exp}_seed{seed}_F{field}"]
    if "ext" in I:
        args += ["--ext-r-max", repr(I["ext"][0]), "--ext-subdivisions", str(I["ext"][1])]
    if I["variant"] == "window":
        script = HERE / "E5_signature_modes_window.jl"
        args += ["--window", str(I["window"])]
    elif I["variant"] == "tool":
        script = TOOLS / "signature_modes.jl"
    else:
        return f"variant {I['variant']}: skipped"
    log = d / f"T3_F{field}.log"
    if log.exists():
        log = d / f"T3_F{field}_attempt{int(time.time())}.log"
    secs = julia(script, args, log)
    (d / f"T3_F{field}.time").write_text(f"{secs:.1f}\n")
    return f"finished in {secs:.0f} s"


def cmd_betti(lane: str, exp: str, seed: int) -> str:
    I = run_info(lane, exp, seed)
    if not I["ready"]:
        return "not ready"
    d = run_dir(lane, exp, seed)
    out = d / "beta1_Y_by_field.json"
    if out.exists():
        return "done"
    d.mkdir(parents=True, exist_ok=True)
    args = ["--positions", I["positions"], "--tangents", I["tangents"], "--boxsize", str(I["boxsize"]),
            "--sb-radius", str(I["sb_radius"]), "--stride", str(I["stride"]), "--r-max", str(I["r_max"]),
            "--fields", "2,3,43", "--out", str(out), "--label", f"{lane}_{exp}_seed{seed}"]
    log = d / "beta1_Y_by_field.log"
    if log.exists():
        log = d / f"beta1_Y_by_field_attempt{int(time.time())}.log"
    secs = julia(HERE / "fu_prime_betti.jl", args, log)
    return f"finished in {secs:.0f} s"


def lane_jobs(name: str) -> list[tuple]:
    lane = {"A": "matched_cpu", "B": "matched_gpu"}[name]
    jobs = [("betti", lane, e, s) for e in ("rimless", "phi007") for s in SEEDS]
    for e in EXPS:
        for s in SEEDS:
            for f in FIELDS:
                jobs.append(("t3", lane, e, s, f))
    jobs += [("betti", lane, "phi_3", s) for s in SEEDS]
    return jobs


def cmd_lane(name: str) -> None:
    pending = lane_jobs(name)
    for attempt in range(40):  # not-ready jobs (the watcher still auditing) are retried
        left = []
        for job in pending:
            try:
                msg = cmd_t3(*job[1:]) if job[0] == "t3" else cmd_betti(*job[1:])
            except Exception as e:  # recorded, the lane continues
                msg = f"ERROR {type(e).__name__}: {e}"
            print(f"[{time.strftime('%F %T')}] {job}: {msg}", flush=True)
            if msg == "not ready":
                left.append(job)
        if not left:
            break
        pending = left
        print(f"[{time.strftime('%F %T')}] {len(left)} jobs not ready, retry in 5 minutes", flush=True)
        time.sleep(300)
    print(f"[{time.strftime('%F %T')}] === lane {name} done", flush=True)


def cmd_jobs() -> None:
    for name in ("A", "B"):
        for job in lane_jobs(name):
            d = run_dir(*job[1:4])
            done = (d / f"F{job[4]}" / "modes_summary.json").exists() if job[0] == "t3" else (d / "beta1_Y_by_field.json").exists()
            print(name, job, "done" if done else "")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["t3"]:
        print(cmd_t3(a[1], a[2], int(a[3]), int(a[4])))
    elif a[:1] == ["betti"]:
        print(cmd_betti(a[1], a[2], int(a[3])))
    elif a[:1] == ["lane"]:
        cmd_lane(a[1])
    elif a[:1] == ["jobs"]:
        cmd_jobs()
    else:
        raise SystemExit(__doc__)
