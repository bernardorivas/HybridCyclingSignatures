"""E5b final (2026-11-19): the E5b signature runs above the bound over F_2, F_3 and F_43.

The method of e5final_driver.py (E5), applied to the two E5b arms. For every arm (lanes encoder_only_spec,
encoder_only_e5_weights of the watcher), experiment (rimless, phi007, phi_3 with the encoder JVP tangents,
phi_3_fd with tag-aware finite-difference tangents) and seed 1..5, in the stored box cover of the run
(positions, tangents, box size, sb_radius, stride 1, r_max of the run) and with the stored segment starts,
recompute the rank-one counts by length with the audit tools, unmodified: signature_modes.jl (rimless,
phi007) or the windowed copy E5_signature_modes_window.jl (cascade), modes curve and cloud, corrected edge
map, at the fields F_2, F_43, F_3, and beta_1(Y) over F_2, F_3, F_43 with fu_prime_betti.jl.

Rules fixed before any rank was computed (2026-11-19, the E5 rules plus one addition):
- thresholds t (package threshold; offset radius r = t/2, bound h/2): the first grid threshold above the
  bound that the watcher audited (status.json, results.first_radius_above_bound), and the cited thresholds
  where they are above the run's bound: rimless t = 0.275, compass phi = 0.07 t = 0.28 and t = 0.435.
  Cascade: the watcher's threshold only.
- Addition for E5b. Where the watcher dropped its ext grid (memory cap of the watcher, cascade lifts with
  more than 2.9 million window pairs) it has no threshold above the bound. Then t1 is computed by the
  watcher's own rule from its bound (the package's max_consecutive_distance, T1): the first point above the
  bound of the grid of step boxsize / 60, and the ext grid ends at t1. The F_2 run of such a run uses modes
  curve, split and cloud with both edge maps, the watcher's edge classes and the stored births, so that it
  stands in for the watcher's audit above the bound; F_43 and F_3 are as everywhere else.
- grids: the stored grid of the run (--grid-heatmap); rimless adds [0, max(0.3, watcher ext end)] in steps
  of 0.005, phi007 and the cascade the watcher's ext grid of the same run (or the one above).
- F_2 is validated against the watcher's F_2 outputs of the same run (births per segment up to the common
  edge maximum, and counts at the threshold), see e5bfinal_summarize.py.
- 95-percent onset: smallest length with at least 95 percent of the segments at rank one. Where
  beta_1(Y) = 2 the rank-two counts are reported as well.

    python e5bfinal_driver.py jobs                       list the jobs and their state
    python e5bfinal_driver.py info LANE EXP SEED         inputs of one run
    python e5bfinal_driver.py t3 LANE EXP SEED FIELD     one T3 run
    python e5bfinal_driver.py betti LANE EXP SEED        beta_1(Y) over F_2, F_3, F_43
    python e5bfinal_driver.py worker K                   worker K of 3: claims jobs in order until all are done
"""
from __future__ import annotations

import json
import math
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
OUT = OUTPUTS / "curve_hypothesis_audit_2026-11-18/E5b_final_2026-11-19"
ROOT = OUTPUTS / "multiseed_encoder_only_2026-11-17"
JULIA = "/home/bernardo/.juliaup/bin/julia"
JULIA_PROJECT = str(CODE / "period_doubling/julia")
LANES = {"encoder_only_spec": "spec", "encoder_only_e5_weights": "e5_weights"}
EXPS = ("rimless", "phi007", "phi_3", "phi_3_fd")
SEEDS = (1, 2, 3, 4, 5)
FIELDS = (2, 43, 3)
CITED = {"rimless": [0.275], "phi007": [0.28, 0.435], "phi_3": [], "phi_3_fd": []}
MIN_GB = 3.0
EXTRA_GB = {"rimless": 1.0, "phi007": 1.5, "phi_3": 3.0, "phi_3_fd": 3.0}  # estimated need of one process
N_WORKERS = 3


def mem_gb() -> float:
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1048576
    return 0.0


def wait_mem(need: float) -> None:
    while mem_gb() < MIN_GB + need:
        print(f"[{time.strftime('%F %T')}] waiting: {mem_gb():.1f} GB available, need {MIN_GB + need:.1f}", flush=True)
        time.sleep(60)


def plan_record(arm: str, exp: str, seed: int) -> dict:
    plan = json.loads((ROOT / "encoder-only-plan.json").read_text())
    stage = "signature_fd" if exp == "phi_3_fd" else "signature"
    pexp = "phi_3" if exp == "phi_3_fd" else exp
    return next(s for s in plan["plan"] if s["arm"] == arm and s["experiment"] == pexp and s["seed"] == seed and s["stage"] == stage)


def run_info(lane: str, exp: str, seed: int) -> dict:
    """Inputs of one run: the plan record of its signature stage and the watcher's descriptor and status."""
    st = plan_record(LANES[lane], exp, seed)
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
    boxsize = float(D["boxsize"])
    fa = res.get("first_radius_above_bound")
    if fa is not None:
        first, t1_source = float(fa["radius"]), f"watcher ({fa['grid']} grid)"
        ext = (D["ext_r_max"], D["ext_subdivisions"]) if "ext_r_max" in D else None
    else:
        step = round(boxsize / 60, 10)
        n1 = int(math.floor(bound / step)) + 1
        first = round(n1 * step, 10)
        assert first > bound
        t1_source = "computed (watcher ext grid dropped): first point above the bound of the grid of step boxsize/60"
        ext = (first, n1 + 1)
    radii = [first] + [t for t in CITED[exp] if t > bound and abs(t - first) > 1e-12]
    if exp == "rimless":
        E = max(0.3, ext[0] if ext else 0.0)
        ext = (round(E, 10), int(round(E / 0.005)) + 1)
    pref = dd / f"subsegments_{base}"
    return {"ready": True, "lane": lane, "arm": LANES[lane], "exp": exp, "seed": seed, "data_dir": str(dd), "base": base,
            "positions": D["positions"], "tangents": D["tangents"], "boxsize": D["boxsize"], "sb_radius": D["sb_radius"],
            "stride": D.get("stride", 1), "r_max": D["r_max"], "eval_radius": D["report_radii"][0],
            "heat0": f"{pref}_rank_heatmap_rank0.csv", "starts": f"{pref}_segment_starts.csv", "births": f"{pref}_birth_summary.csv",
            "bound": bound, "first": first, "t1_source": t1_source, "watcher_has_t1": fa is not None, "radii": radii,
            "cited_below_bound": [t for t in CITED[exp] if t <= bound], "variant": status["t3_variant"],
            "beta1_Y_stored": int(status["stored_metadata"]["beta1_Y"]), "watch_dir": str(wdir), "watch_t3": status["t3_dir"],
            "edges": str(wdir / "audit" / "edges_stride1.csv"), "window": status.get("pair_counts", {}).get("window"),
            "ext": ext}


def julia(script: Path, args: list[str], log: Path, need: float) -> float:
    env = dict(os.environ, JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="")
    wait_mem(need)
    t0 = time.time()
    with open(log, "x") as fh:
        proc = subprocess.run(["/usr/bin/time", "-v", JULIA, f"--project={JULIA_PROJECT}", str(script), *args], stdout=fh,
                              stderr=subprocess.STDOUT, env=env, cwd="/tmp")
    if proc.returncode != 0:
        raise RuntimeError(f"{script.name} failed (exit {proc.returncode}), see {log}")
    return time.time() - t0


def run_dir(lane: str, exp: str, seed: int) -> Path:
    return OUT / lane / exp / f"seed_{seed:03d}"


def t3_done(lane: str, exp: str, seed: int, field: int) -> bool:
    return (run_dir(lane, exp, seed) / f"F{field}" / "modes_summary.json").exists()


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
    if not (d / "inputs.json").exists():
        (d / "inputs.json").write_text(json.dumps(I, indent=1))
    full = field == 2 and not I["watcher_has_t1"]
    args = ["--positions", I["positions"], "--tangents", I["tangents"], "--boxsize", str(I["boxsize"]),
            "--sb-radius", str(I["sb_radius"]), "--stride", str(I["stride"]), "--r-max", str(I["r_max"]),
            "--grid-heatmap", I["heat0"], "--report-radii", ",".join(repr(r) for r in [I["eval_radius"]] * full + I["radii"]),
            "--starts", I["starts"], "--modes", "curve,split,cloud" if full else "curve,cloud",
            "--edge-maps", "literal,corrected" if full else "corrected", "--field", str(field), "--package-check", "0",
            "--tri-samples", "500", "--tri-radii", repr(I["first"]), "--out-dir", str(out),
            "--label", f"{lane}_{exp}_seed{seed}_F{field}"]
    if full:
        args += ["--edges", I["edges"], "--stored-births", I["births"]]
    if I["ext"]:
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
    secs = julia(script, args, log, EXTRA_GB[exp] * (1.5 if full else 1.0))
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
    secs = julia(HERE / "fu_prime_betti.jl", args, log, EXTRA_GB[exp])
    return f"finished in {secs:.0f} s"


def all_jobs() -> list[tuple]:
    """Priority order: rimless and canonical compass first, then the cascade of arm spec, then e5_weights."""
    jobs = [("betti", l, e, s) for e in ("rimless", "phi007") for l in LANES for s in SEEDS]
    for e in ("rimless", "phi007"):
        for l in LANES:
            for s in SEEDS:
                for f in FIELDS:
                    jobs.append(("t3", l, e, s, f))
    for l in LANES:
        for e in ("phi_3", "phi_3_fd"):
            for s in SEEDS:
                for f in FIELDS:
                    jobs.append(("t3", l, e, s, f))
            jobs += [("betti", l, e, s) for s in SEEDS]
    return jobs


def job_done(job: tuple) -> bool:
    if job[0] == "t3":
        return t3_done(*job[1:])
    return (run_dir(*job[1:4]) / "beta1_Y_by_field.json").exists()


def claim(job: tuple) -> bool:
    cdir = OUT / "_claims"
    cdir.mkdir(parents=True, exist_ok=True)
    name = "_".join(str(x) for x in job) + ".claim"
    try:
        fd = os.open(cdir / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{os.getpid()} {time.strftime('%F %T')}\n".encode())
    os.close(fd)
    return True


def cmd_worker(k: int) -> None:
    for cycle in range(100):  # not-ready jobs (the watcher still auditing) are retried every 5 minutes
        waiting = 0
        for job in all_jobs():
            if job_done(job):
                continue
            I = run_info(*job[1:4])
            if not I["ready"]:
                waiting += 1
                continue
            if not claim(job):
                continue
            try:
                msg = cmd_t3(*job[1:]) if job[0] == "t3" else cmd_betti(*job[1:])
            except Exception as e:  # recorded, the worker continues
                msg = f"ERROR {type(e).__name__}: {e}"
            print(f"[{time.strftime('%F %T')}] worker {k} {job}: {msg}", flush=True)
        left = [j for j in all_jobs() if not job_done(j)]
        if not left:
            break
        unclaimed = [j for j in left if not (OUT / "_claims" / ("_".join(str(x) for x in j) + ".claim")).exists()]
        if not unclaimed:
            print(f"[{time.strftime('%F %T')}] worker {k}: {len(left)} jobs left, all claimed by other workers", flush=True)
            break
        print(f"[{time.strftime('%F %T')}] worker {k}: {waiting} jobs not ready, {len(left)} left, retry in 5 minutes", flush=True)
        time.sleep(300)
    print(f"[{time.strftime('%F %T')}] === worker {k} done", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# Reduced window for the e5_weights cascade lifts (added 2026-11-19 13:45, before any of their ranks was read).
# Their bounds are 1.25 to 1.51 (2.8 to 3.4 box sizes), so the first threshold above the bound lists about 7 million
# window pairs (W = 800), most of them several boxes long, and the edge map runs at about 2400 pairs per second
# (50 minutes per field before the segment passes; measured on e5_weights phi_3 seed 1). These lifts are rerun with
# the window W = 200 and the stored lengths 20, 40, ..., 200 only: a segment of length L <= 200 contains no pair with
# j - i > 199, so every birth of these 1500 stored segments is the same as with W = 800 (the argument of
# E5_signature_modes_window.jl). Fields F_2 (modes curve, split, cloud, corrected map, the watcher's edge classes) and
# F_43 (curve, cloud) on every lift, F_3 on two of them (F_3 and F_43 gave identical births on every segment of every
# E5 and E5b run computed before). Outputs F<p>_w200/. e5_weights phi_3 seed 1 keeps its W = 800 runs, already started.
# ---------------------------------------------------------------------------------------------------------------
RED_W = 200
RED_LENGTHS = ",".join(str(x) for x in range(20, 201, 20))
RED_F3 = {("phi_3", 2), ("phi_3_fd", 2)}


def red_dir(lane: str, exp: str, seed: int, field: int) -> Path:
    return run_dir(lane, exp, seed) / f"F{field}_w{RED_W}"


def cmd_t3r(lane: str, exp: str, seed: int, field: int) -> str:
    I = run_info(lane, exp, seed)
    if not I["ready"]:
        return "not ready"
    d = run_dir(lane, exp, seed)
    out = red_dir(lane, exp, seed, field)
    if (out / "modes_summary.json").exists():
        return "done"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists, is not empty and has no modes_summary.json; not overwritten")
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "inputs.json").exists():
        (d / "inputs.json").write_text(json.dumps(dict(I, reduced={"window": RED_W, "lengths": RED_LENGTHS}), indent=1))
    f2 = field == 2
    # the windowed script refuses a window below the largest length of its starts file, so it is given the stored
    # starts restricted to the lengths <= RED_W (rows copied unchanged, in their order)
    starts = d / f"segment_starts_le{RED_W}.csv"
    if not starts.exists():
        keep = set(int(x) for x in RED_LENGTHS.split(","))
        lines = Path(I["starts"]).read_text().splitlines()
        rows = [lines[0]] + [ln for ln in lines[1:] if ln.strip() and int(ln.split(",")[0]) in keep]
        tmp = starts.with_suffix(".tmp")
        tmp.write_text("\n".join(rows) + "\n")
        tmp.rename(starts)
    args = ["--positions", I["positions"], "--tangents", I["tangents"], "--boxsize", str(I["boxsize"]),
            "--sb-radius", str(I["sb_radius"]), "--stride", str(I["stride"]), "--r-max", str(I["r_max"]),
            "--grid-heatmap", I["heat0"], "--report-radii", ",".join(repr(r) for r in [I["eval_radius"]] * f2 + I["radii"]),
            "--starts", str(starts), "--modes", "curve,split,cloud" if f2 else "curve,cloud", "--edge-maps", "corrected",
            "--field", str(field), "--package-check", "0", "--tri-samples", "500", "--tri-radii", repr(I["first"]),
            "--window", str(RED_W), "--out-dir", str(out), "--label", f"{lane}_{exp}_seed{seed}_F{field}_w{RED_W}"]
    if f2:
        args += ["--edges", I["edges"]]
    if I["ext"]:
        args += ["--ext-r-max", repr(I["ext"][0]), "--ext-subdivisions", str(I["ext"][1])]
    log = d / f"T3_F{field}_w{RED_W}.log"
    if log.exists():
        log = d / f"T3_F{field}_w{RED_W}_attempt{int(time.time())}.log"
    secs = julia(HERE / "E5_signature_modes_window.jl", args, log, EXTRA_GB[exp])
    (d / f"T3_F{field}_w{RED_W}.time").write_text(f"{secs:.1f}\n")
    return f"finished in {secs:.0f} s"


def sched_jobs() -> list[tuple]:
    lane = "encoder_only_e5_weights"
    jobs = [("betti", lane, e, s) for e in ("phi_3", "phi_3_fd") for s in SEEDS]
    for f in (2, 43):
        for e in ("phi_3", "phi_3_fd"):
            for s in SEEDS:
                if (e, s) != ("phi_3", 1):
                    jobs.append(("t3r", lane, e, s, f))
    jobs += [("t3r", lane, e, s, 3) for (e, s) in sorted(RED_F3)]
    return jobs


def sched_done(job: tuple) -> bool:
    if job[0] == "betti":
        return (run_dir(*job[1:4]) / "beta1_Y_by_field.json").exists()
    return (red_dir(*job[1:]) / "modes_summary.json").exists()


def my_julia() -> int:
    out = subprocess.run(["ps", "-eo", "comm,args"], capture_output=True, text=True).stdout.splitlines()
    return sum(1 for ln in out if ln.startswith("julia") and str(OUT) in ln)


def cmd_sched(limit: int = 3) -> None:
    """One process that launches the jobs of sched_jobs() as children, so that at most `limit` Julia processes of
    this step (the three workers' included) run at a time."""
    children: dict = {}
    failed = set()
    while True:
        for job, p in list(children.items()):
            if p.poll() is not None:
                print(f"[{time.strftime('%F %T')}] sched {job}: exit {p.returncode}", flush=True)
                if p.returncode != 0:
                    failed.add(job)
                del children[job]
        pending = [j for j in sched_jobs() if not sched_done(j) and j not in children and j not in failed]
        if not pending and not children:
            break
        launched = False
        for job in pending:
            if not run_info(*job[1:4])["ready"]:
                continue
            if my_julia() >= limit or mem_gb() < MIN_GB + EXTRA_GB[job[2]]:
                break
            c0 = my_julia()
            cmd = [sys.executable, "-u", str(Path(__file__).resolve()), job[0], *[str(x) for x in job[1:]]]
            p = subprocess.Popen(cmd)
            children[job] = p
            print(f"[{time.strftime('%F %T')}] sched launched {job} (pid {p.pid}), {c0} Julia processes of this step before", flush=True)
            t0 = time.time()
            while my_julia() <= c0 and p.poll() is None and time.time() - t0 < 120:  # until its Julia process shows
                time.sleep(2)
            time.sleep(10)
            launched = True
            break
        if not launched:
            time.sleep(60)
    print(f"[{time.strftime('%F %T')}] === sched done; failed: {sorted(failed)}", flush=True)


def cmd_jobs() -> None:
    for job in all_jobs():
        print(job, "done" if job_done(job) else "")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["t3"]:
        print(cmd_t3(a[1], a[2], int(a[3]), int(a[4])))
    elif a[:1] == ["betti"]:
        print(cmd_betti(a[1], a[2], int(a[3])))
    elif a[:1] == ["info"]:
        print(json.dumps(run_info(a[1], a[2], int(a[3])), indent=1))
    elif a[:1] == ["worker"]:
        cmd_worker(int(a[1]))
    elif a[:1] == ["jobs"]:
        cmd_jobs()
    elif a[:1] == ["t3r"]:
        print(cmd_t3r(a[1], a[2], int(a[3]), int(a[4])))
    elif a[:1] == ["sched"]:
        cmd_sched()
    else:
        raise SystemExit(__doc__)
