"""E5b final (2026-11-19): independent_checks.jl (breadth-first forests, no union-find, no cha_common.jl)
against the field reruns of e5bfinal_driver.py, corrected edge map, on 30 stored segments at the lengths where
the counts move, at the thresholds of the rerun. As e5final_indep.py for E5. The package comparison in
independent_checks.jl uses the literal map, so where the annotations differ between the maps curve_vs_package
can differ by design.

    python e5bfinal_indep.py run LANE EXP SEED FIELD
    python e5bfinal_indep.py all        the fixed list below, one process at a time
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e5bfinal_driver as D  # noqa: E402

LENGTHS = {"rimless": "170,180,190,200", "phi007": "110,120,130,140", "phi_3": "20,40,60,80", "phi_3_fd": "20,40,60,80"}
# chosen before the reruns were read: the smallest bound, a beta_1(Y) = 2 cover with the largest t1, the largest
# spec compass bound, one rimless run over F_3, and two cascade runs whose t1 was computed here (watcher ext dropped)
JOBS = [("encoder_only_e5_weights", "rimless", 4, 43), ("encoder_only_e5_weights", "phi007", 1, 43),
        ("encoder_only_spec", "phi007", 2, 43), ("encoder_only_spec", "rimless", 3, 3),
        ("encoder_only_spec", "phi_3", 1, 43), ("encoder_only_spec", "phi_3_fd", 2, 43),
        # added 15:20, after the canonical compass reruns had been inspected: a beta_1(Y) = 3 cascade cover (reduced
        # window), and the canonical compass cover with 109010 pairs left unmapped by the corrected map
        ("encoder_only_e5_weights", "phi_3", 3, 43), ("encoder_only_e5_weights", "phi007", 2, 43)]


def my_julia_processes() -> int:
    """Julia processes of this step (their arguments name the E5b_final output folder)."""
    import subprocess
    out = subprocess.run(["ps", "-eo", "comm,args"], capture_output=True, text=True).stdout.splitlines()
    return sum(1 for ln in out if ln.startswith("julia") and "E5b_final_2026-11-19" in ln)


def wait_slot(limit: int = 3) -> None:
    while my_julia_processes() >= limit:
        time.sleep(60)


def run(lane: str, exp: str, seed: int, field: int) -> str:
    I = D.run_info(lane, exp, seed)
    d = D.run_dir(lane, exp, seed)
    t3 = d / f"F{field}"
    if not (t3 / "modes_summary.json").exists():
        t3 = D.red_dir(lane, exp, seed, field)  # reduced window: its starts file and lengths <= 200
    if not (t3 / "modes_summary.json").exists():
        return "rerun missing"
    starts = I["starts"] if t3.name == f"F{field}" else str(d / f"segment_starts_le{D.RED_W}.csv")
    out = d / f"independent_check_F{field}.json"
    if out.exists():
        return "done"
    args = ["--positions", I["positions"], "--tangents", I["tangents"], "--boxsize", str(I["boxsize"]),
            "--sb-radius", str(I["sb_radius"]), "--stride", str(I["stride"]), "--r-max", str(I["r_max"]),
            "--r-pkg", repr(max(I["radii"])), "--starts", starts, "--radii", ",".join(repr(r) for r in I["radii"]),
            "--field", str(field), "--modes", "curve,cloud", "--edge-map", "corrected", "--t3-dir", str(t3),
            "--t3-suffix", "_corrected", "--n-segments", "30", "--seed", "7", "--lengths", LENGTHS[exp], "--out", str(out)]
    if Path(I["edges"]).exists():
        args += ["--edges", I["edges"]]
    log = d / f"independent_check_F{field}.log"
    secs = D.julia(D.TOOLS / "independent_checks.jl", args, log, D.EXTRA_GB[exp])
    return f"finished in {secs:.0f} s"


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["run"]:
        print(run(a[1], a[2], int(a[3]), int(a[4])))
    elif a[:1] == ["all"]:
        for job in JOBS:
            try:
                while not ((D.run_dir(*job[:3]) / f"F{job[3]}" / "modes_summary.json").exists()
                           or (D.red_dir(*job) / "modes_summary.json").exists()):
                    time.sleep(120)  # the rerun of this job is not written yet
                wait_slot(3)  # at most 3 compute processes of this step at a time
                msg = run(*job)
            except Exception as e:
                msg = f"ERROR {type(e).__name__}: {e}"
            print(f"[{time.strftime('%F %T')}] {job}: {msg}", flush=True)
        print(f"[{time.strftime('%F %T')}] === indep done", flush=True)
    else:
        raise SystemExit(__doc__)
