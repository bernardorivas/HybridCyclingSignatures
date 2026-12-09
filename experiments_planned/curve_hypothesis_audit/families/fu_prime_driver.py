"""Follow-up odd_prime (2026-11-18): the cited walker results above the bound over F_2, F_3 and F_43.

Recomputes, in the stored box cover of each run and with the stored segment starts, the rank-one counts of the
audit tools (signature_modes.jl, modes curve, split, cloud, corrected and literal edge map) over F_2, F_3 and F_43,
and beta_1(Y) over each field (fu_prime_betti.jl). The audit tools are used unmodified.

    python fu_prime_driver.py t3 RUN FIELD       one signature_modes.jl run
    python fu_prime_driver.py betti RUN          beta_1(Y) over F_2, F_3, F_43 and a rational proxy
    python fu_prime_driver.py indep RUN FIELD    independent_checks.jl against the T3 outputs
    python fu_prime_driver.py lane A|B|I           the sequence of one lane (run each lane in its own tmux session)
    python fu_prime_driver.py summarize          tables from the outputs (fu_prime_summarize.py)

Rules fixed before any rank was computed (2026-11-18):
- runs and thresholds t (the package threshold, the offset radius is r = t/2): rimless wheel, both direction sources, t = 0.275,
  compass gait phi = 0.07, vector-field directions t = 0.28, finite differences t = 0.435.
- fields F_2, F_3, F_43, modes curve, split, cloud, both edge maps (corrected is the one reported, literal validates).
- comparison space: the stored box cover of each run (positions, tangents, box size 0.3, sb_radius 1, stride 1).
- segments: the stored segment starts of each run, radius grid: the stored grid of the run.
- 95-percent onset: smallest segment length with at least 95 percent of the segments at rank one.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[2]
TOOLS = HERE.parent
OUTROOT = CODE / "experiments_planned/outputs/curve_hypothesis_audit_2026-11-18"
OUT = OUTROOT / "followup_2026-11-18/odd_prime"
RIM = OUTROOT / "followup_2026-11-18/rimless_above_bound"
ARC = OUTROOT / "archived"
CAS = CODE / "chyll_v2/cycling_signature/data/compass_gait_phi007"
JULIA = "/home/bernardo/.juliaup/bin/julia"
JULIA_PROJECT = str(CODE / "period_doubling/julia")
FIELDS = [2, 3, 43]


def rimless(src: str) -> dict:
    base = "continuous_lift_chyll_v2_phaseB" + ("_vfield" if src == "vfield" else "")
    d = RIM / base
    pref = d / f"subsegments_{base}"
    return dict(
        label=f"rimless_{src}", system="rimless wheel", source=src, t=0.275, r_max=0.3,
        positions=d / f"{base}_positions.csv", tangents=d / f"{base}_tangents.csv",
        heat0=Path(str(pref) + "_rank_heatmap_rank0.csv"), heat1=Path(str(pref) + "_rank_heatmap_rank1.csv"),
        starts=Path(str(pref) + "_segment_starts.csv"), births=Path(str(pref) + "_birth_summary.csv"),
        metadata=Path(str(pref) + "_metadata.txt"),
        edges=RIM / f"audit/followup_rimless_phaseB_{src}_above_bound/edges_stride1.csv",
        t1=RIM / f"audit/followup_rimless_phaseB_{src}_above_bound/T1/consecutive_summary.json",
        extra_radii=[0.254 if src == "diff" else 0.273], n_per_length=100)


def compass(src: str) -> dict:
    mid = "" if src == "diff" else "_vfield"
    pref = CAS / f"subsegments_chyll_v2_compass_phaseA{mid}"
    lift = "continuous_lift_chyll_v2_compass" + mid
    return dict(
        label=f"compass_{src}", system="compass gait, phi = 0.07", source=src, t=0.435 if src == "diff" else 0.28, r_max=0.5,
        positions=CAS / f"{lift}_positions.csv", tangents=CAS / f"{lift}_tangents.csv",
        heat0=Path(str(pref) + "_rank_heatmap_rank0.csv"), heat1=Path(str(pref) + "_rank_heatmap_rank1.csv"),
        starts=Path(str(pref) + "_segment_starts.csv"), births=Path(str(pref) + "_birth_summary.csv"),
        metadata=Path(str(pref) + "_metadata.txt"),
        edges=ARC / f"archived_compass_phi007_{src}/edges_stride1.csv",
        t1=ARC / f"archived_compass_phi007_{src}/T1/consecutive_summary.json",
        extra_radii=[], n_per_length=200)


RUNS = {k: v for k, v in ((f"rimless_{s}", rimless(s)) for s in ("diff", "vfield"))}
RUNS.update({f"compass_{s}": compass(s) for s in ("diff", "vfield")})
BOXSIZE, SB_RADIUS, STRIDE = 0.3, 1, 1


def julia(script: str, args: list[str], log: Path) -> float:
    env = dict(os.environ, JULIA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    t0 = time.time()
    with open(log, "w") as fh:
        proc = subprocess.run([JULIA, f"--project={JULIA_PROJECT}", str(script), *args],
                              stdout=fh, stderr=subprocess.STDOUT, env=env, cwd="/tmp")
    if proc.returncode != 0:
        raise SystemExit(f"{script} failed, see {log}")
    return time.time() - t0


def check_inputs(R: dict) -> None:
    for k in ("positions", "tangents", "heat0", "heat1", "starts", "births", "edges", "t1"):
        if not R[k].exists():
            raise SystemExit(f"missing input {k}: {R[k]}")


def cmd_t3(run: str, field: int) -> None:
    R = RUNS[run]
    check_inputs(R)
    d = OUT / run
    out = d / f"F{field}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} exists and is not empty")
    d.mkdir(parents=True, exist_ok=True)
    radii = ",".join(str(r) for r in [R["t"], *R["extra_radii"]])
    args = ["--positions", str(R["positions"]), "--tangents", str(R["tangents"]), "--boxsize", str(BOXSIZE),
            "--sb-radius", str(SB_RADIUS), "--stride", str(STRIDE), "--r-max", str(R["r_max"]),
            "--grid-heatmap", str(R["heat0"]), "--report-radii", radii, "--starts", str(R["starts"]),
            "--modes", "curve,split,cloud", "--edge-maps", "literal,corrected", "--field", str(field),
            "--package-check", "40", "--tri-samples", "500", "--tri-radii", str(R["t"]),
            "--edges", str(R["edges"]), "--stored-births", str(R["births"]),
            "--out-dir", str(out), "--label", f"{run}_F{field}"]
    secs = julia(TOOLS / "signature_modes.jl", args, d / f"T3_F{field}.log")
    (d / f"T3_F{field}.time").write_text(f"{secs:.1f}\n")
    print(f"{run} F_{field}: signature_modes.jl finished in {secs:.0f} s")


def cmd_betti(run: str) -> None:
    R = RUNS[run]
    check_inputs(R)
    d = OUT / run
    d.mkdir(parents=True, exist_ok=True)
    out = d / "beta1_Y_by_field.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    args = ["--positions", str(R["positions"]), "--tangents", str(R["tangents"]), "--boxsize", str(BOXSIZE),
            "--sb-radius", str(SB_RADIUS), "--stride", str(STRIDE), "--r-max", str(R["r_max"]),
            "--fields", "2,3,43,1000003", "--out", str(out), "--label", run]
    secs = julia(HERE / "fu_prime_betti.jl", args, d / "beta1_Y_by_field.log")
    print(f"{run}: beta_1(Y) by field finished in {secs:.0f} s")


INDEP_RADII = {"rimless_diff": [0.1, 0.254, 0.275], "rimless_vfield": [0.1, 0.273, 0.275],
               "compass_diff": [0.05, 0.2, 0.435], "compass_vfield": [0.05, 0.1, 0.28]}
INDEP_LENGTHS = {"rimless_diff": "170,180,190,200", "rimless_vfield": "170,180,190,200",
                 "compass_diff": "100,110,120,130,140", "compass_vfield": "100,110,120,130,140"}


def cmd_indep(run: str, field: int) -> None:
    """independent_checks.jl (breadth-first forests, no union-find, no cha_common.jl) against the T3 outputs of this
    follow-up and the package, on 30 stored segments at the lengths where the counts move, corrected edge map."""
    R = RUNS[run]
    check_inputs(R)
    d = OUT / run
    out = d / f"independent_check_F{field}.json"
    if out.exists():
        raise SystemExit(f"{out} exists")
    args = ["--positions", str(R["positions"]), "--tangents", str(R["tangents"]), "--boxsize", str(BOXSIZE),
            "--sb-radius", str(SB_RADIUS), "--stride", str(STRIDE), "--r-max", str(R["r_max"]), "--r-pkg", str(R["r_max"]),
            "--starts", str(R["starts"]), "--edges", str(R["edges"]),
            "--radii", ",".join(str(r) for r in INDEP_RADII[run]), "--field", str(field), "--edge-map", "corrected",
            "--t3-dir", str(d / f"F{field}"), "--t3-suffix", "_corrected", "--n-segments", "30", "--seed", "7",
            "--lengths", INDEP_LENGTHS[run], "--out", str(out)]
    secs = julia(TOOLS / "independent_checks.jl", args, d / f"independent_check_F{field}.log")
    print(f"{run} F_{field}: independent_checks.jl finished in {secs:.0f} s")


LANES = {
    # F_2 first in every lane, so that the validation against the stored counts comes first
    "A": [("t3", "rimless_diff", 2), ("t3", "rimless_diff", 3), ("t3", "rimless_diff", 43),
          ("t3", "rimless_vfield", 2), ("t3", "rimless_vfield", 3), ("t3", "rimless_vfield", 43),
          ("t3", "compass_diff", 2), ("t3", "compass_diff", 3), ("t3", "compass_diff", 43)],
    "I": [("indep", run, f) for run in ("compass_vfield", "compass_diff", "rimless_diff", "rimless_vfield") for f in (2, 3, 43)],
    "B": [("t3", "compass_vfield", 2), ("t3", "compass_vfield", 3), ("t3", "compass_vfield", 43),
          ("betti", "rimless_diff", None), ("betti", "rimless_vfield", None),
          ("betti", "compass_diff", None), ("betti", "compass_vfield", None)],
}


def cmd_lane(name: str) -> None:
    for kind, run, field in LANES[name]:
        # skip a step whose output already exists (a restarted lane never overwrites)
        if kind == "t3" and (OUT / run / f"F{field}" / "modes_summary.json").exists():
            print(f"skip {run} F_{field}: done")
            continue
        if kind == "betti" and (OUT / run / "beta1_Y_by_field.json").exists():
            print(f"skip betti {run}: done")
            continue
        if kind == "indep" and (OUT / run / f"independent_check_F{field}.json").exists():
            print(f"skip indep {run} F_{field}: done")
            continue
        if kind == "t3":
            cmd_t3(run, field)
        elif kind == "indep":
            cmd_indep(run, field)
        else:
            cmd_betti(run)
        sys.stdout.flush()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["t3"]:
        cmd_t3(a[1], int(a[2]))
    elif a[:1] == ["indep"]:
        cmd_indep(a[1], int(a[2]))
    elif a[:1] == ["betti"]:
        cmd_betti(a[1])
    elif a[:1] == ["lane"]:
        cmd_lane(a[1])
    elif a[:1] == ["summarize"]:
        sys.path.insert(0, str(HERE))
        import fu_prime_summarize
        fu_prime_summarize.main()
    else:
        raise SystemExit(__doc__)
