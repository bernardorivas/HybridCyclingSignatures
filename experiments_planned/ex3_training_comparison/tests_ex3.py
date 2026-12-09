"""CPU tests of the Example 3 training comparison code (no pytest on this machine: plain assertions, JSON report).

Run from ``code/`` with one thread:
    OMP_NUM_THREADS=1 python experiments_planned/ex3_training_comparison/tests_ex3.py --out-dir <new dir under tests/>

Every test writes only below ``--out-dir``. The report is ``<out-dir>/tests_report.json``.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CODE_ROOT = HERE.parents[1]
for p in (str(CODE_ROOT), str(HERE), str(HERE.parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from chyll_v2.chyll_v2.data import identify_gluing_bool, identify_seam_bool  # noqa: E402
from chyll_v2.chyll_v2.systems.compass_gait import CompassGait  # noqa: E402
import ex3_data  # noqa: E402
import ex3_models  # noqa: E402
import ex3_topology as topo  # noqa: E402
from psi_system import SLOPE_ORDER, PsiCompassGait, guard_psi, psi_to_theta, reset_psi, theta_to_psi  # noqa: E402

PY = str(CODE_ROOT / ".venv" / "bin" / "python")
RESULTS = {}


def test(fn):
    def wrapper(ctx):
        t0 = time.time()
        try:
            detail = fn(ctx) or {}
            RESULTS[fn.__name__] = {"passed": True, "seconds": time.time() - t0, **detail}
            print(f"PASS {fn.__name__} ({time.time() - t0:.1f} s)", flush=True)
        except Exception as exc:  # noqa: BLE001
            RESULTS[fn.__name__] = {"passed": False, "seconds": time.time() - t0, "error": repr(exc),
                                    "traceback": traceback.format_exc()}
            print(f"FAIL {fn.__name__}: {exc!r}", flush=True)
    wrapper.__name__ = fn.__name__
    return wrapper


def run(cmd, log_path):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(log_path, "w") as f:
        rc = subprocess.run(cmd, cwd=str(CODE_ROOT), stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if rc != 0:
        raise RuntimeError(f"command failed ({rc}): {' '.join(map(str, cmd))}; log {log_path}")


# ----------------------------------------------------------------------
# 1. Coordinates and system
# ----------------------------------------------------------------------


@test
def test_fields_guard_reset_against_theta(ctx):
    rng = np.random.default_rng(11)
    out = {}
    for lab in SLOPE_ORDER:
        ps = PsiCompassGait(lab)
        th = CompassGait(phi=ps.phi)
        X = np.column_stack([rng.uniform(-0.6, 0.6, (500, 2)), rng.uniform(-3, 3, (500, 2))])
        f = max(np.abs(ps.base_vector_field(theta_to_psi(x, ps.phi)) - th.base_vector_field(x)).max() for x in X)
        r = max(np.abs(ps.reset_map(theta_to_psi(x, ps.phi)) - theta_to_psi(th.reset_map(x), ps.phi)).max() for x in X)
        g = max(abs(ps.is_guard_hit(0, theta_to_psi(x, ps.phi)) - th.is_guard_hit(0, x)) for x in X)
        assert f < 1e-11 and r < 1e-13 and g < 1e-13, (lab, f, r, g)
        out[lab] = {"field": f, "reset": r, "guard": g}
    return {"max_differences": out}


@test
def test_hybrid_data_shared_across_slopes(ctx):
    """Guard, side condition, direction and reset are identical across slopes; only the field differs."""
    rng = np.random.default_rng(12)
    systems = [PsiCompassGait(lab) for lab in SLOPE_ORDER]
    X = np.column_stack([rng.uniform(-0.6, 0.6, (300, 2)), rng.uniform(-3, 3, (300, 2))])
    field_diff = 0.0
    for x in X:
        r0 = systems[0].reset_map(x)
        g0 = systems[0].is_guard_hit(0, x)
        for s in systems[1:]:
            assert np.array_equal(s.reset_map(x), r0)
            assert s.is_guard_hit(0, x) == g0 == guard_psi(x)
            assert s.guard_direction == systems[0].guard_direction == -1
            d = s.base_vector_field(x) - systems[0].base_vector_field(x)
            assert np.all(d[:2] == 0.0)
            field_diff = max(field_diff, float(np.abs(d).max()))
    assert field_diff > 1e-3
    for s in systems:
        assert type(s).reset_map is PsiCompassGait.reset_map and type(s).is_guard_hit is PsiCompassGait.is_guard_hit
    return {"max_field_difference_across_slopes": field_diff}


@test
def test_initial_conditions_translate(ctx):
    for lab in SLOPE_ORDER:
        ps = PsiCompassGait(lab)
        th = CompassGait(slope_config=ps.slope_config) if ps.slope_config is not None else CompassGait(phi=ps.phi)
        r1, r2 = np.random.default_rng(5), np.random.default_rng(5)
        for _ in range(20):
            a = ps.sample_initial_condition(r1)
            b = th.sample_initial_condition(r2)
            assert np.abs(psi_to_theta(a, ps.phi) - b).max() < 1e-15
    return {}


@test
def test_semiflow_round_trip(ctx):
    """tau-semiflow in psi against chyll_v2 in theta from the same starts, tight tolerances."""
    out = {}
    for lab in SLOPE_ORDER:
        ps = PsiCompassGait(lab)
        th = CompassGait(phi=ps.phi)
        rng = np.random.default_rng(7)
        worst = {"state": 0.0, "s": 0.0}
        for k in range(2):
            x0 = ps.sample_initial_condition(rng)
            tp = ps.generate_trajectory(x0, tau=0.05, n_steps=250, rtol=1e-12, atol=1e-14)
            tt = th.generate_trajectory(psi_to_theta(x0, ps.phi), tau=0.05, n_steps=250, rtol=1e-12, atol=1e-14)
            back = psi_to_theta(tp.states, ps.phi)
            assert np.array_equal(identify_gluing_bool(tp), identify_gluing_bool(tt))
            assert np.array_equal(identify_seam_bool(tp), identify_seam_bool(tt))
            # Impact times: entry index and s at entry give t_hit = k tau - s.
            ent_p = np.where((tp.states[:-1, 4] == 0) & (tp.states[1:, 4] > 0))[0]
            ent_t = np.where((tt.states[:-1, 4] == 0) & (tt.states[1:, 4] > 0))[0]
            assert np.array_equal(ent_p, ent_t)
            hit_p = (ent_p + 1) * 0.05 - tp.states[ent_p + 1, 4]
            hit_t = (ent_t + 1) * 0.05 - tt.states[ent_t + 1, 4]
            # Reset states: first base sample after each gluing edge.
            glue = np.where(identify_gluing_bool(tp))[0] + 1
            worst["state"] = max(worst["state"], float(np.abs(back - tt.states).max()))
            worst["s"] = max(worst["s"], float(np.abs(tp.states[:, 4] - tt.states[:, 4]).max()))
            worst["impact_time"] = max(worst.get("impact_time", 0.0), float(np.abs(hit_p - hit_t).max()) if len(hit_p) else 0.0)
            worst["post_reset_state"] = max(worst.get("post_reset_state", 0.0),
                                            float(np.abs(back[glue] - tt.states[glue]).max()) if len(glue) else 0.0)
            worst["n_impacts"] = worst.get("n_impacts", 0) + int(len(ent_p))
        assert worst["state"] < 1e-7 and worst["impact_time"] < 1e-8, (lab, worst)
        assert worst["n_impacts"] > 0
        out[lab] = worst
    return {"max_differences": out}


@test
def test_off_guard_filter(ctx):
    """A trajectory with an off-guard cylinder sample is rejected; a clean one passes."""
    ps = PsiCompassGait("phi_1")
    tr = ps.generate_trajectory(ps.sample_initial_condition(np.random.default_rng(1)), 0.05, 200)
    assert ps.trajectory_status(tr) == "ok"
    bad = copy.deepcopy(tr)
    cyl = np.where(bad.states[:, 4] > 0)[0]
    bad.states[cyl[0], 0] += 0.1
    assert ps.trajectory_status(bad) == "off_guard"
    return {}


# ----------------------------------------------------------------------
# 2. Data
# ----------------------------------------------------------------------


@test
def test_data_generation_and_hashes(ctx):
    d = ctx["data"]
    metas = {}
    for lab in ctx["slopes"]:
        for split, n in (("train", 6), ("heldout", 4)):
            m = ex3_data.generate(lab, split, d, n_trajectories=n, n_steps=120)
            trajs, meta = ex3_data.load_dataset(d, lab, split, verify=True)
            assert meta["sha256_states_array"] == m["sha256_states_array"]
            assert len(trajs) == m["generation_report"]["n_kept"]
            assert all(PsiCompassGait(lab).trajectory_status(t) == "ok" for t in trajs)
            metas[f"{lab}_{split}"] = {"sha": m["sha256_states_array"][:16], "report": m["generation_report"]}
    try:
        ex3_data.generate(ctx["slopes"][0], "train", d, n_trajectories=2, n_steps=50)
        raise AssertionError("generate overwrote cached data")
    except SystemExit:
        pass
    # Determinism: the same seed gives the same arrays.
    d2 = ctx["out"] / "data_repeat"
    m2 = ex3_data.generate(ctx["slopes"][1], "train", d2, n_trajectories=6, n_steps=120)
    assert m2["sha256_states_array"] == json.loads((d / f"{ctx['slopes'][1]}_train.json").read_text())["sha256_states_array"]
    return {"datasets": metas}


# ----------------------------------------------------------------------
# 3. Arms
# ----------------------------------------------------------------------


def train_cmd(ctx, arm, run_dir, extra, S=60):
    return [PY, str(HERE / "ex3_train.py"), "--arm", arm, "--data-dir", str(ctx["data"]), "--run-dir", str(run_dir),
            "--budget-S", str(S), "--curriculum-horizons", "5,10", "--batch-size", "8", "--log-every", "1",
            "--ode-method", "rk4", "--ode-step-size", "0.01", "--no-adjoint", "--device", "cpu"] + extra


def read_log(run_dir):
    return [json.loads(x) for x in (Path(run_dir) / "train_log.jsonl").read_text().splitlines() if x.strip()]


def check_decrease(recs, horizon=5, k=5):
    r = [x["total"] for x in recs if x["horizon"] == horizon]
    assert all(np.isfinite(x["total"]) for x in recs)
    first, last = float(np.mean(r[:k])), float(np.mean(r[-k:]))
    assert last < first, (first, last)
    return first, last


@test
def test_arms_train(ctx):
    runs = ctx["out"] / "runs"
    s0, s1 = ctx["slopes"][0], ctx["slopes"][1]
    ind = runs / "independent" / s0 / "seed_001"
    run(train_cmd(ctx, "independent", ind, ["--slope", s0, "--seed", "1"]), ctx["out"] / "ind.log")
    pc = runs / "pc" / s1 / "seed_001"
    run(train_cmd(ctx, "pc", pc, ["--slope", s1, "--seed", "1", "--init-from", str(ind / "model.pt"),
                                  "--anchor-from", str(ind / "model.pt"), "--w-anchor", "1.0"]), ctx["out"] / "pc.log")
    joint = runs / "joint" / "seed_001"
    run(train_cmd(ctx, "joint", joint, ["--slopes", ",".join(ctx["slopes"]), "--seed", "1"], S=30),
        ctx["out"] / "joint.log")
    ctx["runs"] = {"independent": ind, "pc": pc, "joint": joint}
    out = {}
    for arm, rd in ctx["runs"].items():
        side = json.loads((rd / "ex3_run.json").read_text())
        assert side["status"] == "complete"
        out[arm] = {"loss_first_last_h5": check_decrease(read_log(rd)), "steps": side["steps_done"],
                    "wall_seconds": side["wall_seconds"]}
    # Equal budget: joint takes n_slopes * S steps.
    sj = json.loads((joint / "ex3_run.json").read_text())
    assert sj["total_steps"] == 30 * len(ctx["slopes"])
    try:
        run(train_cmd(ctx, "independent", ind, ["--slope", s0, "--seed", "1"]), ctx["out"] / "ind_again.log")
        raise AssertionError("trainer wrote into an existing run")
    except RuntimeError:
        pass
    return out


@test
def test_warm_start_and_anchor(ctx):
    ind, pc = ctx["runs"]["independent"], ctx["runs"]["pc"]
    si = json.loads((ind / "ex3_run.json").read_text())
    sp = json.loads((pc / "ex3_run.json").read_text())
    assert sp["init_from"]["state_digest"] == si["final_state_digest"]
    assert sp["init_from"]["file_sha256"] == si["model_sha256"]
    recs = read_log(pc)
    assert recs[0]["step"] == 0 and recs[0]["L_anchor"] == 0.0, recs[0]
    assert any(r["L_anchor"] > 0 for r in recs[1:])
    # Direct check: the anchoring term is zero when E_k = E_{k-1}.
    cfg = ex3_models.compass_config()
    torch.manual_seed(0)
    enc = ex3_models.Encoder(cfg)
    x = torch.randn(32, 5)
    assert float(ex3_models.anchor_loss(enc, copy.deepcopy(enc), x)) == 0.0
    # Independent runs start from the seeded initialization, not from another model.
    assert si["init_from"] is None and si["anchor_from"] is None
    return {"pc_first_L_anchor": recs[0]["L_anchor"], "pc_last_L_anchor": recs[-1]["L_anchor"]}


@test
def test_joint_field_uses_phi(ctx):
    joint = ctx["runs"]["joint"]
    m = ex3_models.load_run(joint)
    z = torch.randn(16, 11)
    phis = [ex3_models.phi_normalized(0.07), ex3_models.phi_normalized(np.radians(5.2))]
    v = [m.nets.vfield(z, torch.tensor([p])) for p in phis]
    diff = float((v[0] - v[1]).abs().max())
    assert diff > 1e-6
    zz = z.clone()
    ph = torch.full((16, 1), phis[0], requires_grad=True)
    m.nets.vfield.mlp.requires_grad_(False)
    out = m.nets.vfield(zz, ph).sum()
    out.backward()
    assert float(ph.grad.abs().max()) > 0
    # Mixed batches: logged slope counts show more than one slope in some batch.
    recs = read_log(joint)
    mixed = sum(1 for r in recs if sum(c > 0 for c in r["slope_counts"]) > 1)
    assert mixed > 0
    # The fixed-slope wrapper used by the analysis passes phi through.
    f0, f1 = m.field(0.07), m.field(np.radians(5.2))
    assert float((f0(z) - f1(z)).abs().max()) > 1e-6
    return {"field_difference": diff, "mixed_batches": mixed, "logged_batches": len(recs)}


@test
def test_data_equal_across_arms(ctx):
    hashes = {}
    for arm, rd in ctx["runs"].items():
        side = json.loads((rd / "ex3_run.json").read_text())
        for lab, meta in side["data"].items():
            cached = json.loads((ctx["data"] / f"{lab}_train.json").read_text())
            assert meta["sha256_states_array"] == cached["sha256_states_array"]
            assert meta["digest"] == cached["digest"]
            hashes.setdefault(lab, set()).add(meta["sha256_states_array"])
    assert all(len(v) == 1 for v in hashes.values())
    return {"slopes": sorted(hashes)}


# ----------------------------------------------------------------------
# 4. Queue driver
# ----------------------------------------------------------------------


@test
def test_queue_plan_and_execution(ctx):
    qroot = ctx["out"] / "queue_e2e"
    base = [PY, str(HERE / "run_queue.py"), "--out-root", str(qroot), "--log-dir", str(qroot / "logs"),
            "--slopes", ",".join(ctx["slopes"]), "--seeds", "1", "--budget-S", "20", "--curriculum-horizons", "5,10",
            "--batch-size", "8", "--log-every", "5", "--data-n-trajectories", "4", "--heldout-n-trajectories", "3",
            "--data-n-steps", "120", "--max-procs", "2", "--launch-spacing", "0", "--poll", "0.5"]
    plan = subprocess.run(base, cwd=str(CODE_ROOT), capture_output=True, text=True)
    assert plan.returncode == 0 and "plan:" in plan.stdout
    full = subprocess.run([PY, str(HERE / "run_queue.py")], cwd=str(CODE_ROOT), capture_output=True, text=True)
    assert full.returncode == 0 and "plan: 40 stages" in full.stdout
    assert not (qroot / "_stages").exists()
    run(base + ["--execute"], ctx["out"] / "queue_execute.log")
    done = sorted(p.name for p in (qroot / "_stages").glob("*.done"))
    n_expected = 2 * len(ctx["slopes"]) + 1 + 1 + (len(ctx["slopes"]) - 1) * 2
    assert len(done) == n_expected, (len(done), n_expected, done)
    # Resume: a second execution launches nothing.
    run(base + ["--execute"], ctx["out"] / "queue_resume.log")
    txt = (ctx["out"] / "queue_resume.log").read_text()
    assert "launched" not in txt, txt[-2000:]
    # Recovery of an interrupted stage: dead pid, partial folder -> moved aside, never deleted.
    sys.argv = ["run_queue.py"]
    import run_queue as rq
    sdir = ctx["out"] / "queue_recover" / "_stages"
    sdir.mkdir(parents=True)
    a = argparse.Namespace()
    st = rq.Stage("train:x", "train", ["true"], ctx["out"] / "queue_recover" / "run_x")
    st.output.mkdir(parents=True)
    (st.output / "train_log.jsonl").write_text("{}\n")
    (sdir / "train_x.running").write_text(json.dumps({"pid": 999999, "device": "cpu", "start": 0}))
    for k, v in dict(stages_dir=sdir, log_dir=sdir, retry_failed=False).items():
        setattr(a, k, v)
    drv = rq.Driver(a, [st])
    drv.recover()
    moved = list((ctx["out"] / "queue_recover").glob("run_x.incomplete-*"))
    assert len(moved) == 1 and (moved[0] / "train_log.jsonl").exists() and not st.output.exists()
    ctx["queue_root"] = qroot
    return {"done_markers": len(done)}


# ----------------------------------------------------------------------
# 5. Analysis
# ----------------------------------------------------------------------


@test
def test_analyze(ctx):
    out_dir = ctx["out"] / "analysis"
    qroot = ctx["queue_root"]
    # Held-out sets for the archived phi_2 model at test size.
    if not (ctx["data"] / "phi_2_heldout.npz").exists():
        ex3_data.generate("phi_2", "heldout", ctx["data"], n_trajectories=4, n_steps=120)
    cmd = [PY, str(HERE / "analyze.py"), "--out-dir", str(out_dir), "--data-dir", str(ctx["data"]),
           "--run-dir", str(qroot / "runs" / "pc" / "phi_1" / "seed_001"),
           "--run-dir", str(qroot / "runs" / "independent" / "phi007" / "seed_001"),
           "--archived", "phi_1,phi_2", "--exact", "--slopes", "phi007,phi_1,phi_2",
           "--daughter-slopes", "phi_1", "--C-values", "0.3,1.0", "--samples-per-stride", "600"]
    run(cmd, ctx["out"] / "analyze.log")
    res = json.loads((out_dir / "analysis.json").read_text())
    fit = {(r["set"], r["slope"]): r for r in res["fit"]}
    assert ("archived", "phi_1") in fit and ("archived", "phi_2") in fit
    for r in res["fit"]:
        assert np.isfinite(r["reconstruction.mean"]) and np.isfinite(r["rollout_rms_per_trajectory.mean"])
        assert np.isfinite(r["gluing_gap.mean"]) and np.isfinite(r["seam_angle_entry_rad.mean"])
    chart = res["chart"]
    assert any(r["set"] == "archived" and r["slope_a"] == "phi_1" for r in chart)
    rows = {(r["set"], r["C"], r["tube"], r["slope"]): r for r in res["topology_rows"]}
    ex = rows[("exact", "1.0", "per_slope", "phi_1")]
    assert ex["integer_class"] == 2
    # E4: F_2 threshold 0.0666 (continuous strand separation 0.0666084); tolerance two lift spacings.
    assert abs(ex["F2_threshold_t"] - 0.0666084) <= 2 * ex["delta"], ex
    assert ("exact", "1.0", "shared", "phi_1") in rows
    arch = rows[("archived", "0.3", "per_slope", "phi_1")]
    tiny = [k for k in rows if k[0].startswith("pc_seed1")]
    return {"exact_C1_phi_1": {k: ex[k] for k in ("integer_class", "F2_threshold_t", "h", "delta", "contained")},
            "archived_C0.3_phi_1": {k: arch.get(k) for k in ("integer_class", "F2_threshold_t", "F3_threshold_t", "h",
                                                             "gap_max", "contained", "sup_distance_to_core", "tube_R")},
            "tiny_model_rows": [list(k) for k in tiny], "n_topology_rows": len(rows)}


# ----------------------------------------------------------------------
# 6. Repository untouched
# ----------------------------------------------------------------------


@test
def test_git_only_untracked(ctx):
    out = subprocess.run(["git", "-C", str(CODE_ROOT), "status", "--short"], capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if l.strip()]
    bad = [l for l in lines if not l.startswith("??")]
    assert not bad, bad
    return {"status_lines": lines}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--only", type=str, default=None)
    args = ap.parse_args(argv)
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise SystemExit(f"{args.out_dir} exists and is not empty")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    ctx = {"out": args.out_dir, "data": args.out_dir / "data", "slopes": ["phi007", "phi_1"]}
    tests = [test_fields_guard_reset_against_theta, test_hybrid_data_shared_across_slopes,
             test_initial_conditions_translate, test_semiflow_round_trip, test_off_guard_filter,
             test_data_generation_and_hashes, test_arms_train, test_warm_start_and_anchor,
             test_joint_field_uses_phi, test_data_equal_across_arms, test_queue_plan_and_execution,
             test_analyze, test_git_only_untracked]
    t0 = time.time()
    for t in tests:
        if args.only and args.only not in t.__name__:
            continue
        t(ctx)
    report = {"seconds": time.time() - t0, "passed": sum(r["passed"] for r in RESULTS.values()),
              "failed": [k for k, r in RESULTS.items() if not r["passed"]], "results": RESULTS}
    (args.out_dir / "tests_report.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("seconds", "passed", "failed")}))
    return 0 if not report["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
