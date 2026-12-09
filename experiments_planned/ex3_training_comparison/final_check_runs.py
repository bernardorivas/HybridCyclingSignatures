"""Completeness check of the 30 Ex3 training runs (2026-11-19). Reads only; writes one JSON report.

For every run: status complete, model.pt sha256 equal to the recorded ``model_sha256``, steps_done = total_steps =
S (3000) per slope model and 5 S (15000) per joint model, the last training-log record at step total - 1, the data hashes
equal to the cached dataset records (so equal across arms), the done marker of its queue stage. For every
predictor-corrector stage additionally: the warm start and the anchor are the stage k - 1 model of the same seed (the
independent 0.07 rad run for k = 1) with matching file sha256, the anchoring rule is the union of slopes k - 1 and k
(``anchor_states``), the previous slope is the one before k in the chain order, the slope k - 1 hashes equal the cached
training set, the generator seed is [seed, 20], ``anchor_n_states`` is [B H, B H] at the first and last record, the
config records the same rule, and the stage started after the trainer change of 19:27:23 on 2026-11-18.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

CHAIN = ["phi007", "phi_1", "phi_2", "phi_3", "phi_4_cloud"]
S = 3000
SEEDS = [1, 2, 3]
BATCH = 64
TRAINER_CHANGE = datetime(2026, 11, 18, 19, 27, 23)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def last_log(p: Path):
    lines = [x for x in p.read_text().splitlines() if x.strip()]
    return json.loads(lines[0]), json.loads(lines[-1]), len(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    a.out_root = a.out_root.resolve()
    runs = a.out_root / "runs"
    data = {}
    for lab in CHAIN:
        rec = json.loads((a.out_root / "data" / f"{lab}_train.json").read_text())
        data[lab] = rec["sha256_states_array"]
    expected = []
    for s in SEEDS:
        expected.append(("joint", None, s, runs / "joint" / f"seed_{s:03d}", f"train_joint_s{s}.done"))
        for lab in CHAIN:
            expected.append(("independent", lab, s, runs / "independent" / lab / f"seed_{s:03d}",
                             f"train_independent_{lab}_s{s}.done"))
        for lab in CHAIN[1:]:
            expected.append(("pc", lab, s, runs / "pc" / lab / f"seed_{s:03d}", f"train_pc_{lab}_s{s}.done"))
    report = {"created": datetime.now().isoformat(timespec="seconds"), "S": S, "runs": [], "failures": []}
    for arm, lab, seed, d, marker in expected:
        r = {"arm": arm, "slope": lab, "seed": seed, "run_dir": str(d), "checks": {}}
        c = r["checks"]
        side = json.loads((d / "ex3_run.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        steps_expected = 5 * S if arm == "joint" else S
        msha = sha256(d / "model.pt")
        first, last, nlog = last_log(d / "train_log.jsonl")
        r["model_sha256"] = msha
        c["status_complete"] = side.get("status") == "complete"
        c["model_sha256_matches_record"] = msha == side.get("model_sha256")
        c["steps_done"] = side.get("steps_done") == steps_expected
        c["total_steps"] = side.get("total_steps") == steps_expected
        c["log_last_step"] = last["step"] == steps_expected - 1
        c["w_v_1"] = side["loss"]["w_v"] == 1.0
        c["solver_rk4_0.01_no_adjoint"] = (side["ode"]["method"] == "rk4" and side["ode"]["step_size"] == 0.01
                                          and side["ode"]["adjoint"] is False)
        c["seed"] = side["seed"] == seed
        c["device_cpu_one_thread"] = side["device"] == "cpu" and side["torch_threads"] == 1
        c["slopes"] = side["slopes"] == (CHAIN if arm == "joint" else [lab])
        c["data_hashes_equal_cached"] = all(side["data"][s]["sha256_states_array"] == data[s] for s in side["slopes"])
        c["stage_done_marker"] = (a.out_root / "_stages" / marker).exists()
        r["steps_done"] = side.get("steps_done")
        r["started"], r["finished"] = side.get("started"), side.get("finished")
        r["wall_seconds"], r["process_cpu_seconds"] = side.get("wall_seconds"), side.get("process_cpu_seconds")
        r["n_log_records"] = nlog
        if arm == "pc":
            k = CHAIN.index(lab)
            prev = CHAIN[k - 1]
            prev_dir = (runs / "independent" / prev if k == 1 else runs / "pc" / prev) / f"seed_{seed:03d}"
            prev_sha = sha256(prev_dir / "model.pt")
            ast = side.get("anchor_states") or {}
            cps = (cfg.get("system_params") or {}).get("pc_anchor_states") or {}
            c["init_from_is_stage_k-1"] = (Path(side["init_from"]["path"]).parent == prev_dir
                                           and side["init_from"]["file_sha256"] == prev_sha)
            c["init_loaded_digest_equal"] = side["init_from"]["state_digest"] == side["init_from"]["loaded_state_digest"]
            c["anchor_from_is_stage_k-1"] = (Path(side["anchor_from"]["path"]).parent == prev_dir
                                             and side["anchor_from"]["file_sha256"] == prev_sha
                                             and side["anchor_from"]["previous_slope"] == prev)
            c["anchor_states_union_rule"] = ast.get("rule", "").startswith("union of the B*H slope-k states")
            c["anchor_states_prev_slope"] = ast.get("slope_prev") == prev and ast.get("slope_k") == lab
            c["anchor_states_prev_hash_equals_cached"] = ast.get("sha256_states_array") == data[prev]
            c["anchor_resolved_from_model_sha"] = ast.get("resolved_from", {}).get("anchor_model_sha256") == prev_sha
            c["generator_seed_entropy"] = ast.get("generator_seed_entropy") == [seed, 20]
            c["config_records_union"] = (cps.get("slopes") == [prev, lab]
                                         and cps.get("slope_prev_sha256_states_array") == data[prev]
                                         and cps.get("generator_seed_entropy") == [seed, 20])
            c["anchor_n_states_first_and_last"] = (first.get("anchor_n_states") == [BATCH * 5, BATCH * 5]
                                                   and last.get("anchor_n_states") == [BATCH * 100, BATCH * 100])
            c["anchor_zero_at_step_0"] = first.get("L_anchor") == 0.0
            c["started_after_trainer_change"] = datetime.strptime(side["started"], "%Y-%m-%d %H:%M:%S") > TRAINER_CHANGE
            r["previous_slope"] = prev
            r["anchor_generator"] = ast.get("generator")
        r["all_ok"] = all(c.values())
        if not r["all_ok"]:
            report["failures"].append({"run_dir": str(d), "failed": [k for k, v in c.items() if not v]})
        report["runs"].append(r)
    # The predictor-corrector stages started after the change; no pc marker or process existed before it (note).
    pcs = [r for r in report["runs"] if r["arm"] == "pc"]
    report["earliest_pc_start"] = min(r["started"] for r in pcs)
    report["n_runs"] = len(report["runs"])
    report["n_ok"] = sum(r["all_ok"] for r in report["runs"])
    report["model_sha256_distinct"] = len({r["model_sha256"] for r in report["runs"]}) == len(report["runs"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("n_runs", "n_ok", "failures", "earliest_pc_start", "model_sha256_distinct")}, indent=1))
    return 0 if not report["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
