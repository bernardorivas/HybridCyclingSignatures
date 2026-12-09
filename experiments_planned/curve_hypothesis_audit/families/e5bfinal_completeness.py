"""E5b final (2026-11-19): completeness of the two E5b arms, identity of the subsegment starts with E5,
and the training logs.

Reads only. For each arm (spec, e5_weights), from encoder-only-plan.json:
  - encoder-only-outcomes.json: every planned stage has an outcome with status done,
  - _stages/<arm>_<exp>_seed_XXX_<stage>.done for every planned stage,
  - models: model.pt, config.json and ablation.json of every training stage; config seed equal to the
    training seed, device, ablation key, w_z = 0, the weights of the arm, vector field unchanged
    (ablation.json sha256 before and after), ablation status complete with the planned step count,
  - lifts: positions and tangents of every signature run, sample count equal to the metadata,
    n_s of the cascade lift (report), positions of lift_fd equal to those of lift,
  - signature outputs: metadata, rank heatmaps 0..3, segment starts, births, rank at radius, and the
    metadata parameters equal to the plan record of the signature stage,
  - segment starts: sha256 and rows, compared over seeds and arms per experiment, with the E5 runs of
    the same experiment (both lanes) and with the archived starts,
  - training logs (train_log.jsonl): non-finite values, the last logged row (all loss terms), the
    largest value of each term over the last horizon, and the stage logs in ~/runs/hcs/e5b for
    Traceback, Error, nan, inf.

    python e5bfinal_completeness.py OUT_JSON
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
OUTPUTS = CODE / "experiments_planned/outputs"
ROOT = OUTPUTS / "multiseed_encoder_only_2026-11-17"
E5_ROOTS = {"matched_gpu": OUTPUTS / "multiseed_matched_2026-11-17", "matched_cpu": OUTPUTS / "multiseed_matched_cpu_2026-11-17"}
STAGE_LOGS = Path("/home/bernardo/runs/hcs/e5b")
ARCHIVED_STARTS = {
    "rimless": CODE / "chyll_v2/cycling_signature/data/rimless_wheel/subsegments_chyll_v2_phaseB_diff_segment_starts.csv",
    "phi007": CODE / "chyll_v2/cycling_signature/data/compass_gait_phi007/subsegments_chyll_v2_compass_phaseA_segment_starts.csv",
    "phi_3": CODE / "period_doubling/data/compass_gait_latent/signatures/subsegments_compass_period8_segment_starts.csv",
}
TERMS = ("total", "L_x", "L_g", "L_v", "L_c", "L_conf")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def starts_rows(p: Path) -> list[tuple[int, int, int]]:
    with open(p) as fh:
        return [(int(r["segment_length"]), int(r["run_index"]), int(r["start_index"])) for r in csv.DictReader(fh)]


def parse_meta(p: Path) -> dict:
    out = {}
    for line in p.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def argv_value(argv: list[str], flag: str) -> str | None:
    val = None
    for i, x in enumerate(argv[:-1]):
        if x == flag:
            val = argv[i + 1]
    return val


def expand_lengths(s: str) -> list[int]:
    a, b, c = (int(x) for x in s.split(":"))
    return list(range(a, c + 1, b))


def train_log_report(p: Path) -> dict:
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    nonfinite = [(r.get("step"), k) for r in rows for k, v in r.items() if isinstance(v, float) and not math.isfinite(v)]
    last = rows[-1] if rows else {}
    hz = last.get("horizon")
    lastH = [r for r in rows if r.get("horizon") == hz]
    first = rows[0] if rows else {}
    return {"n_rows": len(rows), "nonfinite": nonfinite[:20], "n_nonfinite": len(nonfinite),
            "first": {k: first.get(k) for k in ("step", "horizon", *TERMS)},
            "last": {k: last.get(k) for k in ("step", "horizon", "lr", *TERMS)},
            "max_over_last_horizon": {k: max((r[k] for r in lastH if k in r), default=None) for k in TERMS},
            "min_over_last_horizon": {k: min((r[k] for r in lastH if k in r), default=None) for k in TERMS},
            "horizons": sorted({r.get("horizon") for r in rows})}


def stage_log_flags(p: Path) -> dict:
    if not p.exists():
        return {"exists": False}
    txt = p.read_text(errors="replace")
    pat = {"traceback": r"Traceback", "error": r"\bError\b|\bERROR\b", "nan": r"\bnan\b|\bNaN\b", "inf": r"\binf\b"}
    return {"exists": True, **{k: len(re.findall(v, txt)) for k, v in pat.items()}, "lines": txt.count("\n")}


def check(plan: dict, outcomes: dict) -> dict:
    res = {"problems": [], "runs": {}, "training": {}}
    flat = {o["stage"]: o for lst in outcomes.values() for o in lst}
    n_done = 0
    for st in plan["plan"]:
        arm = st["arm"]
        key = f"{arm}_{st['experiment']}_seed_{st['seed']:03d}_{st['stage']}"
        o = flat.get(key)
        if o is None or o.get("status") != "done":
            res["problems"].append(f"outcome missing or not done: {key}: {o}")
        else:
            n_done += 1
        if not (ROOT / "_stages" / f"{key}.done").exists():
            res["problems"].append(f"marker missing: {key}")
        lf = stage_log_flags(STAGE_LOGS / f"{key}.log")
        if not lf.get("exists"):
            res["problems"].append(f"stage log missing: {key}")
        elif lf["traceback"] or lf["error"]:
            res["problems"].append(f"stage log {key}: {lf}")
        argv = [str(x) for x in st["argv"]]
        if st["stage"].startswith("train"):
            rd = Path(argv_value(argv, "--run-dir"))
            rec = {"arm": arm, "experiment": st["experiment"], "seed": st["seed"], "stage": st["stage"], "run_dir": str(rd),
                   "stage_log": lf, "elapsed_s": (o or {}).get("elapsed_seconds")}
            ok = all((rd / f).is_file() and (rd / f).stat().st_size > 0 for f in ("model.pt", "config.json", "ablation.json", "train_log.jsonl"))
            rec["files_ok"] = ok
            if not ok:
                res["problems"].append(f"training files missing in {rd}")
            else:
                cfg = json.loads((rd / "config.json").read_text())
                ab = json.loads((rd / "ablation.json").read_text())
                rec.update({"config_seed": cfg.get("seed"), "config_device": cfg.get("device"), "config_ablation": cfg.get("ablation"),
                            "w": {k: cfg.get(k) for k in ("w_x", "w_z", "w_g", "w_v", "w_c")},
                            "loss": {k: ab["loss"].get(k) for k in ("w_x", "w_g", "w_v", "w_c", "w_conf", "w_z", "seam_mode")},
                            "ablation_status": ab.get("status"), "steps": ab.get("steps"),
                            "planned_steps": len(cfg["curriculum_horizons"]) * cfg["steps_per_horizon"],
                            "horizons": cfg["curriculum_horizons"], "steps_per_horizon": cfg["steps_per_horizon"],
                            "load_from": ab.get("load_from"), "vector_field": ab.get("vector_field"),
                            "data_sha256_states": ab.get("data", {}).get("sha256_states"),
                            "initial_sha256_encoder": ab.get("initial_state", {}).get("sha256_encoder"),
                            "log": train_log_report(rd / "train_log.jsonl")})
                exp_w_v = float(argv_value(argv, "--w-v") or 0.0)
                exp_conf = float(argv_value(argv, "--w-conf") or 0.0)
                checks = {"seed": cfg.get("seed") == st["seed"], "device": cfg.get("device") == plan["device"],
                          "ablation": cfg.get("ablation") == "encoder_only", "w_z": cfg.get("w_z") == 0.0,
                          "w_v": math.isclose(float(ab["loss"]["w_v"]), exp_w_v), "w_conf": math.isclose(float(ab["loss"]["w_conf"]), exp_conf),
                          "seam_mode": ab["loss"].get("seam_mode") == argv_value(argv, "--seam-mode") or argv_value(argv, "--seam-mode") is None,
                          "status_complete": ab.get("status") == "complete", "steps": ab.get("steps") == rec["planned_steps"],
                          "vector_field_unchanged": bool((ab.get("vector_field") or {}).get("unchanged")),
                          "log_finite": rec["log"]["n_nonfinite"] == 0}
                rec["checks"] = checks
                for k, v in checks.items():
                    if not v:
                        res["problems"].append(f"training check {k} failed in {rd}")
            res["training"][key] = rec
        if st["stage"] in ("signature", "signature_fd"):
            exp = st["experiment"] + ("_fd" if st["stage"] == "signature_fd" else "")
            dd = Path(argv_value(argv, "--data-dir"))
            base = argv_value(argv, "--base")
            pref = dd / f"subsegments_{base}"
            files = {k: Path(f"{pref}_{k}") for k in ("metadata.txt", "rank_heatmap_rank0.csv", "rank_heatmap_rank1.csv",
                                                      "rank_heatmap_rank2.csv", "rank_heatmap_rank3.csv", "segment_starts.csv",
                                                      "birth_summary.csv", "rank_at_radius.csv")}
            missing = [k for k, p in files.items() if not p.is_file() or p.stat().st_size == 0]
            if missing:
                res["problems"].append(f"signature outputs missing in {dd}: {missing}")
            meta = parse_meta(files["metadata.txt"]) if files["metadata.txt"].is_file() else {}
            pos, tan = dd / f"{base}_positions.csv", dd / f"{base}_tangents.csv"
            n_pos = sum(1 for _ in open(pos)) if pos.is_file() else None
            n_tan = sum(1 for _ in open(tan)) if tan.is_file() else None
            plan_params = {"boxsize": argv_value(argv, "--boxsize"), "sb_radius": argv_value(argv, "--sb-radius"),
                           "r_max": argv_value(argv, "--r-max"), "eval_radius": argv_value(argv, "--eval-radius"),
                           "n_runs": argv_value(argv, "--n-runs"), "seed": argv_value(argv, "--seed"),
                           "segment_lengths": ",".join(str(x) for x in expand_lengths(argv_value(argv, "--segment-lengths")))}
            meta_match = {k: (float(meta.get(k, "nan")) == float(v)) if k != "segment_lengths" else meta.get(k) == v
                          for k, v in plan_params.items()}
            meta_match["positions_path"] = Path(meta.get("positions", "")) == pos
            if not all(meta_match.values()):
                res["problems"].append(f"metadata differs from plan in {dd}: {meta_match}")
            if n_pos is None or n_pos != n_tan or str(n_pos) != meta.get("samples"):
                res["problems"].append(f"lift problem in {dd}: positions {n_pos}, tangents {n_tan}, metadata samples {meta.get('samples')}")
            rows = starts_rows(files["segment_starts.csv"]) if files["segment_starts.csv"].is_file() else []
            n_expected = len(plan_params["segment_lengths"].split(",")) * int(plan_params["n_runs"])
            if len(rows) != n_expected:
                res["problems"].append(f"starts rows {len(rows)} != {n_expected} in {dd}")
            rec = {"arm": arm, "experiment": exp, "seed": st["seed"], "data_dir": str(dd), "base": base, "n_samples": n_pos,
                   "missing_outputs": missing, "metadata_matches_plan": meta_match,
                   "metadata": {k: meta.get(k) for k in ("samples", "dim", "boxsize", "sb_radius", "C", "beta1_Y", "r_max",
                                                         "r_subdivisions", "eval_radius", "n_runs", "seed", "max_rank")},
                   "starts_file": str(files["segment_starts.csv"]), "starts_sha256": sha(files["segment_starts.csv"]) if rows else None,
                   "n_starts": len(rows)}
            if st["experiment"] == "phi_3":
                rep = dd / f"{base}_metadata.txt"
                srcdir = dd if exp == "phi_3" else dd.parent / "lift"
                rpt = srcdir / "report_compass_period8.txt"
                m = re.search(r"arc samples: (\d+)\s+bridge samples: (\d+) \((\d+) impacts x n_s=(\d+)", rpt.read_text()) if rpt.exists() else None
                rec["cascade"] = None if m is None else {"arc_samples": int(m.group(1)), "bridge_samples": int(m.group(2)),
                                                         "impacts": int(m.group(3)), "n_s": int(m.group(4))}
                if exp == "phi_3_fd":
                    a = (dd.parent / "lift" / "compass_period8_positions.csv")
                    rec["fd_positions_equal_lift_positions"] = a.is_file() and sha(a) == sha(pos)
                    if not rec["fd_positions_equal_lift_positions"]:
                        res["problems"].append(f"lift_fd positions differ from lift positions in {dd}")
            res["runs"][f"{arm}/{exp}/seed_{st['seed']:03d}"] = rec
    res["n_outcomes_done"] = n_done
    res["n_markers"] = len(list((ROOT / "_stages").glob("*.done")))
    return res


def main(out_json: str) -> None:
    out = Path(out_json)
    if out.exists():
        raise SystemExit(f"{out} exists")
    plan = json.loads((ROOT / "encoder-only-plan.json").read_text())
    outcomes = json.loads((ROOT / "encoder-only-outcomes.json").read_text())
    rep = {"root": str(ROOT), "julia_seed": plan["julia_seed"], "device": plan["device"], "arms": plan["arms"], "seeds": plan["seeds"],
           "cascade_slope": plan["cascade_slope"], "test_train_args": plan.get("test_train_args"),
           "test_signature_args": plan.get("test_signature_args"), "n_stages": len(plan["plan"])}
    rep.update(check(plan, outcomes))
    # E5 starts per experiment (both lanes)
    e5 = {}
    for lane, root in E5_ROOTS.items():
        p = json.loads((root / "matched-plan.json").read_text())
        for st in p["plan"]:
            if st["stage"] != "signature":
                continue
            dd = Path(argv_value(st["argv"], "--data-dir"))
            base = argv_value(st["argv"], "--base")
            e5.setdefault(st["experiment"], []).append(dd / f"subsegments_{base}_segment_starts.csv")
    ident = {}
    for exp in ("rimless", "phi007", "phi_3", "phi_3_fd"):
        R = {k: r for k, r in rep["runs"].items() if r["experiment"] == exp}
        rows = {k: starts_rows(Path(r["starts_file"])) for k, r in R.items()}
        ref = next(iter(rows.values()))
        base_exp = "phi_3" if exp == "phi_3_fd" else exp
        e5rows = [starts_rows(p) for p in e5.get(base_exp, [])]
        arch = ARCHIVED_STARTS[base_exp]
        arch_rows = starts_rows(arch)
        ident[exp] = {"n_runs": len(R), "distinct_sha256": sorted({r["starts_sha256"] for r in R.values()}),
                      "identical_rows_over_seeds_and_arms": all(v == ref for v in rows.values()), "n_rows": len(ref),
                      "e5_n_runs": len(e5rows), "e5_identical_rows": all(v == ref for v in e5rows) if e5rows else None,
                      "e5_sha256": sorted({sha(p) for p in e5.get(base_exp, [])}),
                      "archived_starts": str(arch), "archived_identical_rows": arch_rows == ref}
        if base_exp == "phi_3":
            ident[exp]["n_s"] = sorted({(r.get("cascade") or {}).get("n_s") for r in R.values()})
            ident[exp]["n_samples"] = sorted({r["n_samples"] for r in R.values()})
        if not ident[exp]["identical_rows_over_seeds_and_arms"] or not ident[exp]["e5_identical_rows"]:
            rep["problems"].append(f"starts differ for {exp}: {ident[exp]}")
    rep["starts_identity"] = ident
    rep["n_problems"] = len(rep["problems"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1))
    print(json.dumps({"n_problems": rep["n_problems"], "problems": rep["problems"][:40], "n_stages": rep["n_stages"],
                      "n_outcomes_done": rep["n_outcomes_done"], "n_markers": rep["n_markers"], "starts_identity": ident}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
