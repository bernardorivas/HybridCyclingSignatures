"""E5 final (2026-11-19): completeness of the two E5 lanes and identity of the subsegment starts.

Reads only. For each lane (matched_gpu, matched_cpu), from matched-plan.json:
  - matched-outcomes.json: every planned stage has an outcome with status done,
  - _stages/<stage>.done for every planned stage,
  - models: model.pt and config.json of every training stage, config seed equal to the training seed,
  - lifts: positions, tangents (and the .npy or .npz) of every export, sample count equal to the metadata,
  - signature outputs: metadata, rank heatmaps 0..3, segment starts, births, rank at radius, and the
    metadata parameters equal to the plan record of the signature stage,
  - segment starts: sha256 of the starts table, compared over seeds and lanes per experiment, and with
    the archived run of the same experiment when one exists.

    python e5final_completeness.py OUT_JSON
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

CODE = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code")
OUTPUTS = CODE / "experiments_planned/outputs"
LANES = {"matched_gpu": OUTPUTS / "multiseed_matched_2026-11-17", "matched_cpu": OUTPUTS / "multiseed_matched_cpu_2026-11-17"}
ARCHIVED_STARTS = {
    "rimless": CODE / "chyll_v2/cycling_signature/data/rimless_wheel/subsegments_chyll_v2_phaseB_diff_segment_starts.csv",
    "phi007": CODE / "chyll_v2/cycling_signature/data/compass_gait_phi007/subsegments_chyll_v2_compass_phaseA_segment_starts.csv",
    "phi_3": CODE / "period_doubling/data/compass_gait_latent/signatures/subsegments_compass_period8_segment_starts.csv",
}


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
    return argv[argv.index(flag) + 1] if flag in argv else None


def expand_lengths(s: str) -> list[int]:
    a, b, c = (int(x) for x in s.split(":"))
    return list(range(a, c + 1, b))


def check_lane(name: str, root: Path) -> dict:
    plan = json.loads((root / "matched-plan.json").read_text())
    outcomes = json.loads((root / "matched-outcomes.json").read_text())
    res = {"root": str(root), "julia_seed": plan["julia_seed"], "device": plan["device"], "n_stages": len(plan["plan"]),
           "problems": [], "runs": {}}
    flat = {o["stage"]: o for seed, lst in outcomes.items() for o in lst}
    n_done = 0
    for st in plan["plan"]:
        key = f"{st['experiment']}_seed_{st['seed']:03d}_{st['stage']}"
        o = flat.get(key)
        if o is None or o.get("status") != "done":
            res["problems"].append(f"outcome missing or not done: {key}: {o}")
        else:
            n_done += 1
        if not (root / "_stages" / f"{key}.done").exists():
            res["problems"].append(f"marker missing: {key}")
        argv = st["argv"]
        rk = f"{st['experiment']}/seed_{st['seed']:03d}"
        run = res["runs"].setdefault(rk, {"experiment": st["experiment"], "seed": st["seed"]})
        if st["stage"].startswith("train"):
            rd = Path(argv_value(argv, "--run-dir"))
            ok = (rd / "model.pt").is_file() and (rd / "model.pt").stat().st_size > 0 and (rd / "config.json").is_file()
            cfg_seed = json.loads((rd / "config.json").read_text()).get("seed") if (rd / "config.json").is_file() else None
            cfg_dev = json.loads((rd / "config.json").read_text()).get("device") if (rd / "config.json").is_file() else None
            run.setdefault("models", []).append({"stage": st["stage"], "model": str(rd / "model.pt"), "ok": ok,
                                                 "config_seed": cfg_seed, "config_device": cfg_dev,
                                                 "model_bytes": (rd / "model.pt").stat().st_size if ok else None})
            if not ok:
                res["problems"].append(f"model missing: {rd}")
            if cfg_seed != st["seed"]:
                res["problems"].append(f"config seed {cfg_seed} != {st['seed']} in {rd}")
        if st["stage"] == "signature":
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
            pos = dd / f"{base}_positions.csv"
            tan = dd / f"{base}_tangents.csv"
            lift_ok = pos.is_file() and tan.is_file()
            n_pos = sum(1 for _ in open(pos)) if pos.is_file() else None
            n_tan = sum(1 for _ in open(tan)) if tan.is_file() else None
            raw = [p.name for p in dd.glob(f"{base}.np*")]
            plan_params = {"boxsize": argv_value(argv, "--boxsize"), "sb_radius": argv_value(argv, "--sb-radius"),
                           "r_max": argv_value(argv, "--r-max"), "eval_radius": argv_value(argv, "--eval-radius"),
                           "n_runs": argv_value(argv, "--n-runs"), "seed": argv_value(argv, "--seed"),
                           "segment_lengths": ",".join(str(x) for x in expand_lengths(argv_value(argv, "--segment-lengths")))}
            meta_match = {k: (float(meta.get(k, "nan")) == float(v)) if k not in ("segment_lengths",) else meta.get(k) == v
                          for k, v in plan_params.items()}
            if not all(meta_match.values()):
                res["problems"].append(f"metadata differs from plan in {dd}: {meta_match}")
            if not lift_ok or n_pos != n_tan or str(n_pos) != meta.get("samples"):
                res["problems"].append(f"lift problem in {dd}: positions {n_pos}, tangents {n_tan}, metadata samples {meta.get('samples')}")
            starts = files["segment_starts.csv"]
            rows = starts_rows(starts) if starts.is_file() else []
            n_expected = len(plan_params["segment_lengths"].split(",")) * int(plan_params["n_runs"])
            if len(rows) != n_expected:
                res["problems"].append(f"starts rows {len(rows)} != {n_expected} in {dd}")
            run.update({"data_dir": str(dd), "base": base, "missing_outputs": missing, "lift_files_ok": lift_ok,
                        "lift_raw_files": raw, "n_samples": n_pos, "metadata": {k: meta.get(k) for k in
                        ("samples", "dim", "boxsize", "sb_radius", "C", "beta1_Y", "r_max", "r_subdivisions", "eval_radius", "n_runs", "seed")},
                        "metadata_matches_plan": meta_match, "starts_file": str(starts),
                        "starts_sha256": sha(starts) if starts.is_file() else None, "n_starts": len(rows)})
    res["n_outcomes_done"] = n_done
    res["n_markers"] = len(list((root / "_stages").glob("*.done")))
    return res


def main(out_json: str) -> None:
    out = Path(out_json)
    if out.exists():
        raise SystemExit(f"{out} exists")
    report = {"lanes": {n: check_lane(n, r) for n, r in LANES.items()}}
    # starts identity per experiment over seeds and lanes
    ident = {}
    for exp in ("rimless", "phi007", "phi_3"):
        hashes = {f"{lane}/{rk}": r["starts_sha256"] for lane, L in report["lanes"].items() for rk, r in L["runs"].items()
                  if r["experiment"] == exp}
        rows_ref = None
        same_rows = True
        for lane, L in report["lanes"].items():
            for rk, r in L["runs"].items():
                if r["experiment"] != exp:
                    continue
                rows = starts_rows(Path(r["starts_file"]))
                if rows_ref is None:
                    rows_ref = rows
                elif rows != rows_ref:
                    same_rows = False
        arch = ARCHIVED_STARTS.get(exp)
        arch_rows = starts_rows(arch) if arch and arch.is_file() else None
        ident[exp] = {"n_runs": len(hashes), "distinct_sha256": sorted(set(hashes.values())), "identical_rows_over_seeds_and_lanes": same_rows,
                      "archived_starts": str(arch) if arch else None,
                      "archived_identical_rows": (arch_rows == rows_ref) if arch_rows is not None else None,
                      "archived_n_rows": len(arch_rows) if arch_rows is not None else None, "e5_n_rows": len(rows_ref or [])}
    report["starts_identity"] = ident
    report["n_problems"] = sum(len(L["problems"]) for L in report["lanes"].values())
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps({"n_problems": report["n_problems"],
                      "lanes": {n: {k: L[k] for k in ("n_stages", "n_outcomes_done", "n_markers", "problems")} for n, L in report["lanes"].items()},
                      "starts_identity": ident}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
