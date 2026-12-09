"""Seam-term share over training and compute time per arm, from the training logs and stage markers (2026-11-19).

Reads only. Writes ``seam_by_run.csv``, ``seam_summary.json``, ``compute_by_run.csv`` and ``compute_summary.json``.

Seam (decision 21). Each run logs one batch every 50 steps (``train_log.jsonl``): total = w_x L_x + w_z L_z + w_g L_g
+ w_v L_v + w_c L_c (+ w_anchor L_anchor), with w_v = 1. Per run: the share w_v L_v / total at step 0, its mean over
each curriculum horizon, the first logged step at which it falls below 1/2 and below 1/10; L_x and L_z at the first and
the last record of each horizon and their ratio (fall factor inside the horizon); final values as the mean of the
last 5 records (single-batch losses are noisy). Loss values at different horizons are not comparable (longer rollouts).

Compute (design section 7 (iv)). Per run: wall and process CPU seconds of the trainer (``ex3_run.json``), the stage
wall time of the queue marker (``_stages/*.done``), device and threads. Per arm and seed: independent = its 5 runs,
joint = its run, predictor-corrector = its 4 stages plus the independent 0.07 rad run of the same seed, which is its
stage 0 and so counts once in each of the two arms (as the design states). The incremental cost of the
predictor-corrector arm (without stage 0) is reported alongside.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

CHAIN = ["phi007", "phi_1", "phi_2", "phi_3", "phi_4_cloud"]
SEEDS = [1, 2, 3]
W = {"L_x": 1.0, "L_z": 1.0, "L_g": 3.0, "L_v": 1.0, "L_c": 1.0, "L_anchor": 1.0}


def runs(out_root: Path):
    r = out_root / "runs"
    for s in SEEDS:
        yield "joint", None, s, r / "joint" / f"seed_{s:03d}", f"train_joint_s{s}.done"
        for lab in CHAIN:
            yield "independent", lab, s, r / "independent" / lab / f"seed_{s:03d}", f"train_independent_{lab}_s{s}.done"
        for lab in CHAIN[1:]:
            yield "pc", lab, s, r / "pc" / lab / f"seed_{s:03d}", f"train_pc_{lab}_s{s}.done"


def seam_row(arm, lab, seed, d):
    recs = [json.loads(x) for x in (d / "train_log.jsonl").read_text().splitlines() if x.strip()]
    for rec in recs:
        recomputed = sum(W[k] * rec.get(k, 0.0) for k in W)
        rec["_check"] = abs(recomputed - rec["total"]) / max(rec["total"], 1e-12)
        rec["_share_v"] = W["L_v"] * rec["L_v"] / rec["total"]
    row = {"arm": arm, "slope": lab or "all", "seed": seed, "n_records": len(recs),
           "total_recomputed_max_rel_dev": max(r["_check"] for r in recs),
           "step0_total": recs[0]["total"], "step0_L_v": recs[0]["L_v"], "step0_L_x": recs[0]["L_x"],
           "step0_L_z": recs[0]["L_z"], "step0_L_g": recs[0]["L_g"], "step0_share_v": recs[0]["_share_v"]}
    for thr, name in ((0.5, "half"), (0.1, "tenth")):
        st = next((r["step"] for r in recs if r["_share_v"] < thr), None)
        row[f"first_step_share_v_below_{name}"] = st
    for H in (5, 10, 25, 50, 100):
        sel = [r for r in recs if r["horizon"] == H]
        if not sel:
            continue
        row[f"H{H}_mean_share_v"] = float(np.mean([r["_share_v"] for r in sel]))
        for k in ("L_x", "L_z"):
            row[f"H{H}_{k}_first"] = sel[0][k]
            row[f"H{H}_{k}_last"] = sel[-1][k]
            row[f"H{H}_{k}_fall_factor"] = sel[0][k] / sel[-1][k] if sel[-1][k] > 0 else None
    tail = recs[-5:]
    for k in ("total", "L_x", "L_z", "L_g", "L_v", "L_c", "L_anchor"):
        row[f"final5_{k}"] = float(np.mean([r.get(k, 0.0) for r in tail]))
    row["final5_share_v"] = float(np.mean([r["_share_v"] for r in tail]))
    row["mean_share_v_all_records"] = float(np.mean([r["_share_v"] for r in recs]))
    return row


def summarize(rows, keys):
    out = {}
    for arm in ("joint", "independent", "pc"):
        sel = [r for r in rows if r["arm"] == arm]
        out[arm] = {}
        for k in keys:
            v = [r[k] for r in sel if r.get(k) is not None]
            if v:
                out[arm][k] = {"min": float(np.min(v)), "median": float(np.median(v)), "max": float(np.max(v)), "n": len(v)}
    return out


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    if a.out_dir.exists() and any(a.out_dir.iterdir()):
        raise SystemExit(f"{a.out_dir} exists and is not empty")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    seam, comp = [], []
    for arm, lab, seed, d, marker in runs(a.out_root):
        seam.append(seam_row(arm, lab, seed, d))
        side = json.loads((d / "ex3_run.json").read_text())
        mk = json.loads((a.out_root / "_stages" / marker).read_text())
        comp.append({"arm": arm, "slope": lab or "all", "seed": seed, "device": side["device"],
                     "torch_threads": side["torch_threads"], "steps": side["steps_done"],
                     "trainer_wall_seconds": side["wall_seconds"], "process_cpu_seconds": side["process_cpu_seconds"],
                     "marker_wall_seconds": mk["wall_seconds"], "marker_device": mk["device"],
                     "started": side["started"], "finished": side["finished"],
                     **{f"horizon_{h}_wall_seconds": v for h, v in side["horizon_wall_seconds"].items()},
                     "max_rss_mb": side["max_rss_mb"]})
    write_csv(a.out_dir / "seam_by_run.csv", seam)
    keys = [k for k in seam[0] if k not in ("arm", "slope", "seed")]
    keys += [k for r in seam for k in r if k not in keys and k not in ("arm", "slope", "seed")]
    (a.out_dir / "seam_summary.json").write_text(json.dumps(summarize(seam, keys), indent=1) + "\n")
    write_csv(a.out_dir / "compute_by_run.csv", comp)

    def tot(sel, k):
        return float(sum(r[k] for r in sel))

    per = []
    for s in SEEDS:
        ind = [r for r in comp if r["arm"] == "independent" and r["seed"] == s]
        st0 = [r for r in ind if r["slope"] == "phi007"]
        pc = [r for r in comp if r["arm"] == "pc" and r["seed"] == s]
        jt = [r for r in comp if r["arm"] == "joint" and r["seed"] == s]
        for name, sel, note in (("joint", jt, ""), ("independent", ind, ""),
                                ("pc (design: stage 0 charged)", pc + st0, "4 pc stages + independent phi007"),
                                ("pc incremental (without stage 0)", pc, "4 pc stages only")):
            per.append({"arm": name, "seed": s, "runs": len(sel), "steps": int(sum(r["steps"] for r in sel)),
                        "process_cpu_hours": tot(sel, "process_cpu_seconds") / 3600,
                        "trainer_wall_hours": tot(sel, "trainer_wall_seconds") / 3600,
                        "marker_wall_hours": tot(sel, "marker_wall_seconds") / 3600,
                        "devices": sorted({r["device"] for r in sel}), "note": note})
    by_arm = {}
    for r in per:
        b = by_arm.setdefault(r["arm"], {"steps": 0, "process_cpu_hours": 0.0, "trainer_wall_hours": 0.0,
                                         "marker_wall_hours": 0.0, "per_seed_cpu_hours": []})
        for k in ("steps", "process_cpu_hours", "trainer_wall_hours", "marker_wall_hours"):
            b[k] += r[k]
        b["per_seed_cpu_hours"].append(r["process_cpu_hours"])

    def span(sel):
        st = min(datetime.strptime(r["started"], "%Y-%m-%d %H:%M:%S") for r in sel)
        en = max(datetime.strptime(r["finished"], "%Y-%m-%d %H:%M:%S") for r in sel)
        return {"first_start": str(st), "last_finish": str(en), "hours": (en - st).total_seconds() / 3600}

    spans = {arm: span([r for r in comp if r["arm"] == arm]) for arm in ("joint", "independent", "pc")}
    spans["all"] = span(comp)
    summary = {"per_arm_and_seed": per, "per_arm_total": by_arm, "wall_clock_spans_interleaved": spans,
               "note": "process CPU time of single-thread CPU runs on a shared machine (load average 5 to 19); "
                       "the arms ran interleaved on up to 4 slots, so the spans are not per-arm makespans"}
    (a.out_dir / "compute_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({"per_arm_total": by_arm, "spans": spans}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
