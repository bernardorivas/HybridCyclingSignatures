#!/usr/bin/env python3
"""Step 3: the stored lift segments in the fixed comparison space Y_R (PROTOCOL.md, Step 3).

Two phases, run from ``code/``:
  .venv/bin/python experiments_planned/walker_fixed_comparison/analyze_segments.py prepare [runs]
      reads Y.json (written before), then the stored lift; writes <run>/analysis/<rule>/ inputs for segment_gcd.jl
      and the per-sample quantities. Refuses to run if Y.json is missing or failed its checks.
  .venv/bin/python experiments_planned/walker_fixed_comparison/analyze_segments.py summarize [runs]
      reads the segment_gcd.jl outputs and writes counts.csv and summary.json per run and rule.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import sys
from pathlib import Path

import numpy as np

from common import CODE_ROOT, OUT_ROOT, RUNS, dC_matrix, dstar, load_reference, phase_function

DATA = CODE_ROOT / "chyll_v2" / "cycling_signature" / "data"
STORED = {
    "rimless_diff": (DATA / "rimless_wheel", "continuous_lift_chyll_v2_phaseB", "subsegments_chyll_v2_phaseB_diff"),
    "rimless_vfield": (DATA / "rimless_wheel", "continuous_lift_chyll_v2_phaseB_vfield", "subsegments_chyll_v2_phaseB_vfield"),
    "compass_vfield": (DATA / "compass_gait_phi007", "continuous_lift_chyll_v2_compass_vfield", "subsegments_chyll_v2_compass_phaseA_vfield"),
    "compass_diff": (DATA / "compass_gait_phi007", "continuous_lift_chyll_v2_compass", "subsegments_chyll_v2_compass_phaseA"),
}
CITED = {"rimless_diff": 0.275, "rimless_vfield": 0.275, "compass_vfield": 0.28, "compass_diff": 0.435}
AUD = CODE_ROOT / "experiments_planned" / "outputs" / "curve_hypothesis_audit_2026-11-18"
BOX_BIRTHS = {
    "rimless_diff": AUD / "followup_2026-11-18/rimless_above_bound/continuous_lift_chyll_v2_phaseB/subsegments_continuous_lift_chyll_v2_phaseB_birth_summary.csv",
    "rimless_vfield": AUD / "followup_2026-11-18/rimless_above_bound/continuous_lift_chyll_v2_phaseB_vfield/subsegments_continuous_lift_chyll_v2_phaseB_vfield_birth_summary.csv",
    "compass_vfield": DATA / "compass_gait_phi007/subsegments_chyll_v2_compass_phaseA_vfield_birth_summary.csv",
    "compass_diff": DATA / "compass_gait_phi007/subsegments_chyll_v2_compass_phaseA_birth_summary.csv",
}
RULES = ("primary", "secondary")
FIELDS = (43, 2)
GRID_STEP = 0.005


def now():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def load_lift(run):
    d, base, prefix = STORED[run]
    P = np.loadtxt(d / f"{base}_positions.csv")
    U = np.loadtxt(d / f"{base}_tangents.csv")
    rows = list(csv.DictReader(open(d / f"{prefix}_segment_starts.csv")))
    segs = [(1, len(P), 0, 0)] + [(int(r["start_index"]), int(r["segment_length"]), int(r["run_index"]), 1) for r in rows]
    return P, U, segs


def prepare(run):
    Y = json.load(open(OUT_ROOT / run / "Y.json"))
    if Y.get("status") != "ok":
        raise RuntimeError(f"{run}: Y.json status {Y.get('status')}")
    read_time = now()
    P, U, segs = load_lift(run)
    ref = load_reference(run)
    D = dC_matrix(P, U, ref["Q"], ref["U"])
    Dmin = D.min(axis=1)
    dst = np.array([dstar(D[i], ref["phase"]) for i in range(len(P))])
    cons = np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), 0.3 * np.linalg.norm(np.diff(U, axis=0), axis=1))
    h = float(cons.max())
    base = OUT_ROOT / run / "analysis"
    base.mkdir(parents=True, exist_ok=True)
    np.savetxt(base / "lift_points.csv", np.hstack([P, U]), delimiter=" ")
    with open(base / "segments.csv", "w") as fh:
        for s, l, _, _ in segs:
            fh.write(f"{s},{l}\n")
    np.savez_compressed(base / "per_sample.npz", Dmin=Dmin, dstar=dst, consecutive=cons)
    meta = {"run": run, "Y_written": Y["written"], "stored_lift_read": read_time, "samples": int(len(P)),
            "segments_including_full": len(segs), "bound_h": h, "h_argmax_edge": int(cons.argmax()),
            "Dmin": {"min": float(Dmin.min()), "median": float(np.median(Dmin)), "max": float(Dmin.max())},
            "dstar_min": float(dst.min()), "rules": {}}
    for rule in RULES:
        R = Y[f"R_{rule}"]
        if not Y[f"checks_{rule}"]["passed"]:
            meta["rules"][rule] = {"R": R, "status": "checks failed, no ranks"}
            continue
        f, resultant = phase_function(D, ref["phase"], R)
        d = base / rule
        d.mkdir(exist_ok=True)
        np.savetxt(d / "f.csv", np.nan_to_num(f, nan=-1.0))
        meta["rules"][rule] = {"R": R, "tmax": 2 * R, "samples_inside_Y": int(np.sum(Dmin < R)),
                               "min_resultant": float(np.nanmin(resultant))}
    with open(base / "prepare_meta.json", "x") as fh:
        json.dump(meta, fh, indent=1)
    return meta


def parse_changes(s):
    if not s:
        return []
    out = []
    for item in s.split(";"):
        t, g = item.split(":")
        out.append((float(t), int(g)))
    return out


def g_at(changes, t):
    g = 0
    for tt, gg in changes:
        if tt <= t:
            g = gg
        else:
            break
    return g


def rank_one(g, p):
    return g is not None and g != 0 and g % p != 0


def box_counts(run, t):
    """Rank-one counts by length of the stored box-cover package run (F_2) at t."""
    out = {}
    for r in csv.DictReader(open(BOX_BIRTHS[run])):
        L = int(r["segment_length"])
        births = [float(x) for x in r["births"].split(",") if x.strip()] if r["births"] else []
        out.setdefault(L, 0)
        if any(b <= t for b in births):
            out[L] += 1
    return out


def onset(counts_by_len, totals, frac=0.95):
    for L in sorted(totals):
        if counts_by_len.get(L, 0) >= frac * totals[L] - 1e-9:
            return L
    return None


def summarize(run):
    base = OUT_ROOT / run / "analysis"
    meta = json.load(open(base / "prepare_meta.json"))
    ps = np.load(base / "per_sample.npz")
    Dmin, dst = ps["Dmin"], ps["dstar"]
    _, _, segs = load_lift(run)
    h = meta["bound_h"]
    totals = {}
    for s, l, _, is_sub in segs:
        if is_sub:
            totals[l] = totals.get(l, 0) + 1
    result = {"run": run, "summarized": now(), "bound_h": h, "offset_bound_h_over_2": h / 2, "cited_t": CITED[run], "rules": {}}
    rows = []
    for rule in RULES:
        info = meta["rules"][rule]
        if "tmax" not in info:
            result["rules"][rule] = info
            continue
        R = info["R"]
        gcd_rows = list(csv.DictReader(open(base / rule / "gcd.csv")))
        assert len(gcd_rows) == len(segs)
        seg_adm = []
        for (s, l, _, _), gr in zip(segs, gcd_rows):
            assert int(gr["start"]) == s and int(gr["length"]) == l
            idx = slice(s - 1, s - 1 + l)
            t_in = float(2 * (R - Dmin[idx].max()))      # admissible iff t < t_in
            t_edge = float(dst[idx].min() - R)             # admissible iff t <= t_edge
            seg_adm.append((t_in, t_edge, parse_changes(gr["changes"])))
        t_max_adm = max(min(a, b) for a, b, _ in seg_adm)
        h_up = (np.floor(h / GRID_STEP) + 1) * GRID_STEP
        grid = [round(x, 6) for x in np.arange(h_up, min(t_max_adm, 2 * R) + 1e-12, GRID_STEP)]
        thresholds = sorted(set(grid + [CITED[run]]))
        per_t = {}
        for t in thresholds:
            cat = "(a)" if t > h else "(b-cloud)"
            by_len = {}
            full = None
            for (s, l, ri, is_sub), (t_in, t_edge, ch) in zip(segs, seg_adm):
                adm = bool((t < t_in) and (t <= t_edge))
                # g is computed by segment_gcd.jl up to tmax = 2R only; beyond it (never admissible) it is unknown.
                g = g_at(ch, t) if t <= info["tmax"] else None
                rec = {"adm": adm, "g": g}
                if not is_sub:
                    full = rec
                    continue
                b = by_len.setdefault(l, {"n": 0, "adm": 0, "F43": 0, "F2": 0, "uncert_F43": 0, "g_hist": {}})
                b["n"] += 1
                if adm:
                    b["adm"] += 1
                    b["F43"] += rank_one(g, 43)
                    b["F2"] += rank_one(g, 2)
                    b["g_hist"][str(g)] = b["g_hist"].get(str(g), 0) + 1
                else:
                    b["uncert_F43"] += rank_one(g, 43)
            n_tot = sum(b["n"] for b in by_len.values())
            n_adm = sum(b["adm"] for b in by_len.values())
            ons = {}
            for p in FIELDS:
                ons[f"F{p}_onset_all"] = onset({L: b[f"F{p}"] for L, b in by_len.items()}, totals)
                adm_tot = {L: b["adm"] for L, b in by_len.items() if b["adm"] > 0}
                ons[f"F{p}_onset_among_admissible"] = onset({L: b[f"F{p}"] for L, b in by_len.items()}, adm_tot)
            g_tot = {}
            for b in by_len.values():
                for k, v in b["g_hist"].items():
                    g_tot[k] = g_tot.get(k, 0) + v
            box = box_counts(run, t)
            per_t[str(t)] = {"t": t, "offset_radius": t / 2, "category": cat, "segments": n_tot, "admissible": n_adm,
                             "fraction_admissible": n_adm / n_tot, "F43_rank_one": sum(b["F43"] for b in by_len.values()),
                             "F2_rank_one": sum(b["F2"] for b in by_len.values()), "index_histogram_admissible": g_tot,
                             "full_trajectory": full, **ons,
                             "box_cover_F2_rank_one": sum(box.values()), "box_cover_F2_onset": onset(box, totals)}
            for L in sorted(by_len):
                b = by_len[L]
                rows.append({"run": run, "rule": rule, "R": R, "t": t, "offset_radius": t / 2, "category": cat, "length": L,
                             "segments": b["n"], "admissible": b["adm"], "F43_rank_one": b["F43"], "F2_rank_one": b["F2"],
                             "uncertified_F43_rank_one": b["uncert_F43"], "box_cover_F2_rank_one": box.get(L, 0),
                             "index_histogram": json.dumps(b["g_hist"], sort_keys=True)})
        adm_thr = np.array([min(a, b) for a, b, _ in seg_adm[1:]])
        result["rules"][rule] = {"R": R, "grid": grid, "largest_admissible_t": t_max_adm,
                                 "segments_admissible_at_cited_t": per_t[str(CITED[run])]["admissible"],
                                 "admissibility_threshold_quantiles": {q: float(np.quantile(adm_thr, q)) for q in (0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)},
                                 "per_t": per_t}
    with open(base / "counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(base / "summary.json", "w") as fh:
        json.dump(result, fh, indent=1)
    return result


def main(argv):
    mode = argv[1]
    for run in (argv[2:] or RUNS):
        r = prepare(run) if mode == "prepare" else summarize(run)
        print(json.dumps(r)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
