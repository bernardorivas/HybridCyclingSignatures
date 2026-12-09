#!/usr/bin/env python3
"""Per-segment comparison, at each threshold of the summary grid, of the certified rank of the fixed comparison space
with the stored box-cover package rank (F_2), on the admissible segments. Writes <run>/analysis/<rule>/box_comparison.json."""
import csv, json, sys
import numpy as np
from analyze_segments import BOX_BIRTHS, CITED, g_at, load_lift, parse_changes, rank_one
from common import OUT_ROOT, RUNS

for run in (sys.argv[1:] or RUNS):
    _, _, segs = load_lift(run)
    box = {}
    for r in csv.DictReader(open(BOX_BIRTHS[run])):
        births = [float(x) for x in r["births"].split(",") if x.strip()] if r["births"] else []
        box[(int(r["segment_length"]), int(r["run_index"]))] = min(births) if births else np.inf
    base = OUT_ROOT / run / "analysis"
    meta = json.load(open(base / "prepare_meta.json"))
    ps = np.load(base / "per_sample.npz")
    summ = json.load(open(base / "summary.json"))
    for rule in ("primary", "secondary"):
        if "tmax" not in meta["rules"][rule]:
            continue
        R = meta["rules"][rule]["R"]
        rows = list(csv.DictReader(open(base / rule / "gcd.csv")))
        out = {"run": run, "rule": rule, "R": R, "per_t": {}}
        for t in [float(x) for x in summ["rules"][rule]["per_t"]]:
            agree = dis_ours1 = dis_box1 = n_adm = 0
            for (s, l, ri, sub), row in zip(segs, rows):
                if not sub:
                    continue
                idx = slice(s - 1, s - 1 + l)
                adm = (t < 2 * (R - ps["Dmin"][idx].max())) and (t <= ps["dstar"][idx].min() - R)
                if not adm:
                    continue
                n_adm += 1
                ours = rank_one(g_at(parse_changes(row["changes"]), t), 43)
                theirs = box[(l, ri)] <= t
                agree += ours == theirs
                dis_ours1 += ours and not theirs
                dis_box1 += theirs and not ours
            out["per_t"][str(t)] = {"admissible": n_adm, "agree": agree, "ours_1_box_0": dis_ours1, "ours_0_box_1": dis_box1}
        json.dump(out, open(base / rule / "box_comparison.json", "w"), indent=1)
        c = out["per_t"][str(CITED[run])]
        tot = {k: sum(v[k] for v in out["per_t"].values()) for k in ("admissible", "agree", "ours_1_box_0", "ours_0_box_1")}
        print(run, rule, "cited", c, "all grid", tot)
