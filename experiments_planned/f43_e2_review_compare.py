"""Independent review of the E2 F_43 rerun: compare the ranks of f43_e2_review_ranks.jl with
(1) the worker's counts (f43_2026-11-19/summary_counts.json), every field, map, mode, threshold and length,
(2) the stored audit F_2 counts (curve_hypothesis_audit_2026-11-18/E2/<run>/T3/modes_summary.json),
and recompute F / O (rank-one fraction over the window, 95 percent onset of rank exactly one) and beta_1(Y).

    python f43_e2_review_compare.py            writes review_independent/comparison.json and prints a table
"""
import csv
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "outputs/exact_suspension_control_2026-11-17/f43_2026-11-19"
REV = OUT / "review_independent"
AUD = HERE / "outputs/curve_hypothesis_audit_2026-11-18/E2"


def load_ranks(path):
    R = defaultdict(lambda: defaultdict(list))  # (field, map, mode, t) -> L -> ranks
    with open(path) as fh:
        for row in csv.DictReader(fh):
            R[(int(row["field"]), row["map"], row["mode"], float(row["t"]))][int(row["length"])].append(int(row["rank"]))
    return R


def to_counts(ranks_by_L, beta):
    return {L: [sum(1 for k in ks if k == j) for j in range(max(beta, 1) + 1)] for L, ks in ranks_by_L.items()}


def FO(cnt, window):
    lo, hi = window
    win = [L for L in cnt if lo <= L <= hi]
    F = min(cnt[L][1] / sum(cnt[L]) for L in win)
    O = next((L for L in sorted(cnt) if cnt[L][1] >= 0.95 * sum(cnt[L])), None)
    G = min(sum(cnt[L][1:]) / sum(cnt[L]) for L in win)
    mx = max(max((k for k, n in enumerate(cnt[L]) if n > 0), default=0) for L in win)
    return F, O, G, mx


def main():
    cells = json.loads((OUT / "cells.json").read_text())["cells"]
    worker = json.loads((OUT / "summary_counts.json").read_text())
    W = {(r["run"], float(r["t"])): r for r in worker}
    res = {}
    for f in sorted(REV.glob("*.ranks.csv")):
        run = f.name[: -len(".ranks.csv")]
        c = cells[run]
        betti = (REV / f"{run}.betti.txt").read_text().split("\n")
        beta = int(betti[0].split("beta_package=")[1])
        R = load_ranks(f)
        st = json.loads((AUD / run / "T3" / "modes_summary.json").read_text())["rank_counts_at_report_radii_by_length(rank0..max_rank)"]
        stc_p = AUD / f"{run}__corrected_map" / "T3" / "modes_summary.json"
        stc = json.loads(stc_p.read_text())["rank_counts_at_report_radii_by_length(rank0..max_rank)"] if stc_p.exists() else {}
        out = {"beta_package": beta, "own_betti": [x for x in betti[1:] if x], "own_boxes": betti[0], "rows": []}
        for (field, mp, mode, t), byL in sorted(R.items()):
            cnt = to_counts(byL, beta)
            cs = {str(L): v for L, v in cnt.items()}
            wk = W[(run, t)][f"{mode}_{mp}_counts"][str(field)]
            eq_worker = cs == wk
            eq_stored = None
            src = None
            if field == 2:
                key = f"{mode}_{mp}_r{t!r}"
                if key in st:
                    eq_stored, src = cs == st[key], "audit T3"
                elif key in stc:
                    eq_stored, src = cs == stc[key], "audit T3 corrected-map follow-up"
            F, O, G, mx = FO(cnt, c["window"])
            out["rows"].append({"field": field, "map": mp, "mode": mode, "t": t, "offset_r": t / 2, "h_over_2": c["h"] / 2,
                                "above_bound": t > c["h"], "F": F, "O": O, "frac_rank_ge1": G, "max_rank_window": mx,
                                "n_segments": sum(sum(v) for v in cnt.values()), "n_lengths": len(cnt),
                                "equal_worker_counts": eq_worker, "equal_stored_F2_counts": eq_stored, "stored_source": src})
        # field independence in own counts
        fi = {}
        for (field, mp, mode, t), byL in R.items():
            fi.setdefault((mp, mode, t), {})[field] = to_counts(byL, beta)
        out["field_independent"] = {f"{k[0]}_{k[1]}_{k[2]}": len({json.dumps(sorted(v.items())) for v in d.values()}) == 1
                                    for k, d in fi.items()}
        res[run] = out
        print(run, out["own_boxes"], out["own_betti"])
        for r in out["rows"]:
            print(f"  F_{r['field']:<2} {r['map']:9} {r['mode']:5} t={r['t']:<6} r={r['offset_r']:<7.5g} h/2={r['h_over_2']:.5f} above={r['above_bound']}"
                  f" F/O={r['F']:.3g}/{r['O']} ge1={r['frac_rank_ge1']:.3g} max={r['max_rank_window']} n={r['n_segments']}"
                  f" =worker {r['equal_worker_counts']} =storedF2 {r['equal_stored_F2_counts']} ({r['stored_source']})")
        print("  field independent:", out["field_independent"])
    (REV / "comparison.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
