"""Spot check of the follow-up results (read only): rank >= 1 counts recomputed from birth files.

For each check, the number of segments with at least one birth <= r is counted per segment length
from the stored (package) birth summary and from the T3 birth files of each mode and edge map, and
compared with the stored heatmap files and with the tables written by the follow-up workers.
Writes one JSON file, given as the only argument.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

AUD = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18")
FU = AUD / "followup_2026-11-18"
PD = Path("/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling/data")
MODES = [f"{m}_{e}" for m in ("curve", "split", "cloud") for e in ("literal", "corrected")]


def parse_births(s):
    s = s.strip()
    return [float(x) for x in s.split(";")] if s else []


def ge1_by_length(path, r, births_col="births"):
    out = defaultdict(int)
    nseg = defaultdict(int)
    rank_hist = defaultdict(int)
    with open(path) as f:
        for row in csv.DictReader(f):
            L = int(row["segment_length"])
            b = parse_births(row[births_col])
            k = sum(x <= r for x in b)
            nseg[L] += 1
            rank_hist[k] += 1
            if k >= 1:
                out[L] += 1
    return dict(out), dict(nseg), dict(rank_hist)


def heatmap_row(path, r):
    with open(path) as f:
        rd = csv.reader(f)
        head = next(rd)
        for row in rd:
            if abs(float(row[0]) - r) < 1e-9:
                return {int(h): int(v) for h, v in zip(head[1:], row[1:])}
    return None


def total(d):
    return sum(d.values())


def archived_check(run, stem, sigdir, r):
    t3 = FU / "archived_undecided" / run / "T3_window"
    stored_births = PD / sigdir / f"subsegments_{stem}_birth_summary.csv"
    stored_h0 = PD / sigdir / f"subsegments_{stem}_rank_heatmap_rank0.csv"
    ge1, nseg, hist = ge1_by_length(stored_births, r)
    h0 = heatmap_row(stored_h0, r)
    res = dict(run=run, r=r, stored_births_file=str(stored_births), n_segments=total(nseg),
               stored_ge1_from_births=total(ge1), stored_rank_hist=hist)
    if h0 is not None:
        res["stored_ge1_from_heatmap_rank0"] = sum(nseg[L] - h0[L] for L in nseg)
        res["stored_heatmap_equals_births_every_length"] = all(nseg[L] - h0[L] == ge1.get(L, 0) for L in nseg)
    else:
        res["stored_heatmap_row"] = "no row at r"
    for m in MODES:
        g, _, _ = ge1_by_length(t3 / f"births_{m}.csv", r)
        res[f"{m}_ge1"] = total(g)
        res[f"{m}_lengths_equal_to_stored"] = sum(g.get(L, 0) == ge1.get(L, 0) for L in nseg)
    # what the worker wrote
    rows = [x for x in csv.DictReader(open(FU / "archived_undecided/summary_table.csv"))
            if "archived_" + x["run"] == run and abs(float(x["r"]) - r) < 1e-12]
    w = rows[0]
    res["worker"] = {k: w[k] for k in ["stored_ge1"] + [f"{m}_ge1" for m in MODES] + ["category"]}
    res["agree_with_worker"] = (int(w["stored_ge1"]) == res["stored_ge1_from_births"]
                                and all(int(w[f"{m}_ge1"]) == res[f"{m}_ge1"] for m in MODES))
    return res


def parse_tables_md(path, lift, r):
    lines = open(path).read().splitlines()
    i = next(k for k, ln in enumerate(lines) if ln.startswith(f"## {lift}:"))
    j = next(k for k in range(i, len(lines)) if lines[k].startswith(f"### r = {r:g} "))
    head = [x.strip() for x in lines[j + 2].strip().strip("|").split("|")]
    out = {}
    for k in range(j + 4, j + 7):
        f = [x.strip() for x in lines[k].strip().strip("|").split("|")]
        out[f[0].split(" ")[0]] = {int(h): int(v) for h, v in zip(head[1:], f[1:])}
    return out


def rimless_check(lift, base, label, r):
    pkg = FU / "rimless_above_bound" / base / f"subsegments_{base}"
    t3 = FU / "rimless_above_bound/audit" / label / "T3"
    ge1, nseg, hist = ge1_by_length(Path(str(pkg) + "_birth_summary.csv"), r)
    h1 = heatmap_row(Path(str(pkg) + "_rank_heatmap_rank1.csv"), r)
    h0 = heatmap_row(Path(str(pkg) + "_rank_heatmap_rank0.csv"), r)
    rar = {int(x["segment_length"]): x for x in csv.DictReader(open(str(pkg) + "_rank_at_radius.csv"))}
    res = dict(lift=lift, r=r, n_segments=total(nseg), package_ge1_by_length_from_births=ge1, package_rank_hist=hist,
               package_heatmap_rank1_equals_births=all(h1[L] == ge1.get(L, 0) for L in nseg) and all(h0[L] == nseg[L] - ge1.get(L, 0) for L in nseg),
               package_rank_at_radius_equals_births=all(int(rar[L]["rank0"]) == nseg[L] - ge1.get(L, 0) for L in nseg))
    tab = parse_tables_md(FU / "rimless_above_bound/summary_tables/tables.md", lift, r)
    for m in MODES:
        g, _, _ = ge1_by_length(t3 / f"births_{m}.csv", r)
        res[f"{m}_equals_package_every_length"] = all(g.get(L, 0) == ge1.get(L, 0) for L in nseg)
        res[f"{m}_ge1_total"] = total(g)
        if m.endswith("literal"):
            mm = m.split("_")[0]
            res[f"{mm}_literal_equals_worker_table"] = all(g.get(L, 0) == tab[mm][L] for L in nseg)
    res["counts_170_180_190_200"] = [ge1.get(L, 0) for L in (170, 180, 190, 200)]
    res["first_length_100_of_100"] = min((L for L in nseg if ge1.get(L, 0) == nseg[L]), default=None)
    return res


out = dict(
    archived=[
        archived_check("archived_pd_latent_compass_chaos", "compass_chaos", "compass_gait_latent/signatures", 0.45),
        archived_check("archived_pd_roessler_period8", "roessler_period8", "roessler/signatures", 1.0),
    ],
    rimless=[
        rimless_check("diff", "continuous_lift_chyll_v2_phaseB", "followup_rimless_phaseB_diff_above_bound", 0.275),
        rimless_check("vfield", "continuous_lift_chyll_v2_phaseB_vfield", "followup_rimless_phaseB_vfield_above_bound", 0.275),
    ],
)
dest = Path(sys.argv[1])
if dest.exists():
    sys.exit(f"refusing to overwrite {dest}")
dest.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(dest, "w"), indent=1)
print(json.dumps(out, indent=1))
