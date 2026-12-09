"""Recount, per segment length, the raw period-2 segments whose curve_literal births (T3 window) differ from the stored births up to r_max 0.3 (read only)."""
import collections
import csv
import json
FU = "/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/followup_2026-11-18"
a = json.load(open(f"{FU}/archived_undecided/archived_pd_raw_compass_period2/args.json"))["args"]
sb = a[a.index("--stored-births") + 1]


def load(p):
    d = {}
    for r in csv.DictReader(open(p)):
        d[(int(r["segment_length"]), int(r["run_index"]))] = [float(x) for x in r["births"].split(";") if x]
    return d


S = load(sb)
T = load(f"{FU}/archived_undecided/archived_pd_raw_compass_period2/T3_window/births_curve_literal.csv")
bad = collections.Counter()
for k in S:
    s = sorted(x for x in S[k] if x <= 0.3)
    t = sorted(x for x in T[k] if x <= 0.3)
    if len(s) != len(t) or any(abs(x - y) > 1e-12 for x, y in zip(s, t)):
        bad[k[0]] += 1
print(f"stored births: {sb}")
print(f"segments: {len(S)}, differing: {sum(bad.values())}, by length: {dict(sorted(bad.items()))}")
