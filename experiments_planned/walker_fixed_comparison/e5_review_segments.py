#!/usr/bin/env python3
"""Independent review (2026-11-19), step 3: the stored E5 lift in the reviewer's own comparison space Y_R at the
cited threshold, for both rules: admissibility, the gcd of the cycle degrees of the phase map on the threshold graph
of every admissible segment (breadth-first spanning forest, real lift of f along the forest, integer discrepancy of
every non-forest edge), rank one over F_43 and F_2, counts by length and onsets. Written from scratch; it reads the
reviewer's own reference set and rule (e5_review_reference.py, e5_review_rule.py), the stored lift and the stored
segment starts, and the worker's outputs only for the final comparison.

Usage (from code/): python e5_review_segments.py <run> [<run> ...]
Writes REV/<run>/my_segments.json (refuses to overwrite).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from math import gcd
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix  # noqa: E402
from scipy.sparse.csgraph import breadth_first_order, connected_components  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from e5_review_reference import FX, REV, dstar_row, pair_dC, spec  # noqa: E402  (the reviewer's own module)

CITED = {"rimless": 0.275, "compass": 0.435}


def princ(x):
    y = x - np.floor(x + 0.5)
    return np.where(y == -0.5, 0.5, y)


def fmap(D, phase, R):
    w = np.clip(R - D, 0, None)
    z = w @ np.exp(2j * np.pi * phase)
    f = np.angle(z) / (2 * np.pi) % 1.0
    f[w.sum(1) <= 0] = np.nan
    return f


def seg_gcd(A, f):
    """gcd of the degrees of f over the cycles of the graph with boolean adjacency A (symmetric, no diagonal)."""
    n = A.shape[0]
    G = csr_matrix(A)
    ncomp, lab = connected_components(G, directed=False)
    F = np.full(n, np.nan)
    for c in range(ncomp):
        root = int(np.flatnonzero(lab == c)[0])
        order, pred = breadth_first_order(G, root, directed=False, return_predecessors=True)
        F[root] = f[root]
        for v in order[1:]:
            u = pred[v]
            F[v] = F[u] + princ(f[v] - f[u])
    i, j = np.nonzero(np.triu(A, 1))
    k = F[i] + princ(f[j] - f[i]) - F[j]
    kr = np.rint(k)
    assert np.all(np.abs(k - kr) < 1e-6), np.abs(k - kr).max()
    g = 0
    for v in np.unique(np.abs(kr).astype(np.int64)):
        g = gcd(g, int(v))
    return g


def onset(cnt, tot):
    for L in sorted(tot):
        if tot[L] > 0 and cnt.get(L, 0) >= 0.95 * tot[L] - 1e-9:
            return L
    return None


def worker_g(changes, t):
    g = 0
    if changes:
        for item in changes.split(";"):
            tt, gg = item.split(":")
            if float(tt) <= t:
                g = int(gg)
    return g


def main(argv):
    for run in argv[1:]:
        sp = spec(run)
        d = REV / run
        out = d / "my_segments.json"
        if out.exists():
            raise FileExistsError(out)
        ref = np.load(d / "my_reference.npz")
        rule = json.load(open(d / "my_rule.json"))
        Q, W, phase = ref["Q"], ref["W"], ref["phase"]
        P = np.loadtxt(sp["lift"] / f"{sp['base']}_positions.csv")
        U = np.loadtxt(sp["lift"] / f"{sp['base']}_tangents.csv")
        rows = list(csv.DictReader(open(sp["lift"] / f"subsegments_{sp['base']}_segment_starts.csv")))
        segs = [(1, len(P), "full")] + [(int(r["start_index"]), int(r["segment_length"]), int(r["run_index"])) for r in rows]
        t = CITED[sp["system"]]
        Dq = pair_dC(P, U, Q, W)
        Dmin = Dq.min(1)
        dst = np.array([dstar_row(Dq[i], phase) for i in range(len(P))])
        DL = pair_dC(P, U, P, U)
        cons = np.array([DL[i, i + 1] for i in range(len(P) - 1)])
        h = float(cons.max())
        res = {"run": run, "t": t, "r": t / 2, "h": h, "h_over_2": h / 2, "category": "(a)" if t > h else "not above h",
               "Dmin_max": float(Dmin.max()), "Dmin_median": float(np.median(Dmin)), "rules": {}}
        for name in ("primary", "secondary"):
            R = rule[name]["R"]
            f = fmap(Dq, phase, R)
            fail_in = np.flatnonzero(~(Dmin + t / 2 < R))
            fail_edge = np.flatnonzero(~(R + t <= dst))
            bad = np.zeros(len(P), bool)
            bad[fail_in] = True
            bad[fail_edge] = True
            per = {}
            gs = {}
            full = None
            for (s, L, ri) in segs:
                if bad[s - 1:s - 1 + L].any():
                    g = None
                else:
                    sub = DL[s - 1:s - 1 + L, s - 1:s - 1 + L]
                    A = sub <= t
                    np.fill_diagonal(A, False)
                    g = seg_gcd(A, f[s - 1:s - 1 + L])
                if ri == "full":
                    full = g
                    continue
                gs[(L, ri)] = g
                b = per.setdefault(L, {"n": 0, "adm": 0, "F43": 0, "F2": 0})
                b["n"] += 1
                if g is not None:
                    b["adm"] += 1
                    b["F43"] += int(g != 0 and g % 43 != 0)
                    b["F2"] += int(g != 0 and g % 2 != 0)
            tot = {L: b["n"] for L, b in per.items()}
            adm = {L: b["adm"] for L, b in per.items()}
            ghist = {}
            for g in gs.values():
                if g is not None:
                    ghist[str(g)] = ghist.get(str(g), 0) + 1
            # comparison with the worker, segment by segment
            wrows = list(csv.DictReader(open(FX / "runs" / run / "analysis" / name / "gcd.csv")))
            assert len(wrows) == len(segs)
            mism = 0
            adm_only_mine = adm_only_theirs = 0
            wps = np.load(FX / "runs" / run / "analysis" / "per_sample.npz")
            wR = json.load(open(FX / "runs" / run / "Y.json"))[f"R_{name}"]
            for (s, L, ri), wr in zip(segs, wrows):
                assert int(wr["start"]) == s and int(wr["length"]) == L
                if ri == "full":
                    continue
                sl = slice(s - 1, s - 1 + L)
                wadm = bool(t < 2 * (wR - wps["Dmin"][sl].max()) and t <= wps["dstar"][sl].min() - wR)
                madm = gs[(L, ri)] is not None
                adm_only_mine += madm and not wadm
                adm_only_theirs += wadm and not madm
                if madm and wadm:
                    gw = worker_g(wr["changes"], t)
                    mine = gs[(L, ri)]
                    for p in (43, 2):
                        if (gw != 0 and gw % p != 0) != (mine != 0 and mine % p != 0):
                            mism += 1
                            break
            wsum = json.load(open(FX / "runs" / run / "analysis" / "summary.json"))["rules"][name]["per_t"][str(t)]
            mine_tot = {"admissible": sum(adm.values()), "F43_rank_one": sum(b["F43"] for b in per.values()),
                        "F2_rank_one": sum(b["F2"] for b in per.values()),
                        "F43_onset_all": onset({L: b["F43"] for L, b in per.items()}, tot),
                        "F43_onset_among_admissible": onset({L: b["F43"] for L, b in per.items()}, adm),
                        "F2_onset_all": onset({L: b["F2"] for L, b in per.items()}, tot),
                        "F2_onset_among_admissible": onset({L: b["F2"] for L, b in per.items()}, adm)}
            worker_tot = {k: wsum[k] for k in mine_tot}
            res["rules"][name] = {
                "R": R, "segments": sum(tot.values()), **mine_tot, "fraction_admissible": sum(adm.values()) / sum(tot.values()),
                "index_histogram": ghist, "full_trajectory_index": full,
                "samples_failing_containment": int(len(fail_in)),
                "containment_fail_range_1based": [int(fail_in.min()) + 1, int(fail_in.max()) + 1] if len(fail_in) else None,
                "samples_failing_edge_condition": int(len(fail_edge)),
                "by_length": {str(L): per[L] for L in sorted(per)},
                "worker": worker_tot, "totals_equal_worker": mine_tot == worker_tot,
                "admissible_only_mine": int(adm_only_mine), "admissible_only_worker": int(adm_only_theirs),
                "rank_mismatches_on_common_admissible": int(mism),
                "worker_full_trajectory": wsum["full_trajectory"]}
            # by-length comparison with the worker's counts.csv
            wc = [r for r in csv.DictReader(open(FX / "runs" / run / "analysis" / "counts.csv"))
                  if r["rule"] == name and abs(float(r["t"]) - t) < 1e-12]
            diff = []
            for r in wc:
                L = int(r["length"])
                b = per[L]
                if (int(r["admissible"]), int(r["F43_rank_one"]), int(r["F2_rank_one"])) != (b["adm"], b["F43"], b["F2"]):
                    diff.append(L)
            res["rules"][name]["lengths_differing_from_worker_counts"] = diff
            res["rules"][name]["worker_count_rows"] = len(wc)
        with open(out, "x") as fh:
            json.dump(res, fh, indent=1)
        short = {k: {kk: v[kk] for kk in ("R", "admissible", "F43_rank_one", "F2_rank_one", "F43_onset_all",
                                          "F43_onset_among_admissible", "totals_equal_worker",
                                          "rank_mismatches_on_common_admissible", "lengths_differing_from_worker_counts")}
                 for k, v in res["rules"].items()}
        print(run, json.dumps(short), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
