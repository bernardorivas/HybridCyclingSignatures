#!/usr/bin/env python3
"""Independent review of ``analyze_relaxed_onsets.py`` (E2c, 2026-11-18), written from scratch.

Rules, fixed before any number below was computed (the onset rule and the radii are those of ``analyze.py`` and ``analyze_relaxed_onsets.py``):
- Onset at edge length t: the shortest relaxed segment length L such that at least 95 percent of the segments of relaxed length L have birth <= t. Row 0 (the full trajectory) is excluded.
- Radii: t0 = two_R of explicit_H1 at the level and each embedding's own two_R, read from ``<system>/results_reviewed.json``. Fields F_2 and F_3.
- Row correspondence, checked without ``int_to_corner.npy``: for every row i >= 1, the first and the last sample of corner segment i (``segments_corner.csv``) have the same coordinates as the first and the last sample of interior segment i (``segments_interior.csv``), in every embedding. The births files must list the same (start, length) as the segment files.
- Curve-resolution bound h of a sample set: the largest distance between consecutive samples in the metric of the level (Euclidean at positions, d_C = max(|dp|, 0.3 |du|) at directions and corner, seams included), an edge length, offset radius h/2. A radius with 2R > h is category (a), otherwise (b-cloud). The rank is a cloud computation (no free flow edge), so (b-split) does not occur.

Writes ``relaxed_onsets_2026-11-18/review_2026-11-18/review.json`` under the outputs folder and refuses to overwrite. Reads only.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent.parent / "outputs" / "embedding_independence_2026-11-18"
DST = OUT / "relaxed_onsets_2026-11-18" / "review_2026-11-18"
C = 0.3
EMBS = ("explicit_H1", "explicit_H0p25", "explicit_H1_diffeo", "learned")


def load_births(p):
    with open(p) as fh:
        r = list(csv.DictReader(fh))
    return {k: np.array([float(x[k]) for x in r]) for k in ("start", "length", "birth_F2", "birth_F3")}


def shortest(b, lens, t):
    if t is None:
        return None
    for L in np.unique(lens):
        g = lens == L
        if (b[g] <= t).sum() >= 0.95 * g.sum():
            return int(L)
    return None


def bound(X, lev):
    if lev == "positions":
        return float(np.linalg.norm(np.diff(X, axis=0), axis=1).max())
    k = X.shape[1] // 2
    dp = np.linalg.norm(np.diff(X[:, :k], axis=0), axis=1)
    du = np.linalg.norm(np.diff(X[:, k:], axis=0), axis=1)
    return float(np.maximum(dp, C * du).max())


def cat(t, h):
    return None if t is None else ("(a)" if t > h else "(b-cloud)")


def main():
    if DST.exists():
        sys.exit(f"refusing to overwrite {DST}")
    out = {"rule": __doc__, "systems": {}}
    for system in ("rimless", "compass_phi007"):
        J = OUT / system / "julia"
        res = json.loads((OUT / system / "results_reviewed.json").read_text())
        I = np.genfromtxt(J / "segments_interior.csv", delimiter=",", dtype=int)
        S = np.genfromtxt(J / "segments_corner.csv", delimiter=",", dtype=int)
        rel = I[1:, 1]
        u, n = np.unique(rel, return_counts=True)
        sysout = {"relaxed_lengths": [int(u.min()), int(u.max()), int(len(u))], "group_sizes": [int(n.min()), int(n.max())],
                  "row_check_by_coordinates": {}, "levels": {}}
        for e in EMBS:
            P = np.genfromtxt(J / f"{e}__positions.csv")
            Q = np.genfromtxt(J / f"{e}__corner.csv")[:, :P.shape[1]]
            a = (Q[S[1:, 0] - 1] == P[I[1:, 0] - 1]).all(1)
            b = (Q[S[1:, 0] + S[1:, 1] - 2] == P[I[1:, 0] + I[1:, 1] - 2]).all(1)
            sysout["row_check_by_coordinates"][e] = {"rows": int(len(a)), "start_match": int(a.sum()), "end_match": int(b.sum())}
        for lev in ("positions", "directions", "corner"):
            E = res["levels"][lev]["embeddings"]
            t0 = E["explicit_H1"].get("two_R")
            levout = {"t0": t0, "embeddings": {}}
            for e in EMBS:
                own = E[e].get("two_R")
                h = bound(np.genfromtxt(J / f"{e}__{lev}.csv"), lev)
                B = load_births(J / f"births_{e}__{lev}.csv")
                ref = S if lev == "corner" else I
                assert (B["start"] == ref[:, 0]).all() and (B["length"] == ref[:, 1]).all(), (system, lev, e)
                rec = {"own_2R": own, "h": h, "h_over_2": h / 2, "category_t0": cat(t0, h), "category_own_2R": cat(own, h),
                       "stored_onset_t0_F2": E[e].get("onset95_length_at_t0_F2"), "stored_onset_own_2R_F2": E[e].get("onset95_length_at_own_2R_F2")}
                for f in ("F2", "F3"):
                    bb = B[f"birth_{f}"][1:]
                    rec[f"onset_t0_{f}"] = shortest(bb, rel, t0)
                    rec[f"onset_own_2R_{f}"] = shortest(bb, rel, own)
                levout["embeddings"][e] = rec
            sysout["levels"][lev] = levout
        out["systems"][system] = sysout
    # Compare with the worker's outputs.
    diffs = []
    for system in out["systems"]:
        W = json.loads((OUT / "relaxed_onsets_2026-11-18" / f"{system}__onsets.json").read_text())
        for lev, Lv in out["systems"][system]["levels"].items():
            for e, r in Lv["embeddings"].items():
                w = W["levels"][lev]["embeddings"][e]
                for f in ("F2", "F3"):
                    for tag in ("t0", "own_2R"):
                        if r[f"onset_{tag}_{f}"] != w[f"relaxed_onset_{tag}_{f}"]:
                            diffs.append([system, lev, e, f, tag, r[f"onset_{tag}_{f}"], w[f"relaxed_onset_{tag}_{f}"]])
    out["differences_from_worker_outputs"] = diffs
    DST.mkdir(parents=True)
    (DST / "review.json").write_text(json.dumps(out, indent=1))
    for system, so in out["systems"].items():
        print(system, so["relaxed_lengths"], so["group_sizes"], so["row_check_by_coordinates"])
        for lev, Lv in so["levels"].items():
            for e, r in Lv["embeddings"].items():
                print(f"  {lev:10s} {e:18s} t0={Lv['t0']} own={r['own_2R']} h={r['h']:.4f} cat t0/own={r['category_t0']}/{r['category_own_2R']} "
                      f"F2 {r['onset_t0_F2']},{r['onset_own_2R_F2']} F3 {r['onset_t0_F3']},{r['onset_own_2R_F3']} stored {r['stored_onset_t0_F2']},{r['stored_onset_own_2R_F2']}")
    print("differences from worker outputs:", diffs)


if __name__ == "__main__":
    main()
