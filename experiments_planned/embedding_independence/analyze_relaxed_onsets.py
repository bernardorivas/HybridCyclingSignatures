#!/usr/bin/env python3
"""Corrected 95 percent onset lengths of experiment E2c (written 2026-11-18, review correction).

``analyze.py`` computes the fixed-radius onset by grouping the segments by the ``length`` column of each births file. At the positions and directions levels that column is the relaxed segment length (groups of 100 or 200 segments). At the corner level it is the length of the segment mapped to the corner-filled set (hundreds of distinct values, groups of 1 to 10 segments), so its corner onsets are not onsets over a common family of segments.
This script groups every level by the relaxed segment length, the second column of ``julia/segments_interior.csv`` (the same relaxed index ranges in every embedding and level), with the row correspondence of ``julia/segments_corner.csv`` checked through ``julia/int_to_corner.npy``.

Rule, unchanged from ``analyze.py``: the onset at radius t is the shortest group length at which at least 95 percent of the segments of the group have birth <= t. Radii: t0 = 2R of explicit_H1 at the level and each embedding's own 2R, both read from ``<system>/results_reviewed.json``. Fields F_2 and F_3.
Also reported, for comparison: the onset grouped by the length column of the births file (the ``analyze.py`` rule), and whether the two groupings agree.

Reads the same inputs as ``analyze.py``. Writes ``relaxed_onsets_2026-11-18/<system>__onsets.json`` and ``relaxed_onsets_2026-11-18/summary.tsv`` under the outputs folder. Does not modify ``analyze.py`` or any of its outputs, and refuses to overwrite.
Usage: python analyze_relaxed_onsets.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE.parent / "outputs" / "embedding_independence_2026-11-18"
DST = OUT_ROOT / "relaxed_onsets_2026-11-18"
SYSTEMS = ("rimless", "compass_phi007")
LEVELS = ("positions", "directions", "corner")
THRESHOLD = 0.95


def read_births(path):
    rows = list(csv.DictReader(open(path)))
    return {
        "length": np.array([int(r["length"]) for r in rows]),
        "F2": np.array([float(r["birth_F2"]) for r in rows]),
        "F3": np.array([float(r["birth_F3"]) for r in rows]),
    }


def onset(births, lengths, t):
    """Shortest length with at least 95 percent of the group having birth <= t. Returns (length, group size) or (None, None)."""
    if t is None:
        return None, None
    for L in sorted(set(lengths.tolist())):
        sel = lengths == L
        if np.mean(births[sel] <= t) >= THRESHOLD:
            return int(L), int(sel.sum())
    return None, None


def group_sizes(lengths):
    _, counts = np.unique(lengths, return_counts=True)
    return {"distinct_lengths": int(len(counts)), "min_group": int(counts.min()), "max_group": int(counts.max())}


def analyze(system):
    root = OUT_ROOT / system
    J = root / "julia"
    res = json.loads((root / "results_reviewed.json").read_text())
    I = np.loadtxt(J / "segments_interior.csv", delimiter=",", dtype=int)
    S = np.loadtxt(J / "segments_corner.csv", delimiter=",", dtype=int)
    m = np.load(J / "int_to_corner.npy")
    cs = m[I[:, 0] - 1] + 1
    ce = m[I[:, 0] + I[:, 1] - 2] + 1
    assert len(I) == len(S)
    # Row 0 is the full trajectory: its corner set has one extra closing sample, and it is excluded from every onset.
    assert (cs[1:] == S[1:, 0]).all() and ((ce - cs + 1)[1:] == S[1:, 1]).all(), "corner rows do not match the mapped interior rows"
    relaxed = I[1:, 1]
    out = {"system": system, "rule": __doc__, "relaxed_groups": group_sizes(relaxed), "levels": {}}
    for lev in LEVELS:
        L = res["levels"][lev]
        t0 = None
        for e in L["embeddings"].values():
            t0 = e.get("t0")
            break
        out["levels"][lev] = {"t0": t0, "embeddings": {}}
        for name, e in L["embeddings"].items():
            B = read_births(J / f"births_{name}__{lev}.csv")
            assert len(B["length"]) - 1 == len(relaxed)
            file_len = B["length"][1:]
            if lev != "corner":
                assert (file_len == relaxed).all(), "positions and directions births must carry the relaxed length"
            rec = {"own_2R": e.get("two_R"), "t0": t0,
                   "stored_onset_t0_F2": e.get("onset95_length_at_t0_F2"),
                   "stored_onset_own_2R_F2": e.get("onset95_length_at_own_2R_F2"),
                   "births_file_length_groups": group_sizes(file_len)}
            for f in ("F2", "F3"):
                b = B[f][1:]
                for tag, t in (("t0", t0), ("own_2R", e.get("two_R"))):
                    L_rel, n_rel = onset(b, relaxed, t)
                    L_file, n_file = onset(b, file_len, t)
                    rec[f"relaxed_onset_{tag}_{f}"] = L_rel
                    rec[f"relaxed_group_size_{tag}_{f}"] = n_rel
                    rec[f"file_length_onset_{tag}_{f}"] = L_file
                    rec[f"file_length_group_size_{tag}_{f}"] = n_file
            rec["relaxed_equals_stored_t0_F2"] = rec["relaxed_onset_t0_F2"] == rec["stored_onset_t0_F2"]
            rec["relaxed_equals_stored_own_2R_F2"] = rec["relaxed_onset_own_2R_F2"] == rec["stored_onset_own_2R_F2"]
            out["levels"][lev]["embeddings"][name] = rec
    return out


def main():
    if DST.exists():
        sys.exit(f"refusing to overwrite {DST}")
    DST.mkdir()
    rows = []
    for system in SYSTEMS:
        out = analyze(system)
        (DST / f"{system}__onsets.json").write_text(json.dumps(out, indent=1))
        for lev, Lv in out["levels"].items():
            for name, r in Lv["embeddings"].items():
                rows.append([system, lev, name, Lv["t0"], r["own_2R"],
                             r["stored_onset_t0_F2"], r["relaxed_onset_t0_F2"], r["relaxed_onset_t0_F3"], r["relaxed_group_size_t0_F2"],
                             r["stored_onset_own_2R_F2"], r["relaxed_onset_own_2R_F2"], r["relaxed_onset_own_2R_F3"], r["relaxed_group_size_own_2R_F2"],
                             r["relaxed_equals_stored_t0_F2"], r["relaxed_equals_stored_own_2R_F2"]])
    hdr = ["system", "level", "embedding", "t0", "own_2R", "stored_t0_F2", "relaxed_t0_F2", "relaxed_t0_F3", "group_t0_F2",
           "stored_own_F2", "relaxed_own_F2", "relaxed_own_F3", "group_own_F2", "same_t0", "same_own"]
    with open(DST / "summary.tsv", "w") as fh:
        fh.write("\t".join(hdr) + "\n")
        for r in rows:
            fh.write("\t".join("" if v is None else str(v) for v in r) + "\n")
    print("\t".join(hdr))
    for r in rows:
        print("\t".join("" if v is None else (f"{v:.4g}" if isinstance(v, float) else str(v)) for v in r))


if __name__ == "__main__":
    main()
