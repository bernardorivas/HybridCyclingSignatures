#!/usr/bin/env python3
"""E2c corner level of the learned lift with the M6 seam segment at the reset (decision 31 of 2026-11-19).

The stored E2c corner set of the learned embedding (``corner_learned_*`` in ``<system>/embeddings.npz``) fills the reset
seam by corner samples at the position of the last bridge sample, E(g, 1), with directions on the great-circle arc to
the direction of the next arc, and then jumps to E(r(g), 0). Here every reset block is replaced by the junction of
``ex3_training_comparison/seam_segment.py``: a corner at E(g, 1) from u^- to e = Delta / |Delta|, the segment from
E(g, 1) to E(r(g), 0) with direction e, and a corner at E(r(g), 0) from e to u^+. The corner rule is the E2c rule
(chord at most 0.1, as ``corner_fill`` of ``build_embeddings.py``), and the segment positions are at most
C * 0.1 = 0.03 apart, so every consecutive d_C step of the junction is at most 0.03. Everything else is the stored
corner set: arc and bridge samples, the guard corners with their matched counts, the levels' metric (d_C, C = 0.3),
the phase rule of ``prepare_jobs.py`` (index within the lap divided by the lap size, the junction in the lap of its
bridge), the stored segments (mapped to the new indices) and the births tmax of the stored F_43 run.

Subcommands (from ``code/``):
  prepare  build the sets, check them, write points, phase, segments and ``jobs_1.tsv`` (births, F_2 barcode at the
           cap 0.2 times the diameter) under the output folder; refuses to overwrite
  tubes    after jobs_1: tube interval by the E2c rule, write ``jobs_2.tsv`` (F_2 and F_43 barcodes at 2R)
  analyze  after jobs_2: the row quantities, against the stored row, into ``results.json``
Julia: ``julia --project=period_doubling/julia experiments_planned/embedding_independence/f43_rips_h1.jl batch <jobs>``.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLANNED = HERE.parent
sys.path.insert(0, str(PLANNED))
sys.path.insert(0, str(PLANNED / "ex3_training_comparison"))
sys.path.insert(0, str(HERE))

import exact_suspension_lib as lib  # noqa: E402
import seam_segment as ss  # noqa: E402
import analyze as e2c_analyze  # noqa: E402  (embedding_independence/analyze.py, read-only use of its functions)
from prepare_jobs import phase_of, diameter  # noqa: E402

SRC = PLANNED / "outputs" / "embedding_independence_2026-11-18"
OUT = PLANNED / "outputs" / "embedding_independence_seam_segment_2026-11-19"
SYSTEMS = ("rimless", "compass_phi007")
C = 0.3
CORNER_MAX_CHORD = 0.1
JUNCTION_STEP = C * CORNER_MAX_CHORD
T_BAR_FRACTION = 0.2
JULIA_SEGMENT_KIND = 3


def reset_blocks(kind, piece):
    """(b, k0, k1): b the last bridge sample of a piece followed by an arc; samples k0..k1-1 are its corner block."""
    out = []
    n = len(kind)
    for b in range(n - 1):
        if kind[b] != lib.BRIDGE:
            continue
        k = b + 1
        while k < n and kind[k] == lib.CORNER:
            k += 1
        if k < n and kind[k] == lib.ARC and k > b and (kind[b + 1] in (lib.CORNER, lib.ARC)):
            out.append((b, b + 1, k))
    return out


def build(system, name):
    A = np.load(SRC / system / "embeddings.npz")
    P = A[f"corner_{name}_positions"]; U = A[f"corner_{name}_tangents"]
    kind = A["corner_kind"].astype(np.int64); piece = A["corner_piece"].astype(np.int64)
    blocks = reset_blocks(kind, piece)
    Ps, Us, Ks, Pc, src = [], [], [], [], []
    seams = []
    start = 0
    for b, k0, k1 in blocks:
        Ps.append(P[start:k0]); Us.append(U[start:k0]); Ks.append(kind[start:k0]); Pc.append(piece[start:k0])
        src.append(np.arange(start, k0))
        p0, um, p1, up = P[b], U[b], P[k1], U[k1]
        if np.linalg.norm(p1 - p0) <= ss.SEAM_GAP_TOL:
            # zero gap: keep the stored corner block (matched counts)
            Ps.append(P[k0:k1]); Us.append(U[k0:k1]); Ks.append(kind[k0:k1]); Pc.append(piece[k0:k1]); src.append(np.arange(k0, k1))
            seams.append({"bridge_index": int(b), "gap": float(np.linalg.norm(p1 - p0)), "mode": "stored corner (gap below tolerance)",
                          "n_stored_corner": int(k1 - k0)})
        else:
            JP, JU, JK, rec = ss.junction(p0, um, p1, up, JUNCTION_STEP, C)
            JK = np.where(JK == ss.SEGMENT, JULIA_SEGMENT_KIND, JK)
            Ps.append(JP); Us.append(JU); Ks.append(JK); Pc.append(np.full(len(JP), piece[b])); src.append(np.full(len(JP), -1))
            rec.update({"bridge_index": int(b), "n_stored_corner": int(k1 - k0)})
            seams.append(rec)
        start = k1
    Ps.append(P[start:]); Us.append(U[start:]); Ks.append(kind[start:]); Pc.append(piece[start:]); src.append(np.arange(start, len(P)))
    return {"P": np.vstack(Ps), "U": np.vstack(Us), "kind": np.concatenate(Ks), "piece": np.concatenate(Pc),
            "src": np.concatenate(src), "seams": seams, "orig": {"P": P, "U": U, "kind": kind, "piece": piece}}


def dc_consecutive(P, U):
    return np.maximum(np.linalg.norm(np.diff(P, axis=0), axis=1), C * np.linalg.norm(np.diff(U, axis=0), axis=1))


def checks(system, S, name):
    o = S["orig"]
    keep = S["src"] >= 0
    same_rest = (np.array_equal(S["P"][keep], o["P"][S["src"][keep]]) and np.array_equal(S["U"][keep], o["U"][S["src"][keep]])
                 and np.array_equal(S["src"][keep], np.where(~np.isin(np.arange(len(o["P"])), removed_indices(S)))[0]))
    steps = dc_consecutive(S["P"], S["U"])
    j = S["src"] < 0
    jsteps = []
    for i in range(len(S["P"]) - 1):
        if j[i] or j[i + 1]:
            jsteps.append(steps[i])
    # Segment end points: the first segment sample after each replaced block is E(g, 1), the last is E(r(g), 0).
    seg_ok = True
    kd = S["kind"]
    for i in range(len(kd)):
        if kd[i] == JULIA_SEGMENT_KIND and (i == 0 or kd[i - 1] != JULIA_SEGMENT_KIND):
            b = i - 1
            while S["src"][b] < 0:
                b -= 1
            k = i
            while kd[k] == JULIA_SEGMENT_KIND:
                k += 1
            nxt = k
            while S["src"][nxt] < 0:
                nxt += 1
            seg_ok &= bool(np.array_equal(S["P"][i], S["P"][b]) and np.array_equal(S["P"][k - 1], S["P"][nxt]))
    return {"non_junction_samples_identical_in_order": bool(same_rest),
            "junction_max_step": float(max(jsteps)) if jsteps else None,
            "junction_step_bound": JUNCTION_STEP,
            "junction_steps_within_bound": bool((max(jsteps) if jsteps else 0.0) <= JUNCTION_STEP * (1 + 1e-12)),
            "h_new": float(steps.max()), "h_orig": float(dc_consecutive(o["P"], o["U"]).max()),
            "n_new": int(len(S["P"])), "n_orig": int(len(o["P"])), "segment_ok": seg_ok}


def removed_indices(S):
    o = S["orig"]
    rem = []
    for rec in S["seams"]:
        if rec["mode"] == "segment":
            b = rec["bridge_index"]
            rem += list(range(b + 1, b + 1 + rec["n_stored_corner"]))
    return np.array(rem, dtype=np.int64)


def prepare():
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"{OUT} exists and is not empty")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = []
    report = {}
    for system in SYSTEMS:
        sdir = OUT / system
        sdir.mkdir()
        S = build(system, "learned")
        rep = {"seams": S["seams"], "checks_learned": checks(system, S, "learned")}
        # Control: the explicit embedding H1 has no gap, so the construction must return the stored corner set.
        Sx = build(system, "explicit_H1")
        rep["control_explicit_H1_identical"] = bool(np.array_equal(Sx["P"], Sx["orig"]["P"]) and np.array_equal(Sx["U"], Sx["orig"]["U"]))
        rep["control_explicit_H1_gaps"] = [s["gap"] for s in Sx["seams"]]
        # Segment mapping: interior index -> stored corner index (int_to_corner) -> new index.
        old_to_new = np.full(len(S["orig"]["P"]), -1)
        old_to_new[S["src"][S["src"] >= 0]] = np.where(S["src"] >= 0)[0]
        int_to_corner = np.load(SRC / system / "julia" / "int_to_corner.npy")
        int_to_new = old_to_new[int_to_corner]
        assert (int_to_new >= 0).all()
        segs_int = np.loadtxt(SRC / system / "julia" / "segments_interior.csv", delimiter=",", dtype=int)
        segs_old = np.loadtxt(SRC / system / "julia" / "segments_corner.csv", delimiter=",", dtype=int)
        n_int = int(segs_int[0, 1])
        segs = []
        for s, l in segs_int:
            if (s, l) == (1, n_int):
                a, b = 0, len(S["P"]) - 1
            else:
                a, b = int_to_new[s - 1], int_to_new[s + l - 2]
            segs.append((a + 1, b - a + 1))
        pts = np.hstack([S["P"], S["U"]])
        np.savetxt(sdir / "learned__corner_seam.csv", pts, delimiter=" ", fmt="%.17g")
        phase = phase_of(S["kind"], S["piece"])
        np.savetxt(sdir / "phase_corner_seam.csv", phase, fmt="%.17g")
        with open(sdir / "segments_corner_seam.csv", "w") as h:
            h.write("\n".join(f"{s},{l}" for s, l in segs) + "\n")
        np.savez_compressed(sdir / "set.npz", P=S["P"], U=S["U"], kind=S["kind"], piece=S["piece"], src=S["src"], int_to_new=int_to_new)
        npos = S["P"].shape[1]
        metric = f"dC,{npos},{C!r}"
        diam = diameter(pts, "corner", npos)
        T_bar = T_BAR_FRACTION * diam
        stored_job = [l.rstrip("\n").split("\t") for l in open(SRC / "f43_2026-11-19" / "jobs_A.tsv")
                      if l.startswith("births") and f"{system}__births_learned__corner.csv" in l][0]
        tmax = float(stored_job[-2])
        rep.update({"metric": metric, "diameter": diam, "T_barcode": T_bar, "births_tmax_stored": tmax,
                    "n_segments": len(segs), "segments_stored_count": int(len(segs_old)),
                    "diameter_stored_level": json.loads((SRC / system / "julia" / "levels.json").read_text())["learned__corner"]["diameter"]})
        jobs.append(["births", str(sdir / "learned__corner_seam.csv"), metric, str(sdir / "phase_corner_seam.csv"),
                     str(sdir / "segments_corner_seam.csv"), repr(tmax), str(sdir / "births_learned__corner_seam.csv")])
        jobs.append(["barcode", str(sdir / "learned__corner_seam.csv"), metric, repr(T_bar), "2",
                     str(sdir / "bars_learned__corner_seam__F2.csv")])
        report[system] = rep
    with open(OUT / "jobs_1.tsv", "x") as h:
        # compass first (the rimless barcode at the cap is the long job)
        for j in sorted(jobs, key=lambda j: (0 if "compass" in j[1] else 1, j[0] != "births")):
            h.write("\t".join(j) + "\n")
    with open(OUT / "prepare_report.json", "x") as h:
        json.dump(report, h, indent=1, default=float)
    print(json.dumps({s: {k: v for k, v in r.items() if k != "seams"} for s, r in report.items()}, indent=1, default=float))
    for s, r in report.items():
        print(s, [(x["gap"], x.get("beta_in"), x.get("beta_out"), x.get("eps_seg")) for x in r["seams"]])


def tubes():
    rep = json.loads((OUT / "prepare_report.json").read_text())
    out = {}
    jobs = []
    for system in SYSTEMS:
        sdir = OUT / system
        births = e2c_analyze.read_births(sdir / "births_learned__corner_seam.csv")
        bars = e2c_analyze.read_bars(sdir / "bars_learned__corner_seam__F2.csv")
        T_bar = rep[system]["T_barcode"]
        orbit_birth = float(births["F2"][0])
        best, runs = e2c_analyze.tube_interval_exact(bars, T_bar, orbit_birth)
        entry = {"orbit_birth_F2": orbit_birth, "interval": best, "runs": runs[:20]}
        if best:
            two_r = float(np.sqrt(best[0] * best[1]))
            entry.update({"two_R": two_r, "R": two_r / 2, "tube_capped": bool(best[2]),
                          "b1_F2_at_2R_from_cap_barcode": int(e2c_analyze.betti_curve(bars, [two_r])[0])})
            metric = rep[system]["metric"]
            for p in (2, 43):
                jobs.append(["barcode", str(sdir / "learned__corner_seam.csv"), metric, repr(two_r), str(p),
                             str(sdir / f"bars_learned__corner_seam__T2R__F{p}.csv")])
        out[system] = entry
    with open(OUT / "jobs_2.tsv", "x") as h:
        for j in jobs:
            h.write("\t".join(j) + "\n")
    with open(OUT / "tubes.json", "x") as h:
        json.dump(out, h, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


def _g_at(hist: str, t: float) -> int:
    g = 0
    if not hist:
        return 0
    for item in hist.split(";"):
        tt, gg = item.split(":")
        if float(tt) <= t:
            g = int(gg)
    return g


def analyze():
    rep = json.loads((OUT / "prepare_report.json").read_text())
    tb = json.loads((OUT / "tubes.json").read_text())
    res = {}
    for system in SYSTEMS:
        sdir = OUT / system
        Z = np.load(sdir / "set.npz")
        P, U = Z["P"], Z["U"]
        steps = dc_consecutive(P, U)
        h = float(steps.max())
        rows = list(csv.DictReader(open(sdir / "births_learned__corner_seam.csv")))
        b2 = np.array([float(r["birth_F2"]) for r in rows]); b43 = np.array([float(r["birth_F43"]) for r in rows])
        gcd_vals = sorted({int(r["gcd"]) for r in rows})
        lengths_int = np.loadtxt(SRC / system / "julia" / "segments_interior.csv", delimiter=",", dtype=int)[:, 1]
        e = tb[system]
        two_r = e.get("two_R")
        old_rows = list(csv.DictReader(open(SRC / "f43_2026-11-19" / "births" / f"{system}__births_learned__corner.csv")))
        ob2 = np.array([float(r["birth_F2"]) for r in old_rows]); ob43 = np.array([float(r["birth_F43"]) for r in old_rows])
        stored = json.loads((SRC / system / "results_reviewed.json").read_text())["levels"]["corner"]["embeddings"]["learned"]
        # Theta at 2R
        phase = np.loadtxt(sdir / "phase_corner_seam.csv")
        npos = P.shape[1]
        D = e2c_analyze.dist_matrix(np.hstack([P, U]), npos, C)
        th = e2c_analyze.theta_matrix(phase)
        edges = D <= two_r
        np.fill_diagonal(edges, False)
        bars2 = e2c_analyze.read_bars(sdir / "bars_learned__corner_seam__T2R__F2.csv")
        bars43 = e2c_analyze.read_bars(sdir / "bars_learned__corner_seam__T2R__F43.csv")
        out = {
            "h": h, "h_over_2": h / 2, "h_stored": stored["max_consecutive"],
            "full_birth_F2_t": float(b2[0]), "full_birth_F43_t": float(b43[0]),
            "full_birth_as_R": float(b43[0]) / 2,
            "full_birth_category": "(a)" if b43[0] > h else "(b-cloud)",
            "stored_full_birth_t": float(ob43[0]), "stored_full_birth_as_R": float(ob43[0]) / 2,
            "stored_h_over_2": stored["max_consecutive"] / 2,
            "two_R": two_r, "R": two_r / 2 if two_r else None, "two_R_over_h": two_r / h if two_r else None,
            "tube_category": ("(a)" if two_r and two_r > h else "(b-cloud)"),
            "stored_two_R": stored["two_R"], "stored_R": stored["R"],
            "b1_at_2R_F2": int(sum(1 for b, d in bars2 if d == np.inf)) if bars2 is not None else None,
            "b1_at_2R_F43": int(sum(1 for b, d in bars43 if d == np.inf)) if bars43 is not None else None,
            "cocycle_max_abs_theta_at_2R": float(th[edges].max()) if two_r else None,
            "edges_abs_theta_ge_third_at_2R": int((th[edges] >= 1 / 3).sum() // 2) if two_r else None,
            "rank_one_segments_at_2R_F43": int(np.sum(b43[1:] <= two_r)), "rank_one_segments_at_2R_F2": int(np.sum(b2[1:] <= two_r)),
            "n_segments": int(len(b43) - 1),
            "stored_rank_one_segments_at_stored_2R_F43": int(np.sum(ob43[1:] <= stored["two_R"])),
            "stored_segments_rank_one_at_new_2R": int(np.sum(ob43[1:] <= two_r)),
            "new_segments_rank_one_at_stored_2R": int(np.sum(b43[1:] <= stored["two_R"])),
            "F2_equals_F43_births": bool(np.array_equal(b2, b43)),
            "gcd_values": gcd_vals,
            "onset95_length_at_own_2R_F43": e2c_analyze.onset_length(b43[1:], lengths_int[1:], two_r),
            "stored_onset95_length_at_own_2R_F2": stored.get("onset95_length_at_own_2R_F2"),
            "segment_birth_changes": int(np.sum(b43[1:] != ob43[1:])),
            "segment_birth_changes_affecting_rank_at_2R": int(np.sum((b43[1:] <= two_r) != (ob43[1:] <= two_r))),
            "seams": rep[system]["seams"],
            "eps_seg": max((s.get("eps_seg") or 0.0) for s in rep[system]["seams"]),
            "gap_max": max(s["gap"] for s in rep[system]["seams"]),
        }
        res[system] = out
    with open(OUT / "results.json", "x") as h:
        json.dump(res, h, indent=1, default=float)
    print(json.dumps({s: {k: v for k, v in r.items() if k != "seams"} for s, r in res.items()}, indent=1, default=float))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"prepare": prepare, "tubes": tubes, "analyze": analyze}.get(cmd, lambda: sys.exit(__doc__))()
