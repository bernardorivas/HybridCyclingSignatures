"""Tests of ``seam_segment.py`` (CPU, one thread). Run from ``code/``:

    .venv/bin/python experiments_planned/ex3_training_comparison/test_seam_segment.py [--out <json>]

1. Synthetic junction: the segment closes the loop (first segment sample at p0, last at p1, both exactly), every
   segment sample has the direction e = (p1 - p0) / |p1 - p0|, every consecutive d_C step from (p0, u^-) through the
   junction to (p1, u^+) is at most delta, the corner directions are the M1 samples (``exact_suspension_lib.slerp`` at
   k / m with the M1 subdivision rule for the chord delta / C), and eps_seg has the stated value.
2. Zero gap: the junction is the M1 corner of ``ex3_topology.assemble`` (``exact_suspension_lib.corner_directions``).
3. Exact suspension: for every exact orbit of the analysis (five period-1 orbits, three daughters) and C in {1, 0.3},
   the lift built with the seam segment equals the original lift bitwise (P, U, kind, stride, phase, h, delta).
4. Learned model (archived 4.75 degree model, period-2 daughter, C = 1): the arc, bridge and entry-corner samples of
   the new lift equal those of the original lift in order, the only change is at the resets, every consecutive step is
   at most max(delta, original h_flow), and there is no gap edge.
5. Limit: an encoder equal to the exact suspension plus s^2 w on the cylinder (a gap of size |w| at every reset)
   gives the segment construction with gap |w| at every reset, and with w = 0 it gives the original lift.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import analyze_checked  # noqa: E402,F401
import analyze  # noqa: E402
import ex3_topology as topo  # noqa: E402
import seam_segment as ss  # noqa: E402

esl = topo.esl
RESULTS = {}


def check(name, cond, detail=None):
    RESULTS[name] = {"pass": bool(cond), "detail": detail}
    print(("PASS " if cond else "FAIL ") + name + ("" if detail is None else f"  {detail}"), flush=True)


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def test_synthetic():
    rng = np.random.default_rng(20261119)
    worst = 0.0
    ok_all = True
    for trial in range(200):
        d = 11
        p0 = rng.normal(size=d)
        gap = 10 ** rng.uniform(-4, 0)
        p1 = p0 + gap * unit(rng.normal(size=d))
        um, up = unit(rng.normal(size=d)), unit(rng.normal(size=d))
        e = unit(p1 - p0)
        if max(esl.seam_angle(um, e), esl.seam_angle(e, up)) > np.pi - 1e-3:
            continue
        C = [1.0, 0.3][trial % 2]
        delta = 10 ** rng.uniform(-3, -1)
        P, U, kind, rec = ss.junction(p0, um, p1, up, delta, C)
        seg = np.where(kind == ss.SEGMENT)[0]
        c0 = np.where((kind == ss.CORNER) & (np.arange(len(kind)) < seg[0]))[0]
        c1 = np.where((kind == ss.CORNER) & (np.arange(len(kind)) > seg[-1]))[0]
        full_P = np.vstack([p0, P, p1]); full_U = np.vstack([um, U, up])
        steps = topo.dc_steps(full_P, full_U, C)
        ok = (np.array_equal(P[seg[0]], p0) and np.array_equal(P[seg[-1]], p1)
              and np.allclose(U[seg], e, atol=1e-15, rtol=0)
              and steps.max() <= delta * (1 + 1e-12)
              and np.all(P[c0] == p0) and np.all(P[c1] == p1))
        m0 = esl.corner_subdivisions(esl.seam_angle(um, e), delta / C)
        m1 = esl.corner_subdivisions(esl.seam_angle(e, up), delta / C)
        ok &= len(c0) == m0 - 1 and len(c1) == m1 - 1
        if m0 > 1:
            ok &= np.allclose(U[c0], esl.slerp(um, e, np.arange(1, m0) / m0), atol=1e-14, rtol=0)
        if m1 > 1:
            ok &= np.allclose(U[c1], esl.slerp(e, up, np.arange(1, m1) / m1), atol=1e-14, rtol=0)
        K = rec["K"]
        ok &= K == max(1, math.ceil(gap / delta)) and len(seg) == K + 1
        beta = max(esl.seam_angle(um, e), esl.seam_angle(e, up))
        eps = max(gap, 2 * C * math.sin(beta / 2), 2 * C * math.sin(esl.seam_angle(um, up) / 4))
        ok &= abs(rec["eps_seg"] - eps) <= 1e-12
        worst = max(worst, steps.max() / delta)
        ok_all &= bool(ok)
    check("synthetic junction closes the loop, steps <= delta, M1 corners, eps_seg", ok_all,
          f"largest step / delta = {worst:.6f}")


def test_zero_gap():
    rng = np.random.default_rng(7)
    ok = True
    for _ in range(50):
        p0 = rng.normal(size=5)
        um, up = unit(rng.normal(size=5)), unit(rng.normal(size=5))
        for gap in (0.0, 1e-14, 0.9 * ss.SEAM_GAP_TOL):
            p1 = p0 + gap * unit(rng.normal(size=5))
            P, U, kind, rec = ss.junction(p0, um, p1, up, 0.01, 1.0)
            ref = esl.corner_directions(um, up, 0.01)
            ok &= np.array_equal(U, ref) and np.all(P == p0) and np.all(kind == ss.CORNER) and rec["mode"].startswith("M1")
    check("zero gap gives the M1 corner of ex3_topology.assemble", ok)


def _lift_pair(enc, orb, C, delta=None):
    ss_installed = topo.assemble is ss.assemble_seam_segment
    topo.assemble = ss._ORIG_ASSEMBLE
    a = topo.build_lift(enc, orb, C, delta=delta)
    topo.assemble = ss.assemble_seam_segment
    b = topo.build_lift(enc, orb, C, delta=delta)
    if not ss_installed:
        topo.assemble = ss._ORIG_ASSEMBLE
    return a, b


def _same(a, b):
    return (np.array_equal(a.P, b.P) and np.array_equal(a.U, b.U) and np.array_equal(a.kind, b.kind)
            and np.array_equal(a.stride, b.stride) and np.array_equal(a.phase_own, b.phase_own)
            and a.info["h"] == b.info["h"] and a.delta == b.delta)


def test_exact(orbits):
    enc = topo.ExactSuspension()
    ok = True
    details = {}
    for key, orb in sorted(orbits.items()):
        for C in (1.0, 0.3):
            a, b = _lift_pair(enc, orb, C)
            same = _same(a, b)
            ok &= same
            details[f"{key[0]}:{key[1]}:C={C}"] = {"identical": same, "n": len(a.P), "h": a.info["h"],
                                                   "seam_gaps": [s["gap"] for s in b.info["seams"]],
                                                   "modes": sorted({s["mode"] for s in b.info["seams"]})}
    check("exact suspension: seam-segment lift equals the original lift bitwise (8 orbits, C = 1 and 0.3)", ok)
    RESULTS["exact_details"] = details


def test_learned(orbits):
    model = analyze.load_archived("phi_1")
    orb = orbits[("phi_1", "daughter")]
    C = 1.0
    a, b = _lift_pair(model, orb, C)
    keep_a = a.kind != topo.CORNER
    keep_b = (b.kind != topo.CORNER) & (b.kind != ss.SEGMENT)
    # entry corners (arc end -> bridge) are unchanged: compare corners whose next non-corner sample is a bridge
    def entry_corners(l):
        idx = []
        n = len(l.kind)
        for i in range(n):
            if l.kind[i] == topo.CORNER:
                j = i
                while l.kind[j % n] == topo.CORNER:
                    j += 1
                if l.kind[j % n] == topo.BRIDGE:
                    idx.append(i)
        return np.array(idx, dtype=np.int64)
    ea, eb = entry_corners(a), entry_corners(b)
    same_pieces = np.array_equal(a.P[keep_a], b.P[keep_b]) and np.array_equal(a.U[keep_a], b.U[keep_b])
    same_entry = np.array_equal(a.P[ea], b.P[eb]) and np.array_equal(a.U[ea], b.U[eb])
    steps_b = np.append(topo.dc_steps(b.P, b.U, C), topo.dc_pair(b.P[-1], b.U[-1], b.P[0], b.U[0], C))
    bound = max(a.delta, a.info["h_flow"])
    ok = same_pieces and same_entry and steps_b.max() <= bound * (1 + 1e-12) and not b.gap_edge.any()
    seams = b.info["seams"]
    check("learned (archived 4.75 deg, period 2, C = 1): only the resets change, steps <= max(delta, old h_flow)", ok,
          {"old_h": a.info["h"], "old_h_flow": a.info["h_flow"], "old_gap_max": a.info["gap_max"],
           "new_h": b.info["h"], "new_h_flow": b.info["h_flow"], "new_h_junction": b.info["h_junction"],
           "delta": a.delta, "gaps": [s["gap"] for s in seams], "beta": [max(s["beta_in"], s["beta_out"]) for s in seams],
           "theta_old": [s["theta_old"] for s in seams], "eps_seg": b.info["seam_eps_seg"],
           "n_old": len(a.P), "n_new": len(b.P)})


class OffsetEncoder:
    """Exact suspension plus s^2 w on the cylinder (arcs exact): a gluing gap |w| at every reset."""

    name = "exact_offset"

    def __init__(self, w):
        self.base = topo.ExactSuspension()
        self.w = np.asarray(w, dtype=np.float64)

    def encode(self, x, phi):
        out = self.base.encode(x, phi)
        s = np.clip(np.asarray(x)[:, 4], 0.0, 1.0)
        out = out + (s ** 2)[:, None] * self.w[None, :]
        return out


def test_limit(orbits):
    orb = orbits[("phi_1", "daughter")]
    C = 1.0
    a, b = _lift_pair(OffsetEncoder(np.zeros(5)), orb, C)
    ok0 = _same(a, b)
    w = np.array([0.0, 0.0, 0.0, 0.0, 0.03])
    a2, b2 = _lift_pair(OffsetEncoder(w), orb, C)
    gaps = [s["gap"] for s in b2.info["seams"]]
    ok1 = all(abs(g - 0.03) < 1e-12 for g in gaps) and all(s["mode"] == "segment" for s in b2.info["seams"])
    steps = np.append(topo.dc_steps(b2.P, b2.U, C), topo.dc_pair(b2.P[-1], b2.U[-1], b2.P[0], b2.U[0], C))
    ok1 &= steps.max() <= max(b2.delta, a2.info["h_flow"]) * (1 + 1e-12)
    check("offset encoder: w = 0 gives the original lift, w = 0.03 e_5 gives a segment of length 0.03 at every reset",
          ok0 and ok1, {"old_h": a2.info["h"], "old_gap_max": a2.info["gap_max"], "new_h": b2.info["h"],
                        "beta_max": b2.info["seam_beta_max"], "eps_seg": b2.info["seam_eps_seg"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    t0 = time.time()
    test_synthetic()
    test_zero_gap()
    orbits = topo.load_orbits()
    test_exact(orbits)
    test_limit(orbits)
    test_learned(orbits)
    n_fail = sum(1 for k, v in RESULTS.items() if isinstance(v, dict) and "pass" in v and not v["pass"])
    RESULTS["seconds"] = time.time() - t0
    RESULTS["n_fail"] = n_fail
    if args.out is not None:
        if args.out.exists():
            raise SystemExit(f"{args.out} exists")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(RESULTS, indent=1, default=float) + "\n")
    print(f"{n_fail} failures, {time.time() - t0:.1f} s")
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
