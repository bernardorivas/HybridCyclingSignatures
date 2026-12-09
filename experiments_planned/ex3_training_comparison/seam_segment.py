"""Seam segment at the reset of a learned lift with a gluing gap (decision 31 of 2026-11-19).

The Ex3 analysis (``ex3_topology.assemble``) fills the reset seam of a learned lift by corner samples at the position
E(g, 1) of the last bridge sample, with directions along the great-circle arc from the bridge direction u^- to the
direction u^+ of the next arc, and then jumps to E(r(g), 0) by one consecutive edge, the gap edge. This module replaces
that construction, and nothing else, by the one of M6 (``notes/2026-11-17/M6-ambient-definition.tex``, Section
"Encoders on the relaxed space", the second possibility after Definition M6:def:encoder):

    p0 = E(g, 1), p1 = E(r(g), 0), Delta = p1 - p0, delta_n = |Delta|, e = Delta / delta_n.

    corner at p0      : directions on the minimizing great-circle arc from u^- to e, at the fixed position p0
    segment           : positions p0 + (k / K) Delta, k = 0..K, all with direction e,
                        K = ceil(delta_n / delta), so consecutive positions are delta_n / K <= delta apart
    corner at p1      : directions on the minimizing great-circle arc from e to u^+, at the fixed position p1

The corners are sampled exactly as M1 and ``exact_suspension_lib.corner_directions`` sample a seam: m - 1 interior
directions with m the smallest integer such that the chord 2 sin(theta / (2 m)) is at most delta / C, so every
consecutive d_C step inside a corner is at most delta. The segment end points carry the direction e. Every consecutive
d_C step of the junction is therefore at most delta, and the polyline is closed at the reset without a gap edge.

If delta_n <= SEAM_GAP_TOL (an exact suspension, where the gap is rounding of order 1e-14 at the closing seam of a
periodic orbit), the M1 corner at p0 of ``ex3_topology.assemble`` is used unchanged, so on an exact suspension the lift
is bitwise identical to the original one. The tolerance is a modeling choice: the segment construction does not converge
to the M1 corner as delta_n -> 0, because its two seam angles depend on the direction of Delta and not on its length
(M6, Example M6:ex:bridge).

Hausdorff error. With beta_n the larger of the two new seam angles, angle(u^-, e) and angle(e, u^+), and theta_n the
old seam angle angle(u^-, u^+), the trace of the segment construction is within d_C-Hausdorff distance

    eps_seg = max_n max{delta_n, 2 C sin(beta_n / 2), 2 C sin(theta_n / 4)}

of the set R_E of M6 (B_E with the arc of directions from u^- to u^+ placed at E(r(g), 0) after each reset). The
first two terms bound the added points (M6, paragraph before Example M6:ex:bridge), the third bounds the points of the
arc of R_E at E(r(g), 0) that the construction does not contain. The bound is per seam and does not tend to zero with
delta_n unless beta_n does. It is reported per lift.

Sample kinds: the two corners are ``CORNER`` (2), the segment samples are ``SEGMENT`` (3). ``install()`` registers
the name of kind 3 in ``exact_suspension_lib.KIND_NAMES`` in memory (no file is changed), replaces
``ex3_topology.assemble`` and wraps ``ex3_topology.tube_analysis`` to report the seam data and the distance to the
core over arc and bridge samples only (the original column counts segment samples as arc or bridge).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ex3_topology as topo  # noqa: E402

esl = topo.esl
ARC, BRIDGE, CORNER = topo.ARC, topo.BRIDGE, topo.CORNER
SEGMENT = 3
SEAM_GAP_TOL = 1e-9
VERSION = "seam_segment 2026-11-19 (M6 segment with corners at both ends)"

_ORIG_ASSEMBLE = topo.assemble
_INSTALLED = {"done": False}


def junction(p0, u_minus, p1, u_plus, delta: float, C: float):
    """Samples that join (p0, u_minus) to (p1, u_plus), excluding both of these samples.

    Returns ``(P, U, kind, record)``. ``P`` and ``U`` have shape (k, d). If |p1 - p0| <= SEAM_GAP_TOL, the result is
    the M1 corner at p0 (interior great-circle directions from u_minus to u_plus), as in ``ex3_topology.assemble``.
    """
    p0 = np.asarray(p0, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    if not C > 0:
        raise ValueError("C must be positive")
    D = p1 - p0
    dn = float(np.linalg.norm(D))
    theta = esl.seam_angle(u_minus, u_plus)
    if dn <= SEAM_GAP_TOL:
        cd = esl.corner_directions(u_minus, u_plus, delta / C)
        P = np.repeat(p0[None, :], len(cd), axis=0)
        rec = {"gap": dn, "mode": "M1 corner (gap below tolerance)", "theta_old": theta, "beta_in": None,
               "beta_out": None, "n_corner_p0": int(len(cd)), "n_corner_p1": 0, "K": 0,
               "eps_seg": 0.0}
        return P, cd, np.full(len(cd), CORNER, dtype=np.int64), rec
    e = D / dn
    e = e / np.linalg.norm(e)
    b_in = esl.seam_angle(u_minus, e)
    b_out = esl.seam_angle(e, u_plus)
    c0 = esl.corner_directions(u_minus, e, delta / C)   # raises if b_in > pi - 1e-6
    c1 = esl.corner_directions(e, u_plus, delta / C)
    K = max(1, int(math.ceil(dn / delta)))
    k = np.arange(K + 1, dtype=np.float64)[:, None] / K
    seg = p0[None, :] + k * D[None, :]
    seg[0] = p0
    seg[-1] = p1
    P = np.vstack([np.repeat(p0[None, :], len(c0), axis=0), seg, np.repeat(p1[None, :], len(c1), axis=0)])
    U = np.vstack([c0, np.repeat(e[None, :], K + 1, axis=0), c1])
    kind = np.concatenate([np.full(len(c0), CORNER), np.full(K + 1, SEGMENT), np.full(len(c1), CORNER)]).astype(np.int64)
    beta = max(b_in, b_out)
    eps = max(dn, 2.0 * C * math.sin(beta / 2.0), 2.0 * C * math.sin(theta / 4.0))
    rec = {"gap": dn, "mode": "segment", "theta_old": theta, "beta_in": b_in, "beta_out": b_out,
           "n_corner_p0": int(len(c0)), "n_corner_p1": int(len(c1)), "K": K, "eps_seg": eps}
    return P, U, kind, rec


def assemble_seam_segment(enc_pieces, m: int, C: float, delta: float):
    """``ex3_topology.assemble`` with the reset seam (bridge end -> next arc) replaced by ``junction``.

    Thinning, the corner at the cylinder entry (arc end -> bridge start, no position gap), the phase and the bounds are
    those of the original. There are no gap edges. ``h_flow`` is the largest consecutive d_C over edges that do not
    start at the last bridge sample of a stride or at a junction sample; ``h_junction`` is the largest over those.
    """
    Ps, Us, kinds, strides, junc = [], [], [], [], []
    max_fine = 0.0
    for _, _, z, u in enc_pieces:
        st = topo.dc_steps(z, u, C)
        if len(st):
            max_fine = max(max_fine, float(st.max()))
    if max_fine >= delta:
        raise ValueError(f"fine step {max_fine:.3g} is not below delta {delta:.3g}; refine DT_FINE or N_BRIDGE_FINE")
    dprime = delta - max_fine
    n_pieces = len(enc_pieces)
    seams = []
    for idx, (kind, j, z, u) in enumerate(enc_pieces):
        cum = np.concatenate([[0.0], np.cumsum(topo.dc_steps(z, u, C))])
        cell = np.floor(cum / dprime).astype(np.int64)
        keep = np.zeros(len(z), dtype=bool)
        keep[0] = keep[-1] = True
        keep[1:] |= cell[1:] != cell[:-1]
        if kind == BRIDGE:
            keep[0] = True
        Ps.append(z[keep]); Us.append(u[keep])
        kinds.append(np.full(keep.sum(), kind)); strides.append(np.full(keep.sum(), j))
        jj = np.zeros(keep.sum(), dtype=bool)
        _, _, z2, u2 = enc_pieces[(idx + 1) % n_pieces]
        if kind == BRIDGE:
            jj[-1] = True  # the edge from the last bridge sample starts the junction
            junc.append(jj)
            P, U, kd, rec = junction(z[-1], u[-1], z2[0], u2[0], delta, C)
            rec["stride"] = int(j)
            seams.append(rec)
            if len(P):
                Ps.append(P); Us.append(U); kinds.append(kd); strides.append(np.full(len(P), j))
                junc.append(np.ones(len(P), dtype=bool))
        else:
            junc.append(jj)
            cd = esl.corner_directions(u[-1], u2[0], delta / C)
            if len(cd):
                Ps.append(np.repeat(z[-1][None, :], len(cd), axis=0)); Us.append(cd)
                kinds.append(np.full(len(cd), CORNER)); strides.append(np.full(len(cd), j))
                junc.append(np.zeros(len(cd), dtype=bool))
    P = np.concatenate(Ps); U = np.concatenate(Us)
    kind = np.concatenate(kinds); stride = np.concatenate(strides); junction_edge = np.concatenate(junc)
    steps = np.append(topo.dc_steps(P, U, C), topo.dc_pair(P[-1], U[-1], P[0], U[0], C))
    cum = np.concatenate([[0.0], np.cumsum(steps[:-1])])
    length = float(steps.sum())
    phase_own = np.zeros(len(P))
    for j in range(m):
        sel = np.where(stride == j)[0]
        a = cum[sel[0]]
        b = cum[sel[-1]] + steps[sel[-1]]
        phase_own[sel] = j + (cum[sel] - a) / (b - a)
    flow = steps[~junction_edge]
    gaps = [s["gap"] for s in seams]
    seg_seams = [s for s in seams if s["mode"] == "segment"]
    info = {
        "n_samples": int(len(P)),
        "n_corner_samples": int((kind == CORNER).sum()),
        "n_segment_samples": int((kind == SEGMENT).sum()),
        "h": float(steps.max()),
        "h_flow": float(flow.max()) if len(flow) else 0.0,
        "h_junction": float(steps[junction_edge].max()) if junction_edge.any() else 0.0,
        "gap_max": 0.0,
        "gap_position_max": 0.0,
        "seam_gap_position_max": float(max(gaps)) if gaps else 0.0,
        "seam_gap_position_min": float(min(gaps)) if gaps else 0.0,
        "seam_beta_max": float(max(max(s["beta_in"], s["beta_out"]) for s in seg_seams)) if seg_seams else None,
        "seam_theta_old_max": float(max(s["theta_old"] for s in seams)) if seams else None,
        "seam_eps_seg": float(max(s["eps_seg"] for s in seams)) if seams else 0.0,
        "seam_n_segment_mode": len(seg_seams),
        "seam_n_m1_mode": len(seams) - len(seg_seams),
        "seams": seams,
        "max_fine_step": max_fine,
        "delta": delta,
        "length": length,
        "construction": VERSION,
    }
    return topo.Lift(P, U, kind, stride, np.zeros(len(P), dtype=bool), m, C, delta, phase_own, length, info)


def _wrap_tube_analysis(fn):
    def tube_analysis_seam(lift, tube, **kw):
        out = fn(lift, tube, **kw)
        sel = (lift.kind == ARC) | (lift.kind == BRIDGE)
        _, d = topo.nearest_dc(lift.P[sel], lift.U[sel], tube.P, tube.U, lift.C)
        out["sup_distance_to_core_arc_and_bridge_only_seam"] = float(d.max())
        out["sup_distance_to_core_segment_only"] = (
            float(topo.nearest_dc(lift.P[lift.kind == SEGMENT], lift.U[lift.kind == SEGMENT], tube.P, tube.U, lift.C)[1].max())
            if (lift.kind == SEGMENT).any() else None)
        for k in ("h_junction", "n_segment_samples", "seam_gap_position_max", "seam_gap_position_min", "seam_beta_max",
                  "seam_theta_old_max", "seam_eps_seg", "seam_n_segment_mode", "seam_n_m1_mode", "construction"):
            out[k] = lift.info.get(k)
        out["seams"] = lift.info.get("seams")
        return out
    tube_analysis_seam.__wrapped__ = fn
    return tube_analysis_seam


def _wrap_rows(fn):
    def topology_rows_seam(topo_res, exact_ref):
        rows = fn(topo_res, exact_ref)
        by_key = {}
        for name, res in topo_res.items():
            for C, cres in res["C"].items():
                for lab, v in cres["per_slope"].items():
                    if "error" not in v:
                        by_key[(name, C, "per_slope", lab)] = v["daughter"]
                if cres.get("shared") and cres["shared"].get("daughter"):
                    for lab, v in cres["shared"]["daughter"].items():
                        by_key[(name, C, "shared", lab)] = v
        for row in rows:
            if "error" in row:
                continue
            rd = by_key[(row["set"], row["C"], row["tube"], row["slope"])]
            for k in ("h_junction", "n_segment_samples", "seam_gap_position_max", "seam_gap_position_min",
                      "seam_beta_max", "seam_theta_old_max", "seam_eps_seg", "seam_n_segment_mode", "seam_n_m1_mode",
                      "sup_distance_to_core_arc_and_bridge_only_seam", "sup_distance_to_core_segment_only", "construction"):
                row[k] = rd.get(k)
            eps = rd.get("seam_eps_seg") or 0.0
            for fld in ("F3", "F43", "F2"):
                t = row.get(f"{fld}_threshold_t")
                row[f"{fld}_offset_radius_above_eps_seg"] = None if t is None else bool(t / 2.0 > eps)
        return rows
    topology_rows_seam.__wrapped__ = fn
    return topology_rows_seam


def install(analyze_module=None) -> None:
    """Replace ``ex3_topology.assemble`` and wrap ``tube_analysis`` (and, if given, ``analyze.topology_rows``)."""
    if _INSTALLED["done"]:
        return
    esl.KIND_NAMES.setdefault(SEGMENT, "segment")
    topo.assemble = assemble_seam_segment
    topo.tube_analysis = _wrap_tube_analysis(topo.tube_analysis)
    if analyze_module is not None:
        analyze_module.topology_rows = _wrap_rows(analyze_module.topology_rows)
    _INSTALLED["done"] = True
