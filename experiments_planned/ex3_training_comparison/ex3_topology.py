"""Exact orbits in psi, encoded relaxed lifts, comparison tubes and cocycle ranks for Ex3 (analysis part iii).

Every rule below is fixed before any daughter is evaluated (see ``Ex3-training-comparison.md``, section Analysis).

Orbits. The period-1 orbits (all five slopes) and the daughters (4.75, 5.00, 5.02 degrees) are read from E4 (``orbits.npz``, absolute angles) and from the psi check (0.07 rad), translated to psi, and integrated again in psi with ``psi_system.vector_field_psi`` (DOP853, rtol 1e-11, atol 1e-13, max_step 0.005, guard ``guard_psi``). The re-integration is checked against E4's stored impact times and pre-impact states, and the orbit closure is checked.

Relaxed samples. Per stride j: the arc ``(x(t), 0)`` on a uniform grid of step ``DT_FINE`` (endpoints included), then the bridge ``(g_j, s)`` with ``s = k / N_BRIDGE_FINE``, k = 0..N (the sample k = 0 has the input of the arc end), then the next arc from ``r(g_j)``. The encoder maps each relaxed sample to ``R^m``; the exact-suspension embedding (``ExactSuspension``) maps ``(x, 0)`` to ``(x, 0)`` and ``(g, s)`` to ``((1 - s) g + s r(g), H sin(pi s))``, H = 1, as in E4.

Directions. Unit finite differences inside each piece (arc or bridge): central in the interior, one-sided at the two ends. They never cross a seam.

Metric. ``d_C((p, u), (q, w)) = max(|p - q|, C |u - w|)``.

Thinning. Inside each piece, keep the samples where ``floor(l / delta')`` changes, with l the cumulative d_C length of the fine piece and ``delta' = delta - max fine step``, and always the two ends; consecutive kept samples are then at most ``delta`` apart (triangle inequality). ``delta = L_1 / SAMPLES_PER_STRIDE`` with ``L_1`` the d_C length of the fine encoded period-1 loop at the slope.

Corner filling (M1). At each seam, directions along the minimizing great-circle arc at the position of the last sample before the seam, with chord at most ``delta / C`` (``exact_suspension_lib.corner_directions``). At the cylinder entry the bridge sample k = 0 has the same position as the arc end. At the reset, a learned encoder leaves a position gap ``|E(g, 1) - E(r(g), 0)|``: the corner samples sit at ``E(g, 1)`` and the next consecutive edge, the gap edge, jumps to ``E(r(g), 0)``. Gap edges are flagged.

Bounds. ``h`` is the largest consecutive d_C of the closed lift (closing pair included), ``h_flow`` the same without gap edges, ``gap`` the largest gap edge. The offset bound is ``h / 2``.

Phase. Each period-1 lift has its phase, the fraction of d_C arclength from the start of the arc (post-impact point). A sample y gets the phase of its d_C-nearest sample of the tube core Gamma.

Tube (comparison space), from Gamma only. ``w`` = smallest d_C between two Gamma samples whose phases differ by at least 1/4 (wrapped). ``R = 3 w / 8`` and ``t_max = w / 4``. For samples within R of Gamma and an edge of length t < t_max, the nearest Gamma points are less than w apart, so their phase difference is below 1/4: the wrapped phase difference is a cocycle on the Rips complex at t (every triangle sums to 0). The tube is ``Y = {y : d_C(y, Gamma) <= R}``. A daughter is ``contained`` if all its samples are in Y.

Ranks without the curve hypothesis (the audit's cloud mode). The graph on the daughter samples with all edges of length at most t (no free consecutive edge). Union-find with integer potentials over the edges in increasing length; ``g(t)`` = gcd of the cocycle sums of the cycles of the graph at t. The image in Z is ``g(t) Z``; the rank over F_p is 1 iff g(t) != 0 and p does not divide g(t). The integer class of the closed daughter loop is the sum of the wrapped phase differences along all consecutive edges (closing edge included), the winding number around Gamma. This equals the class in ``H_1(Y; Z)`` when the nearest-point phase map ``Y -> S^1`` induces an isomorphism on ``H_1``, which is assumed and not verified (the check is that each period-1 loop has class 1).

Lags (E4 convention). The daughter phase of a sample is its stride index plus the fraction of d_C arclength inside the stride. Two samples have lag k if their phase difference is within 1/4 of an integer congruent to k mod m; lags k and m - k form one class. The strand separation of a class is the smallest d_C over its pairs. Lag 0 is excluded.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
PLANNED = HERE.parent
CODE_ROOT = PLANNED.parent
for p in (str(CODE_ROOT), str(HERE), str(PLANNED)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exact_suspension_lib as esl  # noqa: E402
from psi_system import SLOPE_BY_LABEL, guard_psi, reset_psi, theta_to_psi, vector_field_psi  # noqa: E402

E4_OUT = PLANNED / "outputs" / "period_family_common_tube_2026-11-17"
PSI_CHECK_OUT = PLANNED / "outputs" / "ex3_training_comparison_2026-11-18" / "psi_check"

RTOL, ATOL, MAX_STEP = 1e-11, 1e-13, 0.005
DT_FINE = 2e-4
N_BRIDGE_FINE = 2000
SAMPLES_PER_STRIDE = 3000
BRIDGE_HEIGHT = 1.0
TUBE_R_FRACTION = 3.0 / 8.0
TUBE_T_FRACTION = 1.0 / 4.0
PHASE_GAP = 0.25
ODD_PRIMES = (3, 43)

ARC, BRIDGE, CORNER = esl.ARC, esl.BRIDGE, esl.CORNER


# ----------------------------------------------------------------------
# Orbits
# ----------------------------------------------------------------------


@dataclass
class PsiOrbit:
    label: str          # slope label
    phi: float
    m: int
    kind: str           # "period1" or "daughter"
    arcs: list = field(default_factory=list)   # dicts: x_plus, x_minus, tau, sol
    checks: dict = field(default_factory=dict)


def _guard_event(t, y):
    return guard_psi(y)


_guard_event.terminal = True
_guard_event.direction = -1


def integrate_arc(x_plus: np.ndarray, phi: float):
    sol = solve_ivp(lambda t, y: vector_field_psi(y, phi), [0.0, 5.0], np.asarray(x_plus, dtype=np.float64),
                    method="DOP853", events=_guard_event, dense_output=True, rtol=RTOL, atol=ATOL,
                    max_step=MAX_STEP)
    if sol.status != 1:
        raise RuntimeError("no impact within 5 s")
    tau = float(sol.t_events[0][0])
    return tau, np.array(sol.y_events[0][0]), sol.sol


def build_orbit(label: str, kind: str, x_plus_psi: np.ndarray, m: int, stored_tau=None, stored_x_minus_psi=None) -> PsiOrbit:
    phi = SLOPE_BY_LABEL[label].phi
    orb = PsiOrbit(label, phi, m, kind)
    x = np.asarray(x_plus_psi, dtype=np.float64)
    tau_err, xm_err = 0.0, 0.0
    for j in range(m):
        tau, x_minus, sol = integrate_arc(x, phi)
        orb.arcs.append({"x_plus": x.copy(), "x_minus": x_minus, "tau": tau, "sol": sol})
        if stored_tau is not None:
            tau_err = max(tau_err, abs(tau - float(stored_tau[j])))
            xm_err = max(xm_err, float(np.abs(x_minus - stored_x_minus_psi[j]).max()))
        x = reset_psi(x_minus)
    orb.checks = {"closure_error": float(np.abs(x - orb.arcs[0]["x_plus"]).max()),
                  "max_guard_residual": float(max(abs(a["x_minus"][0] + a["x_minus"][1]) for a in orb.arcs)),
                  "stored_tau_max_error": tau_err if stored_tau is not None else None,
                  "stored_x_minus_max_error": xm_err if stored_tau is not None else None,
                  "period": float(sum(a["tau"] for a in orb.arcs))}
    return orb


def load_orbits() -> dict:
    """All exact orbits used by the analysis, keyed ``(label, kind)``."""
    z = np.load(E4_OUT / "orbits" / "orbits.npz")
    regimes = {"phi_1": "period2", "phi_2": "period4", "phi_3": "period8", "phi_4_cloud": "chaos"}
    out = {}
    for label, reg in regimes.items():
        phi = SLOPE_BY_LABEL[label].phi
        for kind, key in (("period1", "period1"), ("daughter", "daughter")):
            name = f"{reg}_{key}"
            if f"{name}_x_plus" not in z.files:
                continue
            xp = theta_to_psi(z[f"{name}_x_plus"], phi)
            xm = theta_to_psi(z[f"{name}_x_minus"], phi)
            tau = z[f"{name}_tau"]
            out[(label, kind)] = build_orbit(label, kind, xp[0], len(tau), tau, xm)
    p07 = json.loads((PSI_CHECK_OUT / "period1_0p07rad.json").read_text())
    orb = build_orbit("phi007", "period1", np.array(p07["x_plus_psi"]), 1)
    orb.checks["stored_period_error"] = abs(orb.checks["period"] - p07["period"])
    out[("phi007", "period1")] = orb
    return out


# ----------------------------------------------------------------------
# Embeddings of relaxed samples
# ----------------------------------------------------------------------


class ExactSuspension:
    """Exact-suspension embedding in psi (E4 bridge, H = 1)."""

    name = "exact_H1"

    def __init__(self, height: float = BRIDGE_HEIGHT):
        self.height = height

    def encode(self, x_aug: np.ndarray, phi: float) -> np.ndarray:
        x = np.asarray(x_aug, dtype=np.float64)
        out = np.zeros((len(x), 5))
        s = x[:, 4]
        base = s <= 0.0
        out[base, :4] = x[base, :4]
        cyl = ~base
        if np.any(cyl):
            g = x[cyl, :4]
            rg = np.array([reset_psi(r) for r in g])
            sc = s[cyl][:, None]
            out[cyl, :4] = (1.0 - sc) * g + sc * rg
            out[cyl, 4] = self.height * np.sin(np.pi * s[cyl])
            out[cyl & (s >= 1.0), 4] = 0.0
        return out


def relaxed_samples(orb: PsiOrbit, dt: float = DT_FINE, n_bridge: int = N_BRIDGE_FINE):
    """Fine relaxed inputs of a closed orbit: list of pieces ``{kind, stride, param, inputs, make}``.

    ``param`` is the arc time or the bridge coordinate s; ``make(param)`` returns the relaxed inputs, so that a piece can be refined.
    """
    pieces = []
    for j, arc in enumerate(orb.arcs):
        n = max(2, int(math.ceil(arc["tau"] / dt)) + 1)

        def make_arc(t, arc=arc):
            xs = arc["sol"](t).T
            xs = np.array(xs, dtype=np.float64)
            xs[t == 0.0] = arc["x_plus"]
            xs[t == arc["tau"]] = arc["x_minus"]
            return np.column_stack([xs, np.zeros(len(t))])

        t = np.linspace(0.0, arc["tau"], n)
        pieces.append({"kind": ARC, "stride": j, "param": t, "make": make_arc})

        def make_bridge(sv, g=arc["x_minus"]):
            return np.column_stack([np.repeat(g[None, :], len(sv), axis=0), sv])

        sv = np.arange(0, n_bridge + 1) / n_bridge
        pieces.append({"kind": BRIDGE, "stride": j, "param": sv, "make": make_bridge})
    for pc in pieces:
        pc["inputs"] = pc["make"](pc["param"])
    return pieces


def _unit_fd(z: np.ndarray) -> np.ndarray:
    d = np.empty_like(z)
    if len(z) == 1:
        raise ValueError("piece with one sample")
    d[1:-1] = z[2:] - z[:-2]
    d[0] = z[1] - z[0]
    d[-1] = z[-1] - z[-2]
    nrm = np.linalg.norm(d, axis=1)
    if np.any(nrm <= 1e-14):
        raise ValueError("zero finite difference inside a piece")
    return d / nrm[:, None]


def dc_steps(P: np.ndarray, U: np.ndarray, C: float) -> np.ndarray:
    dp = np.linalg.norm(np.diff(P, axis=0), axis=1)
    if C == 0.0:
        return dp
    return np.maximum(dp, C * np.linalg.norm(np.diff(U, axis=0), axis=1))


def dc_pair(p, u, q, w, C):
    d = np.linalg.norm(p - q, axis=-1)
    if C == 0.0:
        return d
    return np.maximum(d, C * np.linalg.norm(u - w, axis=-1))


@dataclass
class Lift:
    P: np.ndarray
    U: np.ndarray
    kind: np.ndarray
    stride: np.ndarray
    gap_edge: np.ndarray       # gap_edge[i] True if the consecutive edge i -> i+1 (cyclic) is a reset gap edge
    m: int
    C: float
    delta: float
    phase_own: np.ndarray      # stride + fraction of d_C length inside the stride
    length: float              # d_C length of the closed loop
    info: dict


def encode_pieces(encoder, orb: PsiOrbit, pieces, C: float | None = None, target: float | None = None,
                  max_rounds: int = 8):
    """Encode each piece; with ``target``, insert parameter values until every fine d_C step is at most ``target``."""
    out = []
    for pc in pieces:
        param = pc["param"]
        x = pc["inputs"]
        z = encoder.encode(x, orb.phi)
        for _ in range(max_rounds if target is not None else 0):
            st = dc_steps(z, _unit_fd(z), C)
            bad = np.where(st > target)[0]
            if not len(bad):
                break
            new = []
            for i in bad:
                k = int(math.ceil(st[i] / target))
                new.append(param[i] + (param[i + 1] - param[i]) * np.arange(1, k + 1) / (k + 1))
            param = np.unique(np.concatenate([param] + new))
            x = pc["make"](param)
            z = encoder.encode(x, orb.phi)
        out.append((pc["kind"], pc["stride"], z, _unit_fd(z)))
    return out


def fine_length(enc_pieces, C: float) -> float:
    """d_C length of the fine closed lift without corner filling, plus the seam chords; used for delta."""
    total = 0.0
    for idx, (_, _, z, u) in enumerate(enc_pieces):
        total += float(dc_steps(z, u, C).sum())
        _, _, z2, u2 = enc_pieces[(idx + 1) % len(enc_pieces)]
        total += float(dc_pair(z[-1], u[-1], z2[0], u2[0], C))
    return total


def assemble(enc_pieces, m: int, C: float, delta: float) -> Lift:
    """Thin each piece, corner-fill each seam, and return the closed lift."""
    Ps, Us, kinds, strides, gap = [], [], [], [], []
    max_fine = 0.0
    for _, _, z, u in enc_pieces:
        st = dc_steps(z, u, C)
        if len(st):
            max_fine = max(max_fine, float(st.max()))
    if max_fine >= delta:
        raise ValueError(f"fine step {max_fine:.3g} is not below delta {delta:.3g}; refine DT_FINE or N_BRIDGE_FINE")
    dprime = delta - max_fine
    n_pieces = len(enc_pieces)
    for idx, (kind, j, z, u) in enumerate(enc_pieces):
        cum = np.concatenate([[0.0], np.cumsum(dc_steps(z, u, C))])
        cell = np.floor(cum / dprime).astype(np.int64)
        keep = np.zeros(len(z), dtype=bool)
        keep[0] = keep[-1] = True
        keep[1:] |= cell[1:] != cell[:-1]
        if kind == BRIDGE:
            keep[0] = True  # bridge sample k = 0 (input of the arc end), carries the bridge direction
        Ps.append(z[keep]); Us.append(u[keep])
        kinds.append(np.full(keep.sum(), kind)); strides.append(np.full(keep.sum(), j))
        g = np.zeros(keep.sum(), dtype=bool)
        gap.append(g)
        # Corner fill to the next piece.
        _, _, z2, u2 = enc_pieces[(idx + 1) % n_pieces]
        if C > 0:
            cd = esl.corner_directions(u[-1], u2[0], delta / C)
        else:
            cd = np.zeros((0, u.shape[1]))
        if len(cd):
            Ps.append(np.repeat(z[-1][None, :], len(cd), axis=0)); Us.append(cd)
            kinds.append(np.full(len(cd), CORNER)); strides.append(np.full(len(cd), j))
            gap.append(np.zeros(len(cd), dtype=bool))
        if kind == BRIDGE:
            gap[-1][-1] = True  # the edge from the last sample before the next arc is the reset edge
    P = np.concatenate(Ps); U = np.concatenate(Us)
    kind = np.concatenate(kinds); stride = np.concatenate(strides); gap_edge = np.concatenate(gap)
    steps = np.append(dc_steps(P, U, C), dc_pair(P[-1], U[-1], P[0], U[0], C))
    cum = np.concatenate([[0.0], np.cumsum(steps[:-1])])
    length = float(steps.sum())
    phase_own = np.zeros(len(P))
    for j in range(m):
        sel = np.where(stride == j)[0]
        a = cum[sel[0]]
        b = cum[sel[-1]] + steps[sel[-1]]
        phase_own[sel] = j + (cum[sel] - a) / (b - a)
    flow = steps[~gap_edge]
    info = {
        "n_samples": int(len(P)),
        "n_corner_samples": int((kind == CORNER).sum()),
        "h": float(steps.max()),
        "h_flow": float(flow.max()) if len(flow) else 0.0,
        "gap_max": float(steps[gap_edge].max()) if gap_edge.any() else 0.0,
        "gap_position_max": float(max(np.linalg.norm(P[(i + 1) % len(P)] - P[i]) for i in np.where(gap_edge)[0])) if gap_edge.any() else 0.0,
        "max_fine_step": max_fine,
        "delta": delta,
        "length": length,
    }
    return Lift(P, U, kind, stride, gap_edge, m, C, delta, phase_own, length, info)


def build_lift(encoder, orb: PsiOrbit, C: float, delta: float | None = None, pieces=None,
               samples_per_stride: int = SAMPLES_PER_STRIDE) -> Lift:
    """Closed lift of an orbit. Without ``delta``: delta = L_1 / (m samples_per_stride) from the fine lift."""
    pieces = relaxed_samples(orb) if pieces is None else pieces
    if delta is None:
        delta = fine_length(encode_pieces(encoder, orb, pieces), C) / (orb.m * samples_per_stride)
    enc = encode_pieces(encoder, orb, pieces, C=C, target=delta / 4.0)
    return assemble(enc, orb.m, C, delta)


# ----------------------------------------------------------------------
# Distances, tube, phase
# ----------------------------------------------------------------------


def _combined(P, U, C):
    return np.hstack([P, C * U]) if C > 0 else P


def nearest_dc(P_query, U_query, P_ref, U_ref, C):
    """Exact d_C-nearest reference sample for each query sample, via a Euclidean KD-tree on (p, C u).

    ``d_C <= |(p, Cu) - (q, Cw)| <= sqrt(2) d_C``, so the d_C-nearest point lies within sqrt(2) times the Euclidean-nearest distance.
    """
    A = _combined(P_ref, U_ref, C)
    Q = _combined(P_query, U_query, C)
    tree = cKDTree(A)
    e1, _ = tree.query(Q, k=1)
    idx = np.empty(len(Q), dtype=np.int64)
    dist = np.empty(len(Q))
    for i in range(len(Q)):
        cand = tree.query_ball_point(Q[i], r=math.sqrt(2.0) * e1[i] * (1 + 1e-12) + 1e-15)
        cand = np.asarray(cand, dtype=np.int64)
        d = dc_pair(P_query[i][None, :], U_query[i][None, :], P_ref[cand], U_ref[cand], C)
        k = int(np.argmin(d))
        idx[i] = cand[k]
        dist[i] = d[k]
    return idx, dist


def wrap(x):
    return x - np.round(x)


def _sq_dists(A, B):
    """Squared Euclidean distances between the rows of A and B (Gram form, clipped at 0)."""
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2.0 * A @ B.T, 0.0)


def min_far_distance(P, U, phase, C, far=PHASE_GAP, budget_bytes=1.2e8):
    """Smallest d_C over the pairs whose wrapped phase difference is at least ``far``."""
    n = len(P)
    chunk = max(1, int(budget_bytes // (8 * n * 3)))
    w = np.inf
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        d = np.sqrt(_sq_dists(P[a:b], P))
        if C > 0:
            d = np.maximum(d, C * np.sqrt(_sq_dists(U[a:b], U)))
        mask = np.abs(wrap(phase[None, :] - phase[a:b, None])) >= far
        if mask.any():
            w = min(w, float(d[mask].min()))
    return w


@dataclass
class Tube:
    name: str
    P: np.ndarray
    U: np.ndarray
    phase: np.ndarray
    source: np.ndarray
    C: float
    w: float
    R: float
    t_max: float
    info: dict


def build_tube(name: str, lifts: dict, C: float) -> Tube:
    """Tube around the period-1 lifts ``{label: Lift}`` (one lift: per-slope tube; several: shared tube)."""
    P = np.concatenate([l.P for l in lifts.values()])
    U = np.concatenate([l.U for l in lifts.values()])
    phase = np.concatenate([l.phase_own % 1.0 for l in lifts.values()])
    source = np.concatenate([np.full(len(l.P), i) for i, l in enumerate(lifts.values())])
    w = min_far_distance(P, U, phase, C)
    R = TUBE_R_FRACTION * w
    t_max = TUBE_T_FRACTION * w * (1.0 - 1e-9)
    info = {"n_samples": int(len(P)), "w": w, "R": R, "t_max": t_max, "slopes": list(lifts.keys()),
            "delta": {k: l.delta for k, l in lifts.items()}, "h": {k: l.info["h"] for k, l in lifts.items()}}
    return Tube(name, P, U, phase, source, C, w, R, t_max, info)


# ----------------------------------------------------------------------
# Ranks in the tube
# ----------------------------------------------------------------------


def lag_class(phi_a, phi_b, m):
    """Lag class min(k, m - k) of each pair, or -1 when the phase difference is not within 1/4 of an integer, 0 for lag 0."""
    d = phi_b - phi_a
    k = np.round(d)
    ok = np.abs(d - k) <= 0.25
    k = np.mod(k.astype(np.int64), m)
    cls = np.minimum(k, m - k)
    cls[~ok] = -1
    return cls


def tube_analysis(lift: Lift, tube: Tube, *, r0_factor: float = 4.0, max_edges: int = 10_000_000) -> dict:
    """Containment, integer class, gcd sequence, F_p thresholds and strand separations of one closed lift in a tube."""
    if abs(lift.C - tube.C) > 0:
        raise ValueError("lift and tube use different C")
    C = lift.C
    near_idx, near_d = nearest_dc(lift.P, lift.U, tube.P, tube.U, C)
    phase = tube.phase[near_idx]
    contained = near_d <= tube.R
    n = len(lift.P)
    # Integer class of the closed loop.
    nxt = np.roll(np.arange(n), -1)
    theta_consec = wrap(phase[nxt] - phase)
    winding = float(theta_consec.sum())
    consec_d = np.append(dc_steps(lift.P, lift.U, C), dc_pair(lift.P[-1], lift.U[-1], lift.P[0], lift.U[0], C))
    out = {
        "n_samples": n,
        "h": lift.info["h"], "h_flow": lift.info["h_flow"], "gap_max": lift.info["gap_max"],
        "offset_bound": lift.info["h"] / 2.0,
        "delta": lift.delta,
        "tube": tube.name, "tube_w": tube.w, "tube_R": tube.R, "tube_t_max": tube.t_max,
        "sup_distance_to_core": float(near_d.max()),
        "sup_attained_at_kind": esl.KIND_NAMES[int(lift.kind[int(np.argmax(near_d))])],
        "sup_distance_to_core_arc_and_bridge_only": float(near_d[lift.kind != CORNER].max()),
        "fraction_contained": float(contained.mean()),
        "contained": bool(contained.all()),
        "winding": winding,
        "integer_class": int(round(winding)),
        "winding_rounding_error": abs(winding - round(winding)),
        "max_abs_theta_consecutive": float(np.abs(theta_consec).max()),
        "consecutive_edges_above_t_max": int((consec_d > tube.t_max).sum()),
    }
    # Graph on the lift samples, edges of length <= r, growing r until g = 1 or t_max.
    tree = cKDTree(lift.P)
    parent = np.arange(n)
    pot = np.zeros(n, dtype=np.int64)

    def find(x):
        path = []
        while parent[x] != x:
            path.append(x)
            x = parent[x]
        acc = 0
        for y in reversed(path):
            acc += pot[y]
            pot[y] = acc
            parent[y] = x
        return x

    g = 0
    events = []          # (t, g) whenever g changes
    first_cycle_t = None
    max_abs_theta = 0.0
    sep = {}
    r_prev = -1.0
    r = min(tube.t_max, r0_factor * lift.delta)
    n_edges = 0
    stopped = "t_max"
    while True:
        n_pairs_r = (int(tree.count_neighbors(tree, r)) - n) // 2  # Euclidean pairs within r, before the d_C filter
        if n_pairs_r > max_edges:
            stopped = "edge budget"
            break
        pairs = tree.query_pairs(r=r, output_type="ndarray")
        if len(pairs):
            d = dc_pair(lift.P[pairs[:, 0]], lift.U[pairs[:, 0]], lift.P[pairs[:, 1]], lift.U[pairs[:, 1]], C)
            sel = (d <= r) & (d > r_prev)
            pairs = pairs[sel]; d = d[sel]
        else:
            d = np.zeros(0)
        order = np.argsort(d, kind="stable")
        pairs = pairs[order]; d = d[order]
        n_edges += len(d)
        if n_edges > max_edges:
            stopped = "edge budget"
            break
        if len(d):
            I, J = pairs[:, 0], pairs[:, 1]
            th = wrap(phase[J] - phase[I])
            nab = np.round(th - (phase[J] - phase[I])).astype(np.int64)
            max_abs_theta = max(max_abs_theta, float(np.abs(th).max()))
            cls = lag_class(lift.phase_own[I], lift.phase_own[J], lift.m)
            for c in np.unique(cls[cls > 0]):
                v = float(d[cls == c].min())
                sep[int(c)] = min(sep.get(int(c), np.inf), v)
            for e in range(len(d)):
                a, b = int(I[e]), int(J[e])
                ra, rb = find(a), find(b)
                pa = 0 if ra == a else int(pot[a])
                pb = 0 if rb == b else int(pot[b])
                if ra != rb:
                    parent[rb] = ra
                    pot[rb] = pa + int(nab[e]) - pb
                else:
                    s = pa + int(nab[e]) - pb
                    if s != 0:
                        if first_cycle_t is None:
                            first_cycle_t = float(d[e])
                        g_new = int(math.gcd(g, abs(s)))
                        if g_new != g:
                            g = g_new
                            events.append((float(d[e]), g))
                        if g == 1:
                            break
        r_scanned = r
        if g == 1:
            stopped = "g = 1"
            break
        if r >= tube.t_max:
            break
        r_prev = r
        r = min(tube.t_max, 2.0 * r)
    if stopped == "edge budget":
        r_scanned = max(r_prev, 0.0)
    out["gcd_events"] = [{"t": t, "offset_radius": t / 2.0, "g": gg, "above_bound": t >= lift.info["h"]} for t, gg in events]
    out["radius_scanned"] = r_scanned
    out["stopped"] = stopped
    out["n_edges_processed"] = n_edges
    out["max_abs_theta_edges"] = max_abs_theta
    out["cocycle_condition_holds"] = bool(max_abs_theta < 1.0 / 3.0)
    out["first_cycle_t"] = first_cycle_t

    def threshold(pred):
        for t, gg in events:
            if gg != 0 and pred(gg):
                return t
        return None

    out["F2_threshold"] = threshold(lambda gg: gg % 2 == 1)
    for p in ODD_PRIMES:
        out[f"F{p}_threshold"] = threshold(lambda gg, p=p: gg % p != 0)
    out["strand_separation_by_lag_class"] = {str(k): v for k, v in sorted(sep.items())}
    out["strand_separation_lower_bound_unseen"] = r_scanned
    odd = [v for k, v in sep.items() if k % 2 == 1]
    out["min_odd_lag_separation"] = min(odd) if odd else None
    return out


def categorize(t, h):
    if t is None:
        return None
    return "(a)" if t >= h else "(b-cloud)"
