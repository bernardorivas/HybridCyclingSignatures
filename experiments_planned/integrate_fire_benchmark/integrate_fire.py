"""Integrate-and-fire oscillator in the exact circular representation of its suspension.

System: X = [0, 1], flow x' = 1, guard G = {1}, reset r(1) = 0, cylinder length 1. The suspension is a circle of circumference 2 traversed at unit speed. The fixed representation is z(t) = RHO (cos(pi t), sin(pi t)) with RHO = 1 / pi and t in [0, 2): the flow interval is t = x in [0, 1] and the cylinder is t = 1 + s with s in [0, 1]. The unit direction is u(t) = (-sin(pi t), cos(pi t)). The ideal trace A = {(z(t), u(t))} lives in Z_C = R^2 x R^2 with d_C((x, u), (y, v)) = max(|x - y|, C |u - v|).

All clouds are arrays of shape (n, 4) with columns (x1, x2, u1, u2).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

RHO = 1.0 / math.pi
PERIOD = 2.0
SPEED = 1.0  # |z'(t)|, so V = v_min = 1
ACCELERATION = math.pi  # |z''(t)| = RHO pi^2


# ----------------------------------------------------------------------------
# Exact representation
# ----------------------------------------------------------------------------

def position(t):
    t = np.asarray(t, dtype=float)
    return RHO * np.stack([np.cos(np.pi * t), np.sin(np.pi * t)], axis=-1)


def direction(t):
    t = np.asarray(t, dtype=float)
    return np.stack([-np.sin(np.pi * t), np.cos(np.pi * t)], axis=-1)


def ideal_trace(n):
    """n equally spaced points of A."""
    t = PERIOD * np.arange(n) / n
    return np.hstack([position(t), direction(t)])


def ideal_trace_discretization_error(n, C):
    """Exact d_C Hausdorff distance between A and its n equally spaced points."""
    return 2.0 * max(RHO, C) * math.sin(math.pi / (2.0 * n))


def pairwise_d_C(P, Q, C):
    dx = np.hypot(P[:, None, 0] - Q[None, :, 0], P[:, None, 1] - Q[None, :, 1])
    du = np.hypot(P[:, None, 2] - Q[None, :, 2], P[:, None, 3] - Q[None, :, 3])
    return np.maximum(dx, C * du)


# ----------------------------------------------------------------------------
# Directions
# ----------------------------------------------------------------------------

def finite_difference_directions(Z, arc_lengths=None):
    """Forward differences along the stored sequence, backward difference at the last sample.

    With arc_lengths (sample counts of consecutive arcs), differences are taken within each arc only, with a backward difference at the last sample of each arc.
    """
    Z = np.asarray(Z, dtype=float)
    n = len(Z)
    D = np.empty_like(Z)
    D[:-1] = Z[1:] - Z[:-1]
    D[-1] = D[-2]
    if arc_lengths is not None:
        ends = np.cumsum(arc_lengths) - 1
        for e in ends:
            D[e] = D[e - 1]
    norms = np.linalg.norm(D, axis=1)
    for i in np.flatnonzero(norms < 1e-14):
        j = i - 1
        while j >= 0 and norms[j] < 1e-14:
            j -= 1
        D[i] = D[j] if j >= 0 else D[np.flatnonzero(norms >= 1e-14)[0]]
    return D / np.linalg.norm(D, axis=1, keepdims=True)


# ----------------------------------------------------------------------------
# Arms 1 to 4
# ----------------------------------------------------------------------------

def raw_samples(N, n_periods, across_reset):
    """Arm 1. Hybrid trajectory sampled at h = 2 / N with no cylinder: x = 0, h, ..., 1 - h on each arc."""
    n_flow = N // 2
    x = np.arange(n_flow) * PERIOD / N
    Z = np.tile(position(x), (n_periods, 1))
    if across_reset:
        U = finite_difference_directions(Z)
    else:
        U = finite_difference_directions(Z, arc_lengths=[n_flow] * n_periods)
    return np.hstack([Z, U]), n_flow


def suspended_samples(N, n_periods, exact_directions=True):
    """Arm 2 (exact directions) and arm 6 (finite differences). Suspended trajectory at mesh h = 2 / N."""
    t = np.arange(N * n_periods) * PERIOD / N
    Z = position(t)
    U = direction(t) if exact_directions else finite_difference_directions(Z)
    return np.hstack([Z, U]), N


def event_localized_samples(h, eta, m, bridge, n_periods):
    """Arm 3. Flow samples x = 0, h, ..., up to the last pre-jump sample 1 - eta, then m + 1 bridge samples.

    bridge = "retraction": the anchor is R(1 - eta) = 1, the bridge is the exact cylinder.
    bridge = "rotation": no retraction, collar extension E(x, s) = RHO e(pi (x + s)), anchored at x = 1 - eta.
    bridge = "translation": no retraction, collar extension E(x, s) = Ebar(1, s) + Ebar(x) - Ebar(1), anchored at x = 1 - eta.
    Directions are the exact tangents of each piece.
    """
    k_max = int(math.floor((1.0 - eta) / h + 1e-9))
    x = h * np.arange(k_max + 1)
    if (1.0 - eta) - x[-1] > 1e-9:
        x = np.append(x, 1.0 - eta)
    s = np.arange(m + 1) / m
    if bridge == "retraction":
        Zb, Ub = position(1.0 + s), direction(1.0 + s)
    elif bridge == "rotation":
        Zb, Ub = position(1.0 - eta + s), direction(1.0 - eta + s)
    elif bridge == "translation":
        Zb = position(1.0 + s) + position(1.0 - eta) - position(1.0)
        Ub = direction(1.0 + s)
    else:
        raise ValueError(bridge)
    one_period = np.vstack([np.hstack([position(x), direction(x)]), np.hstack([Zb, Ub])])
    return np.tile(one_period, (n_periods, 1)), len(one_period)


def noisy_samples(N, n_periods, sigma, seed):
    """Arm 4. Positions of arm 2 plus noise uniform in the disk of radius sigma, finite-difference directions."""
    rng = np.random.default_rng(seed)
    t = np.arange(N * n_periods) * PERIOD / N
    radius = sigma * np.sqrt(rng.uniform(size=len(t)))
    angle = rng.uniform(0.0, 2.0 * np.pi, size=len(t))
    Z = position(t) + radius[:, None] * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    return np.hstack([Z, finite_difference_directions(Z)]), N


# ----------------------------------------------------------------------------
# Hausdorff distances in (Z_C, d_C)
# ----------------------------------------------------------------------------

def distance_to_ideal_trace(P, C):
    """Exact d_C distance from each point of P to A.

    The function theta -> max(g1, g2), with g1 = |x - RHO e(theta)| and g2 = C |u - J e(theta)|, attains its minimum at the minimizer of g1, at the minimizer of g2, or where g1 = g2. The last condition is a cos(theta) + b sin(theta) = g and has at most two solutions.
    """
    P = np.asarray(P, dtype=float)
    x, u = P[:, :2], P[:, 2:]
    rx, ru = np.linalg.norm(x, axis=1), np.linalg.norm(u, axis=1)
    tx = np.arctan2(x[:, 1], x[:, 0])
    tu = np.arctan2(u[:, 1], u[:, 0]) - 0.5 * np.pi

    def f(theta):
        g1 = np.sqrt(np.maximum(rx**2 + RHO**2 - 2.0 * RHO * rx * np.cos(theta - tx), 0.0))
        g2 = C * np.sqrt(np.maximum(ru**2 + 1.0 - 2.0 * ru * np.cos(theta - tu), 0.0))
        return np.maximum(g1, g2)

    a = -2.0 * RHO * rx * np.cos(tx) + 2.0 * C**2 * ru * np.cos(tu)
    b = -2.0 * RHO * rx * np.sin(tx) + 2.0 * C**2 * ru * np.sin(tu)
    g = C**2 * (ru**2 + 1.0) - rx**2 - RHO**2
    amp = np.hypot(a, b)
    valid = amp > np.abs(g)
    base = np.arctan2(b, a)
    delta = np.arccos(np.clip(np.divide(g, amp, out=np.zeros_like(g), where=amp > 0), -1.0, 1.0))
    candidates = [f(tx), f(tu)]
    for sign in (1.0, -1.0):
        candidates.append(np.where(valid, f(base + sign * delta), np.inf))
    return np.min(np.stack(candidates), axis=0)


def directed_distance(Q, P, C, k=16):
    """For each point of Q, the d_C distance to the finite set P (exact, k-d tree with a ball-query fallback).

    With w = (x, C u), d_C <= |w - w'|_2 <= sqrt(2) d_C. A candidate among the k Euclidean nearest neighbors is the d_C nearest point whenever the k-th Euclidean distance is at least sqrt(2) times the best candidate d_C.
    """
    scale = np.array([1.0, 1.0, C, C])
    k = min(k, len(P))
    tree = cKDTree(P * scale)
    dist_e, idx = tree.query(Q * scale, k=k)
    if k == 1:
        dist_e, idx = dist_e[:, None], idx[:, None]
    cand = P[idx]
    dx = np.hypot(cand[..., 0] - Q[:, None, 0], cand[..., 1] - Q[:, None, 1])
    du = np.hypot(cand[..., 2] - Q[:, None, 2], cand[..., 3] - Q[:, None, 3])
    best = np.maximum(dx, C * du).min(axis=1)
    if k < len(P):
        # The d_C nearest point lies in the Euclidean ball of radius sqrt(2) * best around the query.
        unsure = np.flatnonzero(dist_e[:, -1] < math.sqrt(2.0) * best)
        if len(unsure):
            balls = tree.query_ball_point(Q[unsure] * scale, r=math.sqrt(2.0) * best[unsure] * (1.0 + 1e-12))
            for row, members in zip(unsure, balls):
                cand = P[members]
                dx = np.hypot(cand[:, 0] - Q[row, 0], cand[:, 1] - Q[row, 1])
                du = np.hypot(cand[:, 2] - Q[row, 2], cand[:, 3] - Q[row, 3])
                best[row] = np.maximum(dx, C * du).min()
    return best


def hausdorff_to_ideal_trace(P, C, n_dense=2**17):
    """d_C Hausdorff distance between A and the finite cloud P, with the discretization bound.

    The distance from P to A is exact. The distance from A to P is the maximum over n_dense points of A, which underestimates the supremum by at most delta = ideal_trace_discretization_error(n_dense, C).
    """
    dense = ideal_trace(n_dense)
    from_trace = directed_distance(dense, P, C)
    to_trace = distance_to_ideal_trace(P, C)
    delta = ideal_trace_discretization_error(n_dense, C)
    d_ap, d_pa = float(from_trace.max()), float(to_trace.max())
    return {
        "eps": max(d_ap, d_pa),
        "eps_upper": max(d_ap + delta, d_pa),
        "d_trace_to_cloud": d_ap,
        "d_cloud_to_trace": d_pa,
        "discretization_error": delta,
        "t_worst_trace_point": float(PERIOD * np.argmax(from_trace) / n_dense),
    }


def hausdorff_finite(Q, P, C):
    """d_C Hausdorff distance between two finite sets."""
    d_qp = float(directed_distance(Q, P, C).max())
    d_pq = float(directed_distance(P, Q, C).max())
    return max(d_qp, d_pq), d_qp, d_pq


# ----------------------------------------------------------------------------
# Cubical comparison space of the package (sphere-bundle cover) and its admissible radius
# ----------------------------------------------------------------------------

def quantize(P, boxsize, sb_radius):
    """Box index of each point, as in sb_cubical_vr_comparison_space_via_cover of CyclingSignatures.jl."""
    P = np.asarray(P, dtype=float)
    pos = np.rint(P[:, :2] / boxsize).astype(int)
    u = P[:, 2:]
    dirs = np.rint(sb_radius * u / np.abs(u).max(axis=1, keepdims=True)).astype(int)
    return np.hstack([pos, dirs])


def direction_cells(sb_radius):
    """Angular intervals [lo, hi] (radians, lo < hi, possibly beyond 2 pi) of the direction cells and their integer labels."""
    t = (np.arange(-sb_radius, sb_radius) + 0.5) / sb_radius
    bounds = np.sort(np.mod(np.concatenate([f * 0.5 * np.pi + np.arctan(t) for f in range(4)]), 2.0 * np.pi))
    lo = bounds
    hi = np.append(bounds[1:], bounds[0] + 2.0 * np.pi)
    mid = 0.5 * (lo + hi)
    um = np.stack([np.cos(mid), np.sin(mid)], axis=1)
    labels = np.rint(sb_radius * um / np.abs(um).max(axis=1, keepdims=True)).astype(int)
    assert len({tuple(l) for l in labels}) == len(labels)
    return lo, hi, labels


def distance_to_complement(P, boxes, boxsize, sb_radius, C, chunk=4000):
    """d_C distance from each unit-direction point of P to the complement of Y.

    Y is the set of (x, u) with u != 0 whose box index (position box of side boxsize, direction cell of u / |u|_inf) is in boxes. The distance from a unit vector u to the cone over a direction cell at angular distance alpha is sin(alpha) for alpha <= pi / 2 and 1 otherwise, and the distance to u = 0 is 1.
    """
    P = np.asarray(P, dtype=float)
    lo, hi, labels = direction_cells(sb_radius)
    occupied = {}
    for row in np.asarray(boxes, dtype=int):
        occupied.setdefault((row[2], row[3]), set()).add((row[0], row[1]))
    i_min = min(int(boxes[:, 0].min()), int(np.floor(P[:, 0].min() / boxsize))) - 3
    i_max = max(int(boxes[:, 0].max()), int(np.ceil(P[:, 0].max() / boxsize))) + 3
    j_min = min(int(boxes[:, 1].min()), int(np.floor(P[:, 1].min() / boxsize))) - 3
    j_max = max(int(boxes[:, 1].max()), int(np.ceil(P[:, 1].max() / boxsize))) + 3
    window = [(i, j) for i in range(i_min, i_max + 1) for j in range(j_min, j_max + 1)]
    # distance to the region outside the window, where every box is unoccupied
    x = P[:, :2]
    outside = np.minimum.reduce([
        x[:, 0] - boxsize * (i_min - 0.5), boxsize * (i_max + 0.5) - x[:, 0],
        x[:, 1] - boxsize * (j_min - 0.5), boxsize * (j_max + 0.5) - x[:, 1],
    ])
    outside = np.maximum(outside, 0.0)
    phi = np.mod(np.arctan2(P[:, 3], P[:, 2]), 2.0 * np.pi)
    result = np.full(len(P), C)  # distance to u = 0
    for c in range(len(labels)):
        inside = ((phi >= lo[c]) & (phi <= hi[c])) | ((phi + 2.0 * np.pi >= lo[c]) & (phi + 2.0 * np.pi <= hi[c]))
        gap = np.minimum.reduce([
            np.abs(np.angle(np.exp(1j * (phi - lo[c])))),
            np.abs(np.angle(np.exp(1j * (phi - hi[c])))),
        ])
        alpha = np.where(inside, 0.0, gap)
        du = C * np.sin(np.minimum(alpha, 0.5 * np.pi))
        occ = occupied.get((labels[c][0], labels[c][1]), set())
        free = np.array([b for b in window if b not in occ], dtype=float)
        dx = outside.copy()
        if len(free):
            for start in range(0, len(P), chunk):
                xs = x[start:start + chunk]
                ex = np.maximum(np.abs(xs[:, None, 0] - boxsize * free[None, :, 0]) - 0.5 * boxsize, 0.0)
                ey = np.maximum(np.abs(xs[:, None, 1] - boxsize * free[None, :, 1]) - 0.5 * boxsize, 0.0)
                dx[start:start + chunk] = np.minimum(dx[start:start + chunk], np.hypot(ex, ey).min(axis=1))
        result = np.minimum(result, np.maximum(dx, du))
    return result


def origin_distance_to_position_boxes(boxes, boxsize):
    """Distance from x = 0 to the union of the occupied position boxes. Positive means Y avoids x = 0."""
    b = np.unique(np.asarray(boxes, dtype=int)[:, :2], axis=0).astype(float)
    ex = np.maximum(np.abs(boxsize * b[:, 0]) - 0.5 * boxsize, 0.0)
    ey = np.maximum(np.abs(boxsize * b[:, 1]) - 0.5 * boxsize, 0.0)
    return float(np.hypot(ex, ey).min())


# ----------------------------------------------------------------------------
# Exact rank of Cyc_r(P, Y) for a finite cloud P
# ----------------------------------------------------------------------------

def cech_rank_onset(P, C, r_cap, primes=(2, 3)):
    """Smallest r at which im[H_1(O_r(P)) -> H_1(Y)] is nonzero, over Q and over F_p.

    Valid for r < r_0(Y; P) when Y avoids x = 0 and H_1(Y) has rank one, generated by the class of A. The image of H_1 of the Cech complex equals the image of H_1 of its 1-skeleton, whose edges are the pairs with d_C <= 2 r. An edge is sent to the straight segment between its endpoints, and the class of a cycle in H_1(Y) is its winding number about x = 0. The winding numbers of the cycles of a connected component form a subgroup g Z, tracked with a union-find structure with integer potentials. Returns a dict with keys "Q", 2, 3, ... (math.inf when no such cycle appears for r <= r_cap).
    """
    P = np.asarray(P, dtype=float)
    P = np.unique(P, axis=0)
    n = len(P)
    angle = np.arctan2(P[:, 1], P[:, 0])
    ii, jj, dd = [], [], []
    for start in range(0, n, 1000):
        D = pairwise_d_C(P[start:start + 1000], P, C)
        a, b = np.nonzero(D <= 2.0 * r_cap)
        keep = (a + start) < b
        ii.append(a[keep] + start)
        jj.append(b[keep])
        dd.append(D[a[keep], b[keep]])
    ii, jj, dd = np.concatenate(ii), np.concatenate(jj), np.concatenate(dd)
    order = np.argsort(dd, kind="stable")
    ii, jj, dd = ii[order], jj[order], dd[order]
    raw = angle[jj] - angle[ii]
    wrapped = np.angle(np.exp(1j * raw))
    kk = np.rint((wrapped - raw) / (2.0 * np.pi)).astype(int)

    parent = list(range(n))
    weight = [0] * n  # winding potential from node to parent
    group = [0] * n  # generator of the winding subgroup of the component, stored at the root

    def find(i):
        path = []
        while parent[i] != i:
            path.append(i)
            i = parent[i]
        root = i
        total = 0
        for node in reversed(path):
            total += weight[node]
            weight[node] = total
            parent[node] = root
        return root

    onset = {"Q": math.inf}
    onset.update({p: math.inf for p in primes})
    pending = set(onset)
    for i, j, d, k in zip(ii.tolist(), jj.tolist(), dd.tolist(), kk.tolist()):
        ri, rj = find(i), find(j)
        wi = weight[i] if parent[i] != i else 0
        wj = weight[j] if parent[j] != j else 0
        if ri != rj:
            parent[ri] = rj
            weight[ri] = k + wj - wi
            group[rj] = math.gcd(group[ri], group[rj])
            g = group[rj]
        else:
            g = math.gcd(group[ri], abs(wi - wj - k))
            group[ri] = g
        if g != 0:
            for key in list(pending):
                if key == "Q" or g % key != 0:
                    onset[key] = 0.5 * d
                    pending.discard(key)
            if not pending:
                break
    return onset


# ----------------------------------------------------------------------------
# I/O of unit-tangent lifts (space-delimited, one sample per row)
# ----------------------------------------------------------------------------

def write_lift(directory, base, P):
    np.savetxt(f"{directory}/{base}_positions.csv", P[:, :2], fmt="%.17g", delimiter=" ")
    np.savetxt(f"{directory}/{base}_tangents.csv", P[:, 2:], fmt="%.17g", delimiter=" ")


def read_lift(directory, base):
    X = np.loadtxt(f"{directory}/{base}_positions.csv", ndmin=2)
    U = np.loadtxt(f"{directory}/{base}_tangents.csv", ndmin=2)
    return np.hstack([X, U])
