#!/usr/bin/env python
"""Independent recomputation of selected numbers of the integrate-and-fire benchmark.

This script imports nothing from the other files of this folder. It reads the stored clouds, the box list of the comparison space, and the learned checkpoints, and recomputes with separate code:

1. d_C Hausdorff distances between cloud segments and the ideal trace A, by brute force against a dense sampling of A (no closed form, no k-d tree);
2. the onset radius of the exact Cech rank, by bisection over the edge lengths with a breadth-first spanning forest and real-valued angle potentials;
3. the admissible radius r_0(Y; A) of the union of boxes Y, as a minimum over the free cells, with an explicit witness point outside Y and a random test that the smaller offset stays inside Y;
4. beta_1 of Y over F_2 and F_3 from the nerve of the closed cover by boxes (position square times cone over a direction cell), and the same for the nerve that the package builds (Chebyshev distance one on the integer labels);
5. the seam data of the learned map (forward pass and tangent written out in numpy), its distance to A, and the location of the worst point in the comparisons of the learned clouds with the trace of the learned map.

Usage (from code/):
  .venv/bin/python experiments_planned/integrate_fire_benchmark/independent_recomputation.py --out-dir <dir>

Output: <dir>/review/independent_recomputation.json
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

RHO = 1.0 / math.pi
TWO_PI = 2.0 * math.pi


def circle(t):
    return RHO * np.stack([np.cos(np.pi * t), np.sin(np.pi * t)], axis=-1)


def tangent(t):
    return np.stack([-np.sin(np.pi * t), np.cos(np.pi * t)], axis=-1)


def load_cloud(out, case):
    X = np.loadtxt(os.path.join(out, "clouds", f"{case}_positions.csv"), ndmin=2)
    U = np.loadtxt(os.path.join(out, "clouds", f"{case}_tangents.csv"), ndmin=2)
    return np.hstack([X, U])


def d_C_matrix(Q, P, C):
    dx = np.sqrt((Q[:, None, 0] - P[None, :, 0]) ** 2 + (Q[:, None, 1] - P[None, :, 1]) ** 2)
    du = np.sqrt((Q[:, None, 2] - P[None, :, 2]) ** 2 + (Q[:, None, 3] - P[None, :, 3]) ** 2)
    return np.maximum(dx, C * du)


def directed_distances(Q, P, C, chunk=4000):
    """max over Q of the distance to P, max over P of the distance to Q, and the two arg max indices."""
    row_min = np.empty(len(Q))
    col_min = np.full(len(P), np.inf)
    for start in range(0, len(Q), chunk):
        D = d_C_matrix(Q[start:start + chunk], P, C)
        row_min[start:start + chunk] = D.min(axis=1)
        col_min = np.minimum(col_min, D.min(axis=0))
    return float(row_min.max()), float(col_min.max()), int(row_min.argmax()), int(col_min.argmax())


def hausdorff_to_A(P, C, n_dense):
    """Bracket of d_H(A, P) from n_dense equally spaced points of A.

    The distance from A to P is a maximum of a 1-Lipschitz function, so the dense maximum is below the supremum by at most delta. The distance from each point of P to the dense points is above its distance to A by at most delta.
    """
    t = 2.0 * np.arange(n_dense) / n_dense
    dense = np.hstack([circle(t), tangent(t)])
    d_ap, d_pa, i_ap, _ = directed_distances(dense, P, C)
    delta = 2.0 * max(RHO, C) * math.sin(math.pi / (2.0 * n_dense))
    return dict(d_A_to_P=d_ap, d_P_to_A=d_pa, delta=delta, lower=max(d_ap, d_pa - delta), upper=max(d_ap + delta, d_pa), t_worst_A=float(t[i_ap]))


def cech_onset(P, C, cap=0.16):
    """Smallest r <= cap at which the graph with edges d_C <= 2 r carries a cycle of nonzero winding number about x = 0, over Q, F_2, F_3."""
    n = len(P)
    D = d_C_matrix(P, P, C)
    iu, ju = np.triu_indices(n, k=1)
    d = D[iu, ju]
    keep = d <= 2.0 * cap
    iu, ju, d = iu[keep], ju[keep], d[keep]
    theta = np.arctan2(P[:, 1], P[:, 0])
    w = np.mod(theta[ju] - theta[iu] + np.pi, TWO_PI) - np.pi  # angle swept by the straight segment from i to j
    thresholds = np.unique(d)
    cache = {}

    def winding_gcd(thr):
        if thr in cache:
            return cache[thr]
        sel = d <= thr
        a, b, ww = iu[sel], ju[sel], w[sel]
        graph = csr_matrix((np.ones(2 * len(a)), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n))
        _, labels = connected_components(graph, directed=False)
        step = {}
        for x, y, v in zip(a.tolist(), b.tolist(), ww.tolist()):
            step[(x, y)] = v
            step[(y, x)] = -v
        phi = np.zeros(n)
        seen = np.zeros(n, dtype=bool)
        for root in range(n):
            if seen[root]:
                continue
            order, pred = breadth_first_order(graph, root, directed=False, return_predecessors=True)
            seen[order] = True
            for node in order[1:].tolist():
                parent = int(pred[node])
                phi[node] = phi[parent] + step[(parent, node)]
        k = np.rint((phi[a] + ww - phi[b]) / TWO_PI).astype(int)
        g = int(np.gcd.reduce(np.abs(k))) if len(k) else 0
        cache[thr] = g
        return g

    out = {}
    for name, test in (("Q", lambda g: g != 0), ("F2", lambda g: g % 2 != 0), ("F3", lambda g: g % 3 != 0)):
        if len(thresholds) == 0 or not test(winding_gcd(thresholds[-1])):
            out[name] = math.inf
            continue
        lo, hi = 0, len(thresholds) - 1  # smallest index at which the test holds
        while lo < hi:
            mid = (lo + hi) // 2
            if test(winding_gcd(thresholds[mid])):
                hi = mid
            else:
                lo = mid + 1
        out[name] = 0.5 * float(thresholds[lo])
    return out


# ----------------------------------------------------------------------------
# Comparison space: union of boxes Y
# ----------------------------------------------------------------------------

LABEL_ORDER = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]  # direction cells in angular order (sb_radius 1)
HALF_EDGE = math.atan(0.5)  # an edge cell (one zero label) spans the angles within atan(1/2) of its axis


def cell_interval(c):
    """Angular interval [lo, hi] of direction cell c of LABEL_ORDER."""
    center = c * math.pi / 4.0
    if c % 2 == 0:
        return center - HALF_EDGE, center + HALF_EDGE
    return center - (math.pi / 4.0 - HALF_EDGE), center + (math.pi / 4.0 - HALF_EDGE)


def box_key(I, J, A, B):
    return ((I + 512) * 1024 + (J + 512)) * 9 + (A + 1) * 3 + (B + 1)


def in_Y(X, U, keys, boxsize):
    """Membership of (x, u) in Y with the quantization of the package: round(x / boxsize) and round(u / |u|_inf)."""
    norm_inf = np.abs(U).max(axis=1)
    ok = norm_inf > 0
    safe = np.where(ok, norm_inf, 1.0)
    I = np.rint(X[:, 0] / boxsize).astype(np.int64)
    J = np.rint(X[:, 1] / boxsize).astype(np.int64)
    A = np.rint(U[:, 0] / safe).astype(np.int64)
    B = np.rint(U[:, 1] / safe).astype(np.int64)
    return ok & np.isin(box_key(I, J, A, B), keys)


def admissible_radius(boxes, boxsize, C, n_dense=50000, seed=0):
    keys = np.unique(box_key(boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]))
    occupied = {tuple(b) for b in boxes.tolist()}
    reach = int(np.abs(boxes[:, :2]).max()) + 3
    free = [(i, j, c) for i in range(-reach, reach + 1) for j in range(-reach, reach + 1) for c in range(8) if (i, j) + LABEL_ORDER[c] not in occupied]
    free = np.array(free)
    t = 2.0 * np.arange(n_dense) / n_dense
    X, U = circle(t), tangent(t)
    phi = np.arctan2(U[:, 1], U[:, 0])
    # distance from the unit vector u to the cone over each direction cell
    cone = np.empty((n_dense, 8))
    for c in range(8):
        lo, hi = cell_interval(c)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        off = np.abs(np.mod(phi - mid + np.pi, TWO_PI) - np.pi)
        alpha = np.maximum(off - half, 0.0)
        cone[:, c] = np.where(alpha < 0.5 * np.pi, np.sin(alpha), 1.0)
    best = np.full(n_dense, C)  # distance to u = 0
    arg = np.full(n_dense, -1)
    for a0 in range(0, n_dense, 5000):
        rows = slice(a0, min(a0 + 5000, n_dense))
        Xa, cone_a = X[rows], cone[rows]
        for start in range(0, len(free), 500):
            f = free[start:start + 500]
            ex = np.maximum(np.abs(Xa[:, None, 0] - boxsize * f[None, :, 0]) - 0.5 * boxsize, 0.0)
            ey = np.maximum(np.abs(Xa[:, None, 1] - boxsize * f[None, :, 1]) - 0.5 * boxsize, 0.0)
            dist = np.maximum(np.sqrt(ex**2 + ey**2), C * cone_a[:, f[:, 2]])
            k = dist.argmin(axis=1)
            v = dist[np.arange(len(Xa)), k]
            better = np.flatnonzero(v < best[rows])
            best[a0 + better] = v[better]
            arg[a0 + better] = start + k[better]
    i_min = int(best.argmin())
    r0 = float(best[i_min])
    delta = 2.0 * max(RHO, C) * math.sin(math.pi / (2.0 * n_dense))
    result = dict(r0_A=r0, r0_A_lower=r0 - delta, t_min=float(t[i_min]), n_free_cells=int(len(free)))

    # Witness: the nearest point of the minimizing free cell, moved slightly into the cell, tested with the quantization of the package.
    if arg[i_min] >= 0:
        i, j, c = free[arg[i_min]].tolist()
        x, u = X[i_min], U[i_min]
        margin = 1e-7
        qx = np.clip(x, [boxsize * (i - 0.5) + margin, boxsize * (j - 0.5) + margin], [boxsize * (i + 0.5) - margin, boxsize * (j + 0.5) - margin])
        lo, hi = cell_interval(c)
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        off = (phi[i_min] - mid + np.pi) % TWO_PI - np.pi
        if abs(off) <= half:
            qu = u.copy()
        else:
            edge = mid + math.copysign(half - margin, off)  # boundary ray of the cone nearest to u, moved inside
            ray = np.array([math.cos(edge), math.sin(edge)])
            qu = max(float(u @ ray), 1e-3) * ray
        outside = not bool(in_Y(qx[None, :], qu[None, :], keys, boxsize)[0])
        result.update(witness_position=qx.tolist(), witness_direction=qu.tolist(), witness_outside_Y=outside, witness_distance=float(max(np.linalg.norm(qx - x), C * np.linalg.norm(qu - u))), witness_cell=[i, j, list(LABEL_ORDER[c])])

    # Random test: points of the closed offset of radius 0.999 r0 around A must lie in Y.
    rng = np.random.default_rng(seed)
    r_in = 0.999 * r0
    n_out, n_tested = 0, 0
    for _ in range(40):
        idx = rng.integers(0, n_dense, size=200000)
        s1 = 1.0 - 0.3 * rng.uniform(size=len(idx)) ** 3
        s2 = 1.0 - 0.3 * rng.uniform(size=len(idx)) ** 3
        a1, a2 = rng.uniform(0.0, TWO_PI, size=len(idx)), rng.uniform(0.0, TWO_PI, size=len(idx))
        Xs = X[idx] + (r_in * s1)[:, None] * np.stack([np.cos(a1), np.sin(a1)], axis=1)
        Us = U[idx] + (r_in / C * s2)[:, None] * np.stack([np.cos(a2), np.sin(a2)], axis=1)
        n_out += int((~in_Y(Xs, Us, keys, boxsize)).sum())
        n_tested += len(idx)
    result.update(random_test_radius=r_in, random_test_points=n_tested, random_test_points_outside_Y=n_out)
    # The same random test slightly above r0, near the minimizing parameter, should find points outside Y.
    r_out = 1.02 * r0
    n_out = 0
    near = np.flatnonzero(np.abs(np.mod(t - t[i_min] + 1.0, 2.0) - 1.0) < 0.01)
    for _ in range(20):
        idx = rng.choice(near, size=200000)
        a1, a2 = rng.uniform(0.0, TWO_PI, size=len(idx)), rng.uniform(0.0, TWO_PI, size=len(idx))
        Xs = X[idx] + r_out * np.stack([np.cos(a1), np.sin(a1)], axis=1)
        Us = U[idx] + (r_out / C) * np.stack([np.cos(a2), np.sin(a2)], axis=1)
        n_out += int((~in_Y(Xs, Us, keys, boxsize)).sum())
    result.update(random_test_radius_above=r_out, random_test_points_outside_Y_above=n_out)
    return result


def rank_mod_p(columns, p):
    """Rank over F_p of a sparse matrix given by columns {row: coefficient}."""
    pivots = {}
    rank = 0
    for col in columns:
        col = {r: v % p for r, v in col.items() if v % p}
        while col:
            low = max(col)
            if low not in pivots:
                pivots[low] = col
                rank += 1
                break
            other = pivots[low]
            factor = (col[low] * pow(other[low], -1, p)) % p
            for r, v in other.items():
                nv = (col.get(r, 0) - factor * v) % p
                if nv:
                    col[r] = nv
                else:
                    col.pop(r, None)
    return rank


def betti_1_of_flag_complex(n, adjacent, primes=(2, 3)):
    """beta_0, edge and triangle counts, and beta_1 over F_p of the flag complex of a graph on n vertices."""
    nbrs = [set() for _ in range(n)]
    edges = []
    for i, j in adjacent:
        nbrs[i].add(j)
        nbrs[j].add(i)
        edges.append((i, j) if i < j else (j, i))
    edges = sorted(set(edges))
    edge_index = {e: k for k, e in enumerate(edges)}
    triangles = []
    for i, j in edges:
        for k in nbrs[i] & nbrs[j]:
            if k > j:
                triangles.append((i, j, k))
    graph = csr_matrix((np.ones(len(edges)), ([e[0] for e in edges], [e[1] for e in edges])), shape=(n, n))
    beta0, _ = connected_components(graph, directed=False)
    out = dict(n_vertices=n, n_edges=len(edges), n_triangles=len(triangles), beta_0=int(beta0))
    for p in primes:
        cols = [{edge_index[(j, k)]: 1, edge_index[(i, k)]: -1, edge_index[(i, j)]: 1} for i, j, k in triangles]
        rank2 = rank_mod_p(cols, p)
        out[f"beta_1_F{p}"] = len(edges) - n + int(beta0) - rank2
    return out


def comparison_space_homology(boxes):
    n = len(boxes)
    cyc = {lab: c for c, lab in enumerate(LABEL_ORDER)}
    c_idx = np.array([cyc[(a, b)] for a, b in boxes[:, 2:].tolist()])
    by_pos = {}
    for v, (i, j) in enumerate(boxes[:, :2].tolist()):
        by_pos.setdefault((i, j), []).append(v)
    geometric, chebyshev = [], []
    for (i, j), vs in by_pos.items():
        for di, dj in itertools.product((-1, 0, 1), repeat=2):
            for w in by_pos.get((i + di, j + dj), []):
                for v in vs:
                    if v >= w:
                        continue
                    dc = (c_idx[v] - c_idx[w]) % 8
                    if dc in (0, 1, 7):
                        geometric.append((v, w))
                    if max(abs(boxes[v, 2] - boxes[w, 2]), abs(boxes[v, 3] - boxes[w, 3])) <= 1:
                        chebyshev.append((v, w))
    return dict(
        nerve_of_boxes=betti_1_of_flag_complex(n, geometric),
        nerve_of_package=betti_1_of_flag_complex(n, chebyshev),
    )


# ----------------------------------------------------------------------------
# Learned map
# ----------------------------------------------------------------------------

def load_mlp(path):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = payload["state_dict"]
    layers = []
    k = 0
    while f"encoder.net.{k}.weight" in sd:
        layers.append((sd[f"encoder.net.{k}.weight"].double().numpy(), sd[f"encoder.net.{k}.bias"].double().numpy()))
        k += 2
    return layers


def mlp_with_tangent(layers, w, dw):
    h, dh = w, dw
    for W, b in layers[:-1]:
        h = np.tanh(h @ W.T + b)
        dh = (1.0 - h**2) * (dh @ W.T)
    W, b = layers[-1]
    return h @ W.T + b, dh @ W.T


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def learned_checks(out, checkpoint, metrics_name, C, cloud_cases):
    layers = load_mlp(os.path.join(out, "learned", checkpoint))
    with open(os.path.join(out, "learned", metrics_name)) as fh:
        stored = json.load(fh)
    Q, b = np.array(stored["alignment_Q"]), np.array(stored["alignment_b"])
    n = 20001
    s = np.linspace(0.0, 1.0, n)
    zf, vf = mlp_with_tangent(layers, np.stack([s, np.zeros(n)], axis=1), np.tile([1.0, 0.0], (n, 1)))
    zc, vc = mlp_with_tangent(layers, np.stack([np.ones(n), s], axis=1), np.tile([0.0, 1.0], (n, 1)))
    res = {}
    res["seam_gap"] = float(np.linalg.norm(zc[-1] - zf[0]))
    res["seam_angle_flow_to_cylinder"] = float(math.acos(np.clip(unit(vf[-1]) @ unit(vc[0]), -1.0, 1.0)))
    res["seam_angle_cylinder_to_flow"] = float(math.acos(np.clip(unit(vc[-1]) @ unit(vf[0]), -1.0, 1.0)))
    # one-sided difference quotients of the map at the reset seam, as a check of the tangent code
    e = 1e-6
    z_a, _ = mlp_with_tangent(layers, np.array([[1.0, 1.0], [1.0, 1.0 - e], [0.0, 0.0], [e, 0.0]]), np.zeros((4, 2)))
    res["seam_angle_cylinder_to_flow_by_difference_quotients"] = float(math.acos(np.clip(unit(z_a[0] - z_a[1]) @ unit(z_a[3] - z_a[2]), -1.0, 1.0)))
    speed = np.linalg.norm(np.vstack([vf, vc]), axis=1)
    res["speed_min"], res["speed_max"] = float(speed.min()), float(speed.max())
    # rigid alignment recomputed (Kabsch, reflections allowed) on a uniform time grid
    Z = np.vstack([zf, zc])
    T = np.concatenate([s, 1.0 + s])
    ref = circle(T)
    mu, mu_ref = Z.mean(axis=0), ref.mean(axis=0)
    Uu, _, Vt = np.linalg.svd((ref - mu_ref).T @ (Z - mu))
    Q2 = Uu @ Vt
    res["alignment_Q_max_difference_from_stored"] = float(np.abs(Q2 - Q).max())
    res["alignment_det"] = float(np.linalg.det(Q2))

    def arc(u0, u1, m=400):
        a0 = math.atan2(u0[1], u0[0])
        da = math.atan2(u0[0] * u1[1] - u0[1] * u1[0], float(u0 @ u1))
        a = a0 + da * np.linspace(0.0, 1.0, m)
        return np.stack([np.cos(a), np.sin(a)], axis=1)

    flow = np.hstack([zf @ Q.T + b, unit(vf) @ Q.T])
    cyl = np.hstack([zc @ Q.T + b, unit(vc) @ Q.T])
    arc1 = arc(flow[-1, 2:], cyl[0, 2:])
    arc2 = arc(cyl[-1, 2:], flow[0, 2:])
    corner1 = np.hstack([np.tile(flow[-1, :2], (len(arc1), 1)), arc1])
    corner2 = np.hstack([np.tile(flow[0, :2], (len(arc2), 1)), arc2])
    trace = np.vstack([flow, cyl, corner1, corner2])
    piece = np.concatenate([np.zeros(n, int), np.ones(n, int), np.full(len(arc1), 2), np.full(len(arc2), 3)])
    param = np.concatenate([s, s, np.linspace(0, 1, len(arc1)), np.linspace(0, 1, len(arc2))])
    names = ["flow piece", "cylinder piece", "direction arc at the flow-to-cylinder seam", "direction arc at the reset seam"]
    n_dense = 20000
    t = 2.0 * np.arange(n_dense) / n_dense
    dense = np.hstack([circle(t), tangent(t)])
    d_at, d_ta, _, _ = directed_distances(dense, trace, C, chunk=200)
    gap = max(float(np.maximum(np.linalg.norm(np.diff(pc[:, :2], axis=0), axis=1), C * np.linalg.norm(np.diff(pc[:, 2:], axis=0), axis=1)).max()) for pc in (flow, cyl))
    delta = 2.0 * max(RHO, C) * math.sin(math.pi / (2.0 * n_dense))
    res.update(d_A_to_learned_trace=d_at, d_learned_trace_to_A=d_ta, hausdorff_A_learned_trace=max(d_at, d_ta), discretization_A=delta, learned_trace_max_consecutive_gap=gap)
    res["stored"] = {k: stored[k] for k in ("seam_gap", "seam_angle_flow_to_cylinder", "seam_angle_cylinder_to_flow", "speed_min", "speed_max")}

    res["clouds_against_trace_of_learned_map"] = {}
    for case, start, length in cloud_cases:
        P = load_cloud(out, case)[start - 1:start - 1 + length]
        d_tp, d_pt, i_tp, i_pt = directed_distances(trace, P, C, chunk=2000)
        res["clouds_against_trace_of_learned_map"][case] = dict(
            start=start, length=length, d_trace_to_cloud=d_tp, d_cloud_to_trace=d_pt, hausdorff=max(d_tp, d_pt),
            worst_trace_point_piece=names[piece[i_tp]], worst_trace_point_parameter=float(param[i_tp]),
            C_times_half_seam_angle_flow_to_cylinder=0.5 * C * res["seam_angle_flow_to_cylinder"], C_times_seam_angle_cylinder_to_flow=C * res["seam_angle_cylinder_to_flow"],
        )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-dense", type=int, default=400000)
    args = ap.parse_args()
    out = os.path.abspath(args.out_dir)
    os.makedirs(os.path.join(out, "review"), exist_ok=True)
    with open(os.path.join(out, "config.json")) as fh:
        config = json.load(fh)
    C, boxsize = config["C"], config["boxsize"]
    with open(os.path.join(out, "segments.csv")) as fh:
        segments = {(r["case"], r["segment_id"]): (int(r["start"]), int(r["length"])) for r in csv.DictReader(fh)}
    with open(os.path.join(out, "analysis", "hausdorff.csv")) as fh:
        stored = {(r["case"], r["segment_id"]): r for r in csv.DictReader(fh)}
    report = {"C": C, "n_dense": args.n_dense}

    selection = [
        ("a2_exact_N0064", "a1.00"), ("a2_exact_N0064", "a0.50"), ("a2_exact_N0064", "b1.00"), ("a2_exact_N0064", "a2.00"), ("a2_exact_N0512", "a1.00"),
        ("a6_fd_N0032", "a1.00"), ("a6_fd_N0128", "a1.00"), ("a6_fd_N0512", "a1.00"),
        ("a1_raw_within_N0064", "a1.00"), ("a1_raw_across_N0064", "a1.00"), ("a1_raw_within_N0128", "b1.00"),
        ("a3_cylinder_m0008", "a1.00"), ("a3_retraction_eta0p080", "a1.00"), ("a3_rotation_eta0p080", "a1.00"), ("a3_translation_eta0p040", "a1.00"), ("a3_translation_eta0p160", "a1.00"),
        ("a4_noise_N0064_sigma0p0020", "a1.00"), ("a4_noise_N0256_sigma0p0020", "a1.00"), ("a4_noise_N0256_sigma0p0010", "a1.00"),
        ("a5_fd_N0512", "a1.00"), ("a5_field_N0512", "a1.00"), ("a5_autodiff_N0128", "a1.00"), ("a5early_fd_N0128", "a1.00"), ("a5early_field_N0032", "a1.00"),
    ]
    rows = []
    for case, seg in selection:
        start, length = segments[(case, seg)]
        P = load_cloud(out, case)[start - 1:start - 1 + length]
        H = hausdorff_to_A(P, C, args.n_dense)
        onset = cech_onset(P, C)
        s = stored[(case, seg)]
        row = dict(case=case, segment_id=seg, n_points=length, **H, cech_onset_Q=onset["Q"], cech_onset_F2=onset["F2"], cech_onset_F3=onset["F3"],
                   stored_eps=float(s["eps"]), stored_eps_upper=float(s["eps_upper"]), stored_cech_onset_F2=float(s["cech_onset_F2"]), stored_cech_onset_Q=float(s["cech_onset_Q"]), stored_cech_onset_F3=float(s["cech_onset_F3"]))
        row["stored_bracket_meets_recomputed_bracket"] = bool(row["stored_eps"] <= H["upper"] + 1e-12 and H["lower"] <= row["stored_eps_upper"] + 1e-12)
        row["cech_onset_difference"] = 0.0 if onset["F2"] == row["stored_cech_onset_F2"] else abs(onset["F2"] - row["stored_cech_onset_F2"])
        row["onset_at_most_distance_from_A_to_P_upper"] = bool(onset["F2"] <= H["d_A_to_P"] + H["delta"])
        rows.append(row)
        print(f"{case:30s} {seg}  d_H in [{H['lower']:.6g}, {H['upper']:.6g}]  stored [{row['stored_eps']:.6g}, {row['stored_eps_upper']:.6g}]  onset {onset['F2']:.6g} stored {row['stored_cech_onset_F2']:.6g}", flush=True)
    report["hausdorff_and_cech_onset"] = rows

    # Second tangent weight, one case.
    start, length = segments[("a6_fd_N0064", "a1.00")]
    P = load_cloud(out, "a6_fd_N0064")[start - 1:start - 1 + length]
    report["hausdorff_C_0p1_a6_fd_N0064"] = hausdorff_to_A(P, 0.1, args.n_dense)
    print("C = 0.1, a6_fd_N0064:", report["hausdorff_C_0p1_a6_fd_N0064"], flush=True)

    for space, sig_dir in (("tube", "tube_main"), ("ideal", "ideal_main")):
        boxes = np.loadtxt(os.path.join(out, "signatures", sig_dir, "boxes.csv"), delimiter=",", dtype=int, ndmin=2)
        info = dict(n_boxes=int(len(boxes)))
        info["admissible_radius"] = admissible_radius(boxes, boxsize, C)
        info["homology"] = comparison_space_homology(boxes)
        pos = np.unique(boxes[:, :2], axis=0).astype(float)
        ex = np.maximum(np.abs(boxsize * pos[:, 0]) - 0.5 * boxsize, 0.0)
        ey = np.maximum(np.abs(boxsize * pos[:, 1]) - 0.5 * boxsize, 0.0)
        info["distance_from_origin_to_position_boxes"] = float(np.sqrt(ex**2 + ey**2).min())
        report[f"comparison_space_{space}"] = info
        print(space, json.dumps(info, indent=1), flush=True)

    report["learned"] = {}
    for checkpoint, metrics_name, cases in (
        ("model.pt", "metrics.json", [("a5_fd_N0512",) + segments[("a5_fd_N0512", "a1.00")], ("a5_field_N0512",) + segments[("a5_field_N0512", "a1.00")]]),
        ("model_adam01000.pt", "metrics_adam01000.json", [("a5early_fd_N0128",) + segments[("a5early_fd_N0128", "a1.00")], ("a5early_fd_N0512",) + segments[("a5early_fd_N0512", "a1.00")]]),
    ):
        report["learned"][checkpoint] = learned_checks(out, checkpoint, metrics_name, C, cases)
        for case, _, _ in cases:
            report["learned"][checkpoint]["clouds_against_trace_of_learned_map"][case]["stored_eps_learned_trace_filled"] = float(stored[(case, "a1.00")]["eps_learned_trace_filled"])
        print(checkpoint, json.dumps(report["learned"][checkpoint], indent=1), flush=True)

    def finite(obj):
        # strict JSON has no infinity
        if isinstance(obj, dict):
            return {k: finite(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [finite(v) for v in obj]
        if isinstance(obj, float) and math.isinf(obj):
            return "inf"
        return obj

    with open(os.path.join(out, "review", "independent_recomputation.json"), "w") as fh:
        json.dump(finite(report), fh, indent=2)
    print("wrote", os.path.join(out, "review", "independent_recomputation.json"))


if __name__ == "__main__":
    main()
