#!/usr/bin/env python3
"""Independent recomputation for the review of the E5 note (2026-11-19).

Written from scratch with NumPy and SciPy. It shares no code with the package
CyclingSignatures.jl, the audit tools (cha_common.jl, signature_modes.jl,
independent_checks.jl, edge_classes.py) or the e5final_* scripts of the compile
step. It reads the exported lifts, the stored segment starts and metadata, and,
for comparison only, the stored rank-one heatmap and the compile step's
counts_by_length.csv.

For one lift it computes:
  1. d_C(i, j) = max(|p_i - p_j|, C |u_i - u_j|) with C = boxsize * sb_radius, the
     bound h (largest consecutive d_C) with its position and direction parts, and
     the number of consecutive pairs with d_C >= t at the stored threshold.
  2. The box cover Y (boxes round(p / boxsize) x round(sb_radius u / |u|_inf)),
     the flag complex of Chebyshev adjacency up to triangles, and H_1(Y; F_p) by a
     breadth-first spanning forest and sparse elimination of the triangle
     relations, giving a cocycle (one value per edge of the complex) for each p.
  3. The edge map with positions in box units (the corrected map): the boxes met
     by the straight path (sampled densely, direction part normalized in the sup
     norm), boxes outside Y dropped, gaps joined by a breadth-first shortest path
     among the boxes of Y within Chebyshev distance dist + 2 of both ends.
  4. For each stored segment and threshold t: the rank of the image of the cycle
     space of the graph on the segment's samples in H_1(Y; F_p), with the pairs of
     d_C <= t (mode cloud) or those plus every consecutive pair (mode curve).
     Potentials on a breadth-first forest (SciPy), rank of the closing values.

Usage (one lift):
  e5final_review_indep.py --lane matched_gpu --exp rimless --seed 5 \
      --thresholds t1,0.275,0.001 --fields 2,43 --modes cloud,curve --out OUT.json
"t1" is replaced by the first grid threshold strictly above h (grid step: rimless
0.3/60, canonical compass 0.5/100, cascade 0.45/60). --max-length restricts the
segment lengths (needed for the cascade, where the pairs are kept in a band).
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import deque

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

ROOT = '/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs'
LANES = {'matched_gpu': 'multiseed_matched_2026-11-17', 'matched_cpu': 'multiseed_matched_cpu_2026-11-17'}
BASES = {'rimless': 'rimless_seed_{s:03d}', 'phi007': 'compass_phi007_seed_{s:03d}', 'phi_3': 'compass_period8'}
GRID = {'rimless': (0.3, 60), 'phi007': (0.5, 100), 'phi_3': (0.45, 60)}
FIN_COUNTS = ROOT + '/curve_hypothesis_audit_2026-11-18/E5_final_2026-11-19/summary/counts_by_length.csv'


def log(*a):
    print(time.strftime('[%H:%M:%S]'), *a, flush=True)


def paths(lane, exp, seed):
    lift = os.path.join(ROOT, LANES[lane], exp, 'seed_%03d' % seed, 'lift')
    base = BASES[exp].format(s=seed)
    sub = os.path.join(lift, 'subsegments_' + base)
    return dict(lift=lift, base=base, pos=os.path.join(lift, base + '_positions.csv'),
                tan=os.path.join(lift, base + '_tangents.csv'), meta=sub + '_metadata.txt',
                starts=sub + '_segment_starts.csv', heat1=sub + '_rank_heatmap_rank1.csv')


def read_meta(path):
    out = {}
    with open(path) as f:
        for line in f:
            if '=' in line:
                k, v = line.rstrip('\n').split('=', 1)
                out[k] = v
    return out


# ---------------------------------------------------------------- metric
def dist_pairs(X, U, C, I, J):
    dp = np.sqrt(((X[I] - X[J]) ** 2).sum(axis=1))
    du = C * np.sqrt(((U[I] - U[J]) ** 2).sum(axis=1))
    return np.maximum(dp, du), dp, du


# ---------------------------------------------------------------- cover and H_1
class Cover:
    def __init__(self, X, U, boxsize, sb):
        self.b = boxsize
        self.sb = sb
        pb = np.rint(X / boxsize).astype(np.int64)
        ub = np.rint(sb * U / np.abs(U).max(axis=1, keepdims=True)).astype(np.int64)
        B = np.hstack([pb, ub])
        self.Y, self.sample_box = np.unique(B, axis=0, return_inverse=True)
        self.sample_box = self.sample_box.ravel()
        self.m = len(self.Y)
        self.index = {tuple(r): k for k, r in enumerate(self.Y.tolist())}
        Yi = self.Y
        CH = np.zeros((self.m, self.m), dtype=np.int64)
        for k in range(self.m):
            CH[k] = np.abs(Yi - Yi[k]).max(axis=1)
        self.CH = CH
        self.adj = (CH == 1)
        a, b = np.nonzero(np.triu(self.adj, 1))
        self.edges = list(zip(a.tolist(), b.tolist()))
        self.eid = {e: k for k, e in enumerate(self.edges)}
        tris = []
        for (x, y) in self.edges:
            common = np.nonzero(self.adj[x] & self.adj[y])[0]
            for z in common[common > y].tolist():
                tris.append((x, y, z))
        self.tris = tris
        self.nbrs = [np.nonzero(self.adj[k])[0].tolist() for k in range(self.m)]
        # spanning forest
        tree = np.zeros(len(self.edges), bool)
        seen = np.zeros(self.m, bool)
        ncomp = 0
        for r in range(self.m):
            if seen[r]:
                continue
            ncomp += 1
            seen[r] = True
            dq = deque([r])
            while dq:
                x = dq.popleft()
                for y in self.nbrs[x]:
                    if not seen[y]:
                        seen[y] = True
                        tree[self.eid[(min(x, y), max(x, y))]] = True
                        dq.append(y)
        self.ncomp = ncomp
        self.tree = tree
        self.nontree = np.nonzero(~tree)[0]
        self.col = -np.ones(len(self.edges), np.int64)
        self.col[self.nontree] = np.arange(len(self.nontree))

    def cocycle(self, p):
        """Return (beta1, ann): ann[e] in F_p^beta1 for every complex edge e (oriented low -> high)."""
        rows = []
        for (a, b, c) in self.tris:
            r = {}
            for (x, y, s) in ((b, c, 1), (a, c, -1), (a, b, 1)):
                j = int(self.col[self.eid[(x, y)]])
                if j >= 0:
                    r[j] = (r.get(j, 0) + s) % p
            r = {k: v for k, v in r.items() if v}
            if r:
                rows.append(r)
        rows.sort(key=len)
        piv = {}
        for r in rows:
            while r:
                c = max(r)
                if c in piv:
                    f = r[c]
                    for k, v in piv[c].items():
                        nv = (r.get(k, 0) - f * v) % p
                        if nv:
                            r[k] = nv
                        else:
                            r.pop(k, None)
                else:
                    inv = pow(r[c], p - 2, p)
                    piv[c] = {k: (v * inv) % p for k, v in r.items()}
                    break
        nnt = len(self.nontree)
        free = [j for j in range(nnt) if j not in piv]
        beta1 = len(free)
        fpos = {j: k for k, j in enumerate(free)}
        pi = np.zeros((nnt, beta1), np.int64)
        for j in range(nnt):  # increasing order: pivot rows only reference smaller columns
            if j in fpos:
                pi[j, fpos[j]] = 1
            else:
                acc = np.zeros(beta1, np.int64)
                for k, v in piv[j].items():
                    if k != j:
                        acc = (acc - v * pi[k]) % p
                pi[j] = acc
        ann = np.zeros((len(self.edges), beta1), np.int64)
        ann[self.nontree] = pi
        # self-test: every triangle boundary annotates to zero
        bad = 0
        for (a, b, c) in self.tris:
            s = (ann[self.eid[(b, c)]] - ann[self.eid[(a, c)]] + ann[self.eid[(a, b)]]) % p
            bad += int(np.any(s))
        return beta1, ann, bad

    def bfs_fix(self, a, b):
        dist = self.CH[a, b]
        ok = np.maximum(self.CH[a], self.CH[b]) <= dist + 2
        prev = {a: -1}
        dq = deque([a])
        while dq:
            x = dq.popleft()
            if x == b:
                break
            for y in self.nbrs[x]:
                if ok[y] and y not in prev:
                    prev[y] = x
                    dq.append(y)
        if b not in prev:
            return None
        path = [b]
        while prev[path[-1]] != -1:
            path.append(prev[path[-1]])
        return path[::-1]

    def path_boxes(self, xi, xj, ui, uj):
        """Box indices of Y along the straight path, consecutive ones adjacent; None if a gap cannot be joined."""
        uti = ui / np.abs(ui).max()
        utj = uj / np.abs(uj).max()
        n = 256
        while True:
            l = np.linspace(0.0, 1.0, n)[:, None]
            pos = ((1 - l) * xi + l * xj) / self.b
            w = (1 - l) * uti + l * utj
            mx = np.abs(w).max(axis=1, keepdims=True)
            if np.any(mx < 1e-9):
                raise RuntimeError('direction path through zero')
            B = np.rint(np.hstack([pos, self.sb * w / mx])).astype(np.int64)
            keep = np.ones(n, bool)
            keep[1:] = np.any(B[1:] != B[:-1], axis=1)
            B = B[keep]
            if len(B) < 2 or np.abs(np.diff(B, axis=0)).max() <= 1 or n >= 65536:
                break
            n *= 4
        ids = [self.index.get(tuple(r)) for r in B.tolist()]
        ids = [k for k in ids if k is not None]
        out = [ids[0]]
        for k in ids[1:]:
            if k != out[-1]:
                out.append(k)
        full = [out[0]]
        for k in out[1:]:
            if self.CH[full[-1], k] == 1:
                full.append(k)
            else:
                fx = self.bfs_fix(full[-1], k)
                if fx is None:
                    return None
                full.extend(fx[1:])
        return full

    def chain_value(self, boxes, ann):
        v = np.zeros(ann.shape[1], np.int64)
        for x, y in zip(boxes[:-1], boxes[1:]):
            if x < y:
                v += ann[self.eid[(x, y)]]
            else:
                v -= ann[self.eid[(y, x)]]
        return v


# ---------------------------------------------------------------- segment ranks
def rank_mod_p(V, p):
    V = [list(r) for r in V]
    rank = 0
    ncol = len(V[0]) if V else 0
    for c in range(ncol):
        pr = next((i for i in range(rank, len(V)) if V[i][c] % p), None)
        if pr is None:
            continue
        V[rank], V[pr] = V[pr], V[rank]
        inv = pow(V[rank][c], p - 2, p)
        V[rank] = [(x * inv) % p for x in V[rank]]
        for i in range(len(V)):
            if i != rank and V[i][c] % p:
                f = V[i][c]
                V[i] = [(x - f * y) % p for x, y in zip(V[i], V[rank])]
        rank += 1
    return rank


def segment_rank(L, u, v, vals_by_field, fields):
    """u < v local indices; vals_by_field[p]: (E, beta1) annotation of (u -> v) mod p."""
    if len(u) == 0:
        return {p: 0 for p in fields}
    G = csr_matrix((np.ones(len(u), np.int8), (u, v)), shape=(L, L))
    ncomp, lab = connected_components(G, directed=False)
    ce = np.bincount(lab[u], minlength=ncomp)
    cn = np.bincount(lab, minlength=ncomp)
    cyc = np.nonzero(ce >= cn)[0]
    if len(cyc) == 0:
        return {p: 0 for p in fields}
    E = -np.ones((L, L), np.int64)
    E[u, v] = np.arange(len(u))
    E[v, u] = np.arange(len(u))
    out = {}
    pots = {p: np.zeros((L, vals_by_field[p].shape[1]), np.int64) for p in fields}
    for c in cyc.tolist():
        root = int(np.nonzero(lab == c)[0][0])
        order, pred = breadth_first_order(G, root, directed=False, return_predecessors=True)
        for x in order[1:].tolist():
            par = int(pred[x])
            k = E[par, x]
            for p in fields:
                a = vals_by_field[p][k] if u[k] == par else -vals_by_field[p][k]
                pots[p][x] = (pots[p][par] + a) % p
    sel = np.isin(lab[u], cyc)
    for p in fields:
        P = pots[p]
        val = (P[u[sel]] + vals_by_field[p][sel] - P[v[sel]]) % p
        nz = val[np.any(val != 0, axis=1)]
        if len(nz) == 0:
            out[p] = 0
        elif nz.shape[1] == 1:
            out[p] = 1
        else:
            out[p] = rank_mod_p(np.unique(nz, axis=0).tolist(), p)
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True)
    ap.add_argument('--exp', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--thresholds', default='t1')
    ap.add_argument('--fields', default='2,43')
    ap.add_argument('--modes', default='cloud,curve')
    ap.add_argument('--max-length', type=int, default=0)
    ap.add_argument('--beta-only', action='store_true')
    ap.add_argument('--edges', default='', help='edge-class CSV (edge_index,i,j,class,...) for mode split: '
                    'consecutive flow and cylinder pairs enter at 0, all other pairs at their length')
    ap.add_argument('--tri-samples', type=int, default=0)
    ap.add_argument('--no-segments', action='store_true')
    ap.add_argument('--band', type=int, default=0, help='largest index offset + 1 of the mapped pairs (default: longest segment)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit('refusing to overwrite ' + a.out)
    fields = [int(x) for x in a.fields.split(',')]
    modes = a.modes.split(',')
    P = paths(a.lane, a.exp, a.seed)
    meta = read_meta(P['meta'])
    boxsize = float(meta['boxsize'])
    sb = float(meta['sb_radius'])
    C = boxsize * sb
    t_stored = float(meta['eval_radius'])
    X = np.loadtxt(P['pos'])
    U = np.loadtxt(P['tan'])
    n, d = X.shape
    res = dict(lane=a.lane, exp=a.exp, seed=a.seed, positions=P['pos'], tangents=P['tan'], n_samples=n, dim=d,
               boxsize=boxsize, sb_radius=sb, C=C, stored_t=t_stored,
               tangent_norm_max_dev=float(np.abs(np.sqrt((U ** 2).sum(1)) - 1).max()))
    # 1. bound
    I = np.arange(n - 1)
    dc, dp, du = dist_pairs(X, U, C, I, I + 1)
    k = int(np.argmax(dc))
    h = float(dc[k])
    top, nsteps = GRID[a.exp]
    kk = int(np.floor(h * nsteps / top)) + 1  # first multiple of the grid step strictly above h (grid extended past top)
    while kk * top / nsteps <= h:
        kk += 1
    t1 = kk * top / nsteps
    res.update(bound_h=h, h_over_2=h / 2, bound_pair_1based=[k + 1, k + 2], bound_position_part=float(dp[k]),
               bound_direction_part=float(du[k]), bound_part='position' if dp[k] >= du[k] else 'direction',
               consecutive_min=float(dc.min()), consecutive_median=float(np.median(dc)),
               consecutive_ge_stored_t=int((dc >= t_stored).sum()), n_consecutive=int(n - 1), t1=t1,
               t1_minus_h=(t1 - h) if t1 is not None else None)
    log('bound h = %.6f (%s part), t1 = %s, consecutive >= %g: %d of %d'
        % (h, res['bound_part'], t1, t_stored, res['consecutive_ge_stored_t'], n - 1))
    # 2. cover and cohomology
    cov = Cover(X, U, boxsize, sb)
    res.update(Y_boxes=cov.m, Y_edges=len(cov.edges), Y_triangles=len(cov.tris), Y_components=cov.ncomp)
    cb = np.abs(cov.Y[cov.sample_box[1:]] - cov.Y[cov.sample_box[:-1]]).max(axis=1)
    res['consecutive_box_distance_counts'] = {str(int(v)): int((cb == v).sum()) for v in np.unique(cb)}
    anns = {}
    for p in fields:
        b1, ann, bad = cov.cocycle(p)
        anns[p] = ann
        res['beta1_F%d' % p] = b1
        res['triangles_nonzero_F%d' % p] = bad
    log('Y: %d boxes, %d edges, %d triangles, %d components, beta1 %s'
        % (cov.m, len(cov.edges), len(cov.tris), cov.ncomp, [res['beta1_F%d' % p] for p in fields]))
    if a.beta_only:
        json.dump(res, open(a.out, 'w'), indent=1)
        return
    # thresholds
    ts = []
    for s in a.thresholds.split(','):
        ts.append(t1 if s == 't1' else float(s))
    tmax = max(ts)
    # starts
    starts = []
    with open(P['starts']) as f:
        for r in csv.DictReader(f):
            L = int(r['segment_length'])
            if a.max_length and L > a.max_length:
                continue
            starts.append((L, int(r['run_index']), int(r['start_index'])))
    lengths = sorted(set(s[0] for s in starts))
    W = a.band if a.band else max(lengths)
    # 3. pairs (band of width W) with d_C <= tmax, plus every consecutive pair
    Is, Js, Ds = [], [], []
    for off in range(1, W):
        i = np.arange(n - off)
        dd, _, _ = dist_pairs(X, U, C, i, i + off)
        keep = (dd <= tmax) | (off == 1)
        Is.append(i[keep])
        Js.append(i[keep] + off)
        Ds.append(dd[keep])
    Ip = np.concatenate(Is)
    Jp = np.concatenate(Js)
    Dp = np.concatenate(Ds)
    o = np.lexsort((Jp, Ip))
    Ip, Jp, Dp = Ip[o], Jp[o], Dp[o]
    ties = {str(t): int((np.abs(Dp - t) < 1e-9).sum()) for t in ts}
    res['pairs_mapped'] = int(len(Ip))
    res['pairs_within_1e-9_of_threshold'] = ties
    log('pairs to map: %d (band %d), ties %s' % (len(Ip), W, ties))
    bi = cov.sample_box[Ip]
    bj = cov.sample_box[Jp]
    bd = cov.CH[bi, bj]
    vals = {p: np.zeros((len(Ip), anns[p].shape[1]), np.int64) for p in fields}
    mapped = np.ones(len(Ip), bool)
    n_path = 0
    for idx in np.nonzero(bd == 1)[0].tolist():
        x, y = int(bi[idx]), int(bj[idx])
        for p in fields:
            vals[p][idx] = anns[p][cov.eid[(x, y)]] if x < y else -anns[p][cov.eid[(y, x)]]
    far = np.nonzero(bd >= 2)[0]
    for idx in far.tolist():
        i, j = int(Ip[idx]), int(Jp[idx])
        pb = cov.path_boxes(X[i], X[j], U[i], U[j])
        n_path += 1
        if pb is None:
            mapped[idx] = False
            continue
        for p in fields:
            vals[p][idx] = cov.chain_value(pb, anns[p])
    for p in fields:
        vals[p] %= p
    res['pairs_box_distance_ge2'] = int(len(far))
    res['pairs_unmapped'] = int((~mapped).sum())
    res['consecutive_unmapped'] = int((~mapped & (Jp == Ip + 1)).sum())
    res['pairs_unmapped_by_box_distance'] = {str(int(v)): int((~mapped & (bd == v)).sum()) for v in np.unique(bd[~mapped])}
    res['pairs_by_box_distance'] = {str(int(v)): int((bd == v).sum()) for v in np.unique(bd)}
    log('box distance >= 2: %d pairs (path), unmapped %d' % (len(far), res['pairs_unmapped']))
    freecons = np.zeros(len(Ip), bool)
    if 'split' in modes:
        cls = {}
        with open(a.edges) as f:
            for r in csv.DictReader(f):
                cls[int(r['i'])] = r['class']  # 1-based i, pair (i, i + 1)
        if len(cls) != n - 1:
            sys.exit('edge file has %d rows for %d consecutive pairs' % (len(cls), n - 1))
        cons = Jp == Ip + 1
        freecons = cons & np.array([cls.get(int(i) + 1, '') in ('flow', 'cylinder') for i in Ip])
        res['split_free_consecutive'] = int(freecons.sum())
        res['split_edge_classes'] = {c: sum(1 for v in cls.values() if v == c) for c in sorted(set(cls.values()))}
    if a.tri_samples:
        # data triangles (i < j < k) with all three sides <= t: boundary annotation a(i,j) + a(j,k) - a(i,k)
        rng = np.random.default_rng(20261119)
        tri = {}
        for t in ts:
            okp = (Dp <= t) & mapped
            look = {(int(x), int(y)): k for k, (x, y) in enumerate(zip(Ip[okp], Jp[okp]))}
            idxs = np.nonzero(okp)[0]
            tested = nonzero = 0
            tries = 0
            while tested < a.tri_samples and tries < 50 * a.tri_samples:
                tries += 1
                i = int(Ip[idxs[rng.integers(len(idxs))]])
                lo = np.searchsorted(Ip, i, 'left')
                hi = np.searchsorted(Ip, i + 1, 'left')
                nb = [k for k in range(lo, hi) if okp[k]]
                if len(nb) < 2:
                    continue
                k1, k2 = sorted(rng.choice(nb, 2, replace=False).tolist(), key=lambda k: Jp[k])
                j, kk = int(Jp[k1]), int(Jp[k2])
                kjk = look.get((j, kk))
                if kjk is None:
                    continue
                kjk = idxs[kjk]
                tested += 1
                bad = any(np.any((vals[p][k1] + vals[p][kjk] - vals[p][k2]) % p) for p in fields)
                nonzero += int(bad)
            tri[str(t)] = dict(tested=tested, nonzero_boundary=nonzero)
        res['data_triangles'] = tri
        log('data triangles', tri)
    if a.no_segments:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1)
        log('wrote', a.out)
        return
    # 4. segment ranks
    counts = {}
    t0 = time.time()
    for (L, run, s) in starts:
        a0 = s - 1
        b0 = a0 + L
        lo = np.searchsorted(Ip, a0, 'left')
        hi = np.searchsorted(Ip, b0 - 1, 'left')
        sl = np.arange(lo, hi)
        sl = sl[(Jp[sl] < b0) & mapped[sl]]
        for t in ts:
            for mode in modes:
                if mode == 'cloud':
                    e = sl[Dp[sl] <= t]
                elif mode == 'split':
                    e = sl[(Dp[sl] <= t) | freecons[sl]]
                else:
                    e = sl[(Dp[sl] <= t) | (Jp[sl] == Ip[sl] + 1)]
                r = segment_rank(L, Ip[e] - a0, Jp[e] - a0, {p: vals[p][e] for p in fields}, fields)
                for p in fields:
                    key = (str(t), mode, p, L)
                    c = counts.setdefault(key, [0, 0, 0])
                    c[min(r[p], 2)] += 1
    log('segments done in %.0f s' % (time.time() - t0))
    # compare with the stored heatmap (package, F_2) and the compile step's counts
    stored = {}
    with open(P['heat1']) as f:
        rd = csv.reader(f)
        head = next(rd)
        for row in rd:
            stored[float(row[0])] = {int(L): int(v) for L, v in zip(head[1:], row[1:])}
    fin = {}
    if os.path.exists(FIN_COUNTS):
        with open(FIN_COUNTS) as f:
            for r in csv.DictReader(f):
                if r['lane'] == a.lane and r['experiment'] == a.exp and int(r['seed']) == a.seed:
                    fin[(round(float(r['t']), 9), r['source'], r['field'], r['mode'], int(r['segment_length']))] = int(r['rank1'])
    nseg = {L: sum(1 for s in starts if s[0] == L) for L in lengths}
    table = []
    for (t, mode, p, L), c in sorted(counts.items(), key=lambda kv: (float(kv[0][0]), kv[0][1], kv[0][2], kv[0][3])):
        tt = float(t)
        row = dict(t=tt, r=tt / 2, mode=mode, field=p, length=L, n_segments=nseg[L], rank0=c[0], rank1=c[1], rank_ge2=c[2])
        sk = [k for k in stored if abs(k - tt) < 1e-9]
        row['package_stored_F2'] = stored[sk[0]].get(L) if sk else None
        row['compile_rerun'] = fin.get((round(tt, 9), 'rerun', str(p), mode + '_corrected', L))
        table.append(row)
    res['table'] = table
    # onsets
    frac = {'rimless': 0.95, 'phi007': 0.95, 'phi_3': 0.95}[a.exp]
    ons = {}
    for t in ts:
        for mode in modes:
            for p in fields:
                rows = [r for r in table if abs(r['t'] - t) < 1e-12 and r['mode'] == mode and r['field'] == p]
                on = next((r['length'] for r in rows if r['rank1'] + r['rank_ge2'] >= frac * r['n_segments']), None)
                ons['t=%s %s F%d' % (t, mode, p)] = on
    res['onset_95'] = ons
    # agreement summaries
    dif_fin = [(r['t'], r['mode'], r['field'], r['length'], r['rank1'], r['compile_rerun']) for r in table
               if r['compile_rerun'] is not None and r['compile_rerun'] != r['rank1']]
    cmp_fin = sum(1 for r in table if r['compile_rerun'] is not None)
    dif_pkg = [(r['t'], r['field'], r['length'], r['rank1'], r['package_stored_F2']) for r in table
               if r['mode'] == 'curve' and r['field'] == 2 and r['package_stored_F2'] is not None and r['package_stored_F2'] != r['rank1']]
    cmp_pkg = sum(1 for r in table if r['mode'] == 'curve' and r['field'] == 2 and r['package_stored_F2'] is not None)
    res['compare_compile_rerun'] = dict(cells=cmp_fin, differ=len(dif_fin), first_differences=dif_fin[:20])
    res['compare_package_curve_F2'] = dict(cells=cmp_pkg, differ=len(dif_pkg), first_differences=dif_pkg[:20])
    log('onsets', ons)
    log('vs compile rerun: %d cells, %d differ; vs package (curve F2): %d cells, %d differ'
        % (cmp_fin, len(dif_fin), cmp_pkg, len(dif_pkg)))
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)
    log('wrote', a.out)


if __name__ == '__main__':
    main()
