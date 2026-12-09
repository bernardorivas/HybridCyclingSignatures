#!/usr/bin/env python3
"""Review of the E5 note (2026-11-19): why beta_1(Y) = 0 for canonical compass seed 1.

For each consecutive pair whose endpoint boxes are at Chebyshev distance >= 2, report its class
(watcher edge file, labels only), its d_C parts, and the shortest path length between the two
boxes in the 1-skeleton of Y (unrestricted breadth-first search). Then add to the box set the
boxes met by the straight paths of these consecutive pairs (dense sampling, as in
e5final_review_indep.py) and recompute beta_1 over F_2 and F_43. Usage:
  e5final_review_seed1.py --lane matched_gpu --exp phi007 --seed 1 --out OUT.json
"""
import argparse
import csv
import json
import os
import sys
from collections import deque

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e5final_review_indep as R  # noqa: E402

AUD = '/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18'


def bfs_len(cov, a, b):
    dist = {a: 0}
    dq = deque([a])
    while dq:
        x = dq.popleft()
        if x == b:
            return dist[x]
        for y in cov.nbrs[x]:
            if y not in dist:
                dist[y] = dist[x] + 1
                dq.append(y)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--lane', required=True)
    ap.add_argument('--exp', default='phi007')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit('refusing to overwrite ' + a.out)
    P = R.paths(a.lane, a.exp, a.seed)
    meta = R.read_meta(P['meta'])
    b, sb = float(meta['boxsize']), float(meta['sb_radius'])
    X = np.loadtxt(P['pos'])
    U = np.loadtxt(P['tan'])
    U = U / np.sqrt((U ** 2).sum(axis=1, keepdims=True))
    n = len(X)
    cls = {}
    with open('%s/E5/%s/%s/seed_%03d/audit/edges_stride1.csv' % (AUD, a.lane, a.exp, a.seed)) as f:
        for r in csv.DictReader(f):
            cls[int(r['i'])] = r['class'] + ('/' + r['subclass'] if r['subclass'] else '')
    cov = R.Cover(X, U, b, sb)
    res = dict(lane=a.lane, exp=a.exp, seed=a.seed, Y_boxes=cov.m, Y_components=cov.ncomp)
    res['beta1_Y'] = {p: cov.cocycle(p)[0] for p in (2, 43)}
    I = np.arange(n - 1)
    dc, dp, du = R.dist_pairs(X, U, b * sb, I, I + 1)
    bi, bj = cov.sample_box[:-1], cov.sample_box[1:]
    bd = cov.CH[bi, bj]
    far = np.nonzero(bd >= 2)[0]
    rows = []
    extra = set()
    for k in far.tolist():
        uti = U[k] / np.abs(U[k]).max()
        utj = U[k + 1] / np.abs(U[k + 1]).max()
        l = np.linspace(0, 1, 4096)[:, None]
        pos = ((1 - l) * X[k] + l * X[k + 1]) / b
        w = (1 - l) * uti + l * utj
        B = np.rint(np.hstack([pos, sb * w / np.abs(w).max(axis=1, keepdims=True)])).astype(np.int64)
        missing = [tuple(r) for r in np.unique(B, axis=0).tolist() if tuple(r) not in cov.index]
        extra.update(missing)
        rows.append(dict(pair_1based=[k + 1, k + 2], cls=cls.get(k + 1), d_C=float(dc[k]), position_part=float(dp[k]),
                         direction_part=float(du[k]), box_distance=int(bd[k]),
                         path_length_in_Y=bfs_len(cov, int(bi[k]), int(bj[k])), boxes_on_segment_not_in_Y=len(missing)))
    res['consecutive_box_distance_ge2'] = rows
    # augmented cover: Y plus the boxes on the straight paths of these consecutive pairs
    Yb = np.vstack([cov.Y, np.array(sorted(extra), dtype=np.int64)]) if extra else cov.Y
    # rebuild the complex on the augmented box set with the same construction (box centers as points;
    # with sb_radius = 1 every direction box has a coordinate +-1, so it maps to itself)
    d = X.shape[1]
    aug = R.Cover(Yb[:, :d] * b, Yb[:, d:].astype(float), b, sb)
    ok = (aug.m == len(np.unique(Yb, axis=0)))
    res['augmented'] = dict(boxes_added=len(extra), boxes=aug.m, rebuilt_box_set_equal=bool(ok),
                            components=aug.ncomp, beta1={p: aug.cocycle(p)[0] for p in (2, 43)})
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
