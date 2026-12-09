#!/usr/bin/env python3
"""E5b final (2026-11-19): the cover diagnostics of e5final_review_seed1.py (E5 review), for E5b runs.

For each consecutive pair whose endpoint boxes are at Chebyshev distance >= 2: its class (watcher edge file),
its d_C parts, and the shortest path length between the two boxes in the 1-skeleton of Y (unrestricted
breadth-first search). Then the boxes met by the straight paths of these pairs are added to the box set and
beta_1 is recomputed over F_2 and F_43. The cover, the metric and the cocycle computation are those of
e5final_review_indep.py (imported, not modified), which shares no code with the package or the audit tools.

  e5bfinal_cover_cause.py --lane encoder_only_e5_weights --exp phi007 --seed 2 --out OUT.json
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
import e5bfinal_driver as DRV  # noqa: E402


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
    ap.add_argument('--exp', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        sys.exit('refusing to overwrite ' + a.out)
    I0 = DRV.run_info(a.lane, a.exp, a.seed)
    b, sb = float(I0['boxsize']), float(I0['sb_radius'])
    X = np.loadtxt(I0['positions'])
    U = np.loadtxt(I0['tangents'])
    U = U / np.sqrt((U ** 2).sum(axis=1, keepdims=True))
    n = len(X)
    cls = {}
    with open(I0['edges']) as f:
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
    Yb = np.vstack([cov.Y, np.array(sorted(extra), dtype=np.int64)]) if extra else cov.Y
    d = X.shape[1]
    aug = R.Cover(Yb[:, :d] * b, Yb[:, d:].astype(float), b, sb)
    ok = (aug.m == len(np.unique(Yb, axis=0)))
    res['augmented'] = dict(boxes_added=len(extra), boxes=aug.m, rebuilt_box_set_equal=bool(ok),
                            components=aug.ncomp, beta1={p: aug.cocycle(p)[0] for p in (2, 43)})
    with open(a.out, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != 'consecutive_box_distance_ge2'}, indent=1))
    for r in rows:
        print(r)


if __name__ == '__main__':
    main()
