#!/usr/bin/env python3
"""Review of the E5 note (2026-11-19): compare the reviewer's bounds and beta_1 (bounds/*.json from
e5final_review_indep.py --beta-only) with the compile step's summary/runs.csv, and label each bound
pair with its class from the watcher's ground-truth edge file (labels only).
Usage: e5final_review_tables.py OUT.csv
"""
import csv
import json
import os
import sys

AUD = '/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18'
REV = AUD + '/E5_final_2026-11-19/review_2026-11-19'
RUNS = AUD + '/E5_final_2026-11-19/summary/runs.csv'


def main():
    out = sys.argv[1]
    if os.path.exists(out):
        sys.exit('refusing to overwrite ' + out)
    comp = {}
    with open(RUNS) as f:
        for r in csv.DictReader(f):
            comp[(r['lane'], r['experiment'], int(r['seed']))] = r
    rows = []
    for lane in ('matched_gpu', 'matched_cpu'):
        for exp in ('rimless', 'phi007', 'phi_3'):
            for s in range(1, 6):
                b = json.load(open('%s/bounds/%s_%s_seed%d.json' % (REV, lane, exp, s)))
                c = comp[(lane, exp, s)]
                i = b['bound_pair_1based'][0]
                cls = ''
                ef = '%s/E5/%s/%s/seed_%03d/audit/edges_stride1.csv' % (AUD, lane, exp, s)
                with open(ef) as f:
                    for e in csv.DictReader(f):
                        if int(e['i']) == i:
                            cls = e['class'] + ('/' + e['subclass'] if e['subclass'] else '')
                            break
                rows.append(dict(lane=lane, exp=exp, seed=s, h=b['bound_h'], h_compile=float(c['bound_h']),
                                 h_diff=b['bound_h'] - float(c['bound_h']), h_over_2=b['h_over_2'], t1=b['t1'],
                                 t1_compile=float(c['t1']), t1_minus_h=b['t1_minus_h'], part=b['bound_part'],
                                 pos_part=b['bound_position_part'], dir_part=b['bound_direction_part'], pair=i, pair_class=cls,
                                 class_compile=c['bound_class'], beta1_F2=b['beta1_F2'], beta1_F43=b['beta1_F43'],
                                 beta1_compile=c['beta1_Y_package'], Y='%d/%d/%d' % (b['Y_boxes'], b['Y_edges'], b['Y_triangles']),
                                 Y_compile=c['Y_boxes_edges_triangles'], Y_components=b['Y_components'],
                                 consecutive_ge_stored_t=b['consecutive_ge_stored_t'], violations_compile=c['stored_violations'],
                                 consecutive_box_distance=json.dumps(b['consecutive_box_distance_counts'])))
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    bad = [r for r in rows if abs(r['h_diff']) > 1e-12 or abs(r['t1'] - r['t1_compile']) > 1e-12
           or str(r['beta1_F2']) != r['beta1_compile'] or r['Y'] != r['Y_compile']
           or str(r['consecutive_ge_stored_t']) != r['violations_compile']]
    for r in rows:
        print('%s %-7s %d h=%.6f (%+.1e) h/2=%.4f t1=%.4f t1-h=%.4f %s part (pos %.4f dir %.4f) pair %d %s | compile %s | b1 %d,%d (%s) Y %s comps %d ge_t %d (%s) boxdist %s' % (
            r['lane'], r['exp'], r['seed'], r['h'], r['h_diff'], r['h_over_2'], r['t1'], r['t1_minus_h'], r['part'], r['pos_part'],
            r['dir_part'], r['pair'], r['pair_class'], r['class_compile'], r['beta1_F2'], r['beta1_F43'], r['beta1_compile'], r['Y'],
            r['Y_components'], r['consecutive_ge_stored_t'], r['violations_compile'], r['consecutive_box_distance']))
    print('rows differing from the compile step:', len(bad))


if __name__ == '__main__':
    main()
