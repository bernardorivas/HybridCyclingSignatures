#!/usr/bin/env python3
"""Completeness check for the review of the E5 note (2026-11-19), written from scratch.

Reads the plans, outcomes, stage markers, run folders and the watcher index, and
checks: 50 of 50 stages done per lane with markers; model.pt and config.json for
every training stage, with the config seed equal to the training seed; the lift
sample counts; the signature outputs and their metadata against the plan's
arguments; the segment starts identical over seeds, lanes and the archived run;
the watcher's E5 rows. Usage: e5final_review_complete.py OUT.json
"""
import csv
import hashlib
import json
import os
import sys

ROOT = '/home/bernardo/Work/Projects/hybrid-cycling-signatures/code'
OUTS = ROOT + '/experiments_planned/outputs'
LANES = {'matched_gpu': 'multiseed_matched_2026-11-17', 'matched_cpu': 'multiseed_matched_cpu_2026-11-17'}
ARCH = {'rimless': ROOT + '/chyll_v2/cycling_signature/data/rimless_wheel/subsegments_chyll_v2_phaseB_diff_segment_starts.csv',
        'phi007': ROOT + '/chyll_v2/cycling_signature/data/compass_gait_phi007/subsegments_chyll_v2_compass_phaseA_segment_starts.csv',
        'phi_3': ROOT + '/period_doubling/data/compass_gait_latent/signatures/subsegments_compass_period8_segment_starts.csv'}
BASES = {'rimless': 'rimless_seed_{s:03d}', 'phi007': 'compass_phi007_seed_{s:03d}', 'phi_3': 'compass_period8'}
NSAMP = {'rimless': 960, 'phi007': 1260, 'phi_3': 24257}
WATCH = OUTS + '/curve_hypothesis_audit_2026-11-18/E5/index.csv'


def sha(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def rows(path):
    with open(path) as f:
        return [tuple(r) for r in csv.reader(f)]


def main():
    out = sys.argv[1]
    if os.path.exists(out):
        sys.exit('refusing to overwrite ' + out)
    res = {'problems': []}
    P = res['problems']
    starts_hash = {}
    for lane, d in LANES.items():
        base = os.path.join(OUTS, d)
        plan = json.load(open(base + '/matched-plan.json'))
        outc = json.load(open(base + '/matched-outcomes.json'))
        st = [s for v in outc.values() for s in v]
        done = sum(1 for s in st if s['status'] == 'done')
        markers = sorted(os.listdir(base + '/_stages'))
        res[lane] = dict(plan_stages=len(plan['plan']), outcome_stages=len(st), done=done, markers=len(markers),
                         julia_seed=plan['julia_seed'], device=plan['device'])
        if not (len(plan['plan']) == len(st) == done == len(markers) == 50):
            P.append('%s: stage counts %s' % (lane, res[lane]))
        sig = {}
        for s in plan['plan']:
            exp, seed, stage, argv = s['experiment'], s['seed'], s['stage'], s['argv']
            sd = os.path.join(base, exp, 'seed_%03d' % seed)
            if stage.startswith('train'):
                if exp == 'phi_3':
                    rd = os.path.join(sd, 'runs', 'compass_gait_phi_3_5.02deg')
                elif exp == 'rimless':
                    rd = os.path.join(sd, 'phase_a' if stage == 'train_phase_a' else 'phase_b')
                else:
                    rd = os.path.join(sd, 'run')
                ok = os.path.isfile(rd + '/model.pt') and os.path.isfile(rd + '/config.json')
                if not ok:
                    P.append('%s %s %d %s: missing model or config in %s' % (lane, exp, seed, stage, rd))
                    continue
                cfg = json.load(open(rd + '/config.json'))
                if cfg.get('seed') != seed:
                    P.append('%s %s %d %s: config seed %s' % (lane, exp, seed, stage, cfg.get('seed')))
                dev = cfg.get('device')
                res.setdefault('train_devices', {}).setdefault(lane, set()).add(str(dev))
            if stage == 'signature':
                lift = os.path.join(sd, 'lift')
                b = BASES[exp].format(s=seed)
                sub = os.path.join(lift, 'subsegments_' + b)
                need = [sub + x for x in ['_metadata.txt', '_birth_summary.csv', '_segment_starts.csv', '_rank_at_radius.csv']
                        + ['_rank_heatmap_rank%d.csv' % k for k in range(4)]]
                need += [os.path.join(lift, b + '_positions.csv'), os.path.join(lift, b + '_tangents.csv')]
                miss = [x for x in need if not os.path.isfile(x)]
                if miss:
                    P.append('%s %s %d: missing %s' % (lane, exp, seed, miss))
                    continue
                meta = dict(l.rstrip('\n').split('=', 1) for l in open(sub + '_metadata.txt') if '=' in l)
                ar = {}
                for i, t in enumerate(argv):
                    if t.startswith('--') and i + 1 < len(argv):
                        ar[t] = argv[i + 1]
                lo, step, hi = [int(x) for x in ar['--segment-lengths'].split(':')]
                checks = {'boxsize': float(meta['boxsize']) == float(ar['--boxsize']),
                          'sb_radius': float(meta['sb_radius']) == float(ar['--sb-radius']),
                          'lengths': [int(x) for x in meta['segment_lengths'].split(',')] == list(range(lo, hi + 1, step)),
                          'n_runs': int(meta['n_runs']) == int(ar['--n-runs']),
                          'seed': int(meta['seed']) == int(ar['--seed']) == 20260512,
                          'r_max': float(meta['r_max']) == float(ar['--r-max']),
                          'eval': float(meta['eval_radius']) == float(ar['--eval-radius']),
                          'samples': int(meta['samples']) == NSAMP[exp]}
                npos = sum(1 for _ in open(os.path.join(lift, b + '_positions.csv')))
                ntan = sum(1 for _ in open(os.path.join(lift, b + '_tangents.csv')))
                checks['positions_rows'] = npos == NSAMP[exp]
                checks['tangents_rows'] = ntan == NSAMP[exp]
                bad = [k for k, v in checks.items() if not v]
                if bad:
                    P.append('%s %s %d: metadata mismatch %s' % (lane, exp, seed, bad))
                sig[(exp, seed)] = sub + '_segment_starts.csv'
                starts_hash.setdefault(exp, {})['%s/%d' % (lane, seed)] = sha(sub + '_segment_starts.csv')
        res[lane]['signature_runs'] = len(sig)
    res['train_devices'] = {k: sorted(v) for k, v in res.get('train_devices', {}).items()}
    # starts
    res['starts'] = {}
    for exp, hs in starts_hash.items():
        uniq = sorted(set(hs.values()))
        any_path = os.path.join(OUTS, LANES['matched_gpu'], exp, 'seed_001', 'lift',
                                'subsegments_' + BASES[exp].format(s=1) + '_segment_starts.csv')
        mine = rows(any_path)
        arch = rows(ARCH[exp])
        # compare (length, run, start) row by row, header aside
        same = mine[1:] == arch[1:]
        res['starts'][exp] = dict(n_runs=len(hs), distinct_sha256=len(uniq), rows=len(mine) - 1,
                                  archived_rows=len(arch) - 1, header=list(mine[0]), archived_header=list(arch[0]),
                                  equal_to_archived_row_by_row=same)
        if len(uniq) != 1 or not same:
            P.append('starts %s: distinct %d, equal to archived %s' % (exp, len(uniq), same))
    # watcher
    with open(WATCH) as f:
        w = [r for r in csv.DictReader(f) if r['family'] == 'E5']
    res['watcher'] = dict(rows=len(w), done=sum(r['status'] == 'done' for r in w),
                          runs=len(set((r['lane'], r['experiment'], r['seed']) for r in w)),
                          kinds=sorted(set(r['radius_kind'] for r in w)),
                          last_finished=max(r['finished'] for r in w))
    with open(out, 'w') as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
