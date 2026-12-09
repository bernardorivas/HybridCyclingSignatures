#!/usr/bin/env bash
# Curve hypothesis audit, family E2: follow-up with the corrected edge map.
#
# Waits until the tmux session of the main chain (default cha-e2-chain) has ended. Then, for every run of
# the queue whose T3 ran with the literal edge map only and reported edges whose annotation differs
# between the literal and the corrected map, runs T3 again with the corrected map (modes curve, split,
# cloud) into <out>/<run>__corrected_map/ through run_audit.py, from a copy of the run's descriptor with
# that label and edge_maps "corrected". E2_summarize.py reads these folders as the corrected variants of
# the run. One run at a time; waits while less than 3 GB of memory is available.
#
#   bash E2_corrected_followup.sh [queue file] [session to wait for]
set -o pipefail
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
TOOLS=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/curve_hypothesis_audit
DESC=$TOOLS/families/E2_descriptors
OUT=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E2
QUEUE=${1:-$DESC/queue.txt}
WAIT_FOR=${2:-cha-e2-chain}
cd "$TOOLS" || exit 1

while tmux has-session -t "$WAIT_FOR" 2>/dev/null; do sleep 60; done
echo "[$(date +%T)] $WAIT_FOR has ended; checking runs"

mapfile -t RUNS < <(grep -v '^\s*$' "$QUEUE")
for run in "${RUNS[@]}"; do
  ms="$OUT/$run/T3/modes_summary.json"
  [ -f "$ms" ] || continue
  need=$("$PY" -c "
import json, sys
d = json.load(open('$ms'))
print('yes' if 'corrected' not in d['edge_maps'] and d['n_edges_annotation_differs_between_maps'] > 0 else 'no')
" < /dev/null)
  [ "$need" = "yes" ] || continue
  label="${run}__corrected_map"
  if [ -f "$OUT/$label/audit_summary.json" ]; then
    echo "[$(date +%T)] skip $label (done)"
    continue
  fi
  "$PY" -c "
import json
d = json.load(open('$DESC/$run.json'))
d['label'] = '$label'
d['edge_maps'] = 'corrected'
d['package_check'] = 0
json.dump(d, open('$DESC/$label.json', 'w'), indent=2)
" < /dev/null
  while true; do
    avail=$(free -g | awk '/^Mem:/{print $7}')
    [ "$avail" -ge 3 ] && break
    echo "[$(date +%T)] waiting: $avail GB available"; sleep 60
  done
  force=""
  [ -d "$OUT/$label" ] && force="--force"
  echo "[$(date +%T)] start $label"
  t0=$(date +%s)
  "$PY" run_audit.py --descriptor "$DESC/$label.json" --out-root "$OUT" $force < /dev/null
  echo "[$(date +%T)] end $label: exit $? after $(( $(date +%s) - t0 )) s"
done
echo "[$(date +%T)] follow-up finished"
