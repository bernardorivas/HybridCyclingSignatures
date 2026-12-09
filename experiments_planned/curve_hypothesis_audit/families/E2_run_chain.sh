#!/usr/bin/env bash
# Curve hypothesis audit, family E2: runs run_audit.py (T2, T1, T3) for every descriptor named in a
# queue file, one run at a time (one Python and one Julia process), and then independent_checks.jl
# for the runs that have an <run>.indep.args file. Skips runs whose audit_summary.json exists.
# Waits while less than 3 GB of memory is available.
#
#   bash E2_run_chain.sh [queue file]
set -o pipefail
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
JL=/home/bernardo/.juliaup/bin/julia
PROJ=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling/julia
TOOLS=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/curve_hypothesis_audit
DESC=$TOOLS/families/E2_descriptors
OUT=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E2
QUEUE=${1:-$DESC/queue.txt}
cd "$TOOLS" || exit 1

wait_memory() {
  while true; do
    avail=$(free -g | awk '/^Mem:/{print $7}')
    [ "$avail" -ge 3 ] && return 0
    echo "[$(date +%T)] waiting: $avail GB available"
    sleep 60
  done
}

mapfile -t RUNS < <(grep -v '^\s*$' "$QUEUE")
for run in "${RUNS[@]}"; do
  if [ -f "$OUT/$run/audit_summary.json" ]; then
    echo "[$(date +%T)] skip $run (audit_summary.json exists)"
  else
    wait_memory
    force=""
    [ -d "$OUT/$run" ] && force="--force"
    echo "[$(date +%T)] start $run"
    t0=$(date +%s)
    "$PY" run_audit.py --descriptor "$DESC/$run.json" --out-root "$OUT" $force < /dev/null
    st=$?
    echo "[$(date +%T)] end $run: exit $st after $(( $(date +%s) - t0 )) s"
  fi
  if [ -f "$DESC/$run.indep.args" ] && [ -f "$OUT/$run/T3/modes_summary.json" ] && [ ! -f "$OUT/$run/independent_check.json" ]; then
    wait_memory
    mapfile -t IARGS < "$DESC/$run.indep.args"
    echo "[$(date +%T)] independent check $run"
    t0=$(date +%s)
    "$JL" --project="$PROJ" independent_checks.jl "${IARGS[@]}" < /dev/null > "$OUT/$run/independent_check.log" 2>&1
    st=$?
    echo "[$(date +%T)] independent check $run: exit $st after $(( $(date +%s) - t0 )) s; $(grep -E '^segments:' "$OUT/$run/independent_check.log")"
  fi
done
echo "[$(date +%T)] chain finished"
