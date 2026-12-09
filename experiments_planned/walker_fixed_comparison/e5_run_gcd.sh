#!/bin/bash
# segment_gcd.jl (unmodified) for each E5 run and rule with a prepared analysis folder (protocol Step 3).
# Usage: e5_run_gcd.sh <root> <name> [<name> ...]   (sequential). Waits for 3 GB of free memory.
set -o pipefail
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
J="/home/bernardo/.juliaup/bin/julia --project=$CODE/period_doubling/julia"
W=$CODE/experiments_planned/walker_fixed_comparison/segment_gcd.jl
PY=$CODE/.venv/bin/python
ROOT=$1; shift
for run in "$@"; do
  a=$ROOT/$run/analysis
  npos=$($PY -c "import json;print(json.load(open('$ROOT/$run/reference/reference_meta.json'))['latent_dim'])")
  for rule in primary secondary; do
    [ -f $a/$rule/f.csv ] || { echo "no f.csv for $run $rule"; continue; }
    tmax=$($PY -c "import json;print(json.load(open('$a/prepare_meta.json'))['rules']['$rule']['tmax'])")
    while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 3 ]; do echo "waiting for memory $(date -Iseconds)"; sleep 60; done
    $J $W $a/lift_points.csv $npos 0.3 $a/$rule/f.csv $a/segments.csv $tmax $a/$rule/gcd.csv
  done
done
echo "gcd lane done $(date -Iseconds)"
