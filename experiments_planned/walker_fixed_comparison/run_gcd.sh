#!/bin/bash
# segment_gcd.jl for each run and rule with a prepared analysis folder. Usage: run_gcd.sh <run> [<run> ...]
set -o pipefail
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
OUT=$CODE/experiments_planned/outputs/walker_fixed_comparison_2026-11-18
J="/home/bernardo/.juliaup/bin/julia --project=$CODE/period_doubling/julia"
W=$CODE/experiments_planned/walker_fixed_comparison/segment_gcd.jl
PY=$CODE/.venv/bin/python
for run in "$@"; do
  a=$OUT/$run/analysis
  npos=$($PY -c "import json;print(json.load(open('$OUT/$run/reference/reference_meta.json'))['latent_dim'])")
  for rule in primary secondary; do
    [ -f $a/$rule/f.csv ] || { echo "no f.csv for $run $rule"; continue; }
    tmax=$($PY -c "import json;print(json.load(open('$a/prepare_meta.json'))['rules']['$rule']['tmax'])")
    $J $W $a/lift_points.csv $npos 0.3 $a/$rule/f.csv $a/segments.csv $tmax $a/$rule/gcd.csv
  done
done
echo "gcd lane done $(date -Iseconds)"
