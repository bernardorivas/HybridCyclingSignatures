#!/bin/bash
# Čech (and Rips, for information) barcodes of the reference sets over F_2 and F_43, R_cap = 1.0.
# Usage: run_barcodes.sh <run> [<run> ...]   (one lane, sequential)
set -o pipefail
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
OUT=$CODE/experiments_planned/outputs/walker_fixed_comparison_2026-11-18
J="/home/bernardo/.juliaup/bin/julia --project=$CODE/period_doubling/julia"
W=$CODE/experiments_planned/walker_fixed_comparison/cech_h1.jl
for run in "$@"; do
  ref=$OUT/$run/reference
  npos=$(/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python -c "import json;print(json.load(open('$ref/reference_meta.json'))['latent_dim'])")
  mkdir -p $OUT/$run/barcodes
  for mode in cech rips; do
    for p in 43 2; do
      $J $W $ref/reference_points.csv $npos 0.3 1.0 $p $mode $OUT/$run/barcodes/${mode}_F${p}_Rcap1.csv
    done
  done
done
echo "lane done $(date -Iseconds)"
