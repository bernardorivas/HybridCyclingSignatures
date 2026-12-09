#!/bin/bash
# Cech (and Rips, for information) barcodes over F_2 and F_43, R_cap = 1.0, of the E5 reference sets, with the
# unmodified cech_h1.jl (protocol Step 2). Usage: e5_run_barcodes.sh <root> <name> [<name> ...]   (sequential)
# <root>: .../walker_fixed_comparison_E5_2026-11-19/runs or .../validation. Waits for 3 GB of free memory.
set -o pipefail
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
J="/home/bernardo/.juliaup/bin/julia --project=$CODE/period_doubling/julia"
W=$CODE/experiments_planned/walker_fixed_comparison/cech_h1.jl
PY=$CODE/.venv/bin/python
ROOT=$1; shift
for run in "$@"; do
  ref=$ROOT/$run/reference
  npos=$($PY -c "import json;print(json.load(open('$ref/reference_meta.json'))['latent_dim'])")
  mkdir -p $ROOT/$run/barcodes
  for mode in cech rips; do
    for p in 43 2; do
      while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 3 ]; do echo "waiting for memory $(date -Iseconds)"; sleep 60; done
      $J $W $ref/reference_points.csv $npos 0.3 1.0 $p $mode $ROOT/$run/barcodes/${mode}_F${p}_Rcap1.csv
    done
  done
done
echo "lane done $(date -Iseconds)"
