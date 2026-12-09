#!/usr/bin/env bash
# Independent review (2026-11-19): the reviewer's Čech barcodes over F_2 and F_43, truncated at min(1, R_P) of the
# reviewer's own reference set, for the runs given as arguments, one after the other, single-threaded.
# Usage (from code/): bash experiments_planned/walker_fixed_comparison/e5_review_run_cech.sh <run> [<run> ...]
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REV="$HERE/../outputs/walker_fixed_comparison_E5_2026-11-19/review_2026-11-19"
JL=/home/bernardo/.juliaup/bin/julia
PROJ=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling/julia
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
export JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for run in "$@"; do
  d="$REV/$run"
  read -r npos T < <("$PY" -I -c "
import json, numpy as np
r = json.load(open('$d/my_reference.json'))
q = np.loadtxt('$d/my_reference_points.csv')
print(q.shape[1] // 2, repr(min(1.0, r['R_P'])))")
  echo "== $run npos=$npos T=$T $(date -Iseconds)"
  "$JL" --project="$PROJ" "$HERE/e5_review_cech.jl" "$d/my_reference_points.csv" "$npos" 0.3 "$T" 2,43 "$d/my_cech"
done
echo "lane done $(date -Iseconds)"
