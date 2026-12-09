#!/usr/bin/env bash
# Independent review of the E2 F_43 rerun: runs f43_e2_review_ranks.jl on the cells named as arguments,
# with the inputs of f43_2026-11-19/cells.json. Usage: f43_e2_review_run.sh FIELDS MAPS cell1 [cell2 ...]
set -euo pipefail
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HERE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned
OUT=$HERE/outputs/exact_suspension_control_2026-11-17/f43_2026-11-19/review_independent
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
JL="/home/bernardo/.juliaup/bin/julia --project=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/period_doubling/julia"
FIELDS=$1; MAPS=$2; shift 2
mkdir -p "$OUT"
for cell in "$@"; do
  if [ -e "$OUT/$cell.ranks.csv" ]; then echo "exists: $OUT/$cell.ranks.csv"; continue; fi
  read -r P T S B SB TH < <($PY -I -c "
import json,sys
c=json.load(open('$HERE/outputs/exact_suspension_control_2026-11-17/f43_2026-11-19/cells.json'))['cells']['$cell']
print(c['positions'],c['tangents'],c['starts'],c['boxsize'],c['sb_radius'],','.join(repr(t) for t in c['thresholds']))")
  echo "== $cell (boxsize $B, thresholds $TH) $(date)"
  /usr/bin/time -f "%e s, %M kB" $JL $HERE/f43_e2_review_ranks.jl --positions "$P" --tangents "$T" --starts "$S" \
    --boxsize "$B" --sb-radius "$SB" --thresholds "$TH" --fields "$FIELDS" --maps "$MAPS" --modes curve,cloud \
    --out "$OUT/$cell.ranks.csv.part" --betti-out "$OUT/$cell.betti.txt"
  mv "$OUT/$cell.ranks.csv.part" "$OUT/$cell.ranks.csv"
done
echo "EXIT 0 $(date)"
