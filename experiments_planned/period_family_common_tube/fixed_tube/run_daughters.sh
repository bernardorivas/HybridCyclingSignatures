#!/bin/bash
# Usage: run_daughters.sh <C> <Ctag> <R list label=value,...>
# Runs daughter_index.py on the daughters and the period-1 controls in the arm (C, R). Outputs under OUT/index_<Ctag>/.
set -euo pipefail
C=$1; CT=$2; RL=$3
OUT=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/period_family_common_tube_2026-11-17/fixed_tube_2026-11-18
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=1
run() { # base m outname
  if [ -e "$OUT/index_$CT/$3.json" ]; then echo "exists, skipped: $3"; return; fi
  echo "=== $3"
  $PY $HERE/daughter_index.py --Q-points $OUT/tube_C1/Q_points.csv --Q-phase $OUT/tube_C1/Q_phase.csv --lift-base $1 --m $2 --C $C --R "$RL" --out $OUT/index_$CT/$3.json
}
L5=$OUT/lifts_spacing0p005; L10=$OUT/lifts_spacing0p01
run $L5/psi_compass_slope4p75_period2_spacing0p005 2 period2_spacing0p005
run $L5/psi_compass_slope5p00_period4_spacing0p005 4 period4_spacing0p005
run $L10/psi_compass_slope5p02_period8_spacing0p01 8 period8_spacing0p01
run $L5/psi_compass_slope5p02_period8_spacing0p005 8 period8_spacing0p005
for s in 4p00 4p75 5p00 5p02 5p20; do run $L5/psi_compass_slope${s}_period1_spacing0p005 1 period1_slope${s}_spacing0p005; done
echo done
