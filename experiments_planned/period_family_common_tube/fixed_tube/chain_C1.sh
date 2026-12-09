#!/bin/bash
# Waits for the two C = 1 Rips barcodes of Q, records R by the preregistered rule (record_R.py), then runs the daughter index in the C = 1 arm and writes the tables.
set -euo pipefail
OUT=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/period_family_common_tube_2026-11-17/fixed_tube_2026-11-18
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
HERE=$(cd "$(dirname "$0")" && pwd)
export OMP_NUM_THREADS=1
until [ -e $OUT/tube_C1/bars_Q_C1_F2.csv ] && [ -e $OUT/tube_C1/bars_Q_C1_F3.csv ]; do sleep 60; done
echo "barcodes present $(date)"
until [ $(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) -ge 4 ]; do echo "waiting for memory $(date)"; sleep 120; done
[ -e $OUT/tube_C1/R_record.json ] || $PY $HERE/record_R.py --Q-points $OUT/tube_C1/Q_points.csv --Q-phase $OUT/tube_C1/Q_phase.csv --bars-F2 $OUT/tube_C1/bars_Q_C1_F2.csv --bars-F3 $OUT/tube_C1/bars_Q_C1_F3.csv --C 1.0 --T 1.7303573688333964 --out $OUT/tube_C1/R_record.json
RL=$($PY -c "import json; r=json.load(open('$OUT/tube_C1/R_record.json'))['radii']; print(','.join(f'{k}={v[\"R\"]!r}' for k,v in r.items()))")
echo "radii: $RL"
$HERE/run_daughters.sh 1.0 C1 "$RL"
$PY $HERE/make_tables.py > /dev/null && echo "tables written"
echo "chain done $(date)"
