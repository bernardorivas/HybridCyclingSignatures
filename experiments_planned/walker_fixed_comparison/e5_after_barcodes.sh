#!/bin/bash
# Stages after the barcodes, for the validation runs and the 20 E5 runs. At most two compute processes at a time.
# Every Y.json (select) is written before any stored lift is read (prepare). Usage: e5_after_barcodes.sh
set -eo pipefail
export OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
PY=$CODE/.venv/bin/python
DRV=$CODE/experiments_planned/walker_fixed_comparison/e5_driver.py
G=$CODE/experiments_planned/walker_fixed_comparison/e5_run_gcd.sh
O=$CODE/experiments_planned/outputs/walker_fixed_comparison_E5_2026-11-19
cd $CODE
echo "select $(date -Iseconds)"; $PY $DRV select val all
echo "prepare $(date -Iseconds)"; $PY $DRV prepare val all
echo "gcd $(date -Iseconds)"
( bash $G $O/validation rimless_diff compass_diff && bash $G $O/runs gpu_rimless_seed1 gpu_rimless_seed2 gpu_rimless_seed3 gpu_rimless_seed4 gpu_rimless_seed5 gpu_phi007_seed1 gpu_phi007_seed2 gpu_phi007_seed3 gpu_phi007_seed4 gpu_phi007_seed5 ) > ~/runs/hcs/e5fx-gcdA.log 2>&1 &
pa=$!
bash $G $O/runs cpu_rimless_seed1 cpu_rimless_seed2 cpu_rimless_seed3 cpu_rimless_seed4 cpu_rimless_seed5 cpu_phi007_seed1 cpu_phi007_seed2 cpu_phi007_seed3 cpu_phi007_seed4 cpu_phi007_seed5 > ~/runs/hcs/e5fx-gcdB.log 2>&1
wait $pa
echo "summarize $(date -Iseconds)"; $PY $DRV summarize val all
echo "validate $(date -Iseconds)"; $PY $DRV validate
echo "box $(date -Iseconds)"; $PY $DRV box all
echo "checks $(date -Iseconds)"; $PY $DRV checks val all
echo "tables $(date -Iseconds)"; $PY $CODE/experiments_planned/walker_fixed_comparison/e5_tables.py > $O/tables_stdout.txt
echo "all done $(date -Iseconds)"
