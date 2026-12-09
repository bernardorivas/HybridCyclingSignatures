#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
S=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/curve_hypothesis_audit/families/e5final_review_indep.py
OUT=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E5_final_2026-11-19/review_2026-11-19
echo "=== start $(date)"
echo "=== phi_3 gpu seed 3, t1, lengths <= 100 ($(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) GB available)"
nice -n 10 $PY -I $S --lane matched_gpu --exp phi_3 --seed 3 --thresholds t1 --fields 2,43 --modes cloud --max-length 100 --out $OUT/matched_gpu_phi_3_seed3_t1_L100.json
echo "=== exit $? $(date +%T)"
echo "=== phi_3 gpu seed 3, stored t = 0.1125, all lengths ($(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) GB available)"
nice -n 10 $PY -I $S --lane matched_gpu --exp phi_3 --seed 3 --thresholds 0.1125 --fields 2,43 --modes cloud,curve --out $OUT/matched_gpu_phi_3_seed3_stored.json
echo "=== exit $? $(date +%T)"
echo "=== done $(date)"
