#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
S=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/curve_hypothesis_audit/families/e5final_review_indep.py
OUT=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E5_final_2026-11-19/review_2026-11-19
mem() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
echo "=== start $(date)"
for lane in matched_gpu matched_cpu; do
echo "=== phi007 $lane seed 1: map all pairs with d_C <= 0.5, no segments ($(mem) GB) $(date +%T)"
nice -n 10 $PY -I $S --lane $lane --exp phi007 --seed 1 --thresholds 0.5 --band 1260 --no-segments --out $OUT/${lane}_phi007_seed1_edgemap.json
echo "=== exit $? $(date +%T)"
done
echo "=== done $(date)"
