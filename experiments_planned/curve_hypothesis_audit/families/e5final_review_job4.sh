#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
S=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/curve_hypothesis_audit/families/e5final_review_indep.py
OUT=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E5_final_2026-11-19/review_2026-11-19
echo "=== start $(date)"
echo "=== phi_3 cpu seed 3, t1, all lengths, cloud ($(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) GB available)"
nice -n 10 $PY -I $S --lane matched_cpu --exp phi_3 --seed 3 --thresholds t1 --fields 2,43 --modes cloud --out $OUT/matched_cpu_phi_3_seed3_t1_all.json
echo "=== exit $? $(date +%T)"
echo "=== done $(date)"
