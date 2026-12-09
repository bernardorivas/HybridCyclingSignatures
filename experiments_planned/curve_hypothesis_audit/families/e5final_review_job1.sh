#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
S=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/curve_hypothesis_audit/families/e5final_review_indep.py
OUT=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E5_final_2026-11-19/review_2026-11-19
echo "=== start $(date)"
for spec in "matched_gpu rimless 5 t1,0.275,0.001" "matched_cpu rimless 5 t1,0.275,0.001" "matched_gpu phi007 3 t1,0.435,0.05" "matched_cpu phi007 3 t1,0.435,0.05"; do
  set -- $spec
  echo "=== $1 $2 seed $3 thresholds $4 ($(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo) GB available) $(date +%T)"
  nice -n 10 $PY -I $S --lane $1 --exp $2 --seed $3 --thresholds $4 --fields 2,43 --modes cloud,curve --out $OUT/${1}_${2}_seed$3.json
  echo "=== exit $? $(date +%T)"
done
for lane in matched_gpu matched_cpu; do for exp in rimless phi007 phi_3; do for s in 1 2 3 4 5; do
  echo "=== bounds $lane $exp $s $(date +%T)"
  nice -n 10 $PY -I $S --lane $lane --exp $exp --seed $s --beta-only --out $OUT/bounds/${lane}_${exp}_seed$s.json
done; done; done
echo "=== done $(date)"
