#!/bin/bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 JULIA_NUM_THREADS=1
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
S=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/curve_hypothesis_audit/families/e5final_review_indep.py
OUT=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E5_final_2026-11-19/review_2026-11-19
W=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E5
mem() { awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo; }
echo "=== start $(date)"
echo "=== rimless gpu 5 split at 0.001 and t1, triangles ($(mem) GB) $(date +%T)"
nice -n 10 $PY -I $S --lane matched_gpu --exp rimless --seed 5 --thresholds 0.001,t1 --modes split --edges $W/matched_gpu/rimless/seed_005/audit/edges_stride1.csv --tri-samples 3000 --out $OUT/matched_gpu_rimless_seed5_split.json
echo "=== exit $? $(date +%T)"
echo "=== phi_3 gpu 3 split at 0.1125, all lengths ($(mem) GB) $(date +%T)"
nice -n 10 $PY -I $S --lane matched_gpu --exp phi_3 --seed 3 --thresholds 0.1125 --modes split --edges $W/matched_gpu/phi_3/seed_003/audit/edges_stride1.csv --out $OUT/matched_gpu_phi_3_seed3_split.json
echo "=== exit $? $(date +%T)"
echo "=== phi_3 gpu 3 triangles at t1 ($(mem) GB) $(date +%T)"
nice -n 10 $PY -I $S --lane matched_gpu --exp phi_3 --seed 3 --thresholds t1 --max-length 100 --tri-samples 5000 --no-segments --out $OUT/matched_gpu_phi_3_seed3_triangles.json
echo "=== exit $? $(date +%T)"
echo "=== phi007 gpu 3 split at 0.05 ($(mem) GB) $(date +%T)"
nice -n 10 $PY -I $S --lane matched_gpu --exp phi007 --seed 3 --thresholds 0.05 --modes split --edges $W/matched_gpu/phi007/seed_003/audit/edges_stride1.csv --out $OUT/matched_gpu_phi007_seed3_split.json
echo "=== exit $? $(date +%T)"
echo "=== phi007 gpu 3 triangles at t1 and 0.435 ($(mem) GB) $(date +%T)"
nice -n 10 $PY -I $S --lane matched_gpu --exp phi007 --seed 3 --thresholds t1,0.435 --tri-samples 5000 --no-segments --out $OUT/matched_gpu_phi007_seed3_triangles.json
echo "=== exit $? $(date +%T)"
echo "=== done $(date)"
