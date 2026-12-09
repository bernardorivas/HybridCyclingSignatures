#!/bin/bash
# Validation of e5b_driver.py: the E5 runs gpu_rimless_seed1 and gpu_phi007_seed1 recomputed into
# walker_fixed_comparison_E5b_2026-11-19/validation/ and compared with walker_fixed_comparison_E5_2026-11-19/runs/.
# One compute process at a time. Usage (from anywhere): bash e5b_validation.sh [from-barcodes]
# Without an argument it starts with the reference stage; "from-barcodes" skips it (reference already computed).
set -eo pipefail
export OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
PY=$CODE/.venv/bin/python
WF=$CODE/experiments_planned/walker_fixed_comparison
DRV=$WF/e5b_driver.py
O=$CODE/experiments_planned/outputs/walker_fixed_comparison_E5b_2026-11-19
cd $CODE
memwait() { while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 3 ]; do echo "waiting for memory $(date -Iseconds)"; sleep 60; done; }
if [ "$1" != "from-barcodes" ]; then echo "reference $(date -Iseconds)"; memwait; $PY $DRV reference val; fi
echo "barcodes $(date -Iseconds)"; bash $WF/e5_run_barcodes.sh $O/validation gpu_rimless_seed1 gpu_phi007_seed1
echo "select $(date -Iseconds)"; memwait; $PY $DRV select val
echo "prepare $(date -Iseconds)"; memwait; $PY $DRV prepare val
echo "gcd $(date -Iseconds)"; bash $WF/e5_run_gcd.sh $O/validation gpu_rimless_seed1 gpu_phi007_seed1
echo "summarize $(date -Iseconds)"; memwait; $PY $DRV summarize val
echo "box $(date -Iseconds)"; memwait; $PY $DRV box val
echo "checks $(date -Iseconds)"; memwait; $PY $DRV checks val
echo "bridge $(date -Iseconds)"; memwait; $PY $DRV bridge val
echo "validate $(date -Iseconds)"; $PY $DRV validate
echo "validation done $(date -Iseconds)"
