#!/bin/bash
# Stages after the barcodes for the 20 E5b runs. At most two compute processes at a time. Refuses to start unless
# validation/validation_report_2.json says all_identical for both validation runs. Every Y.json (select) is written
# before any stored lift is read (prepare). Usage: e5b_after_barcodes.sh
set -eo pipefail
export OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
PY=$CODE/.venv/bin/python
WF=$CODE/experiments_planned/walker_fixed_comparison
DRV=$WF/e5b_driver.py
G=$WF/e5_run_gcd.sh
O=$CODE/experiments_planned/outputs/walker_fixed_comparison_E5b_2026-11-19
cd $CODE
memwait() { while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 3 ]; do echo "waiting for memory $(date -Iseconds)"; sleep 60; done; }
$PY -c "import json,sys; r=json.load(open('$O/validation/validation_report_2.json')); ok=all(v['all_identical'] for v in r['runs'].values()); print('validation all identical:', ok); sys.exit(0 if ok else 1)"
A="spec_rimless_seed1 spec_rimless_seed2 spec_rimless_seed3 spec_rimless_seed4 spec_rimless_seed5 spec_phi007_seed1 spec_phi007_seed2 spec_phi007_seed3 spec_phi007_seed4 spec_phi007_seed5"
B="e5_weights_rimless_seed1 e5_weights_rimless_seed2 e5_weights_rimless_seed3 e5_weights_rimless_seed4 e5_weights_rimless_seed5 e5_weights_phi007_seed1 e5_weights_phi007_seed2 e5_weights_phi007_seed3 e5_weights_phi007_seed4 e5_weights_phi007_seed5"
echo "select $(date -Iseconds)"; memwait; $PY $DRV select all
echo "prepare $(date -Iseconds)"; memwait; $PY $DRV prepare all
echo "gcd $(date -Iseconds)"; memwait
bash $G $O/runs $A > ~/runs/hcs/e5bfx-gcdA.log 2>&1 &
pa=$!
memwait; bash $G $O/runs $B > ~/runs/hcs/e5bfx-gcdB.log 2>&1
wait $pa
echo "summarize $(date -Iseconds)"; memwait; $PY $DRV summarize all
echo "box $(date -Iseconds)"; memwait
$PY $DRV box $A > ~/runs/hcs/e5bfx-boxA.log 2>&1 &
pa=$!
memwait; $PY $DRV box $B > ~/runs/hcs/e5bfx-boxB.log 2>&1
wait $pa
echo "checks $(date -Iseconds)"; memwait; $PY $DRV checks all
echo "bridge $(date -Iseconds)"; memwait; $PY $DRV bridge all
echo "tables $(date -Iseconds)"; memwait; $PY $WF/e5b_tables.py > $O/tables_stdout.txt
echo "all done $(date -Iseconds)"
