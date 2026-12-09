#!/usr/bin/env bash
# Follow-up 2026-11-18: T4 (T2, T1, T3, both edge maps) on one rimless above-bound run. Usage: followup_rimless_t4.sh diff|vfield
set -u
export OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
TOOLS=$CODE/experiments_planned/curve_hypothesis_audit
OUT=$CODE/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/followup_2026-11-18/rimless_above_bound/audit
cd "$TOOLS" || exit 1
$CODE/.venv/bin/python run_audit.py --descriptor "$TOOLS/families/followup_descriptors/followup_rimless_phaseB_$1_above_bound.json" --out-root "$OUT"
