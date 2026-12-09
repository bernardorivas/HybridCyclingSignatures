#!/usr/bin/env bash
# Curve hypothesis audit, archived family. One Python and one Julia process at a time, single-threaded.
#   stage headline:    T4 (T2, T1, T3 with both edge maps) on the four headline runs
#   stage secondary:   T4 with --skip-t3 (T2 and T1 only) on the bouncing-ball and period-doubling runs
#   stage independent: independent_checks.jl on the T3 outputs of the headline runs
# Usage: archived_chain.sh [headline] [secondary] [independent]
set -u
export OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
TOOLS=$CODE/experiments_planned/curve_hypothesis_audit
FAM=$TOOLS/families
OUT=$CODE/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/archived
PY=$CODE/.venv/bin/python
JL="/home/bernardo/.juliaup/bin/julia --project=$CODE/period_doubling/julia"
STAGES="${*:-headline secondary independent}"

wait_mem() {
  until [ "$(free -g | awk '/^Mem:/{print $7}')" -ge 3 ]; do echo "waiting for memory $(date)"; sleep 30; done
}

cd "$TOOLS" || exit 1
for stage in $STAGES; do
  case $stage in
    headline)
      for d in archived_rimless_phaseB_diff archived_rimless_phaseB_vfield archived_compass_phi007_diff archived_compass_phi007_vfield; do
        wait_mem
        echo "=== T4 $d $(date)"
        $PY run_audit.py --descriptor "$FAM/$d.json" --out-root "$OUT" || echo "FAILED $d"
      done
      ;;
    secondary)
      while read -r d; do
        [ -z "$d" ] && continue
        wait_mem
        echo "=== T4 (T2, T1) $d $(date)"
        $PY run_audit.py --descriptor "$FAM/archived_secondary_descriptors/$d.json" --out-root "$OUT" --skip-t3 || echo "FAILED $d"
      done < "$FAM/archived_secondary_descriptors/index.txt"
      ;;
    independent)
      run_ind() {  # label positions tangents r_max radii
        local L=$1
        wait_mem
        echo "=== independent check $L $(date)"
        (cd /tmp && $JL "$TOOLS/independent_checks.jl" --positions "$2" --tangents "$3" --boxsize 0.3 --sb-radius 1 --stride 1 \
          --r-max "$4" --r-pkg "$4" --starts "$5" --edges "$OUT/$L/edges_stride1.csv" --radii "$6" --field 2 \
          --t3-dir "$OUT/$L/T3" --t3-suffix _literal --n-segments 30 --out "$OUT/$L/independent_check.json") || echo "FAILED independent $L"
      }
      RW=$CODE/chyll_v2/cycling_signature/data/rimless_wheel
      CG=$CODE/chyll_v2/cycling_signature/data/compass_gait_phi007
      run_ind archived_rimless_phaseB_diff $RW/continuous_lift_chyll_v2_phaseB_positions.csv $RW/continuous_lift_chyll_v2_phaseB_tangents.csv \
        0.002 $RW/subsegments_chyll_v2_phaseB_diff_segment_starts.csv 0.001,0.002,0.03,0.06,0.1,0.2,0.255,0.3
      run_ind archived_rimless_phaseB_vfield $RW/continuous_lift_chyll_v2_phaseB_vfield_positions.csv $RW/continuous_lift_chyll_v2_phaseB_vfield_tangents.csv \
        0.002 $RW/subsegments_chyll_v2_phaseB_vfield_segment_starts.csv 0.001,0.002,0.06,0.1,0.2,0.275,0.3
      run_ind archived_compass_phi007_diff $CG/continuous_lift_chyll_v2_compass_positions.csv $CG/continuous_lift_chyll_v2_compass_tangents.csv \
        0.5 $CG/subsegments_chyll_v2_compass_phaseA_segment_starts.csv 0.05,0.1,0.2,0.3,0.315,0.35,0.4,0.435,0.5
      run_ind archived_compass_phi007_vfield $CG/continuous_lift_chyll_v2_compass_vfield_positions.csv $CG/continuous_lift_chyll_v2_compass_vfield_tangents.csv \
        0.5 $CG/subsegments_chyll_v2_compass_phaseA_vfield_segment_starts.csv 0.05,0.1,0.17,0.2,0.25,0.28,0.3,0.5
      ;;
  esac
done
echo "=== chain done $(date)"
