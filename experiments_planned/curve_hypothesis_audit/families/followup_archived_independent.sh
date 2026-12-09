#!/usr/bin/env bash
# Independent check (independent_checks.jl, used unmodified) of the T3_window outputs of five runs of the
# archived-undecided follow-up: one at a time, single-threaded. Writes <run>/independent_check.json and
# <run>/independent_check.log into the run folders under
# outputs/curve_hypothesis_audit_2026-11-18/followup_2026-11-18/archived_undecided/.
set -u
export OMP_NUM_THREADS=1 JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
TOOLS=$CODE/experiments_planned/curve_hypothesis_audit
AUD=$CODE/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18
OUT=$AUD/followup_2026-11-18/archived_undecided
ARCH=$AUD/archived
JL="/home/bernardo/.juliaup/bin/julia --project=$CODE/period_doubling/julia"
DE=$CODE/period_doubling/data
DF=$CODE/period_doubling/data_fine

wait_mem() {
  until [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -ge 5 ]; do echo "waiting for memory $(date)"; sleep 30; done
}

check() {  # label positions tangents stored_dir prefix boxsize stride rmax radii nseg [extra args]
  local L=$1 P=$2 T=$3 SD=$4 PRE=$5 BS=$6 ST=$7 RM=$8 RAD=$9 NS=${10}
  shift 10
  [ -e "$OUT/$L/independent_check.json" ] && { echo "exists, skipped: $L"; return; }
  wait_mem
  echo "=== independent check $L $(date)"
  (cd "$OUT/$L" && $JL "$TOOLS/independent_checks.jl" --positions "$P" --tangents "$T" --boxsize "$BS" --sb-radius 1 --stride "$ST" \
    --r-max "$RM" --r-pkg "$RM" --starts "$SD/${PRE}_segment_starts.csv" --edges "$ARCH/$L/edges_stride$ST.csv" --radii "$RAD" --field 2 \
    --t3-dir "$OUT/$L/T3_window" --t3-suffix _literal --n-segments "$NS" "$@" \
    --out "$OUT/$L/independent_check.json" > "$OUT/$L/independent_check.log" 2>&1) || echo "FAILED $L"
}

check archived_pd_latent_compass_chaos $DE/compass_gait_latent/compass_chaos_positions.csv $DE/compass_gait_latent/compass_chaos_tangents.csv \
  $DE/compass_gait_latent/signatures subsegments_compass_chaos 0.45 1 0.45 0.3,0.4365,0.45 30
check archived_pd_fine_latent_compass_chaos $DF/compass_gait_latent/compass_chaos_positions.csv $DF/compass_gait_latent/compass_chaos_tangents.csv \
  $DF/compass_gait_latent/signatures subsegments_compass_chaos 0.2 2 0.2 0.15,0.192,0.2 30
check archived_pd_raw_compass_period2 $DE/compass_gait/compass_period2_positions.csv $DE/compass_gait/compass_period2_tangents.csv \
  $DE/compass_gait/signatures subsegments_compass_period2 0.3 2 0.3 0.1,0.2,0.3 120 --lengths 40,50,60,70
check archived_pd_roessler_period4 $DE/roessler/roessler_period4_positions.csv $DE/roessler/roessler_period4_tangents.csv \
  $DE/roessler/signatures subsegments_roessler_period4 1.5 2 1.5 0.5,1.0,1.5 30
echo "=== done $(date)"
