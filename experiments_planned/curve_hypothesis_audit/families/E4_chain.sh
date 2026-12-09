#!/usr/bin/env bash
# E4 curve hypothesis audit: modes curve, split, cloud for the E4 signature runs, one Julia process at a time.
# Usage: E4_chain.sh headline | rest
#   headline: the boxsizes with beta1(Y) = 1 (C = 1 and C = 0.2), all period-1 boxsizes at 4.00 degrees, and the two subsegment runs
#   rest:     the remaining boxsizes of the stored grids (beta1(Y) > 1)
# The full-loop driver skips a boxsize whose folder already exists, so the two groups write into the same run folders.
set -uo pipefail
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
JL="/home/bernardo/.juliaup/bin/julia --project=$CODE/period_doubling/julia"
FAM=$CODE/experiments_planned/curve_hypothesis_audit/families
E4=$CODE/experiments_planned/outputs/period_family_common_tube_2026-11-17
O=$CODE/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E4
L005=$E4/lifts_spacing0p005
L01=$E4/lifts_spacing0p01_period8
LD=$O/lifts

wait_mem() {
  until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 3 ]; do sleep 20; done
  free -g | head -2
}

full() {  # run C slope_prefix gamma_lift_dir gamma_base daughter_lift_dir daughter_base boxsizes stored_prefixes
  local run=$1 C=$2 gdir=$3 gbase=$4 ddir=$5 dbase=$6 boxes=$7 stored=$8
  wait_mem
  echo "=== $run boxsizes $boxes ($(date))"
  local dargs=()
  if [ -n "$dbase" ]; then dargs=(--daughter-base "$ddir/$dbase" --daughter-lift-dir "$LD/$(basename $(dirname $ddir/x) | sed 's/^lifts_//')__$dbase"); fi
  $JL $FAM/E4_modes_full_loop.jl --gamma-base "$gdir/$gbase" --gamma-lift-dir "$LD/$(basename $gdir | sed 's/^lifts_//')__$gbase" "${dargs[@]}" \
    --boxsizes "$boxes" --C "$C" --sb-radius 1 --fields 2,43,3 --edge-cap 0.1 --modes curve,split,cloud \
    --stored-prefixes "$stored" --out-dir "$O/$run" || echo "FAILED: $run"
}

subseg() {  # run regime_prefix gamma_base loop_base tiled_base
  local run=$1 pre=$2 gbase=$3 lbase=$4 tbase=$5
  wait_mem
  echo "=== $run ($(date))"
  $JL $FAM/E4_modes_subsegments.jl --gamma-base "$L005/$gbase" --loop-base "$L005/$lbase" --tiled-base "$E4/tiled_lifts_spacing0p02/$tbase" \
    --tiled-lift-dir "$LD/tiled_spacing0p02__$tbase" --boxsize 0.45 --C 1 --sb-radius 1 --fields 2,43 --edge-cap 0.15 --report-radii 0.04,0.15 \
    --stored-subsegments "$E4/subsegments_C1/${pre}_subsegments.csv" --modes curve,split,cloud --out-dir "$O/$run" || echo "FAILED: $run"
}

P1_400=compass_slope4p00_period1_orbit_corner_filled
P1_475=compass_slope4p75_period1_orbit_corner_filled; P2=compass_slope4p75_period2_orbit_corner_filled
P1_500=compass_slope5p00_period1_orbit_corner_filled; P4=compass_slope5p00_period4_orbit_corner_filled
P1_502=compass_slope5p02_period1_orbit_corner_filled; P8=compass_slope5p02_period8_orbit_corner_filled
ALL=0.02,0.03,0.05,0.075,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.6,0.7,0.8,1.0

case "${1:-}" in
  headline)
    full C1_slope4p75_period2 1.0 $L005 $P1_475 $L005 $P2 0.45,0.6,0.7,0.8,1.0 $E4/signatures_C1/slope4p75_period2
    full C1_slope5p00_period4 1.0 $L005 $P1_500 $L005 $P4 0.45,0.5,0.6 $E4/signatures_C1/slope5p00_period4
    full C1_slope5p02_period8 1.0 $L01 $P1_502 $L01 $P8 0.4,0.45,0.5,0.6 $E4/signatures_C1/slope5p02_period8
    full C1_slope4p00_period1 1.0 $L005 $P1_400 "" "" $ALL $E4/signatures_C1/slope4p00_period1,$E4/signatures_C1/slope4p00_period1_more_boxsizes
    full C0p2_slope4p75_period2 0.2 $L005 $P1_475 $L005 $P2 0.45,0.6,0.7,0.8,1.0 $E4/signatures_C0p2/slope4p75_period2
    full C0p2_slope5p00_period4 0.2 $L005 $P1_500 $L005 $P4 0.45,0.5,0.6 $E4/signatures_C0p2/slope5p00_period4
    full C0p2_slope4p00_period1 0.2 $L005 $P1_400 "" "" $ALL $E4/signatures_C0p2/slope4p00_period1
    subseg subsegments_C1_slope4p75_period2 slope4p75_period2 $P1_475 $P2 compass_slope4p75_period2_orbit_8_periods
    subseg subsegments_C1_slope5p00_period4 slope5p00_period4 $P1_500 $P4 compass_slope5p00_period4_orbit_5_periods
    ;;
  rest)
    full C1_slope4p75_period2 1.0 $L005 $P1_475 $L005 $P2 $ALL $E4/signatures_C1/slope4p75_period2
    full C1_slope5p00_period4 1.0 $L005 $P1_500 $L005 $P4 $ALL $E4/signatures_C1/slope5p00_period4
    full C1_slope5p02_period8 1.0 $L01 $P1_502 $L01 $P8 0.25,0.3,0.35,0.7,0.8,1.0 $E4/signatures_C1/slope5p02_period8
    full C0p2_slope4p75_period2 0.2 $L005 $P1_475 $L005 $P2 $ALL $E4/signatures_C0p2/slope4p75_period2
    full C0p2_slope5p00_period4 0.2 $L005 $P1_500 $L005 $P4 $ALL $E4/signatures_C0p2/slope5p00_period4
    ;;
  *) echo "usage: $0 headline|rest"; exit 2 ;;
esac
echo "chain $1 finished ($(date))"
