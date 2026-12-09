#!/usr/bin/env bash
# Curve hypothesis audit of E1: one E1_modes.jl run per stored signature run, one at a time, single-threaded.
# Usage: bash E1_chain.sh <run> [<run> ...]   with runs among tube_raw tube_main tube_noise ideal_main tube_unscaled_main
set -o pipefail
set -f   # no pathname expansion of the case regexes
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
E1=$CODE/experiments_planned/outputs/integrate_fire_benchmark_2026-11-17
AUD=$CODE/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E1
PREP=$AUD/prep
F=$CODE/experiments_planned/curve_hypothesis_audit/families
JL="/home/bernardo/.juliaup/bin/julia --project=$CODE/period_doubling/julia"
COMMON="--clouds-dir $E1/clouds --segments $E1/segments.csv --space-dir $E1/comparison_space --boxsize 0.04 --sb-radius 1 --C 0.3183098861837907 --r-max 0.3 --field 2 --edges-dir $PREP/edges --detect-dir $PREP/detection"
for run in "$@"; do
  case $run in
    tube_raw)           args="--space-base tube  --case-regex ^a1 --rescale-positions true --edge-maps literal" ;;
    tube_main)          args="--space-base tube  --case-regex ^a[02356] --rescale-positions true --edge-maps literal" ;;
    tube_noise)         args="--space-base tube  --case-regex ^a4 --rescale-positions true --edge-maps literal" ;;
    ideal_main)         args="--space-base ideal --case-regex ^a[012356] --rescale-positions true --edge-maps literal" ;;
    tube_unscaled_main) args="--space-base tube  --case-regex ^a[02356] --rescale-positions false --edge-maps literal,corrected" ;;
    *) echo "unknown run $run"; exit 2 ;;
  esac
  while [ "$(free -g | awk '/^Mem:/ {print $7}')" -lt 3 ]; do echo "waiting for memory"; sleep 60; done
  echo "=== $run $(date) ==="
  $JL $F/E1_modes.jl $COMMON $args --radii $PREP/radii/${run}_radii.csv --stored-dir $E1/signatures/$run --label $run --out-dir $AUD/$run || exit 1
done
echo "=== chain done $(date) ==="
