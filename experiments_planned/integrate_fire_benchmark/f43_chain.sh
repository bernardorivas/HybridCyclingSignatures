#!/usr/bin/env bash
# F_43 recomputation of the E1 rank results (2026-11-19). Two lanes, each one process at a time, single-threaded, CPU only.
#   bash f43_chain.sh pkg     package births in the tube over FF{2} (validation) and FF{43}, then beta_1 of the tube over F_2, F_3, F_43
#   bash f43_chain.sh modes   exact Cech onsets over Q, F_2, F_3, F_43 and the homology of both spaces, then E1_modes.jl (curve, split, cloud)
#                             over F_2 (validation against the audit) and over F_43 (after the package FF{43} run has finished)
# Existing scripts are called unchanged; every output goes to a new folder under $DEST.
set -o pipefail
set -f
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
B=$CODE/experiments_planned/integrate_fire_benchmark
OUT=$CODE/experiments_planned/outputs/integrate_fire_benchmark_2026-11-17
AUD=$CODE/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E1
F=$CODE/experiments_planned/curve_hypothesis_audit/families
DEST=$OUT/f43_2026-11-19
PY=$CODE/.venv/bin/python
JL="/home/bernardo/.juliaup/bin/julia --project=$CODE/period_doubling/julia"
SIG="$JL $B/run_cycling_signatures.jl --clouds-dir $OUT/clouds --segments $OUT/segments.csv --space-dir $OUT/comparison_space --boxsize 0.04 --sb-radius 1 --C 0.3183098861837907 --r-max 0.3"
mkdir -p $DEST

waitmem() {
  while [ "$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)" -lt 4 ]; do echo "waiting for memory $(date)"; sleep 60; done
}

modes_run() {   # field run stored_dir out_root
  local field=$1 run=$2 stored=$3 root=$4 args
  case $run in
    tube_raw)   args="--space-base tube --case-regex ^a1 --rescale-positions true --edge-maps literal" ;;
    tube_main)  args="--space-base tube --case-regex ^a[02356] --rescale-positions true --edge-maps literal" ;;
    tube_noise) args="--space-base tube --case-regex ^a4 --rescale-positions true --edge-maps literal" ;;
  esac
  waitmem
  echo "=== modes F_$field $run $(date) ==="
  $JL $F/E1_modes.jl --clouds-dir $OUT/clouds --segments $OUT/segments.csv --space-dir $OUT/comparison_space --boxsize 0.04 --sb-radius 1 \
    --C 0.3183098861837907 --r-max 0.3 --field $field --edges-dir $AUD/prep/edges --detect-dir $AUD/prep/detection $args \
    --radii $AUD/prep/radii/${run}_radii.csv --stored-dir $stored --label $run --out-dir $root/$run || exit 1
}

case $1 in
  pkg)
    for p in 2 43; do
      waitmem
      echo "=== package FF{$p} tube, all cases $(date) ==="
      $SIG --field $p --space-base tube --case-regex '^a' --out-dir $DEST/package_tube_F$p || exit 1
      touch $DEST/package_tube_F$p/DONE
    done
    waitmem
    echo "=== beta_1 of the tube $(date) ==="
    $JL $B/f43_tube_betti.jl --space-dir $OUT/comparison_space --space-base tube --stored-boxes $OUT/signatures/tube_main/boxes.csv \
      --clouds-dir $OUT/clouds --boxsize 0.04 --sb-radius 1 --fields 2,3,43 --out $DEST/tube_betti_F2_F3_F43.json || exit 1
    ;;
  modes)
    waitmem
    echo "=== Cech onsets and homology $(date) ==="
    (cd $B && $PY f43_cech_and_homology.py --out-dir $OUT --dest $DEST/cech_homology) || exit 1
    mkdir -p $DEST/modes_F2 $DEST/modes_F43
    for run in tube_main tube_noise tube_raw; do modes_run 2 $run $OUT/signatures/$run $DEST/modes_F2; done
    while [ ! -f $DEST/package_tube_F43/DONE ]; do echo "waiting for the package FF{43} run $(date)"; sleep 60; done
    for run in tube_main tube_noise tube_raw; do modes_run 43 $run $DEST/package_tube_F43 $DEST/modes_F43; done
    ;;
  *) echo "usage: f43_chain.sh pkg|modes"; exit 2 ;;
esac
echo "=== lane $1 done $(date) ==="
