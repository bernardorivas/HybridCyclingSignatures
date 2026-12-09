#!/usr/bin/env bash
# Ground-truth tags and consecutive edge classes for every lift used by the E4 signature runs.
# Exact-suspension npz lifts: edge_classes.py npz-tags (kind 0 arc, 1 bridge, 2 corner fill) then classify.
# Tiled lifts of the subsegment runs: E4_tiled_tags.py (checks the tiling) then classify.
# Writes only into a new folder E4/lifts/<base>/.
set -euo pipefail
export OMP_NUM_THREADS=1
CODE=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code
PY=$CODE/.venv/bin/python
AUD=$CODE/experiments_planned/curve_hypothesis_audit
E4OUT=$CODE/experiments_planned/outputs/period_family_common_tube_2026-11-17
OUT=$CODE/experiments_planned/outputs/curve_hypothesis_audit_2026-11-18/E4/lifts

for spec in \
  lifts_spacing0p005/compass_slope4p00_period1_orbit_corner_filled \
  lifts_spacing0p005/compass_slope4p75_period1_orbit_corner_filled \
  lifts_spacing0p005/compass_slope4p75_period2_orbit_corner_filled \
  lifts_spacing0p005/compass_slope5p00_period1_orbit_corner_filled \
  lifts_spacing0p005/compass_slope5p00_period4_orbit_corner_filled \
  lifts_spacing0p01_period8/compass_slope5p02_period1_orbit_corner_filled \
  lifts_spacing0p01_period8/compass_slope5p02_period8_orbit_corner_filled ; do
  dir=$(dirname "$spec"); base=$(basename "$spec")
  label="${dir#lifts_}__${base}"
  d=$OUT/$label
  if [ -e "$d" ]; then echo "exists: $d"; exit 1; fi
  mkdir -p "$d"
  $PY $AUD/edge_classes.py npz-tags --npz $E4OUT/$spec.npz --out $d/tags.csv
  $PY $AUD/edge_classes.py classify --tags $d/tags.csv --stride 1 --out $d/edges_stride1.csv
done

for spec in \
  "compass_slope4p75_period2_orbit_corner_filled compass_slope4p75_period2_orbit_8_periods" \
  "compass_slope5p00_period4_orbit_corner_filled compass_slope5p00_period4_orbit_5_periods" ; do
  set -- $spec
  label="tiled_spacing0p02__$2"
  d=$OUT/$label
  if [ -e "$d" ]; then echo "exists: $d"; exit 1; fi
  mkdir -p "$d"
  $PY $AUD/families/E4_tiled_tags.py --lift-npz $E4OUT/lifts_spacing0p02/$1.npz --tiled-dir $E4OUT/tiled_lifts_spacing0p02 --tiled-base $2 --out $d/tags.csv
  $PY $AUD/edge_classes.py classify --tags $d/tags.csv --stride 1 --out $d/edges_stride1.csv
done
echo done
