#!/usr/bin/env bash
# Loop of the E5 and E5b curve hypothesis audit watcher: one E5_watch.py --once cycle every
# INTERVAL seconds (default 300), for at most 48 hours. Stops earlier when a cycle reports that no
# unfinished stage and no pending audit is left (exit code 3). Single-threaded; run it under nice.
#   bash E5_watch.sh [extra E5_watch.py options]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/home/bernardo/Work/Projects/hybrid-cycling-signatures/code/.venv/bin/python
INTERVAL="${INTERVAL:-300}"
export JULIA_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
start=$(date +%s)
deadline=$(( start + 48 * 3600 ))
echo "[$(date)] watcher started; deadline $(date -d @$deadline)"
while [ "$(date +%s)" -lt "$deadline" ]; do
  echo "[$(date)] cycle; $(free -g | awk '/^Mem:/ {print "available " $7 " GB"}')"
  cd /tmp && "$PY" "$HERE/E5_watch.py" --once "$@"
  rc=$?
  if [ "$rc" -eq 3 ]; then
    echo "[$(date)] no unfinished stage left; watcher exits"
    exit 0
  elif [ "$rc" -ne 0 ]; then
    echo "[$(date)] cycle ended with exit code $rc; continuing"
  fi
  sleep "$INTERVAL"
done
echo "[$(date)] 48 hour limit reached; watcher exits"
