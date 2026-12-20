#!/bin/bash
# usage: rev_worker_gen.sh GPU REGEX — like rev_worker.sh but only claims jobs whose name matches REGEX (generation-only jobs on a shared GPU)
cd "$(dirname "$0")/.."; GPU=$1; RX=$2; source scripts/rev_env.sh; export CUDA_VISIBLE_DEVICES=$GPU
mkdir -p $O/claim $O/done $O/fail $O/logs
log() { echo "[$(date '+%m-%d %H:%M:%S')] gpu$GPU $*" >> $O/worker.log; }
log "start (filter $RX)"
while true; do
  job=""
  exec 9>$O/jobs.lock; flock 9
  pending=0
  while IFS='|' read -r name dep cmd; do
    [ -z "$name" ] && continue; [[ "$name" == \#* ]] && continue
    [ -e $O/claim/$name ] && continue
    [[ "$name" =~ $RX ]] || continue
    pending=1
    if [ "$dep" = "-" ] || [ -e $O/done/$dep ]; then job="$name|$cmd"; touch $O/claim/$name; break; fi
  done < $O/jobs.txt
  flock -u 9; exec 9>&-
  if [ -z "$job" ]; then
    [ $pending -eq 0 ] && { log "no jobs left, exit"; exit 0; }
    sleep 120; continue
  fi
  name="${job%%|*}"; cmd="${job#*|}"
  log "run $name"
  if bash -c "source scripts/rev_env.sh; export CUDA_VISIBLE_DEVICES=$GPU; set -e; $cmd" > $O/logs/$name.log 2>&1; then
    touch $O/done/$name; log "done $name"
  else
    touch $O/fail/$name; log "FAIL $name"
  fi
done
