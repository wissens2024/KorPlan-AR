#!/bin/bash
# Buildings revision: clean re-measurement of generation time.
# The reported gen_seconds (eRK42-46, eK42, xK42, xRK42) were measured while other generation and CPU evaluation jobs
# shared the GPU/CPU. This re-runs the same generation commands one at a time on one otherwise idle GPU, logs board
# power every second, and writes to results_rev/timing_rev/ (results_rev/samples/ is not touched).
# usage: bash scripts/timing_rev.sh GPU
cd "$(dirname "$0")/.."; source scripts/rev_env.sh; GPU=${1:-0}; export CUDA_VISIBLE_DEVICES=$GPU
T=$O/timing_rev; mkdir -p $T
ts() { date '+%m-%d %H:%M:%S'; }
nvidia-smi -i $GPU --query-gpu=timestamp,utilization.gpu,power.draw,power.limit,memory.used,clocks.sm --format=csv -lms 1000 > $T/gpu${GPU}_power.csv 2>&1 &
MON=$!
echo "[$(ts)] begin gpu$GPU pid $$ monitor $MON" >> $T/timing.log
run() { local c=$1 tag=$2; shift 2
  echo "[$(ts)] start $c$tag | $(nvidia-smi -i $GPU --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | apps: $(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')" >> $T/timing.log
  $P scripts/gen_save.py --ckpt ckpts/$c.pt --vocab $G/vocab.json --out $T/$c$tag.jsonl "$@" > $T/$c$tag.log 2>&1
  echo "[$(ts)] end $c$tag rc=$?" >> $T/timing.log; }
run korplan_ar_rk_grp_s42_ep180 ""
run korplan_ar_rk_grp_s43_ep180 ""
run korplan_ar_rk_grp_s44_ep180 ""
run korplan_ar_rk_grp_s45_ep180 ""
run korplan_ar_rk_grp_s46_ep180 ""
run korplan_ar_rk_grp_s42_ep180 _xmask --xmask
run korplan_ar_k_grp_s42_ep80 ""
run korplan_ar_k_grp_s42_ep80 _xmask --xmask
kill $MON
echo "[$(ts)] all done" >> $T/timing.log
