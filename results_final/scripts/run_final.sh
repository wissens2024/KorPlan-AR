#!/bin/bash
# 2026-12-23: revised Eq. (9) (corrected plan re-checked) - every acceptance-dependent value, written to ~/rev_docx/meas_final only.
cd ~/plan2graph
P=/home/ju/.local/share/mamba/envs/p2g/bin/python
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" PYTHONIOENCODING=utf-8
O=/home/ju/rev_docx/meas_final; OB=/home/ju/rev_docx/meas_bna; R=results_rev; S=$R/samples
mkdir -p $O/logs $O/winside
run() { local name=$1; shift; echo "[$(date +%H:%M:%S)] start $name" >> $O/logs/run.log
        nice -n 15 "$@" > $O/logs/$name.log 2>&1; echo "[$(date +%H:%M:%S)] end $name rc=$?" >> $O/logs/run.log; }
throttle() { while [ $(jobs -rp | wc -l) -ge 6 ]; do sleep 2; done; }
$P $O/mk_final_scripts.py > $O/logs/mk.log 2>&1 || { echo "mk failed" >> $O/logs/run.log; exit 1; }
run numbers_final $P $O/numbers_rev_final.py --dir results_rev & throttle
run real_final $P $O/bna_real_final.py & throttle
run runs_final $P $O/bna_runs_final.py & throttle
ws() { run ws_$1 $P $O/bna_winside_final.py --samples $2 --acc $3 --ev $4 --nested-key $5 --delta 0.01 --json-out $O/winside/$1.json $6 $7; }
ws gt_val_na $R/winside/gt_val_as_samples.jsonl $R/gt_acc_grouped_val.json $R/gt_grouped_val.json gt:val --keep $OB/keep_line_idx.json & throttle
for s in 42 43 44 45 46; do
  n=korplan_ar_rk_grp_s${s}_ep180; ws rk_s$s $S/$n.jsonl $R/acc_$n.json $R/ev_$n.json $n & throttle
  for e in 80 100; do
    n=korplan_ar_k_grp_s${s}_ep$e; ws k${e}_s$s $S/$n.jsonl $R/acc_$n.json $R/ev_$n.json $n & throttle
  done
done
wait
run gen_final $P $O/bna_gen_final.py
run letters_final $P $O/letter_values_final.py
# single-core timing last, alone, twice
runp() { local name=$1; shift; echo "[$(date +%H:%M:%S)] start $name" >> $O/logs/run.log
         "$@" > $O/logs/$name.log 2>&1; echo "[$(date +%H:%M:%S)] end $name rc=$?" >> $O/logs/run.log; }
G=data/staging/tokens_korean_gated_grouped
runp cpu_final env OMP_NUM_THREADS=1 taskset -c 7 $P $O/bna_cpu_final.py --samples $S/korplan_ar_rk_grp_s42_ep180.jsonl --vocab $G/vocab.json --json-out $O/cpu_time_final.json
runp cpu_final2 env OMP_NUM_THREADS=1 taskset -c 7 $P $O/bna_cpu_final.py --samples $S/korplan_ar_rk_grp_s42_ep180.jsonl --vocab $G/vocab.json --json-out $O/cpu_time_final2.json
touch $O/all_done
