#!/bin/bash
# Split (na) + acceptance B reruns (2026-12-22). Writes only to ~/rev_docx/meas_bna/. Canonical files are read only.
cd ~/plan2graph
P=/home/ju/.local/share/mamba/envs/p2g/bin/python
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
O=/home/ju/rev_docx/meas_bna; T=$O/tok; G=data/staging/tokens_korean_gated_grouped
R=results_rev; S=$R/samples
mkdir -p $O/logs $O/winside
run() { local name=$1; shift; echo "[$(date +%H:%M:%S)] start $name" >> $O/logs/run.log
        nice -n 15 "$@" > $O/logs/$name.log 2>&1; echo "[$(date +%H:%M:%S)] end $name rc=$?" >> $O/logs/run.log; }
throttle() { while [ $(jobs -rp | wc -l) -ge 6 ]; do sleep 2; done; }

run rules_gt_na $P scripts/rules_gt_rev.py --data $T/val.jsonl --json-out $O/rules_gt_val_na.json & throttle
run presnap_na $P $O/bna_presnap.py & throttle
run gaps_full $P ~/rev_docx/pdfcheck/r2_letter_analyses.py $G/vocab.json $G/val.jsonl & throttle
run gaps_na $P ~/rev_docx/pdfcheck/r2_letter_analyses.py $G/vocab.json $T/val.jsonl & throttle
run negctrl_na $P $O/bna_negctrl.py & throttle
run snap_full $P $O/bna_snap.py data/staging/tokens_korean_gated/val.jsonl $O/snap_shift_full_check.json & throttle
run snap_na $P $O/bna_snap.py $T/val.jsonl $O/snap_shift_na.json & throttle
run collapse_full $P $O/bna_collapse.py $G/val.jsonl $O/collapse_full_check.json & throttle
run collapse_na $P $O/bna_collapse.py $T/val.jsonl $O/collapse_na.json & throttle
run desc_na $P $O/bna_desc.py & throttle
run nov_full $P scripts/novelty_saved.py --samples $G/val.jsonl --vocab $G/vocab.json --data $G --json-out $O/nov_val_full_check.json & throttle
run nov_na $P scripts/novelty_saved.py --samples $T/val.jsonl --vocab $G/vocab.json --data $T --json-out $O/nov_val_na.json & throttle
run runs_B $P $O/bna_runs.py & throttle
ws() { run ws_$1 $P $O/bna_winside.py --samples $2 --acc $3 --ev $4 --nested-key $5 --delta 0.01 --json-out $O/winside/$1.json $6 $7; }
ws gt_val_na $R/winside/gt_val_as_samples.jsonl $R/gt_acc_grouped_val.json $R/gt_grouped_val.json gt:val --keep $O/keep_line_idx.json & throttle
for s in 42 43 44 45 46; do
  n=korplan_ar_rk_grp_s${s}_ep180; ws rk_s$s $S/$n.jsonl $R/acc_$n.json $R/ev_$n.json $n & throttle
  for e in 80 100; do
    n=korplan_ar_k_grp_s${s}_ep$e; ws k${e}_s$s $S/$n.jsonl $R/acc_$n.json $R/ev_$n.json $n & throttle
  done
done
wait
# single-core timing last, alone: acceptance-B verifier and the canonical verifier in the same session
runp() { local name=$1; shift; echo "[$(date +%H:%M:%S)] start $name" >> $O/logs/run.log
         "$@" > $O/logs/$name.log 2>&1; echo "[$(date +%H:%M:%S)] end $name rc=$?" >> $O/logs/run.log; }
runp cpu_B env OMP_NUM_THREADS=1 taskset -c 7 $P $O/bna_cpu.py --samples $S/korplan_ar_rk_grp_s42_ep180.jsonl --vocab $G/vocab.json --json-out $O/cpu_time_B.json
runp cpu_orig_now env OMP_NUM_THREADS=1 taskset -c 7 $P scripts/cpu_time_rev.py --samples $S/korplan_ar_rk_grp_s42_ep180.jsonl --vocab $G/vocab.json --json-out $O/cpu_time_orig_now.json
runp cpu_B2 env OMP_NUM_THREADS=1 taskset -c 7 $P $O/bna_cpu.py --samples $S/korplan_ar_rk_grp_s42_ep180.jsonl --vocab $G/vocab.json --json-out $O/cpu_time_B2.json
touch $O/all_done
