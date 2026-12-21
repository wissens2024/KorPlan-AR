#!/bin/bash
# Window-side audit of L12 (Buildings R1, Figure 4 #13). Read-only: does not change rules_rev or any result file.
# Reconstructed 2026-12-20 from the "samples"/"acc" inputs recorded in each output JSON.
# PYTHONHASHSEED=0: correct_rev chooses an egress door by iterating a set, so counts of rooms lit only by interior
# windows can differ by one plan between hash seeds; acceptance itself is unaffected (recompute mismatch 0 everywhere).
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
O=results_rev/winside
run() { nice -n 15 $P scripts/window_side_rev.py --samples "$2" --acc "$3" --json-out $O/$1.json > $O/$1.log 2>&1; }
S=results_rev/samples; A=results_rev
jobs=( "rk_s42 $S/korplan_ar_rk_grp_s42_ep180.jsonl $A/acc_korplan_ar_rk_grp_s42_ep180.json"
       "k80_s42 $S/korplan_ar_k_grp_s42_ep80.jsonl $A/acc_korplan_ar_k_grp_s42_ep80.json"
       "k100_s42 $S/korplan_ar_k_grp_s42_ep100.jsonl $A/acc_korplan_ar_k_grp_s42_ep100.json"
       "gt_val $O/gt_val_as_samples.jsonl $A/gt_acc_grouped_val.json" )
for s in 43 44 45 46; do
  jobs+=( "rk_grp_s${s}_ep180 $S/korplan_ar_rk_grp_s${s}_ep180.jsonl $A/acc_korplan_ar_rk_grp_s${s}_ep180.json" )
  for e in 80 100; do jobs+=( "k_grp_s${s}_ep${e} $S/korplan_ar_k_grp_s${s}_ep${e}.jsonl $A/acc_korplan_ar_k_grp_s${s}_ep${e}.json" ); done
done
for j in "${jobs[@]}"; do run $j & while [ $(jobs -rp | wc -l) -ge 5 ]; do sleep 2; done; done
wait; touch $O/all_done
