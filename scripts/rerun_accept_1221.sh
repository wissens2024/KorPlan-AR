#!/bin/bash
# Buildings revision 2026-12-21: recompute every acceptance file after the rules_rev change (window credit for every
# room of the window's edge; geometric exterior parts for added windows) and the held-out grouping (test 541 -> 272).
# Old files are copied to results_rev/pre1221/ first. CPU only, nice 15, PYTHONHASHSEED=0 (correct_rev iterates sets).
cd "$(dirname "$0")/.." && source scripts/rev_env.sh
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
A=results_rev; L=$A/logs/acc1221; mkdir -p $A/pre1221 $L
cp -p $A/acc_*.json $A/gt_acc_grouped_val.json $A/gt_acc_grouped_test.json $A/gt_grouped_test.json $A/gt_summary_rev.json $A/gt_summary_rev_test.json $A/pre1221/
echo "[$(date '+%F %T')] start" > $L/run.log
# real plans, evaluation partition (grouped 272): geometry first
nice -n 15 $P scripts/eval_saved.py --data $G/test.jsonl --vocab $G/vocab.json --json-out $A/gt_grouped_test.json > $L/gt_test_eval.log 2>&1
W=data/staging/rev_work; mkdir -p $W   # evaluation plans in the sample format (derived data, not released)
$P -c "import json,sys;[print(json.dumps({\"i\":i,\"id\":json.loads(l)[\"id\"],\"tokens\":json.loads(l)[\"tokens\"]})) for i,l in enumerate(open(sys.argv[1]))]" $G/test.jsonl > $W/gt_test_as_samples.jsonl
{
  for f in $A/acc_*.json; do n=$(basename $f .json); n=${n#acc_}; echo "$A/samples/$n.jsonl $A/ev_$n.json $A/acc_$n.json"; done
  echo "$A/winside/gt_val_as_samples.jsonl $A/gt_grouped_val.json $A/gt_acc_grouped_val.json"
  echo "$W/gt_test_as_samples.jsonl $A/gt_grouped_test.json $A/gt_acc_grouped_test.json"
} > $L/jobs.txt
cat $L/jobs.txt | xargs -P 8 -L 1 bash -c 'nice -n 15 '$P' scripts/accept_saved.py --samples $0 --eval $1 --vocab '$G'/vocab.json --json-out $2 > '$L'/$(basename $2 .json).log 2>&1; echo "[$(date "+%F %T")] done $(basename $2) rc=$?" >> '$L'/run.log'
nice -n 15 $P scripts/gt_summary_rev.py > $L/gt_summary_val.log 2>&1
sed "s/gt_acc_grouped_val/gt_acc_grouped_test/; s/gt_summary_rev.json/gt_summary_rev_test.json/; s/491 of 492/decodable evaluation plans/" scripts/gt_summary_rev.py > $W/gt_summary_test.py
nice -n 15 $P $W/gt_summary_test.py > $L/gt_summary_test.log 2>&1
echo "[$(date '+%F %T')] all done" >> $L/run.log
