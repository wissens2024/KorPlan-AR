#!/bin/bash
# Buildings revision 2026-12-21: analyses that depend on rules_rev / the acceptance files / the evaluation partition,
# recomputed after rerun_accept_1221.sh. Old outputs are copied to results_rev/pre1221/ first.
cd "$(dirname "$0")/.." && source scripts/rev_env.sh
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
A=results_rev; L=$A/logs/acc1221
mkdir -p $A/pre1221/area $A/pre1221/winside
cp -p $A/area/*.json $A/pre1221/area/; cp -p $A/winside/*.json $A/pre1221/winside/
cp -p $A/rules_gt_rev_val.json $A/runs_test_rev.json $A/descriptive_stats.json $A/appendix_vocab_rev.json $A/numbers_rev.json $A/numbers_rev.md $A/table_values_rev.json $A/cpu_time_rev.json $A/pre1221/
echo "[$(date '+%F %T')] deps start" >> $L/run.log
# area sensitivity: same inputs as recorded in each file
for f in $A/area/*.json; do
  read src ev < <($P -c "import json,sys;d=json.load(open(sys.argv[1]));print(d['source'],d['eval'])" $f)
  n=$(basename $f .json); n=${n#area_}
  acc=$A/acc_$n.json; [ "$n" = "gt_val" ] && acc=$A/gt_acc_grouped_val.json
  echo "$src $ev $f $acc"
done > $L/area_jobs.txt
cat $L/area_jobs.txt | xargs -P 6 -L 1 bash -c 'nice -n 15 '$P' scripts/area_accept_rev.py --samples $0 --eval $1 --vocab '$G'/vocab.json --json-out $2 --acc $3 > '$L'/area_$(basename $2 .json).log 2>&1; echo "[$(date "+%F %T")] done $(basename $2) rc=$?" >> '$L'/run.log' &
rm -f $A/winside/all_done; bash scripts/window_side_all_rev.sh &
nice -n 15 $P scripts/rules_gt_rev.py --json-out $A/rules_gt_rev_val.json > $L/rules_gt.log 2>&1 &
wait
nice -n 15 $P scripts/runs_test_rev.py > $L/runs_test.log 2>&1
nice -n 15 $P scripts/descriptive_stats_rev.py > $L/descriptive.log 2>&1
nice -n 15 $P scripts/appendix_vocab_rev.py > $L/appendix_vocab.log 2>&1
nice -n 15 $P scripts/numbers_rev.py > $L/numbers.log 2>&1
nice -n 15 $P scripts/table_values_rev.py > $L/table_values.log 2>&1
echo "[$(date '+%F %T')] deps done (cpu_time next)" >> $L/run.log
taskset -c 7 $P scripts/cpu_time_rev.py --samples $A/samples/korplan_ar_rk_grp_s42_ep180.jsonl --vocab $G/vocab.json --json-out $A/cpu_time_rev.json > $L/cpu_time.log 2>&1
echo "[$(date '+%F %T')] all deps done" >> $L/run.log
