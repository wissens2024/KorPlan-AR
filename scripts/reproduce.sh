#!/bin/bash
# Training and evaluation commands for the reported experiments (one GPU, run from the repository root).
# Requires the token corpora (see README, "Data"): $KDIR (target) and $RDIR (RPLAN); writes checkpoints to ckpts/.
# Paper settings are the defaults. For a quick check of the pipeline on a few plans, e.g.:
#   EP_R=1 SEL_R=1 EP_K=1 SEL_K=1 EP_RK=2 SEL_RK=2 N=8 DIAG_N=2 SEEDS=42 KDIR=<small dir> RDIR=<small dir> bash scripts/reproduce.sh
set -e
export PYTHONPATH=src
PY=${PYTHON:-python}
KDIR=${KDIR:-data/tokens_korean}; RDIR=${RDIR:-data/tokens_rplan}; OUT=${OUT:-results_repro}; CK=${CK:-ckpts}
EP_R=${EP_R:-80}; SEL_R=${SEL_R:-80}       # R: 80 epochs, checkpoint epoch 80
EP_K=${EP_K:-100}; SEL_K=${SEL_K:-80}      # K: 100 epochs, checkpoint epoch 80
EP_RK=${EP_RK:-180}; SEL_RK=${SEL_RK:-180} # RK: from R epoch 80 to cumulative epoch 180
N=${N:-1000}; SEEDS=${SEEDS:-"42 43 44"}
DIAG_N=${DIAG_N:-64}                       # progress diagnostic only
KV=$KDIR/vocab.json; RV=$RDIR/vocab.json
mkdir -p $CK $OUT
ARCH="--batch 32 --lr 1e-4 --d-model 512 --n-layer 24 --n-head 32 --max-len 1152 --dim-ff 1408 --grad-ckpt --amp --constrained --orthogonal --room-perm --room-perm-prob 0.5 --ckpt-every 20 --diag-n $DIAG_N"
EV_K="--vocab $KV --n $N --seed 42 --country 0 --constrained --orthogonal --aspect-max 10 --fp-fill 0.60 --fp-convex 0.70"
EV_R="--vocab $RV --n $N --seed 42 --country 1 --constrained --orthogonal --aspect-max 8 --fp-fill 0.60 --fp-convex 0.75"

# R: RPLAN-only
$PY scripts/train_wall_cycle.py --data $RDIR/train.jsonl --vocab $RV $ARCH --country 1 --epochs $EP_R --seed 42 --out $CK/r.pt
$PY scripts/eval_3seed.py $EV_R --ckpt $CK/r_ep$SEL_R.pt --json-out $OUT/r_s42.json

# K (target-only) and RK (initialized from R), per seed: drawable-clean (Table 5) and acceptance (Tables 7-8)
for S in $SEEDS; do
  $PY scripts/train_wall_cycle.py --data $KDIR/train.jsonl --vocab $KV $ARCH --country 0 --epochs $EP_K --seed $S --out $CK/k_s$S.pt
  $PY scripts/train_wall_cycle.py --data $KDIR/train.jsonl --vocab $KV $ARCH --country 0 --epochs $EP_RK --seed $S \
      --resume $CK/r_ep$SEL_R.pt --out $CK/rk_s$S.pt
  $PY scripts/eval_3seed.py $EV_K --ckpt $CK/k_s${S}_ep$SEL_K.pt   --json-out $OUT/k_s$S.json
  $PY scripts/eval_3seed.py $EV_K --ckpt $CK/rk_s${S}_ep$SEL_RK.pt --json-out $OUT/rk_s$S.json
  $PY scripts/eval_acceptance.py --ckpt $CK/rk_s${S}_ep$SEL_RK.pt --vocab $KV --n $N --seed 42 --json-out $OUT/acceptance_rk_s$S.json
done

# Relation to the training data (Section 4.4.1), seed 42
$PY scripts/novelty_nn.py --ckpt $CK/k_s42_ep$SEL_K.pt   --vocab $KV --data $KDIR --n $N --json-out $OUT/novelty_k_s42.json
$PY scripts/novelty_nn.py --ckpt $CK/rk_s42_ep$SEL_RK.pt --vocab $KV --data $KDIR --n $N --json-out $OUT/novelty_rk_s42.json

# Ground-truth reference (Section 4.4.1)
$PY scripts/measure_corpus.py --corpus $KDIR/train.jsonl --vocab $KV --n 100000 --json-out $OUT/gt_corpus_train.json

# Deduplicated training set (Section 4.4.1): same procedure on the listed plans
$PY scripts/subset_by_ids.py --src $KDIR --ids data/splits/korean_dedup_train.txt --out ${KDIR}_dedup
for S in $SEEDS; do
  $PY scripts/train_wall_cycle.py --data ${KDIR}_dedup/train.jsonl --vocab $KV $ARCH --country 0 --epochs $EP_K --seed $S --out $CK/k_dedup_s$S.pt
  $PY scripts/train_wall_cycle.py --data ${KDIR}_dedup/train.jsonl --vocab $KV $ARCH --country 0 --epochs $EP_RK --seed $S \
      --resume $CK/r_ep$SEL_R.pt --out $CK/rk_dedup_s$S.pt
  $PY scripts/eval_3seed.py $EV_K --ckpt $CK/k_dedup_s${S}_ep$SEL_K.pt   --json-out $OUT/dedup_k_s$S.json
  $PY scripts/eval_3seed.py $EV_K --ckpt $CK/rk_dedup_s${S}_ep$SEL_RK.pt --json-out $OUT/dedup_rk_s$S.json
done
echo "done: results in $OUT"
