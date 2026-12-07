#!/bin/bash
# Training and evaluation commands for the reported experiments (one GPU, run from the repository root).
# Requires the token corpora (see README, "Data") at $KDIR (target) and $RDIR (RPLAN), and writes checkpoints to ckpts/.
set -e
export PYTHONPATH=src
KDIR=${KDIR:-data/tokens_korean}; RDIR=${RDIR:-data/tokens_rplan}; OUT=${OUT:-results_repro}
KV=$KDIR/vocab.json; RV=$RDIR/vocab.json
mkdir -p ckpts $OUT
ARCH="--batch 32 --lr 1e-4 --d-model 512 --n-layer 24 --n-head 32 --max-len 1152 --dim-ff 1408 --grad-ckpt --amp --constrained --orthogonal --room-perm --room-perm-prob 0.5 --ckpt-every 20"
EV_K="--vocab $KV --n 1000 --seed 42 --country 0 --constrained --orthogonal --aspect-max 10 --fp-fill 0.60 --fp-convex 0.70"
EV_R="--vocab $RV --n 1000 --seed 42 --country 1 --constrained --orthogonal --aspect-max 8 --fp-fill 0.60 --fp-convex 0.75"

# R: RPLAN-only (80 epochs) -> ckpts/r_ep80.pt
python scripts/train_wall_cycle.py --data $RDIR/train.jsonl --vocab $RV $ARCH --country 1 --epochs 80 --seed 42 --out ckpts/r.pt
python scripts/eval_3seed.py $EV_R --ckpt ckpts/r_ep80.pt --json-out $OUT/r_s42.json

# K (target-only, 100 epochs, checkpoint epoch 80) and RK (from R epoch 80, to cumulative epoch 180), three seeds
for S in 42 43 44; do
  python scripts/train_wall_cycle.py --data $KDIR/train.jsonl --vocab $KV $ARCH --country 0 --epochs 100 --seed $S --out ckpts/k_s$S.pt
  python scripts/train_wall_cycle.py --data $KDIR/train.jsonl --vocab $KV $ARCH --country 0 --epochs 180 --seed $S \
      --resume ckpts/r_ep80.pt --out ckpts/rk_s$S.pt
  python scripts/eval_3seed.py $EV_K --ckpt ckpts/k_s${S}_ep80.pt   --json-out $OUT/k_s$S.json     # drawable-clean (Table 5, Sec. 4.4.1)
  python scripts/eval_3seed.py $EV_K --ckpt ckpts/rk_s${S}_ep180.pt --json-out $OUT/rk_s$S.json
  python scripts/eval_acceptance.py --ckpt ckpts/rk_s${S}_ep180.pt --vocab $KV --n 1000 --seed 42 \
      --json-out $OUT/acceptance_rk_s$S.json                                                       # Tables 7-8
done

# Relation to the training data (Sec. 4.4.1), seed 42
python scripts/novelty_nn.py --ckpt ckpts/k_s42_ep80.pt   --vocab $KV --data $KDIR --json-out $OUT/novelty_k_s42.json
python scripts/novelty_nn.py --ckpt ckpts/rk_s42_ep180.pt --vocab $KV --data $KDIR --json-out $OUT/novelty_rk_s42.json

# Ground-truth reference (Sec. 4.4.1) and connectivity calibration (Table 6)
python scripts/measure_corpus.py --corpus $KDIR/train.jsonl --vocab $KV --n 100000 --json-out $OUT/gt_corpus_train.json

# Deduplicated training set (Sec. 4.4.1): same procedure on the listed plans
python scripts/subset_by_ids.py --src $KDIR --ids data/splits/korean_dedup_train.txt --out ${KDIR}_dedup
for S in 42 43 44; do
  python scripts/train_wall_cycle.py --data ${KDIR}_dedup/train.jsonl --vocab $KV $ARCH --country 0 --epochs 100 --seed $S --out ckpts/k_dedup_s$S.pt
  python scripts/train_wall_cycle.py --data ${KDIR}_dedup/train.jsonl --vocab $KV $ARCH --country 0 --epochs 180 --seed $S \
      --resume ckpts/r_ep80.pt --out ckpts/rk_dedup_s$S.pt
  python scripts/eval_3seed.py $EV_K --ckpt ckpts/k_dedup_s${S}_ep80.pt   --json-out $OUT/dedup_k_s$S.json
  python scripts/eval_3seed.py $EV_K --ckpt ckpts/rk_dedup_s${S}_ep180.pt --json-out $OUT/dedup_rk_s$S.json
done
