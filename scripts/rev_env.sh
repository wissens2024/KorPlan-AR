# Buildings revision (buildings-4794535) experiment environment — sourced by rev_worker.sh
export PYTHONPATH=src
P=${PYTHON:-python}
G=data/staging/tokens_korean_gated_grouped
RV=data/staging/tokens_rplan/vocab.json
R=ckpts/korplan_ar_r_roomperm_seed42
BIG="--d-model 512 --n-layer 24 --n-head 32 --dim-ff 1408"
COMMON="--batch 32 --lr 1e-4 --max-len 1152 --diag-every 20 --ckpt-every 20 --constrained --orthogonal --grad-ckpt --amp --room-perm --room-perm-prob 0.5"
TR="--data $G/train.jsonl --vocab $G/vocab.json $COMMON --country 0"
EV="--vocab $G/vocab.json --n 1000 --seed 42 --country 0 --constrained --orthogonal --aspect-max 10 --fp-fill 0.60 --fp-convex 0.70"
O=results_rev
ev()  { $P scripts/eval_3seed.py $EV --ckpt ckpts/$1.pt --json-out $O/$1.json; }        # drawable / connectivity
nov() { $P scripts/novelty_nn.py --ckpt ckpts/$1.pt --vocab $G/vocab.json --data $G --json-out $O/nov_$1.json; }
# generate once on GPU, metrics on CPU in the background (eval_saved / novelty_saved / accept_saved)
gen() { local c=$1; shift; $P scripts/gen_save.py --ckpt ckpts/$c.pt --vocab $G/vocab.json --out $O/samples/$c${TAG:-}.jsonl "$@"; }
cpu() { local s=$O/samples/$1.jsonl
  ( CUDA_VISIBLE_DEVICES="" $P scripts/eval_saved.py --samples $s --vocab $G/vocab.json --json-out $O/ev_$1.json \
    && CUDA_VISIBLE_DEVICES="" $P scripts/novelty_saved.py --samples $s --eval $O/ev_$1.json --vocab $G/vocab.json --data $G --json-out $O/nov_$1.json \
    && CUDA_VISIBLE_DEVICES="" $P scripts/accept_saved.py --samples $s --eval $O/ev_$1.json --vocab $G/vocab.json --json-out $O/acc_$1.json \
    && touch $O/done/cpu_$1 || touch $O/fail/cpu_$1 ) > $O/logs/cpu_$1.log 2>&1 & }
ge() { gen "$@" && cpu $1${TAG:-}; }    # usage: ge CKPTNAME [gen_save options]; TAG=_suffix for variants
