"""10% RPLAN subset for the pretraining-data control (Buildings revision, Reviewer 2 point 1).

Draws round(0.1 x N) of the N RPLAN training sequences without replacement (random.Random(0)) and keeps them in
file order; 72,555 -> 7,256 sequences. Training uses the vocabulary of the full RPLAN corpus (--vocab $RV).

usage: python scripts/build_rplan_subset_rev.py [--src data/staging/tokens_rplan] [--out data/staging/tokens_rplan_sub10]
"""
import argparse, os, random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/staging/tokens_rplan")
    ap.add_argument("--out", default="data/staging/tokens_rplan_sub10")
    ap.add_argument("--frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    lines = open(os.path.join(a.src, "train.jsonl"), encoding="utf-8").readlines()
    n = round(a.frac * len(lines))
    idx = sorted(random.Random(a.seed).sample(range(len(lines)), n))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "train.jsonl"), "w", encoding="utf-8") as f:
        f.writelines(lines[i] for i in idx)
    print({"train_in": len(lines), "subset": n, "seed": a.seed})


if __name__ == "__main__":
    main()
