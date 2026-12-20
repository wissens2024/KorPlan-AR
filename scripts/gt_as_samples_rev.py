"""Write a ground-truth token corpus in the gen_save.py sample format, so that accept_saved.py can score real plans
with the same verification and correction as generated plans (real-plan reference values, Section 5.2).

usage: python scripts/gt_as_samples_rev.py data/staging/tokens_korean_gated_grouped/val.jsonl /tmp/gt_val_as_samples.jsonl
then:  python scripts/eval_saved.py --data data/staging/tokens_korean_gated_grouped/val.jsonl --vocab $G/vocab.json \
           --json-out results_rev/gt_grouped_val.json
       python scripts/accept_saved.py --samples /tmp/gt_val_as_samples.jsonl --eval results_rev/gt_grouped_val.json \
           --vocab $G/vocab.json --json-out results_rev/gt_acc_grouped_val.json
"""
import argparse, json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--label", default="ground truth grouped val")
    a = ap.parse_args()
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": {"source": a.label}}) + "\n")
        for i, line in enumerate(open(a.src, encoding="utf-8")):
            r = json.loads(line)
            f.write(json.dumps({"i": i, "id": r["id"], "tokens": r["tokens"]}) + "\n")


if __name__ == "__main__":
    main()
