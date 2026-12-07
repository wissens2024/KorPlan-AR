"""Select token records by plan identifier.

Used to form the deduplicated training set of the paper from a token corpus:
    python scripts/subset_by_ids.py --src <token_dir> --ids data/splits/korean_dedup_train.txt \
        --out <dedup_dir>
The training split of <src> is reduced to the listed plans; val/test and vocab.json are copied unchanged.
The list contains one plan per group of repeated drawings, excluding groups with a copy in val/test.
"""
import argparse, json, os, shutil

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True); ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
keep = {l.strip() for l in open(a.ids) if l.strip()}
os.makedirs(a.out, exist_ok=True)
n = 0
with open(os.path.join(a.out, "train.jsonl"), "w") as f:
    for l in open(os.path.join(a.src, "train.jsonl")):
        if json.loads(l)["id"] in keep: f.write(l); n += 1
for fn in ("val.jsonl", "test.jsonl", "vocab.json"):
    if os.path.exists(os.path.join(a.src, fn)): shutil.copy(os.path.join(a.src, fn), os.path.join(a.out, fn))
print("selected", n, "of", len(keep), "listed plans")
