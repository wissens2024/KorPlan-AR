"""Layout grouping between the validation and evaluation partitions (Buildings revision, 2026-12-21).

build_grouped_tokens.py removed every training plan near-identical to a validation or evaluation plan, but copied the
validation and evaluation files unchanged; with the same near-copy measure (label IoU of 64x64 room-type maps, max over
the 8 rotations/reflections, threshold 0.99) 269 of the 541 evaluation plans had a near-identical validation plan.
The validation plans calibrate the connectivity allowance and the rule profile, so evaluation plans near-identical to a
validation plan are removed: the evaluation partition then checks the calibration on layouts not used for it.
The training and validation files are not changed (no model is retrained). The original evaluation file is kept as
test_before_heldout_grouping.jsonl; the report is added to grouped_split_report.json under "heldout_grouping".
"""
from __future__ import annotations
import argparse, json, os, shutil, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import numpy as np
import build_grouped_tokens as B


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/staging/tokens_korean_gated_grouped")
    ap.add_argument("--thr", type=float, default=0.99)
    a = ap.parse_args()
    D = a.dir
    orig = f"{D}/test_before_heldout_grouping.jsonl"
    if not os.path.exists(orig):
        shutil.copy2(f"{D}/test.jsonl", orig)
    vocab = json.load(open(f"{D}/vocab.json", encoding="utf-8"))
    va, vm = B.load(f"{D}/val.jsonl", vocab)
    te, tm = B.load(orig, vocab)
    tr, trm = B.load(f"{D}/train.jsonl", vocab)
    V = np.stack([m for m in vm if m is not None])
    tok = [i for i, m in enumerate(tm) if m is not None]
    S = B.sims([tm[i] for i in tok], V, "cpu").max(1)
    drop = {tok[k] for k in np.nonzero(S >= a.thr)[0]}
    keep = [i for i in range(len(te)) if i not in drop]
    with open(f"{D}/test.jsonl", "w", encoding="utf-8") as fo:
        for i in keep:
            fo.write(json.dumps(te[i], ensure_ascii=False) + "\n")
    # checks on the final partitions
    T2 = np.stack([tm[i] for i in keep if tm[i] is not None])
    vt = float(B.sims([m for m in vm if m is not None], T2, "cpu").max()) if len(T2) else 0.0
    TR = np.stack([m for m in trm if m is not None])
    tr_v = float(B.sims([m for m in vm if m is not None], TR, "cpu").max())
    tr_t = float(B.sims([tm[i] for i in keep if tm[i] is not None], TR, "cpu").max())
    rep_path = f"{D}/grouped_split_report.json"
    rep = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
    rep["heldout_grouping"] = {
        "script": "scripts/group_heldout_rev.py", "thr": a.thr,
        "test_in": len(te), "test_not_rasterisable_kept": len(te) - len(tok),
        "test_dropped_near_validation": len(drop), "test_out": len(keep), "val": len(va), "train": len(tr),
        "max_similarity_validation_vs_final_test": round(vt, 4),
        "max_similarity_validation_vs_train": round(tr_v, 4), "max_similarity_final_test_vs_train": round(tr_t, 4),
        "dropped_ids": sorted(te[i]["id"] for i in drop)}
    json.dump(rep, open(rep_path, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in rep["heldout_grouping"].items() if k != "dropped_ids"}, indent=1))


if __name__ == "__main__":
    main()
