"""Layout-grouped training split (Buildings revision, Reviewer 2 point 2).

Starts from the de-duplicated training set (tokens_korean_gated_dedup: one plan per same-drawing group, groups that
also occur in val/test removed) and removes the remaining near-copies measured with the novelty metric of the paper
(label IoU of 64x64 room-type maps, max over the 8 rotations/reflections, scripts/novelty_nn.py):
  1. training plans are clustered with single linkage at similarity >= THR; one plan per cluster is kept (smallest id);
  2. a cluster is dropped completely if any member has similarity >= THR to any validation or test plan.
Validation and test files are copied unchanged, so no held-out plan has a training plan at >= THR.
"""
from __future__ import annotations
import argparse, json, os, shutil, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import numpy as np, torch
from plan2graph import wallcycle_codec as wc
import novelty_nn as NN

def load(path, vocab):
    rows, maps = [], []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); a = None
        try: a = NN.raster(wc.canon_to_graph(wc.decode(r["tokens"], vocab)))
        except Exception: pass
        rows.append(r); maps.append(a)
    return rows, maps

def sims(Q, T, dev):
    """Q: list of (G,G) maps, T: (m,G,G) -> (n,m) similarity, max over the 8 variants of each query."""
    Tt = torch.tensor(T.reshape(len(T), -1), device=dev); Tn = Tt > 0
    out = torch.zeros(len(Q), len(T))
    for i, q in enumerate(Q):
        best = None
        for v in torch.tensor(NN.variants(q).reshape(8, -1), device=dev):
            s = ((Tt == v) & Tn).sum(1).float() / (Tn | (v > 0)).sum(1).float().clamp(min=1)
            best = s if best is None else torch.maximum(best, s)
        out[i] = best.cpu()
    return out.numpy()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/staging/tokens_korean_gated_dedup")
    ap.add_argument("--out", default="data/staging/tokens_korean_gated_grouped")
    ap.add_argument("--thr", type=float, default=0.99)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = json.load(open(f"{a.src}/vocab.json", encoding="utf-8"))
    tr, tm = load(f"{a.src}/train.jsonl", vocab)
    va, vm = load(f"{a.src}/val.jsonl", vocab)
    te, tem = load(f"{a.src}/test.jsonl", vocab)
    ok = [i for i, m in enumerate(tm) if m is not None]
    held = [m for m in vm + tem if m is not None]
    T = np.stack([tm[i] for i in ok]); H = np.stack(held)
    S_tt = sims([tm[i] for i in ok], T, dev); S_tt = np.maximum(S_tt, S_tt.T)
    S_th = sims([tm[i] for i in ok], H, dev)
    par = list(range(len(ok)))
    def f(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for i, j in zip(*np.nonzero(np.triu(S_tt >= a.thr, 1))): par[f(i)] = f(j)
    clusters = {}
    for k in range(len(ok)): clusters.setdefault(f(k), []).append(k)
    hit = S_th.max(1) >= a.thr
    keep, n_drop_held, n_merge = set(), 0, 0
    for mem in clusters.values():
        if any(hit[k] for k in mem): n_drop_held += len(mem); continue
        rep = min(mem, key=lambda k: tr[ok[k]]["id"]); keep.add(ok[rep]); n_merge += len(mem) - 1
    no_raster = [i for i, m in enumerate(tm) if m is None]
    keep |= set(no_raster)   # cannot be compared: kept (count reported)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/train.jsonl", "w", encoding="utf-8") as fo:
        for i, r in enumerate(tr):
            if i in keep: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    for n in ("val.jsonl", "test.jsonl", "vocab.json"): shutil.copy(f"{a.src}/{n}", f"{a.out}/{n}")
    # check: held-out plans with a training plan >= thr after grouping
    kept_ok = [k for k in range(len(ok)) if ok[k] in keep]
    resid = int((S_th[kept_ok].max(0) >= a.thr).sum()) if kept_ok else 0
    rep = {"src": a.src, "thr": a.thr, "metric": "label IoU 64x64, max over 8 dihedral variants (novelty_nn.py)",
           "train_in": len(tr), "train_not_rasterisable_kept": len(no_raster), "clusters": len(clusters),
           "dropped_cluster_near_heldout": n_drop_held, "merged_within_train": n_merge, "train_out": len(keep),
           "val": len(va), "test": len(te), "heldout_with_train_ge_thr_after": resid,
           "cluster_size_max": max(len(m) for m in clusters.values())}
    json.dump(rep, open(f"{a.out}/grouped_split_report.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))

if __name__ == "__main__":
    main()
