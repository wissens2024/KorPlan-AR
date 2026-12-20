"""Novelty, memorisation and diversity of saved samples (Buildings revision, Reviewer 2 point 2; Reviewer 1 6.3).

Three similarity measures between a generated plan and every training plan (max over training):
  label     : the paper's measure (scripts/novelty_nn.py) - 64x64 room-type label map, label IoU, max over 8 dihedral variants
  label+open: the same map with doors and windows drawn as their own labels (3x3 px marks), so plans that differ only in
              openings are distinguished
  graph     : room graph (node = room type + window flag, edge = door / open boundary); exact match = equal
              Weisfeiler-Lehman hash (3 iterations); continuous = cosine of WL subtree-feature counts
Diversity among drawable-clean samples: distinct layouts (single-linkage clusters at label+open >= 0.99), distinct
graph hashes, mean pairwise graph cosine. The validation ground truth is measured against the same training set.
"""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import numpy as np, torch, networkx as nx
from PIL import Image, ImageDraw
from plan2graph import wallcycle_codec as wc
import novelty_nn as NN

G = NN.G

def raster_open(g):
    polys = [(r.get("base") or r.get("role") or "?", r["polygon"]) for r in g["rooms"].values() if len(r.get("polygon") or []) >= 3]
    if not polys: return None
    xs = [x for _, p in polys for x, _ in p]; ys = [y for _, p in polys for _, y in p]
    x0, y0, s = min(xs), min(ys), max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    im = Image.new("L", (G, G), 0); d = ImageDraw.Draw(im)
    area = lambda p: abs(sum(p[i][0] * p[i - 1][1] - p[i - 1][0] * p[i][1] for i in range(len(p)))) / 2
    T = lambda x, y: ((x - x0) / s * (G - 1), (y - y0) / s * (G - 1))
    for role, p in sorted(polys, key=lambda rp: -area(rp[1])):
        d.polygon([T(x, y) for x, y in p], fill=NN.LAB.setdefault(role, len(NN.LAB) + 1))
    for kind, items in (("__door", g.get("doors") or []), ("__win", g.get("windows") or [])):
        lab = NN.LAB.setdefault(kind, len(NN.LAB) + 1)
        for o in items:
            if o.get("position"):
                cx, cy = T(*o["position"]); d.rectangle([cx - 1, cy - 1, cx + 1, cy + 1], fill=lab)
    return np.array(im, dtype=np.uint8)

def room_graph(g):
    win = Counter(w.get("belongs_to") for w in g.get("windows") or [])
    H = nx.Graph()
    for k, r in g["rooms"].items():
        lab = f'{r.get("base") or r.get("role")}|{int(win.get(k, 0) > 0 or win.get(str(k), 0) > 0)}'
        H.add_node(str(k), lab=lab.encode("unicode_escape").decode("ascii"))   # networkx WL hashing needs ASCII labels
    for e in g.get("edges") or []:
        u, v = str(e.get("from")), str(e.get("to"))
        if u in H and v in H: H.add_edge(u, v, lab=str(e.get("via", "door")).encode("unicode_escape").decode("ascii"))
    return H

def wl_feats(H):
    hs = nx.weisfeiler_lehman_subgraph_hashes(H, node_attr="lab", edge_attr="lab", iterations=3)
    c = Counter(H.nodes[n]["lab"] for n in H)
    for n, lst in hs.items(): c.update(lst)
    return c, nx.weisfeiler_lehman_graph_hash(H, node_attr="lab", edge_attr="lab", iterations=3)

def decode(tokens, vocab):
    g = wc.canon_to_graph(wc.decode(tokens, vocab))
    if len(g.get("rooms") or {}) < 2: return None
    for r in g["rooms"].values():
        if r.get("polygon"): r["polygon"] = wc.rectify_diagonals(r["polygon"])
    return g

def load_set(path, vocab):
    out = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "_meta" in r: continue
        try: g = decode(r["tokens"], vocab)
        except Exception: g = None
        out.append((r.get("i", r.get("id")), g, tuple(r["tokens"])))
    return out

def sims_max(Q, T, dev):
    if len(Q) == 0: return np.zeros(0), np.zeros(0, int)
    return NN.nn_sim(np.stack([NN.variants(q) for q in Q]), T, dev)

def cos_max(F, TF):
    keys = {k: i for i, k in enumerate({k for c in TF for k in c})}
    def vec(c):
        v = np.zeros(len(keys), np.float32)
        for k, n in c.items():
            if k in keys: v[keys[k]] = n
        return v
    Tm = np.stack([vec(c) for c in TF]); Tm /= np.linalg.norm(Tm, axis=1, keepdims=True).clip(1e-9)
    out = []
    for c in F:
        v = vec(c); nv = np.linalg.norm(v)
        out.append(float((Tm @ (v / nv)).max()) if nv > 0 else 0.0)
    return np.array(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True); ap.add_argument("--eval", help="eval_saved.py json (drawable flags)")
    ap.add_argument("--vocab", required=True); ap.add_argument("--data", default="data/staging/tokens_korean_gated_grouped")
    ap.add_argument("--json-out", required=True); ap.add_argument("--thr", type=float, default=0.99)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    train = [t for t in load_set(f"{a.data}/train.jsonl", vocab) if t[1] is not None]
    val = [t for t in load_set(f"{a.data}/val.jsonl", vocab) if t[1] is not None]
    gen = load_set(a.samples, vocab)
    draw = {}
    if a.eval:
        for r in json.load(open(a.eval, encoding="utf-8"))["per_sample"]:
            draw[r["i"]] = {k: r.get(k) for k in ("drawable", "drawable_tau0.02", "drawable_door")}
    train_tok = {t[2] for t in train}
    def measures(items):
        ok = [(i, g, tok) for i, g, tok in items if g is not None and NN.raster(g) is not None]
        L = np.stack([NN.raster(g) for _, g, _ in ok]) if ok else np.zeros((0, G, G), np.uint8)
        LO = np.stack([raster_open(g) for _, g, _ in ok]) if ok else np.zeros((0, G, G), np.uint8)
        WL = [wl_feats(room_graph(g)) for _, g, _ in ok]
        return ok, L, LO, WL
    tok_, TL, TLO, TWL = measures(train)
    thash = Counter(h for _, h in TWL)
    def score(items):
        ok, L, LO, WL = measures(items)
        s1, a1 = sims_max(list(L), TL, dev); s2, a2 = sims_max(list(LO), TLO, dev)
        s3 = cos_max([c for c, _ in WL], [c for c, _ in TWL])
        recs = []
        for j, (i, g, tok) in enumerate(ok):
            recs.append({"i": i, "sim_label": round(float(s1[j]), 4), "sim_label_open": round(float(s2[j]), 4),
                         "graph_cos": round(float(s3[j]), 4), "graph_exact": WL[j][1] in thash,
                         "exact_token_copy": tok in train_tok, "train_nn_label_open": tok_[a2[j]][0],
                         "wl_hash": WL[j][1], **draw.get(i, {})})
        return recs, LO, WL
    grec, GLO, GWL = score(gen)
    vrec, _, _ = score(val)
    def summ(recs):
        n = len(recs)
        if n == 0: return {"n": 0}
        f = lambda k, t=None: round(100 * sum((r[k] >= t) if t is not None else bool(r[k]) for r in recs) / n, 1)
        return {"n": n, "near_label_ge%.2f" % a.thr: f("sim_label", a.thr), "near_label_open_ge%.2f" % a.thr: f("sim_label_open", a.thr),
                "graph_exact": f("graph_exact"), "near_label_open_and_graph_exact":
                round(100 * sum(r["sim_label_open"] >= a.thr and r["graph_exact"] for r in recs) / n, 1),
                "exact_token_copy": f("exact_token_copy"),
                "median_label": float(np.median([r["sim_label"] for r in recs])),
                "median_label_open": float(np.median([r["sim_label_open"] for r in recs])),
                "median_graph_cos": float(np.median([r["graph_cos"] for r in recs]))}
    def diversity(sel):
        idx = [j for j, r in enumerate(grec) if sel(r)]
        if not idx: return {"n": 0}
        X = GLO[idx]; s, _ = (np.zeros(0), None)
        par = list(range(len(idx)))
        def f(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        Tt = torch.tensor(X.reshape(len(X), -1), device=dev); Tn = Tt > 0
        for j in range(len(idx)):
            best = None
            for v in torch.tensor(NN.variants(X[j]).reshape(8, -1), device=dev):
                sv = ((Tt == v) & Tn).sum(1).float() / (Tn | (v > 0)).sum(1).float().clamp(min=1)
                best = sv if best is None else torch.maximum(best, sv)
            for k in (best >= a.thr).nonzero().flatten().tolist():
                if k != j: par[f(j)] = f(k)
        hs = [GWL[j][1] for j in idx]
        feats = [GWL[j][0] for j in idx]
        keys = {k: q for q, k in enumerate({k for c in feats for k in c})}
        M = np.zeros((len(idx), len(keys)), np.float32)
        for q, c in enumerate(feats):
            for k, n in c.items(): M[q, keys[k]] = n
        M /= np.linalg.norm(M, axis=1, keepdims=True).clip(1e-9); C = M @ M.T
        mpair = float((C.sum() - np.trace(C)) / max(1, len(idx) * (len(idx) - 1)))
        return {"n": len(idx), "distinct_layouts_label_open": len({f(j) for j in range(len(idx))}),
                "distinct_graphs": len(set(hs)), "mean_pairwise_graph_cos": round(mpair, 4)}
    out = {"samples": a.samples, "train": f"{a.data}/train.jsonl", "n_train": len(train), "thr": a.thr,
           "generated_all": summ(grec), "validation_ground_truth": summ(vrec)}
    if draw:
        for key in ("drawable", "drawable_tau0.02", "drawable_door"):
            sub = [r for r in grec if r.get(key)]
            out[f"generated_{key}"] = summ(sub)
            out[f"generated_{key}_novel_count"] = sum(r["sim_label_open"] < a.thr and not r["graph_exact"] for r in sub)
            out[f"diversity_{key}"] = diversity(lambda r, k=key: r.get(k))
    out["per_sample"] = grec
    json.dump(out, open(a.json_out, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "per_sample"}, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
