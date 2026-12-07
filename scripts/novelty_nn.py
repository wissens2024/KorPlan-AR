"""Novelty of generated plans: nearest-neighbour layout similarity to the training set (Tier 2, paper).

Generates the same samples as eval_3seed/eval_acceptance (same ckpt, seed, prefix, chunk 4, T=1.0, top-k 40, constrained
+ orthogonal mask), decodes and rectifies them exactly as in the evaluation, and compares each plan with every training
plan. Layout = room-type label map: polygons normalised to the plan bounding box (aspect preserved), rasterised on
64x64. Similarity = label IoU = |pixels with the same non-empty label| / |pixels non-empty in either|. The maximum over
the 8 rotations/reflections of the generated plan is used. Reference: validation ground truth vs training set.
"""
from __future__ import annotations
import argparse, json, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import numpy as np, torch
from PIL import Image, ImageDraw
from plan2graph import wallcycle_codec as wc
from plan2graph.generators.wall_cycle import WallCycleLM, make_constraint_mask
import diag_placement as DP
from survey_outline import footprint_metrics
from render_geomclean import _min_unique_verts, _has_diagonal

G = 64
LAB: dict = {}

def raster(g):
    polys = [(r.get("base") or r.get("role") or "?", r["polygon"]) for r in g["rooms"].values() if len(r.get("polygon") or []) >= 3]
    if not polys: return None
    xs = [x for _, p in polys for x, _ in p]; ys = [y for _, p in polys for _, y in p]
    x0, y0, s = min(xs), min(ys), max(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    im = Image.new("L", (G, G), 0); d = ImageDraw.Draw(im)
    area = lambda p: abs(sum(p[i][0] * p[i - 1][1] - p[i - 1][0] * p[i][1] for i in range(len(p)))) / 2
    for role, p in sorted(polys, key=lambda rp: -area(rp[1])):   # large rooms first, small rooms stay visible
        lab = LAB.setdefault(role, len(LAB) + 1)
        d.polygon([((x - x0) / s * (G - 1), (y - y0) / s * (G - 1)) for x, y in p], fill=lab)
    return np.array(im, dtype=np.uint8)

def drawable(g, asp=10.0, fill=0.60, conv=0.70):
    m = DP.metrics(g); fp = footprint_metrics(g)
    return bool(m["selfint_rooms"] == 0 and _min_unique_verts(g) >= 4 and not _has_diagonal(g) and fp and fp["pieces"] == 1
                and fp["fill"] >= fill and fp["convex"] >= conv and m["overlap_frac"] < 0.25 and m["span_ratio"] < asp)

def variants(a):
    out = []
    for k in range(4):
        r = np.rot90(a, k); out += [r, r[:, ::-1]]
    res = []
    for v in out:   # re-anchor at the top-left of the occupied bounding box
        ys, xs = np.nonzero(v)
        w = np.zeros_like(v); c = v[ys.min():, xs.min():]; w[:c.shape[0], :c.shape[1]] = c; res.append(w)
    return np.stack(res)

def nn_sim(Q, T, dev):
    """Q: (n, 8, G, G) query variants; T: (m, G, G) training maps -> (n,) max label IoU and argmax index."""
    T = torch.tensor(T.reshape(len(T), -1), device=dev); Tn = T > 0
    best, arg = [], []
    for q in Q:
        q = torch.tensor(q.reshape(8, -1), device=dev)
        sims = []
        for v in q:
            same = ((T == v) & Tn).sum(1).float(); uni = (Tn | (v > 0)).sum(1).float()
            sims.append(same / uni.clamp(min=1))
        s = torch.stack(sims).max(0).values
        b = int(s.argmax()); best.append(float(s[b])); arg.append(b)
    return np.array(best), np.array(arg)

def load(path, vocab, limit=None):
    maps, ids = [], []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        try:
            g = wc.canon_to_graph(wc.decode(r["tokens"], vocab)); a = raster(g)
        except Exception:
            continue
        if a is not None: maps.append(a); ids.append(r["id"])
        if limit and len(maps) >= limit: break
    return np.stack(maps), ids

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--vocab", required=True)
    ap.add_argument("--data", default="data/staging/tokens_korean_gated")
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-new", type=int, default=650); ap.add_argument("--json-out", required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = json.load(open(args.vocab, encoding="utf-8"))
    ck = torch.load(args.ckpt, map_location=dev); a = ck["args"]
    dimff = ck["model"]["blocks.0.mlp.w1.weight"].shape[0]
    model = WallCycleLM(vocab["size"], d_model=a["d_model"], n_layer=a["n_layer"], n_head=a.get("n_head", 8),
                        max_len=a["max_len"], dim_ff=dimff).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    mask_fn = make_constraint_mask(vocab, orthogonal=True)
    bos, eos = wc.V.BOS, wc.V.EOS
    pre = [bos, vocab["meta"] + 0, vocab["meta"] + len(wc.COUNTRIES) + 0,
           vocab["meta"] + len(wc.COUNTRIES) + len(wc.HOUSING) + 0, vocab["scope"] + 0, vocab["units"] + 1]
    gen, dflag, toks = [], [], []
    for i in range(0, args.n, 4):
        k = min(4, args.n - i)
        out = model.generate(torch.tensor([pre] * k, device=dev), max_new=args.max_new, eos=eos,
                             temperature=1.0, top_k=40, mask_fn=mask_fn)
        for row in out.tolist():
            row = row[:row.index(eos) + 1] if eos in row else row
            try: g = wc.canon_to_graph(wc.decode(row, vocab))
            except Exception: continue
            if len(g.get("rooms") or {}) < 2: continue
            for r in g["rooms"].values():
                if r.get("polygon"): r["polygon"] = wc.rectify_diagonals(r["polygon"])
            m = raster(g)
            if m is None: continue
            gen.append(m); dflag.append(drawable(g)); toks.append(tuple(row))
        if (i + 4) % 200 < 4: print(f"  gen {min(i + 4, args.n)}/{args.n}", flush=True)
    del model; torch.cuda.empty_cache()
    T, tids = load(f"{args.data}/train.jsonl", vocab)
    V, vids = load(f"{args.data}/val.jsonl", vocab)
    train_tok = set(tuple(json.loads(l)["tokens"]) for l in open(f"{args.data}/train.jsonl", encoding="utf-8"))
    print(f"generated {len(gen)} | train {len(T)} | val {len(V)} | labels {len(LAB)}", flush=True)
    sg, ag = nn_sim(np.stack([variants(x) for x in gen]), T, dev)
    sv, _ = nn_sim(np.stack([variants(x) for x in V]), T, dev)
    dflag = np.array(dflag)
    def summ(s):
        if len(s) == 0:   # e.g. no drawable-clean plan among a few samples of an untrained model
            return {"n": 0}
        return {"n": int(len(s)), "median": round(float(np.median(s)), 3), "mean": round(float(s.mean()), 3),
                "p90": round(float(np.percentile(s, 90)), 3),
                **{f"ge{t}": round(float((s >= t).mean()) * 100, 1) for t in (0.8, 0.9, 0.95, 0.99)}}
    out = {"ckpt": args.ckpt, "seed": args.seed, "grid": G, "metric": "label IoU, max over 8 dihedral variants",
           "exact_token_copies": int(sum(t[:len(t)] in train_tok for t in toks)),
           "generated_all": summ(sg), "generated_drawable": summ(sg[dflag]), "val_ground_truth": summ(sv),
           "top_generated": [{"sim": round(float(sg[j]), 3), "train_id": tids[ag[j]], "drawable": bool(dflag[j])}
                             for j in np.argsort(-sg)[:10]]}
    # per-sample record + how frequent each matched training layout is in the training set (near-identical, >= 0.99)
    Tt = torch.tensor(T.reshape(len(T), -1), device=dev); Ttn = Tt > 0
    freq = {}
    for j in sorted(set(int(x) for x in ag[sg >= 0.99])):
        v = Tt[j]; same = ((Tt == v) & Ttn).sum(1).float(); uni = (Ttn | (v > 0)).sum(1).float()
        freq[j] = int((same / uni.clamp(min=1) >= 0.99).sum())
    out["per_sample"] = [{"sim": round(float(sg[j]), 4), "train_id": tids[ag[j]], "drawable": bool(dflag[j]),
                          "train_layout_freq": freq.get(int(ag[j]))} for j in range(len(sg))]
    out["distinct_train_layouts_hit_ge099"] = len(freq)
    json.dump(out, open(args.json_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)

if __name__ == "__main__":
    main()
