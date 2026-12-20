"""Generate N plans once and save the raw token rows (Buildings revision).

Same model loading, seed, prefix, chunk size (4), temperature 1.0, top-k 40 and constrained/orthogonal mask as
scripts/eval_3seed.py and scripts/novelty_nn.py, so the saved rows are the samples those scripts evaluated. All metrics
are then computed on CPU from the saved file (scripts/eval_saved.py, scripts/novelty_saved.py).
Options --temperature/--top-k for the sampling-budget study; --xmask adds the inference-only edge-intersection mask.
Sampling uses the key/value cache in kvgen.py (same tokens as WallCycleLM.generate with the same RNG state: 40/40
identical sequences on korplan_ar_rk_dedup_s42_ep180); --no-kv falls back to the uncached WallCycleLM.generate.
"""
from __future__ import annotations
import argparse, json, sys, time
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import torch
from plan2graph import wallcycle_codec as wc
from plan2graph.generators.wall_cycle import WallCycleLM, make_constraint_mask

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--vocab", required=True)
    ap.add_argument("--n", type=int, default=1000); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--country", type=int, default=0); ap.add_argument("--max-new", type=int, default=650)
    ap.add_argument("--temperature", type=float, default=1.0); ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--xmask", action="store_true", help="edge-intersection mask at inference (xmask.py)")
    ap.add_argument("--no-kv", action="store_true", help="use the uncached WallCycleLM.generate")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    ck = torch.load(a.ckpt, map_location=dev); ca = ck["args"]
    dimff = ck["model"]["blocks.0.mlp.w1.weight"].shape[0]
    model = WallCycleLM(vocab["size"], d_model=ca["d_model"], n_layer=ca["n_layer"], n_head=ca.get("n_head", 8),
                        max_len=ca["max_len"], dim_ff=dimff).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    mask_fn = make_constraint_mask(vocab, orthogonal=True)
    if a.xmask:
        import xmask
        mask_fn = xmask.wrap(mask_fn, vocab)
    import kvgen
    bos, eos = wc.V.BOS, wc.V.EOS
    pre = [bos, vocab["meta"] + a.country, vocab["meta"] + len(wc.COUNTRIES) + 0,
           vocab["meta"] + len(wc.COUNTRIES) + len(wc.HOUSING) + 0, vocab["scope"] + 0, vocab["units"] + 1]
    t0 = time.time(); rows = []
    for i in range(0, a.n, 4):
        k = min(4, a.n - i)
        if a.no_kv:
            out = model.generate(torch.tensor([pre] * k, device=dev), max_new=a.max_new, eos=eos,
                                 temperature=a.temperature, top_k=a.top_k, mask_fn=mask_fn)
        else:
            out = kvgen.generate_cached(model, torch.tensor([pre] * k, device=dev), max_new=a.max_new, eos=eos,
                                        temperature=a.temperature, top_k=a.top_k, mask_fn=mask_fn)
        for row in out.tolist():
            rows.append(row[:row.index(eos) + 1] if eos in row else row)
        if (i + 4) % 200 < 4: print(f"  gen {min(i + 4, a.n)}/{a.n} {time.time() - t0:.0f}s", flush=True)
    sec = time.time() - t0
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(json.dumps({"_meta": {"ckpt": a.ckpt, "epoch": ck.get("epoch"), "n": a.n, "seed": a.seed,
                                      "temperature": a.temperature, "top_k": a.top_k, "xmask": a.xmask, "sampler": "uncached" if a.no_kv else "kv_cache",
                                      "gen_seconds": round(sec, 1), "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
                                      "peak_mem_mb": round(torch.cuda.max_memory_allocated() / 2**20) if dev == "cuda" else None}}) + "\n")
        for j, r in enumerate(rows): f.write(json.dumps({"i": j, "tokens": r}) + "\n")
    print(f"[saved] {a.out} {len(rows)} rows {sec:.0f}s", flush=True)

if __name__ == "__main__":
    main()
