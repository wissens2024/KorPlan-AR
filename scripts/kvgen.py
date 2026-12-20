"""Key/value-cached sampling for WallCycleLM (Buildings revision; inference only, model code unchanged).

WallCycleLM.generate re-runs the full sequence at every step (quadratic cost). The model has no positional
embedding, so caching each layer's keys and values gives the same logits up to floating-point summation order.
Sampling is otherwise identical to WallCycleLM.generate: same mask_fn(x, logits) call on the full token tensor,
same temperature/top-k/multinomial order, same EOS handling. With the same RNG state the sampled sequences are
expected to match the uncached ones except where two tokens' probabilities differ by less than float error.
"""
from __future__ import annotations
import torch
import torch.nn.functional as F


@torch.no_grad()
def generate_cached(model, prefix: torch.Tensor, max_new: int, eos: int, temperature: float = 1.0,
                    top_k: int | None = None, mask_fn=None, stats: dict | None = None):
    import time
    B, T0 = prefix.shape
    dev = prefix.device
    L = len(model.blocks)
    a0 = model.blocks[0].attn
    nh, dk = a0.n_head, a0.d_k
    Tmax = T0 + max_new
    assert Tmax <= model.max_len, "cache path assumes no window truncation"
    dt = model.tok.weight.dtype
    K = [torch.empty(B, nh, Tmax, dk, device=dev, dtype=dt) for _ in range(L)]
    Vc = [torch.empty(B, nh, Tmax, dk, device=dev, dtype=dt) for _ in range(L)]
    x = prefix
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    inp, pos = prefix, 0
    t_model = t_mask = 0.0
    for _ in range(max_new):
        t1 = time.time()
        h = model.tok(inp)                                   # dropout is identity in eval
        Tq = inp.size(1)
        for li, blk in enumerate(model.blocks):
            at = blk.attn
            hn = blk.n1(h)
            qkv = at.qkv(hn).view(B, Tq, 3, nh, dk).permute(0, 2, 3, 1, 4)
            q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
            K[li][:, :, pos:pos + Tq] = k
            Vc[li][:, :, pos:pos + Tq] = v
            kk, vv = K[li][:, :, :pos + Tq], Vc[li][:, :, :pos + Tq]
            if Tq > 1:
                out = F.scaled_dot_product_attention(q, kk, vv, is_causal=True)   # prefix pass: Tq == Tk
            else:
                out = F.scaled_dot_product_attention(q, kk, vv)                   # one query sees all keys
            out = out.transpose(1, 2).contiguous().view(B, Tq, -1)
            h = h + at.proj(out)
            h = h + blk.mlp(blk.n2(h))
        logits = model.head(model.norm(h[:, -1]))            # (B, vocab)
        pos += Tq
        if stats is not None:
            torch.cuda.synchronize() if dev.type == "cuda" else None
            t2 = time.time(); t_model += t2 - t1
        if mask_fn is not None:
            logits = mask_fn(x, logits)
        if stats is not None:
            t_mask += time.time() - t2
        logits = logits / max(1e-6, temperature)
        if top_k:
            vtop, _ = torch.topk(logits, top_k)
            logits[logits < vtop[:, [-1]]] = float("-inf")
        probs = logits.softmax(-1)
        nxt = torch.multinomial(probs, 1)
        nxt[done] = eos
        x = torch.cat([x, nxt], dim=1)
        done = done | (nxt.squeeze(1) == eos)
        inp = nxt
        if done.all():
            break
    if stats is not None:
        stats["t_model"] = stats.get("t_model", 0) + t_model
        stats["t_mask"] = stats.get("t_mask", 0) + t_mask
    return x
