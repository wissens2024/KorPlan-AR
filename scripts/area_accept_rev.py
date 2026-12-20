"""Acceptance with the scale-dependent checks at several assumed exclusive areas (Buildings revision, Section 4.4.3).

For each plan: decode -> rectify diagonals -> estimate_scale(84) -> revised verification -> targeted correction
(rules_rev.correct_rev; room geometry unchanged) -> for each assumed area A: estimate_scale(A) -> verify_rev.
  C        = drawable (tau 2%, from the eval file) and L12 and L3 pass after correction (scale-independent)
  C_area_A = C and L4 (bedrooms >= 7 m2) and L6 (refuge >= 2 m2, only if a refuge space exists) pass at area A
At A = 84 this reproduces accept_C_primary / accept_C_area84 of numbers_rev.py (checked when --acc is given).
Generated samples: --samples (gen_save output) and --eval (eval_saved output); rates over all samples.
Real plans: --data (token jsonl) and --eval (eval_saved on the same file); rates over the decoded plans.
Usage: python scripts/area_accept_rev.py --samples S --eval E --vocab V --json-out O [--acc A]
"""
from __future__ import annotations
import argparse, copy, json, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import estimate_scale
import rules_rev

AREAS = [59.0, 74.0, 84.0, 101.0, 114.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples"); ap.add_argument("--data"); ap.add_argument("--eval", required=True)
    ap.add_argument("--vocab", required=True); ap.add_argument("--json-out", required=True); ap.add_argument("--acc")
    a = ap.parse_args()
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    ev = {r["i"]: r for r in json.load(open(a.eval, encoding="utf-8"))["per_sample"]}
    src = a.samples or a.data; real = a.data is not None
    n = 0; ndec = 0
    C = 0; CA = {A: 0 for A in AREAS}; L4 = {A: [0, 0] for A in AREAS}; L6 = {A: [0, 0] for A in AREAS}
    per = []
    idx = -1
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        if "_meta" in r: continue
        idx += 1; i = r.get("i", idx); n += 1
        e = ev.get(i, {})
        if real and e.get("id") not in (None, r.get("id")):
            raise SystemExit(f"id mismatch at {i}: {e.get('id')} vs {r.get('id')}")
        if not e.get("decoded"):
            per.append({"i": i, "decoded": False}); continue
        ndec += 1
        g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
        for rm in g["rooms"].values():
            if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
        estimate_scale(g)
        g2 = copy.deepcopy(g); rules_rev.verify_rev(g2)
        try:
            rules_rev.correct_rev(g2)
        except Exception:
            pass
        draw = bool(e.get("drawable_tau0.02"))
        rec = {"i": i, "decoded": True, "drawable_tau0.02": draw}
        okC = None
        for A in AREAS:
            estimate_scale(g2, ref_m2=A); v = rules_rev.verify_rev(g2)
            c = draw and v["L12_opening"].get("pass", True) and v["L3_egress"].get("pass", True)
            if okC is None: okC = c
            l4 = v["L4_bedroom"]; l6 = v["L6_refuge"]
            if l4.get("applicable"): L4[A][0] += 1; L4[A][1] += bool(l4.get("pass"))
            if l6.get("applicable"): L6[A][0] += 1; L6[A][1] += bool(l6.get("pass"))
            ca = c and all(v[x].get("pass", True) for x in ("L4_bedroom", "L6_refuge") if v[x].get("applicable"))
            CA[A] += ca; rec[f"C_area{int(A)}"] = bool(ca)
        C += okC; rec["C"] = bool(okC); per.append(rec)
    den = ndec if real else n
    pct = lambda x, d: round(100.0 * x / d, 1) if d else None
    out = {"source": src, "eval": a.eval, "n": n, "decoded": ndec, "denominator": den,
           "accept_C": pct(C, den), "accept_C_area": {str(int(A)): pct(CA[A], den) for A in AREAS},
           "L4_pass_pct": {str(int(A)): pct(L4[A][1], L4[A][0]) for A in AREAS},
           "L6_pass_pct": {str(int(A)): pct(L6[A][1], L6[A][0]) for A in AREAS},
           "L6_applicable": L6[84.0][0], "per_sample": per}
    if a.acc:
        acc = {r["i"]: r for r in json.load(open(a.acc, encoding="utf-8"))["per_sample"]}
        mism = 0
        for rec in per:
            r = acc.get(rec["i"], {})
            if not rec.get("decoded") or "after_rev" not in r: continue
            a2 = r["after_rev"]
            c = bool(r.get("drawable_tau0.02")) and a2["L12_opening"].get("pass", True) and a2["L3_egress"].get("pass", True)
            c84 = c and all(a2[x].get("pass", True) for x in ("L4_bedroom", "L6_refuge") if a2[x].get("applicable"))
            mism += (c != rec["C"]) + (c84 != rec["C_area84"])
        out["mismatch_vs_acc"] = mism
    json.dump(out, open(a.json_out, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "per_sample"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
