"""Appendix A for the revision: vocabulary by class, sequence-length statistics, and an annotated toy sequence
produced by the real codec (encode -> decode round trip). The toy plan is synthetic (not from any dataset)."""
import json, sys, statistics as st
sys.path.insert(0, "src")
from plan2graph import wallcycle_codec as wc
D = "data/staging/tokens_korean_gated_grouped"
V = json.load(open(f"{D}/vocab.json", encoding="utf-8"))
groups = [("special", 0, V["meta"]), ("meta", V["meta"], V["scope"]), ("scope", V["scope"], V["units"]), ("units", V["units"], V["coord"]),
          ("coord", V["coord"], V["cref"]), ("cref", V["cref"], V["role"]), ("role", V["role"], V["pos"]), ("pos", V["pos"], V["room"]),
          ("room", V["room"], V["size"])]
out = {"classes": {g: {"first": a, "last": b - 1, "n": b - a} for g, a, b in groups}, "size": V["size"], "grid": V["grid"]}
lens = {}
for sp in ("train", "val", "test"):
    L = [json.loads(l)["n_tokens"] for l in open(f"{D}/{sp}.jsonl", encoding="utf-8")]
    lens[sp] = {"n": len(L), "mean": round(st.mean(L), 1), "median": st.median(L), "max": max(L), "min": min(L)}
out["seq_len_grouped"] = lens
R = {r: i for i, r in enumerate(wc.ROLES)}
corners = [(0, 0), (0, 48), (0, 64), (64, 0), (64, 48), (128, 0), (128, 48), (128, 64)]
ci = {c: i for i, c in enumerate(corners)}
rooms = [{"id": 0, "role_id": R["거실"], "cycle": [ci[(0, 0)], ci[(64, 0)], ci[(64, 48)], ci[(0, 48)]]},
         {"id": 1, "role_id": R["침실"], "cycle": [ci[(64, 0)], ci[(128, 0)], ci[(128, 48)], ci[(64, 48)]]},
         {"id": 2, "role_id": R["발코니"], "cycle": [ci[(0, 48)], ci[(64, 48)], ci[(128, 48)], ci[(128, 64)], ci[(0, 64)]]}]
openings = [{"kind": "door", "edge": (ci[(64, 0)], ci[(64, 48)]), "pos": 8, "rooms": [0, 1]},
            {"kind": "open", "rooms": [0, 2]},
            {"kind": "window", "edge": (ci[(128, 64)], ci[(0, 64)]), "pos": 8, "rooms": [2]}]
canon = wc.Canon(grid=128, bbox=[0, 0, 128, 64], meta={"country": "KR", "housing": "apartment", "label_schema": "korean_13cat", "scope": "unit", "units": 1},
                 corners=corners, rooms=rooms, openings=openings)
toks = wc.encode(canon, V)
EN = {"거실": "living", "침실": "bedroom", "발코니": "balcony"}
def name(t):
    sp = {0: "<BOS>", 1: "<EOS>", 2: "<CORNERS>", 3: "<ROOMS>", 4: "<OPENINGS>", 5: "<ROOM_END>", 6: "<DOOR>", 7: "<WINDOW>", 8: "<OPEN>"}
    if t in sp: return sp[t]
    for g, a, b in groups:
        if a <= t < b:
            k = t - a
            if g == "meta": return f"<META:{(wc.COUNTRIES + wc.HOUSING + wc.SCHEMAS)[k] if k < 9 else k}>"
            if g == "scope": return f"<SCOPE:{wc.SCOPES[k]}>"
            if g == "units": return f"<UNITS:{k}>"
            if g == "coord": return f"<C:{k}>"
            if g == "cref": return f"<CREF:{k}>"
            if g == "role": return f"<ROLE:{EN.get(wc.ROLES[k], wc.ROLES[k])}>"
            if g == "pos": return f"<POS:{k}>"
            if g == "room": return f"<ROOM:{k}>"
out["toy_tokens"] = toks
out["toy_annotated"] = " ".join(name(t) for t in toks)
back = wc.decode(toks, V)
out["toy_roundtrip"] = {"corners": [list(c) for c in back.corners], "rooms": [(wc.ROLES[r["role_id"]], r["cycle"]) for r in back.rooms],
                        "openings": [{k: v for k, v in o.items()} for o in back.openings]}
json.dump(out, open("results_rev/appendix_vocab_rev.json", "w"), indent=1, ensure_ascii=False, default=str)
print(json.dumps({k: out[k] for k in ("classes", "seq_len_grouped", "toy_annotated", "toy_roundtrip")}, indent=1, ensure_ascii=False, default=str))
