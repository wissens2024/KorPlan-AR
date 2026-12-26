"""Rooms lost to snapping (Appendix B, 'collapsed to degenerate polygons'): for the plans of a token file, rooms of the
pre-snap geometry (tokens_korean_clean_nosnap/val.jsonl, same ids) minus rooms of the serialized geometry, by role.
usage: python bna_collapse.py SERIALIZED_VAL_JSONL OUT_JSON"""
import json, sys
from collections import Counter
sys.path.insert(0, "src")
from plan2graph import wallcycle_codec as wc
ser_path, out_path = sys.argv[1], sys.argv[2]
def rooms(path, vocab, keep=None):
    out = {}
    for l in open(path, encoding="utf-8"):
        r = json.loads(l)
        if keep is not None and r["id"] not in keep: continue
        try: g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
        except Exception: continue
        out[r["id"]] = Counter((x.get("role") or x.get("base")) for x in (g.get("rooms") or {}).values())
    return out
VS = json.load(open("data/staging/tokens_korean_gated_grouped/vocab.json", encoding="utf-8"))
VN = json.load(open("data/staging/tokens_korean_clean_nosnap/vocab.json", encoding="utf-8"))
ser = rooms(ser_path, VS)
pre = rooms("data/staging/tokens_korean_clean_nosnap/val.jsonl", VN, keep=set(ser))
ids = [i for i in ser if i in pre]
lost = Counter(); plans = 0; n_pre = 0; gained = 0
for i in ids:
    d = pre[i] - ser[i]; n_pre += sum(pre[i].values()); lost += d; plans += sum(d.values()) > 0
    gained += sum((ser[i] - pre[i]).values())
out = {"n_plans_serialized": len(ser), "n_plans_common": len(ids), "rooms_pre_snap": n_pre, "rooms_lost": sum(lost.values()),
       "rooms_lost_pct": round(100 * sum(lost.values()) / n_pre, 1), "plans_with_lost_room": plans, "rooms_gained": gained,
       "lost_by_role": dict(lost.most_common())}
json.dump(out, open(out_path, "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False))
