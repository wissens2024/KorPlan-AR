"""Why do real apartment plans fail the L1/L2 opening-presence proxy? (Buildings revision, R2-5 rule validation.)
For every living room / bedroom without an attached window in the ground-truth plans: is it linked (door or open
boundary in the plan's edges) to a balcony, and does that balcony carry a window? Also counts windows per room type."""
import json, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
HAB = ("거실", "침실", "안방")   # 안방 = master bedroom (not in rules_legal.HABITABLE as submitted)
def role(r): return r.get("base") or r.get("role") or "?"
def nwin(r): return r.get("n_windows") or len(r.get("window_ids") or [])
def run(path, vocab):
    c = Counter(); win_by_role = Counter(); rooms_by_role = Counter(); plans = Counter()
    for line in open(path, encoding="utf-8"):
        t = json.loads(line)
        if "_meta" in t: continue
        try: g = wc.canon_to_graph(wc.decode(t["tokens"], vocab))
        except Exception: continue
        R = {str(k): v for k, v in g["rooms"].items()}
        for w in g.get("windows") or []:
            b = R.get(str(w.get("belongs_to")))
            if b is not None: win_by_role[role(b)] += 1
        for r in R.values(): rooms_by_role[role(r)] += 1
        nb = {k: set() for k in R}
        for e in g.get("edges") or []:
            a, b = str(e.get("from")), str(e.get("to"))
            if a in nb and b in nb: nb[a].add((b, e.get("via"))); nb[b].add((a, e.get("via")))
        fail = False; fail_sub = False
        for k, r in R.items():
            if role(r) not in HAB: continue
            c["hab_rooms"] += 1; c[f"hab_rooms_{role(r)}"] += 1
            if nwin(r) >= 1: c["hab_with_window"] += 1; c[f"hab_with_window_{role(r)}"] += 1; continue
            c[f"no_window_{role(r)}"] += 1
            fail = True; fail_sub = fail_sub or role(r) != "안방"
            bal = [(j, via) for j, via in nb[k] if role(R[j]) == "발코니"]
            if bal:
                c["no_window_linked_to_balcony"] += 1
                if any(nwin(R[j]) >= 1 for j, _ in bal): c["no_window_linked_to_balcony_with_window"] += 1
                for _, via in bal: c[f"balcony_link_via_{via}"] += 1
            else:
                c["no_window_no_balcony_link"] += 1
                c[f"no_window_no_balcony_role_{role(r)}"] += 1
        plans["n"] += 1; plans["fail_L1_incl_master"] += fail; plans["fail_L1_as_submitted"] += fail_sub
    return {"plans": dict(plans), "rooms": dict(c), "windows_by_room_type": dict(win_by_role.most_common(12)),
            "rooms_by_type": dict(rooms_by_role.most_common(16))}
vocab = json.load(open("data/staging/tokens_korean_gated_grouped/vocab.json", encoding="utf-8"))
out = {"val": run("data/staging/tokens_korean_gated_grouped/val.jsonl", vocab)}
if len(sys.argv) > 1: out["samples"] = run(sys.argv[1], vocab)
json.dump(out, open("results_rev/gt_window_audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
