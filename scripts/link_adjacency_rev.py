"""Do door and open-boundary links join rooms that are geometrically adjacent? (opening tokens carry room references,
and the decoding mask checks only that the referenced rooms exist.) Adjacent = polygon distance <= tau*L."""
import json, sys
sys.path.insert(0, "src")
from collections import Counter
from shapely.geometry import Polygon
from plan2graph import wallcycle_codec as wc
V = json.load(open("data/staging/tokens_korean_gated_grouped/vocab.json", encoding="utf-8"))
TAUS = (0.0, 0.02, 0.04, 0.06)
res = {}
for path in sys.argv[1:]:
    c = Counter(); n = 0
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        try:
            g = wc.canon_to_graph(wc.decode(r["tokens"], V))
        except Exception:
            continue
        P = {}
        for k, x in g["rooms"].items():
            p = x.get("polygon") or []
            if len(p) >= 3:
                try:
                    q = Polygon(wc.rectify_diagonals(p))
                    P[str(k)] = q if q.is_valid else q.buffer(0)
                except Exception:
                    pass
        if len(P) < 2: continue
        n += 1
        b = [q.bounds for q in P.values() if not q.is_empty]
        L = max(max(x[2] for x in b) - min(x[0] for x in b), max(x[3] for x in b) - min(x[1] for x in b))
        for e in g["edges"]:
            a, bb, kind = str(e["from"]), str(e["to"]), e["via"]
            if a not in P or bb not in P or a == bb:
                c[kind + "_badref"] += 1; continue
            d = P[a].distance(P[bb]); c[kind + "_n"] += 1
            for t in TAUS:
                if d <= t * L + 1e-9: c[f"{kind}_{t}"] += 1
    out = {"plans": n}
    for kind in ("door", "open"):
        N = c[kind + "_n"]
        out[kind] = {"n": N, "self_or_missing_ref": c[kind + "_badref"],
                     **{f"adjacent_tau{t}": round(100 * c[f"{kind}_{t}"] / max(N, 1), 1) for t in TAUS}}
    res[path] = out
    print(path.split("/")[-1], json.dumps(out), flush=True)
json.dump(res, open("results_rev/link_adjacency_rev.json", "w"), indent=1)
