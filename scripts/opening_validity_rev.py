"""NOT CITED (2026-12-19): this distance-based check gives 33% "invalid" doors even on real plans, so it does not measure
attachment correctly. The cited measurement is scripts/opening_edge_rev.py (corner pair is not a room edge).

Opening attachment validity (found 2026-12-19): the decoding mask only checks that an opening refers to listed corners
and rooms, not that the corner pair is a room edge. This measures, per opening, whether it is geometrically attached:
  door   valid if its position lies within tau*L of the boundary of BOTH rooms it connects
  window valid if its position lies within tau*L of the boundary of at least one room (attached = nearest such room)
tau = 0.02 (the representation-aware allowance), L = longer side of the plan's room bounding box."""
import json, sys, argparse
sys.path.insert(0, "src")
from collections import Counter
from shapely.geometry import Point, Polygon
from plan2graph import wallcycle_codec as wc
ap = argparse.ArgumentParser(); ap.add_argument("files", nargs="+"); ap.add_argument("--tau", type=float, default=0.02)
ap.add_argument("--vocab", default="data/staging/tokens_korean_gated_grouped/vocab.json"); a = ap.parse_args()
V = json.load(open(a.vocab, encoding="utf-8"))
res = {}
for path in a.files:
    c = Counter(); n = 0; plans_bad = 0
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
                try: P[str(k)] = Polygon(p).exterior
                except Exception: pass
        if not P: continue
        n += 1
        xs = [q[0] for e in P.values() for q in e.coords]; ys = [q[1] for e in P.values() for q in e.coords]
        tol = a.tau * max(max(xs) - min(xs), max(ys) - min(ys))
        bad = False
        for d in g["doors"]:
            pt = Point(d["position"]); cn = [str(x) for x in d["connects"]]
            ok = len(cn) == 2 and cn[0] != cn[1] and all(k in P and P[k].distance(pt) <= tol for k in cn)
            c["door_valid" if ok else "door_invalid"] += 1; bad |= not ok
        for w in g["windows"]:
            pt = Point(w["position"])
            ok = any(e.distance(pt) <= tol for e in P.values())
            c["win_valid" if ok else "win_invalid"] += 1; bad |= not ok
        plans_bad += bad
    nd = c["door_valid"] + c["door_invalid"]; nw = c["win_valid"] + c["win_invalid"]
    res[path] = {"plans": n, "doors": nd, "door_invalid_pct": round(100 * c["door_invalid"] / max(nd, 1), 1),
                 "windows": nw, "window_invalid_pct": round(100 * c["win_invalid"] / max(nw, 1), 1),
                 "plans_with_invalid_opening_pct": round(100 * plans_bad / max(n, 1), 1)}
    print(path.split("/")[-1], res[path], flush=True)
