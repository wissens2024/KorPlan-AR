# PATCHED COPY of scripts/conn_negctrl_rev.py for split (na) + acceptance B; see mk_bna_scripts.py
"""Negative controls for the connectivity criteria (Buildings revision, R2-4 / R1-5.8, R1-7.2).

Starting from connected ground-truth plans (pass at tau = 2%), two kinds of deliberately disconnected plans are made:
  detach : one room (random, seed 0) is moved away from the plan centre along the dominant axis by a gap of d x span
  pair   : two different ground-truth plans placed side by side with a gap of d x span (multi-unit layout)
For each d, the share rejected by the tau criterion (tau in 0..5%) and by door-graph connectivity is reported.
Also reports tau* = smallest tau at which each ground-truth plan becomes one piece (wall-gap distribution).
"""
import json, random, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from shapely.geometry import Polygon
from plan2graph import wallcycle_codec as wc
from eval_3seed import single_pieces
from eval_saved import door_connected, TAUS, pieces_tau

GAPS = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]

def load(path, vocab, limit=None):
    out = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        try: g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
        except Exception: continue
        if len(g.get("rooms") or {}) < 2: continue
        for rm in g["rooms"].values():
            if rm.get("polygon"): rm["polygon"] = [list(map(float, q)) for q in wc.rectify_diagonals(rm["polygon"])]
        out.append((r["id"], g))
        if limit and len(out) >= limit: break
    return out

def span(g):
    pts = [q for r in g["rooms"].values() for q in (r.get("polygon") or [])]
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)

def shifted(g, keys, dx, dy):
    h = {"rooms": {}, "edges": g.get("edges") or []}
    for k, r in g["rooms"].items():
        p = r.get("polygon") or []
        if k in keys: p = [[x + dx, y + dy] for x, y in p]
        h["rooms"][k] = {**r, "polygon": p}
    return h

def main():
    vocab = json.load(open("data/staging/tokens_korean_gated_grouped/vocab.json", encoding="utf-8"))
    plans = load("/home/ju/rev_docx/meas_bna/tok/val.jsonl", vocab) + \
            load("data/staging/tokens_korean_gated_grouped/train.jsonl", vocab, limit=600)
    rng = random.Random(0)
    taustar = []
    for _, g in plans:
        ts = next((t for t in TAUS if pieces_tau(g, t) == 1), None); taustar.append(ts)
    base = [(pid, g) for pid, g in plans if pieces_tau(g, 0.02) == 1]
    det = {d: {"n": 0, **{f"rej_tau{t}": 0 for t in TAUS}, "rej_door": 0} for d in GAPS}
    pair = {d: {"n": 0, **{f"rej_tau{t}": 0 for t in TAUS}, "rej_door": 0} for d in GAPS}
    for pid, g in base:
        x0, y0, x1, y1 = span(g); S = max(x1 - x0, y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        k = rng.choice([k for k, r in g["rooms"].items() if len(r.get("polygon") or []) >= 3])
        P = Polygon(g["rooms"][k]["polygon"]); rx, ry = P.centroid.x - cx, P.centroid.y - cy
        if abs(rx) >= abs(ry): ux, uy, edge = (1 if rx >= 0 else -1), 0, (x1 - P.bounds[2] if rx >= 0 else P.bounds[0] - x0)
        else: ux, uy, edge = 0, (1 if ry >= 0 else -1), (y1 - P.bounds[3] if ry >= 0 else P.bounds[1] - y0)
        other = [Polygon(r["polygon"]) for kk, r in g["rooms"].items() if kk != k and len(r.get("polygon") or []) >= 3]
        for d in GAPS:
            # move until the room is clear of every other room, then add the gap d*S
            step = 0.0
            for _ in range(400):
                Q = Polygon([[x + ux * step, y + uy * step] for x, y in g["rooms"][k]["polygon"]])
                if all(Q.distance(o) > 0 for o in other): break
                step += 0.5
            h = shifted(g, {k}, ux * (step + d * S), uy * (step + d * S))
            det[d]["n"] += 1
            for t in TAUS: det[d][f"rej_tau{t}"] += pieces_tau(h, t) != 1
            det[d]["rej_door"] += not door_connected(h)
    for j in range(min(300, len(base) - 1)):
        (_, a), (_, b) = base[j], base[j + 1]
        ax0, ay0, ax1, ay1 = span(a); bx0, by0, bx1, by1 = span(b); S = max(ax1 - ax0, ay1 - ay0, bx1 - bx0, by1 - by0) * 2
        for d in GAPS:
            off = ax1 - bx0 + d * S
            h = {"rooms": {}, "edges": []}
            for k, r in a["rooms"].items(): h["rooms"][f"a{k}"] = r
            for k, r in b["rooms"].items(): h["rooms"][f"b{k}"] = {**r, "polygon": [[x + off, y - by0 + ay0] for x, y in (r.get("polygon") or [])]}
            h["edges"] = [{"from": f"a{e['from']}", "to": f"a{e['to']}"} for e in a.get("edges") or []] + \
                         [{"from": f"b{e['from']}", "to": f"b{e['to']}"} for e in b.get("edges") or []]
            pair[d]["n"] += 1
            for t in TAUS: pair[d][f"rej_tau{t}"] += pieces_tau(h, t) != 1
            pair[d]["rej_door"] += not door_connected(h)
    pct = lambda tab: {str(d): {k: (round(100 * v / tab[d]["n"], 1) if k != "n" else v) for k, v in tab[d].items()} for d in tab}
    from collections import Counter
    out = {"n_plans": len(plans), "n_connected_at_2pct": len(base),
           "tau_star_distribution": {str(k): v for k, v in sorted(Counter(map(str, taustar)).items())},
           "detach_one_room": pct(det), "two_units_side_by_side": pct(pair),
           "tau_definition": "rooms connected when d <= tau*L (paper Sec. 4.2.1); legacy code value 0.02 = tau 0.04", "note": "gap d is a fraction of the plan span (two-unit case: of twice the larger unit span); rej = share rejected"}
    json.dump(out, open("/home/ju/rev_docx/meas_bna/conn_negative_control_na.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
