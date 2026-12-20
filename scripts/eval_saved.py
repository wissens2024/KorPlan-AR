"""CPU metrics on saved samples (gen_save.py output) or on ground-truth token files (Buildings revision).

Reproduces the drawable-clean tally of scripts/eval_3seed.py exactly (same decode, rectify, thresholds) and adds, per
plan: connectivity at tau in {0, 0.5, 1, 2, 3, 4, 5}% of the plan span, door-graph connectivity (rooms joined by door or
open-boundary links), drawable variants using each connectivity criterion, and a self-intersection taxonomy.
"""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import networkx as nx
from shapely.geometry import Polygon, LineString
from plan2graph import wallcycle_codec as wc
import diag_placement as DP
from survey_outline import footprint_metrics
from render_geomclean import _min_unique_verts, _has_diagonal
from eval_3seed import single_pieces

# tau as defined in the paper (Section 4.2.1): rooms i, j connected when d(r_i, r_j) <= tau * L.
# single_pieces(g, b) buffers every polygon by b*L, i.e. joins rooms with d <= 2*b*L, so tau maps to b = tau / 2.
# "legacy" = single_pieces(g, 0.02), the value used for the reported "2%" figures (= tau 4% in the paper's definition).
TAUS = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06]
def pieces_tau(g, tau):
    return single_pieces(g, tau / 2.0)

def door_connected(g):
    keys = {str(k) for k in g["rooms"].keys()}
    G = nx.Graph(); G.add_nodes_from(keys)
    for e in g.get("edges") or []:
        u, v = str(e.get("from")), str(e.get("to"))
        if u in keys and v in keys: G.add_edge(u, v)
    return G.number_of_nodes() > 0 and nx.is_connected(G)

def selfint_kind(p):
    """Classify an invalid room polygon: repeat (cycle revisits a corner), spike (collinear back-tracking),
    cross (two non-adjacent edges cross), degenerate (< 3 distinct corners / zero area), other."""
    pts = [tuple(map(float, q)) for q in p]
    if len(pts) > 1 and pts[0] == pts[-1]: pts = pts[:-1]
    if len(set(pts)) < 3: return "degenerate"
    if len(set(pts)) < len(pts): return "repeat"
    n = len(pts)
    for i in range(n):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        u = (b[0] - a[0], b[1] - a[1]); v = (c[0] - b[0], c[1] - b[1])
        if u[0] * v[1] - u[1] * v[0] == 0 and u[0] * v[0] + u[1] * v[1] < 0: return "spike"
    segs = [LineString([pts[i], pts[(i + 1) % n]]) for i in range(n)]
    for i in range(n):
        for j in range(i + 2, n):
            if i == 0 and j == n - 1: continue
            if segs[i].intersects(segs[j]): return "cross"
    try:
        if Polygon(pts).area == 0: return "degenerate"
    except Exception: return "degenerate"
    return "other"

def plan_record(g, asp, fill, conv):
    m = DP.metrics(g); fp = footprint_metrics(g)
    ov, sp = m["overlap_frac"], m["span_ratio"]
    base = (m["selfint_rooms"] == 0 and _min_unique_verts(g) >= 4 and not _has_diagonal(g) and bool(fp)
            and fp["fill"] >= fill and fp["convex"] >= conv and ov < 0.25 and sp < asp)
    pieces = {t: pieces_tau(g, t) for t in TAUS}
    legacy = single_pieces(g, 0.02)
    dc = door_connected(g)
    kinds = []
    for r in g["rooms"].values():
        pp = r.get("polygon") or []
        if len(pp) >= 3:
            try: ok = Polygon(pp).is_valid
            except Exception: ok = False
            if not ok: kinds.append(selfint_kind(pp))
    return {"selfint_rooms": m["selfint_rooms"], "overlap": round(ov, 4), "span": round(sp, 3),
            "fp_pieces": fp["pieces"] if fp else None, "fill": round(fp["fill"], 3) if fp else None,
            "convex": round(fp["convex"], 3) if fp else None, "diag": bool(_has_diagonal(g)),
            "minverts_ok": bool(_min_unique_verts(g) >= 4),
            "pieces": {str(t): pieces[t] for t in TAUS}, "door_connected": dc,
            "drawable": bool(base and fp["pieces"] == 1),
            **{f"drawable_tau{t}": bool(base and pieces[t] == 1) for t in TAUS},
            "drawable_door": bool(base and dc), "drawable_legacy2pct": bool(base and legacy == 1),
            "drawable_door_and_tau0.02": bool(base and dc and pieces[0.02] == 1),
            "selfint_kinds": kinds,
            "n_rooms": len(g["rooms"]), "n_doors": len(g.get("doors") or []), "n_windows": len(g.get("windows") or [])}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", help="gen_save.py output"); ap.add_argument("--data", help="ground-truth token jsonl")
    ap.add_argument("--vocab", required=True); ap.add_argument("--json-out", required=True)
    ap.add_argument("--aspect-max", type=float, default=10.0); ap.add_argument("--fp-fill", type=float, default=0.60)
    ap.add_argument("--fp-convex", type=float, default=0.70); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    src = a.samples or a.data; meta = {}; recs = []; N = 0
    for line in open(src, encoding="utf-8"):
        r = json.loads(line)
        if "_meta" in r: meta = r["_meta"]; continue
        N += 1
        if a.limit and N > a.limit: N -= 1; break
        rec = {"i": r.get("i", N - 1), "id": r.get("id")}
        try: g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
        except Exception: rec["decoded"] = False; recs.append(rec); continue
        if len(g.get("rooms") or {}) < 2: rec["decoded"] = False; recs.append(rec); continue
        for rm in g["rooms"].values():
            if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
        rec["decoded"] = True; rec.update(plan_record(g, a.aspect_max, a.fp_fill, a.fp_convex)); recs.append(rec)
    dec = [r for r in recs if r["decoded"]]
    T = {"n": N, "decoded": len(dec), "drawable": sum(r["drawable"] for r in dec),
         "drawable_door": sum(r["drawable_door"] for r in dec),
         "door_connected": sum(r["door_connected"] for r in dec),
         "drawable_legacy2pct": sum(r["drawable_legacy2pct"] for r in dec),
         "drawable_door_and_tau0.02": sum(r["drawable_door_and_tau0.02"] for r in dec),
         "selfint0": sum(r["selfint_rooms"] == 0 for r in dec)}
    for t in TAUS:
        T[f"connected_tau{t}"] = sum(r["pieces"][str(t)] == 1 for r in dec)
        T[f"drawable_tau{t}"] = sum(r[f"drawable_tau{t}"] for r in dec)
    kinds = Counter(k for r in dec for k in r["selfint_kinds"])
    plan_kind = Counter(Counter(r["selfint_kinds"]).most_common(1)[0][0] for r in dec if r["selfint_kinds"])
    out = {"source": src, "gen_meta": meta, "thresholds": {"aspect_max": a.aspect_max, "fp_fill": a.fp_fill,
           "fp_convex": a.fp_convex, "overlap": 0.25}, "tally": T,
           "selfint_room_kinds": dict(kinds), "selfint_plan_main_kind": dict(plan_kind), "per_sample": recs}
    json.dump(out, open(a.json_out, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps({k: v for k, v in out.items() if k != "per_sample"}, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
