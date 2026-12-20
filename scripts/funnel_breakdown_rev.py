"""Geometry-gate failure breakdown for the 13,325 -> 10,485 step (Buildings revision, R1-5.2 / R2-6).
Same logic as scripts/_gen_gated_ids.py (snap tol 3.5, periphery = balcony/outdoor-unit room/terrace/other), applied to
the original parsed graphs and the clean list of the paper; every failing criterion is recorded."""
import sys, json, os
from collections import Counter
sys.path.insert(0, "src")
from plan2graph import wallcycle_codec as wc
from shapely.geometry import Polygon
from shapely.ops import unary_union
TOL = 3.5; PERIPH = {"발코니", "실외기실", "테라스", "기타"}
ids = json.load(open("data/staging/korean_clean_ids.json.bak_20261113_115353", encoding="utf-8"))
ids = ids["ids"] if isinstance(ids, dict) else ids
ref = json.load(open("data/staging/korean_gated_ids.json.bak_20261113_115353", encoding="utf-8"))
ref = set(ref["ids"] if isinstance(ref, dict) else ref)
first, allc, passed = Counter(), Counter(), []
for k, pid in enumerate(ids):
    f = f"data/staging/parsed/graphs/{pid}.json"
    fails = []
    try:
        g = json.load(open(f, encoding="utf-8"))
    except Exception:
        fails = ["file_missing"]
    if not fails and len(g.get("rooms") or {}) < 2: fails = ["fewer_than_2_rooms"]
    if not fails:
        try:
            G = wc.canon_to_graph(wc.snap_split(wc.canonicalize(g, grid=128), tol=TOL))
        except Exception:
            fails = ["conversion_error"]
    if not fails:
        allp, core, bad, tot = [], [], 0, 0.0
        for rm in G["rooms"].values():
            p = rm.get("polygon") or []
            if len(p) < 3: bad += 1; continue
            P = Polygon(p)
            if not P.is_valid: bad += 1; continue
            if P.area <= 1: continue
            allp.append(P); tot += P.area
            if rm.get("role") not in PERIPH: core.append(P)
        if bad: fails.append("invalid_room_polygon")
        if not core: fails.append("no_core_room")
        else:
            if unary_union(core).geom_type == "MultiPolygon": fails.append("core_rooms_not_connected")
            ov = (tot - unary_union(allp).area) / tot if tot > 0 else 1.0
            if ov >= 0.05: fails.append("overlap_ge_5pct")
    if fails:
        first[fails[0]] += 1
        for x in fails: allc[x] += 1
    else:
        passed.append(pid)
    if (k + 1) % 2000 == 0: print(k + 1, len(passed), flush=True)
ps = set(passed)
out = {"n_clean": len(ids), "passed": len(passed), "reference_gated": len(ref), "same_as_reference": len(ps & ref),
       "only_here": len(ps - ref), "only_reference": len(ref - ps),
       "fail_first_criterion": dict(first), "fail_any_criterion": dict(allc),
       "n_fail_multi": None}
json.dump(out, open("results_rev/funnel_gate_breakdown.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
