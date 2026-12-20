"""R1 7.2b — connectivity calibration on a second real dataset (CubiCasa5K).

Reads room polygons directly from each CubiCasa model.svg (Space groups, per floor: 'Floorplan Floor-N'),
and computes the same statistic as calib_connectivity_rev.py: share of real plans whose rooms form a single
piece when every gap d <= tau * L is closed (L = longer side of the plan's bounding box).

Plans = one floor of one CubiCasa sample whose parsed graph (data/releases/parsed/global_cubicasa/graphs/CC_<id>.json)
has meta.status == 'success' (graphs written by `python -m plan2graph.adapters.cubicasa --src data/raw/cubicasa5k
--out data/releases/parsed/global_cubicasa`). Two room sets:
  rooms      = Space classes kept by the converter (adapters/cubicasa._NON_ROOM excluded; Outdoor/Garage etc. dropped)
  all_spaces = every Space polygon except DimensionsLabel / FixedFurniture (keeps Outdoor, Undefined, ...)
"""
import json, os, sys, glob
import xml.etree.ElementTree as ET
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # repository root
sys.path.insert(0, os.path.join(ROOT, "scripts")); sys.path.insert(0, os.path.join(ROOT, "src"))
from shapely.geometry import Polygon
from shapely.ops import unary_union
from plan2graph.adapters import cubicasa as _cc

TAUS = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
RAW = os.path.join(ROOT, "data/raw/cubicasa5k")
GRAPHS = os.path.join(ROOT, "data/releases/parsed/global_cubicasa/graphs")
OUT = os.path.join(ROOT, "results_rev/connectivity_calibration_cubicasa.json")


def pieces(polys, tau):
    if not polys:
        return 99
    minx = min(p.bounds[0] for p in polys); miny = min(p.bounds[1] for p in polys)
    maxx = max(p.bounds[2] for p in polys); maxy = max(p.bounds[3] for p in polys)
    L = max(maxx - minx, maxy - miny)
    b = tau / 2.0 * L                     # same mapping as eval_saved.pieces_tau: d <= tau*L joins
    ps = [p.buffer(b) for p in polys] if b > 0 else polys
    u = unary_union(ps)
    return len(u.geoms) if u.geom_type == "MultiPolygon" else 1


def floor_polys(floor_el):
    rooms, alls = [], []
    for g in floor_el.iter():
        cls = g.attrib.get("class", "")
        if "Space" not in cls:
            continue
        label = cls.replace("Space", "").strip().split()[0] if cls.strip() != "Space" else "room"
        pts = None
        for ch in g.iter():
            if ch.tag.split("}")[-1] in ("polygon", "path") and ch.attrib.get("points"):
                pts = _cc._points(ch.attrib["points"]); break
        if not pts or len(pts) < 3:
            continue
        try:
            q = Polygon(pts)
        except Exception:
            continue
        if not q.is_valid or q.area <= 1:
            continue
        if label in ("DimensionsLabel", "FixedFurniture"):
            continue
        alls.append(q)
        if label not in _cc._NON_ROOM:
            rooms.append(q)
    return rooms, alls


def main():
    idx = {}
    for sub in ("high_quality_architectural", "high_quality", "colorful"):
        for d in glob.glob(os.path.join(RAW, sub, "*", "model.svg")):
            idx.setdefault(os.path.basename(os.path.dirname(d)), d)
    ids, skipped = [], Counter()
    for f in sorted(os.listdir(GRAPHS)):
        g = json.load(open(os.path.join(GRAPHS, f)))
        if g.get("meta", {}).get("status") != "success":
            skipped["status_not_success"] += 1; continue
        cid = f[3:-5]
        if cid not in idx:
            skipped["svg_not_found"] += 1; continue
        ids.append(cid)
    res = {k: {"n": 0, "conn": [0] * len(TAUS), "n_rooms": []} for k in ("rooms", "all_spaces")}
    n_floors = Counter()
    for i, cid in enumerate(ids):
        try:
            root = ET.parse(idx[cid]).getroot()
        except Exception:
            skipped["svg_parse_error"] += 1; continue
        floors = [el for el in root.iter() if "Floorplan" in el.attrib.get("class", "").split()]
        n_floors[len(floors)] += 1
        for fl in floors:
            rooms, alls = floor_polys(fl)
            for key, ps in (("rooms", rooms), ("all_spaces", alls)):
                if len(ps) < 2:
                    skipped[f"{key}_lt2"] += 1; continue
                r = res[key]; r["n"] += 1; r["n_rooms"].append(len(ps))
                for j, t in enumerate(TAUS):
                    r["conn"][j] += pieces(ps, t) == 1
        if i % 500 == 0:
            print(i, len(ids), {k: v["n"] for k, v in res.items()}, flush=True)
    out = {"source": "CubiCasa5K model.svg Space polygons, per floor", "n_samples": len(ids),
           "floors_per_sample": dict(sorted(n_floors.items())), "skipped": dict(skipped), "taus": TAUS}
    for k, r in res.items():
        n = r["n"]
        out[k] = {"n_plans": n, "mean_rooms": round(sum(r["n_rooms"]) / max(n, 1), 2),
                  "connected_pct": {f"{t:g}": round(100 * c / max(n, 1), 1) for t, c in zip(TAUS, r["conn"])}}
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
