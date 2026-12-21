"""Revised rule profile (v1.1) for the Buildings revision - validated against real apartment plans.

Validating the submitted profile (src/plan2graph/rules_legal.py via gen_verify.verify_plan) on the 492 real validation
plans exposed four implementation defects; this module re-implements the checks with them corrected. The submitted
profile is left untouched and is still reported for comparison.
  1. Master bedrooms (role 안방) were not treated as habitable rooms (L1/L2/L4 checked only 거실 and 침실), although the
     correction step (gen_verify._HAB_ROLES) does treat them as habitable.
  2. Daylight/ventilation through a balcony was not credited. In Korean apartments living rooms and bedrooms usually
     open onto a balcony whose exterior wall carries the windows (76% of window-less habitable rooms in the real plans
     are linked to a balcony; 87% of those balconies have a window).
  3. The egress graph used doors only. Open boundaries (5,732 vs 4,419 doors in the validation plans) are passable, so
     rooms joined by open boundaries were counted as isolated and every real plan failed egress before correction.
  4. The window-to-floor-area ratio (L1_daylight_ratio) was listed as applied but always passed, because generated
     windows have no width. It is not evaluable and is dropped. L6 applies only to plans that contain a refuge space
     (alternatives such as a downward escape hatch are not represented), and L5 is reported but never aggregated
     because the assumed 84 m2 scale satisfies it by construction.

Checks (all on the decoded typed graph; adjacency = door and open-boundary edges):
  L12_opening   each living room / bedroom / master bedroom has its own window, or is linked to a balcony that has one
                (also reported: L12_own_window = own window only)
  L3_egress     every room except structural/shared-core rooms is reachable from the entrance through door/open edges
                (not evaluable without an entrance -> counted as a failure, as in the submitted profile)
  L4_bedroom    every bedroom and master bedroom >= 7 m2 under the assumed scale (design reference, not statutory)
  L5_dwelling   reported only
  L6_refuge     every refuge space >= 2 m2 under the assumed scale; applicable only when a refuge space exists
pass_all = L12_opening and L3_egress and L4_bedroom and L6_refuge (when applicable).

Window credit (2026-12-21): a window counts for every room whose edge carries it. The codec records a decoded window on
the first room (by id) of its corner-pair edge only, so a window on an edge shared by two rooms counted for one of them,
chosen by room numbering; window_credit() adds the other rooms of that edge (graph walls[].rooms / walls[].openings).
Correction (2026-12-21): a window is added on the longest exterior part of the room's edges, found geometrically
(exterior_runs: no room within LINK_TAU * L outside the edge). gen_verify._room_exterior_edges, used before, treated
every edge not repeated identically by another room as exterior, so an edge meeting another room at a T-junction counted
as exterior and some added windows sat on interior walls.
"""
from __future__ import annotations
import networkx as nx
from shapely.geometry import Polygon

HAB = {"거실", "침실", "안방"}
BED = {"침실", "안방"}
NOT_REQUIRED_REACH = {"구조물", "엘리베이터홀", "계단실"}
BED_MIN_M2, REFUGE_MIN_M2, DWELL_MIN_M2 = 7.0, 2.0, 14.0
RULES_REV = ["L12_opening", "L12_own_window", "L3_egress", "L4_bedroom", "L5_dwelling", "L6_refuge"]
AGG = ["L12_opening", "L3_egress", "L4_bedroom", "L6_refuge"]


def _role(r):
    return r.get("role") or r.get("base") or "기타"


def _area_m2(r, scale):
    p = r.get("polygon") or []
    if len(p) < 3 or not scale:
        return None
    try:
        return Polygon(p).area * scale ** 2 / 1e6
    except Exception:
        return None


LINK_TAU = 0.02


def link_filter(g: dict):
    """Geometric link check (option geom=True, added 2026-12-19). Opening tokens carry room references and the decoding
    mask only checks that the referenced corners/rooms exist, so a generated door or open boundary can join rooms that do
    not touch, and a door can sit on a corner pair that is not a room edge. With geom=True a link counts only if
      - the two rooms are within LINK_TAU * L of each other (L = longer side of the plan's room bounding box), and
      - for a decoded door, its corner pair is an edge of the decoded room geometry (on_wall is not None).
    Doors added by correct_rev have no 'on_wall' key and are placed on a shared wall, so they pass."""
    P = {}
    for k, r in (g.get("rooms") or {}).items():
        p = r.get("polygon") or []
        if len(p) >= 3:
            try:
                q = Polygon(p)
                q = q if q.is_valid else q.buffer(0)
                if not q.is_empty:
                    P[str(k)] = q
            except Exception:
                pass
    if not P:
        return lambda a, b, d=None: False
    bb = [q.bounds for q in P.values()]
    tol = LINK_TAU * max(max(x[2] for x in bb) - min(x[0] for x in bb), max(x[3] for x in bb) - min(x[1] for x in bb))
    cache = {}

    def ok(a, b, d=None):
        if d is not None and "on_wall" in d and d.get("on_wall") is None:
            return False
        if a not in P or b not in P or a == b:
            return False
        key = (a, b) if a < b else (b, a)
        if key not in cache:
            cache[key] = P[a].distance(P[b]) <= tol + 1e-9
        return cache[key]
    return ok


def link_graph(g: dict, geom: bool = False) -> nx.Graph:
    rooms = {str(k) for k in (g.get("rooms") or {})}
    ok = link_filter(g) if geom else None
    G = nx.Graph(); G.add_nodes_from(rooms)
    for e in g.get("edges") or []:
        a, b = str(e.get("from")), str(e.get("to"))
        if a in rooms and b in rooms and e.get("via") in ("door", "open"):
            if geom and (e.get("via") == "door" or not ok(a, b)):     # geom: doors are taken from g['doors'] below
                continue
            G.add_edge(a, b)
    for d in g.get("doors") or []:                               # decoded doors and doors added by correction
        cn = d.get("connects") or []
        if len(cn) == 2 and str(cn[0]) in rooms and str(cn[1]) in rooms:
            if geom and not ok(str(cn[0]), str(cn[1]), d):
                continue
            G.add_edge(str(cn[0]), str(cn[1]))
    return G


def window_credit(g: dict) -> dict:
    """room key (str) -> set of window ids on the room's edges: the room a window is recorded on (belongs_to,
    window_ids) and, for a decoded window, every room whose cycle contains its corner-pair edge (walls[].rooms).
    Only windows present in g['windows'] are taken from walls, so removing a window from g['windows'] removes its credit."""
    rooms = g.get("rooms") or {}
    wins = {str(w.get("id")) for w in g.get("windows") or []}
    cred = {str(k): set() for k in rooms}
    for w in g.get("windows") or []:
        b = str(w.get("belongs_to"))
        if b in cred:
            cred[b].add(str(w.get("id")))
    for wall in g.get("walls") or []:
        ws = [str(o) for o in wall.get("openings") or [] if str(o) in wins]
        if ws:
            for rid in wall.get("rooms") or []:
                if str(rid) in cred:
                    cred[str(rid)].update(ws)
    for k, r in rooms.items():                                   # repairs may record windows only on the room
        cred[str(k)].update(str(x) for x in (r.get("window_ids") or []))
    return cred


def _win_counts(g: dict) -> dict:
    cred = window_credit(g)
    return {str(k): max(len(cred[str(k)]), r.get("n_windows") or 0) for k, r in (g.get("rooms") or {}).items()}


def exterior_runs(g: dict, k) -> list:
    """Exterior parts of room k's boundary: parts of its edges with no room (including k itself) inside the outward
    strip of depth LINK_TAU * L (L = longer side of the plan's room bounding box). Returns [(length, a, b, edge_a, edge_b)]."""
    from shapely.geometry.polygon import orient
    from shapely.ops import unary_union
    P = {}
    for kk, r in (g.get("rooms") or {}).items():
        p = r.get("polygon") or []
        if len(p) >= 3:
            try:
                q = Polygon(p)
                q = q if q.is_valid else q.buffer(0)
                if not q.is_empty:
                    P[str(kk)] = q
            except Exception:
                pass
    if str(k) not in P:
        return []
    bb = [q.bounds for q in P.values()]
    L = max(max(x[2] for x in bb) - min(x[0] for x in bb), max(x[3] for x in bb) - min(x[1] for x in bb))
    tol = LINK_TAU * L
    occ = unary_union(list(P.values()))
    eps_a = 1e-9 * max(L, 1.0) ** 2
    runs = []
    for part in getattr(P[str(k)], "geoms", [P[str(k)]]):
        cs = list(orient(part, sign=1.0).exterior.coords)       # counter-clockwise: the outside is to the right
        for a, b in zip(cs[:-1], cs[1:]):
            dx, dy = b[0] - a[0], b[1] - a[1]
            ln = (dx * dx + dy * dy) ** 0.5
            if ln <= 1e-9:
                continue
            ux, uy = dx / ln, dy / ln
            nx_, ny_ = uy, -ux
            strip = Polygon([a, b, (b[0] + nx_ * tol, b[1] + ny_ * tol), (a[0] + nx_ * tol, a[1] + ny_ * tol)])
            hit = strip.intersection(occ)
            cov = []
            for h in getattr(hit, "geoms", [hit]):
                if h.is_empty or h.area <= eps_a:
                    continue
                ts = [(x - a[0]) * ux + (y - a[1]) * uy for x, y in h.exterior.coords]
                cov.append((max(0.0, min(ts)), min(ln, max(ts))))
            cov.sort()
            t = 0.0
            for c0, c1 in cov + [(ln, ln)]:
                if c0 > t + 1e-6 * L:
                    runs.append((c0 - t, (a[0] + ux * t, a[1] + uy * t), (a[0] + ux * c0, a[1] + uy * c0), a, b))
                t = max(t, c1)
    return runs


def verify_rev(g: dict, geom: bool = False) -> dict:
    rooms = {str(k): v for k, v in (g.get("rooms") or {}).items()}
    scale = g.get("scale_mm_per_px")
    nwin = _win_counts(g)
    G = link_graph(g, geom)
    res = {}
    hab = [k for k, r in rooms.items() if _role(r) in HAB]
    if hab:
        own = [k for k in hab if nwin[k] >= 1]
        via_bal = [k for k in hab if nwin[k] < 1 and any(_role(rooms[j]) == "발코니" and nwin[j] >= 1 for j in G[k])]
        res["L12_own_window"] = {"applicable": True, "pass": len(own) == len(hab), "fail_rooms": len(hab) - len(own)}
        res["L12_opening"] = {"applicable": True, "pass": len(own) + len(via_bal) == len(hab),
                              "fail_rooms": len(hab) - len(own) - len(via_bal), "via_balcony": len(via_bal)}
    else:
        res["L12_own_window"] = res["L12_opening"] = {"applicable": False}
    ent = [k for k, r in rooms.items() if _role(r) == "현관"]
    req = [k for k, r in rooms.items() if _role(r) not in NOT_REQUIRED_REACH]
    if not ent:
        res["L3_egress"] = {"applicable": True, "pass": False, "no_entrance": True, "unreached": len(req)}
    else:
        reach = set()
        for e0 in ent:
            reach |= nx.node_connected_component(G, e0)
        un = [k for k in req if k not in reach]
        res["L3_egress"] = {"applicable": True, "pass": not un, "unreached": len(un)}
    beds = [k for k, r in rooms.items() if _role(r) in BED]
    if beds and scale:
        small = [k for k in beds if (_area_m2(rooms[k], scale) or 0) < BED_MIN_M2]
        res["L4_bedroom"] = {"applicable": True, "pass": not small, "fail_rooms": len(small)}
    else:
        res["L4_bedroom"] = {"applicable": False}
    if scale:
        tot = sum(_area_m2(r, scale) or 0 for r in rooms.values() if _role(r) not in ("발코니", "실외기실"))
        res["L5_dwelling"] = {"applicable": True, "pass": tot >= DWELL_MIN_M2}
    else:
        res["L5_dwelling"] = {"applicable": False}
    ref = [k for k, r in rooms.items() if _role(r) == "대피공간"]
    if ref and scale:
        bad = [k for k in ref if (_area_m2(rooms[k], scale) or 0) < REFUGE_MIN_M2]
        res["L6_refuge"] = {"applicable": True, "pass": not bad}
    else:
        res["L6_refuge"] = {"applicable": False}
    res["pass_all"] = all(res[r]["pass"] for r in AGG if res[r].get("applicable"))
    res["pass_all_own_window"] = res["pass_all"] and (res["L12_own_window"].get("pass", True))
    return res


def _nk(k):
    return int(k) if str(k).lstrip("-").isdigit() else k


def correct_rev(g: dict, geom: bool = False) -> list[dict]:
    """Targeted localized correction for the revised profile: only rooms/plans that fail a revised check are edited.
      entrance missing      -> reconstruct an entrance (gen_verify._ensure_entrance, as in the submitted correction)
      L12 room fails        -> add a window at the midpoint of the longest exterior part of the room's edges
                               (exterior_runs); if there is none, add a door to an adjacent balcony that has a window;
                               otherwise unresolved
      L3 unreached rooms    -> add a door to an adjacent reached room (shared wall), repeated until nothing changes
    Returns the list of actions (kind, room, ok)."""
    import math
    from plan2graph import gen_verify as GV
    acts = []
    rooms = g.get("rooms") or {}
    if not rooms:
        return acts
    r0 = verify_rev(g, geom)
    if r0["L3_egress"].get("no_entrance"):
        a = GV._ensure_entrance(g)
        acts.append({"kind": "entrance", "ok": bool(a)})
        rooms = g.get("rooms") or {}
    g.setdefault("windows", []); g.setdefault("doors", [])
    S = {str(k): k for k in rooms}

    def nwin(k):
        return _win_counts(g).get(str(k), 0)

    def graph():
        return link_graph(g, geom)

    G = graph(); wid = len(g["windows"]); did = len(g["doors"])
    for k, r in list(rooms.items()):
        if _role(r) not in HAB or nwin(k) >= 1:
            continue
        if any(_role(rooms[S[j]]) == "발코니" and nwin(S[j]) >= 1 for j in G[str(k)]):
            continue
        ext = exterior_runs(g, k)
        if ext:
            ln, a, b, ea, eb = max(ext, key=lambda e: e[0])
            wl = max(24.0, min(80.0, ln * 0.6))
            name = f"winV{wid}"; wid += 1
            g["windows"].append({"id": name, "belongs_to": k, "position": [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0],
                                 "width_px": round(wl, 1), "on_wall": None,
                                 "orientation_deg": 90.0 if abs(eb[0] - ea[0]) < abs(eb[1] - ea[1]) else 0.0})
            r.setdefault("window_ids", []).append(name)
            acts.append({"kind": "window", "room": str(k), "ok": True}); continue
        done = False
        for j, rj in rooms.items():
            if _role(rj) != "발코니" or nwin(j) < 1:
                continue
            pos = GV._adjacent_door_pos(GV._room_segs(rooms, k), GV._room_segs(rooms, j))
            if pos:
                g["doors"].append({"id": f"dV{did}", "connects": [_nk(k), _nk(j)], "via": "door", "position": pos}); did += 1
                G.add_edge(str(k), str(j)); acts.append({"kind": "balcony_door", "room": str(k), "ok": True}); done = True
                break
        if not done:
            acts.append({"kind": "window", "room": str(k), "ok": False})
    ent = [str(k) for k, r in rooms.items() if _role(r) == "현관"]
    if ent:
        segs = {k: GV._room_segs(rooms, k) for k in rooms}
        for _ in range(len(rooms) + 2):
            reach = set()
            for e0 in ent: reach |= nx.node_connected_component(G, e0)
            un = [k for k, r in rooms.items() if str(k) not in reach and _role(r) not in NOT_REQUIRED_REACH]
            if not un: break
            prog = False
            for k in un:
                for m in list(reach):
                    pos = GV._adjacent_door_pos(segs[k], segs[S[m]])
                    if pos:
                        g["doors"].append({"id": f"dV{did}", "connects": [_nk(k), _nk(S[m])], "via": "door", "position": pos}); did += 1
                        G.add_edge(str(k), m); acts.append({"kind": "egress_door", "room": str(k), "ok": True}); prog = True
                        break
            if not prog:
                for k in un: acts.append({"kind": "egress_door", "room": str(k), "ok": False})
                break
    return acts
