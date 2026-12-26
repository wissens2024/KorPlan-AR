# FINAL COPY of /home/ju/rev_docx/meas_bna/bna_winside.py (mk_final_scripts.py, 2026-12-23): acceptance also requires p' valid + layout
# PATCHED COPY of scripts/window_side_rev.py for split (na) + acceptance B; see mk_bna_scripts.py
"""Which wall carries each window that L12 credits (Buildings revision, Reviewer 1: Figure 4 sample 13).

Decoded windows sit on a corner-pair edge; L12 credits a window to every room whose cycle contains that edge
(rules_rev.window_credit, since 2026-12-21), so a window on an edge shared by two rooms counts for both although it
opens onto an interior wall. For every window credited to a living room / bedroom / master bedroom we test the point just outside the room at the window (offset delta*L along the
edge normal, L = longer side of the plan's room bounding box): no room there = exterior wall; a balcony, outdoor-unit
room, terrace or refuge space = balcony side; any other room = interior wall.
Per file: window shares by side; among accepted plans (C: geometrically valid at tau 2%, L12 and L3 pass after the
targeted correction), the plans / rooms whose L12 pass rests only on interior-wall windows; and a sensitivity variant in
which interior-wall windows of habitable rooms are not credited (removed before verification and the same correction).
Read-only: writes only the --json-out file."""
from __future__ import annotations
import argparse, copy, json, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from shapely.geometry import Polygon, Point
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import estimate_scale
import rules_rev

BALC = {"발코니", "실외기실", "테라스", "대피공간"}
HAB = rules_rev.HAB


def polys(g):
    P = {}
    for k, r in (g.get("rooms") or {}).items():
        p = r.get("polygon") or []
        if len(p) >= 3:
            try:
                q = Polygon(p); q = q if q.is_valid else q.buffer(0)
                if not q.is_empty: P[str(k)] = q
            except Exception: pass
    return P


def side(g, P, k, pos, delta):
    """'exterior' / 'balcony' / 'interior' / 'unknown' for a window of room k at pos."""
    if k not in P or pos is None: return "unknown"
    bb = [q.bounds for q in P.values()]
    L = max(max(x[2] for x in bb) - min(x[0] for x in bb), max(x[3] for x in bb) - min(x[1] for x in bb))
    d = delta * L
    geoms = getattr(P[k], "geoms", [P[k]])
    segs = [(a, b) for gg in geoms for a, b in zip(list(gg.exterior.coords)[:-1], list(gg.exterior.coords)[1:])]
    p = Point(pos); best = None
    for a, b in segs:
        if a == b: continue
        from shapely.geometry import LineString
        dist = LineString([a, b]).distance(p)
        if best is None or dist < best[0]: best = (dist, a, b)
    _, a, b = best
    ex, ey = b[0] - a[0], b[1] - a[1]; n = (ex * ex + ey * ey) ** 0.5
    nx_, ny_ = -ey / n, ex / n
    q1 = Point(pos[0] + nx_ * d, pos[1] + ny_ * d); q2 = Point(pos[0] - nx_ * d, pos[1] - ny_ * d)
    out = q2 if P[k].contains(q1) and not P[k].contains(q2) else q1 if P[k].contains(q2) and not P[k].contains(q1) else None
    if out is None:
        out = q1 if P[k].distance(q1) >= P[k].distance(q2) else q2
    roles = [rules_rev._role(g["rooms"][j] if j in g["rooms"] else g["rooms"][int(j)]) for j, q in P.items()
             if j != k and q.buffer(1e-6).contains(out)]
    if not roles: return "exterior"
    if any(r not in BALC for r in roles): return "interior"
    return "balcony"


def room(g, k):
    R = g["rooms"]
    return R[k] if k in R else R[int(k)]


def win_sides(g, delta, credited=False):
    """(window, room, role, side). credited=False: each window once, for the room it is recorded on (belongs_to) -
    used for the window-location shares. credited=True: one entry per room the window is credited to by L12
    (rules_rev.window_credit) - used for the accepted-plan counts and the strict sensitivity."""
    P = polys(g); out = []
    if not credited:
        for w in g.get("windows") or []:
            k = str(w.get("belongs_to"))
            try: role = rules_rev._role(room(g, k))
            except Exception: continue
            out.append((w, k, role, side(g, P, k, w.get("position"), delta)))
        return out
    W = {str(w.get("id")): w for w in g.get("windows") or []}
    for k, ids in rules_rev.window_credit(g).items():
        try: role = rules_rev._role(room(g, k))
        except Exception: continue
        for wid in sorted(ids):
            if wid in W:
                out.append((W[wid], k, role, side(g, P, k, W[wid].get("position"), delta)))
    return out


def accepted(rec_draw, v):
    return bool(rec_draw) and v["L12_opening"].get("pass", True) and v["L3_egress"].get("pass", True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True); ap.add_argument("--acc", required=True)
    ap.add_argument("--vocab", default="data/staging/tokens_korean_gated_grouped/vocab.json")
    ap.add_argument("--delta", type=float, nargs="+", default=[0.01, 0.005, 0.02]); ap.add_argument("--json-out", required=True)
    ap.add_argument("--ev", required=True); ap.add_argument("--nested-key", required=True); ap.add_argument("--keep")
    a = ap.parse_args()
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    acc = {r["i"]: r for r in json.load(open(a.acc, encoding="utf-8"))["per_sample"]}
    EV = {r["i"]: r for r in json.load(open(a.ev, encoding="utf-8"))["per_sample"]}
    NJ = json.load(open("results_rev/nested_rev.json"))
    NS = set(NJ["gt"][a.nested_key[3:]]["nested"]) if a.nested_key.startswith("gt:") else set(NJ["runs"][a.nested_key]["nested"])
    KEEP = set(json.load(open(a.keep))["val"]) if a.keep else None
    LAY = {i for i, r in EV.items() if r.get("overlap") is not None and r["overlap"] < 0.05 and i not in NS}
    _FR = json.load(open("/home/ju/rev_docx/meas_final/final_recheck2.json"))
    PFS = set(_FR["gt"][a.nested_key[3:]]["post_fail"]) if a.nested_key.startswith("gt:") else set(_FR["runs"][a.nested_key]["post_fail"])
    out = {"samples": a.samples, "acc": a.acc, "by_delta": {}}
    gs = []
    for line in open(a.samples, encoding="utf-8"):
        r = json.loads(line)
        if "_meta" in r: continue
        if KEEP is not None and r["i"] not in KEEP: continue
        rec = acc.get(r["i"], {})
        if not rec.get("decoded") or "after_rev" not in rec: continue
        g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
        for rm in g["rooms"].values():
            if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
        estimate_scale(g)
        gs.append((r["i"], rec, g, r.get("id")))
    n_all = len(acc) if KEEP is None else sum(1 for i in acc if i in KEEP)
    for delta in a.delta:
        T = Counter(); mism = 0; ex_ids = []
        for i, rec, g0, pid in gs:
            draw = rec.get("drawable_tau0.02") and (i in LAY)
            drawA = draw and i not in PFS
            # primary path, as accept_saved.py
            g = copy.deepcopy(g0); rules_rev.correct_rev(g); estimate_scale(g); va = rules_rev.verify_rev(g)
            mism += (accepted(drawA, va) != accepted(drawA, rec["after_rev"]))
            T["std_acc_before"] += accepted(draw, rec["before_rev"])
            for w, k, role, s in win_sides(g0, delta):           # windows before correction (decoded)
                T[f"win_{s}"] += 1
                if role in HAB: T[f"hab_win_{s}"] += 1
            if accepted(drawA, va):
                T["acc"] += 1
                sides = win_sides(g, delta, credited=True)
                G = rules_rev.link_graph(g)
                bad_rooms = 0
                for k, rm in g["rooms"].items():
                    k = str(k)
                    if rules_rev._role(rm) not in HAB: continue
                    own = [s for (w, kk, role, s) in sides if kk == k]
                    if not own: continue                          # credited via a balcony link, not by its own window
                    if all(s == "interior" for s in own):
                        via_bal = any(rules_rev._role(room(g, j)) == "발코니" and
                                      any(kk == str(j) for (w, kk, role, s) in sides) for j in G[k])
                        if not via_bal: bad_rooms += 1
                    T["acc_hab_rooms_with_own_window"] += 1
                T["acc_hab_rooms_only_interior"] += bad_rooms
                T["acc_plans_only_interior"] += bad_rooms > 0
                if bad_rooms and len(ex_ids) < 10: ex_ids.append(pid or i)
            # sensitivity: interior-wall windows of habitable rooms are not credited
            gS = copy.deepcopy(g0)
            drop = {id(w) for (w, k, role, s) in win_sides(gS, delta, credited=True) if role in HAB and s == "interior"}
            dropped = [w["id"] for w in gS.get("windows") or [] if id(w) in drop]
            gS["windows"] = [w for w in gS.get("windows") or [] if id(w) not in drop]
            for rm in gS["rooms"].values():
                rm["window_ids"] = [x for x in (rm.get("window_ids") or []) if x not in dropped]
            vb = rules_rev.verify_rev(gS)
            T["strict_acc_before"] += accepted(draw, vb)
            rules_rev.correct_rev(gS); estimate_scale(gS); vS = rules_rev.verify_rev(gS)
            T["strict_acc"] += accepted(drawA, vS)
        pct = lambda x, n: round(100.0 * x / n, 1) if n else None
        nw = sum(T[f"win_{s}"] for s in ("exterior", "balcony", "interior", "unknown"))
        nh = sum(T[f"hab_win_{s}"] for s in ("exterior", "balcony", "interior", "unknown"))
        out["by_delta"][str(delta)] = {
            "n_plans": n_all, "decoded": len(gs), "recompute_mismatch_vs_acc_file": mism,
            "accept_C_pct": pct(T["acc"], n_all), "accepted": T["acc"],
            "accept_C_before_correction_pct": pct(T["std_acc_before"], n_all), "accepted_before_correction": T["std_acc_before"],
            "strict_accepted": T["strict_acc"], "strict_accepted_before_correction": T["strict_acc_before"],
            "note": "percentages over n_plans = all records of the acc file (real plans: 492 incl. 1 undecodable)",
            "windows_decoded": nw, "windows_side_pct": {s: pct(T[f"win_{s}"], nw) for s in ("exterior", "balcony", "interior", "unknown")},
            "hab_windows_decoded": nh, "hab_windows_side_pct": {s: pct(T[f"hab_win_{s}"], nh) for s in ("exterior", "balcony", "interior", "unknown")},
            "accepted_plans_with_room_lit_only_by_interior_windows": T["acc_plans_only_interior"],
            "accepted_plans_with_room_lit_only_by_interior_windows_pct_of_accepted": pct(T["acc_plans_only_interior"], T["acc"]),
            "accepted_hab_rooms_with_own_window": T["acc_hab_rooms_with_own_window"],
            "accepted_hab_rooms_only_interior": T["acc_hab_rooms_only_interior"],
            "strict_accept_C_before_correction_pct": pct(T["strict_acc_before"], n_all),
            "strict_accept_C_pct": pct(T["strict_acc"], n_all), "examples": ex_ids}
        print(delta, json.dumps(out["by_delta"][str(delta)], ensure_ascii=False))
    json.dump(out, open(a.json_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
