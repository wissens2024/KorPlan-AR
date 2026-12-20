"""Revision figures (Buildings R1 6.4 / 13): generated plans drawn as decoded, with only the diagonal-edge rectification
that the evaluation itself applies, a legend, a scale bar, room labels with areas, and failure / correction panels.
Selection, verification and correction run in the normalized frame used by the evaluation; for drawing only, each plan
is given the median width-to-depth ratio of the validation plans (envelope_rev.set_aspect, audit A4) and the assumed
84 m2 exclusive area (estimate_scale).

Panels are chosen by a fixed rule (first plans in sample order that fall in each category), so no cherry-picking:
  accepted      drawable (tau 2%), revised opening/egress checks pass without any correction
  corrected     drawable (tau 2%), fails a revised check before correction, passes after (edits marked in red)
  failed_selfint / failed_connect / failed_footprint   first plans failing each geometric condition
Usage: python scripts/fig_rev.py --samples S.jsonl --eval ev_S.json --vocab V --out-dir D [--prefix rk_s42]
"""
from __future__ import annotations
import argparse, copy, json, math, os, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MPoly, Patch
from matplotlib.lines import Line2D
from shapely.geometry import Polygon
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import estimate_scale
import rules_rev
import envelope_rev
from fig_v2_render import ROLE_GROUP, V2_COLOR, GROUP_EN, LEGEND_ORDER, ROLE_EN, WIN_COLOR, DOOR_COLOR

EDIT = "#D62728"


def D(g):
    """Drawing copy: restore the median width-to-depth ratio (the normalized frame has none)."""
    return envelope_rev.set_aspect(copy.deepcopy(g))


def decode(tokens, vocab):
    g = wc.canon_to_graph(wc.decode(tokens, vocab))
    return g


def _edges(poly):
    n = len(poly)
    return [(poly[i], poly[(i + 1) % n]) for i in range(n)]


def _nearest_edge(rooms, pos, keys=None):
    best, bd = None, 1e18
    for k, r in rooms.items():
        if keys is not None and str(k) not in keys: continue
        p = r.get("polygon") or []
        for a, b in _edges(p):
            dx, dy = b[0] - a[0], b[1] - a[1]; L2 = dx * dx + dy * dy
            if L2 < 1e-9: continue
            t = max(0, min(1, ((pos[0] - a[0]) * dx + (pos[1] - a[1]) * dy) / L2))
            q = (a[0] + t * dx, a[1] + t * dy); d = (pos[0] - q[0]) ** 2 + (pos[1] - q[1]) ** 2
            if d < bd: bd, best = d, (q, dx / math.sqrt(L2), dy / math.sqrt(L2), math.sqrt(L2))
    return best


def room_schedule(g, scale):
    """Rooms ordered by area (largest first): list of (no, role_en, m2, key)."""
    out = []
    for k, r in (g.get("rooms") or {}).items():
        p = r.get("polygon") or []
        if len(p) < 3: continue
        try: a = Polygon(p).area * scale ** 2 / 1e6
        except Exception: continue
        out.append([ROLE_EN.get(r.get("role") or r.get("base"), r.get("role") or "?"), a, k])
    out.sort(key=lambda x: -x[1])
    return [(n + 1, nm, a, k) for n, (nm, a, k) in enumerate(out)]


def draw(ax, g, title, scale=None, labels=True, new_win_from=None, new_door_from=None, note=None, numbers=None,
         bad_rooms=()):
    rooms = g.get("rooms") or {}
    xs = [p[0] for r in rooms.values() for p in (r.get("polygon") or [])]
    ys = [p[1] for r in rooms.values() for p in (r.get("polygon") or [])]
    if not xs:
        ax.axis("off"); ax.set_title(title, fontsize=8); return
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); span = max(x1 - x0, y1 - y0, 1)
    for k, r in rooms.items():
        p = r.get("polygon") or []
        if len(p) >= 3:
            role = r.get("role") or r.get("base")
            ax.add_patch(MPoly(p, closed=True, facecolor=V2_COLOR[ROLE_GROUP.get(role, "other")], edgecolor="#161616",
                               lw=0.7, alpha=0.9, zorder=1))
            if k in bad_rooms:
                ax.add_patch(MPoly(p, closed=True, fill=False, edgecolor=EDIT, lw=1.6, ls=(0, (3, 1.5)), zorder=6))
    for di, d in enumerate(g.get("doors") or []):
        pos = d.get("position")
        if not pos: continue
        ne = _nearest_edge(rooms, pos)
        if not ne: continue
        (qx, qy), ux, uy, L = ne; w = min(span * 0.05, L * 0.8)
        col = EDIT if (new_door_from is not None and di >= new_door_from) else DOOR_COLOR
        ax.plot([qx - ux * w / 2, qx + ux * w / 2], [qy - uy * w / 2, qy + uy * w / 2], color=col, lw=2.4, zorder=4,
                solid_capstyle="butt")
    for wi, w in enumerate(g.get("windows") or []):
        pos = w.get("position")
        if not pos: continue
        ne = _nearest_edge(rooms, pos, {str(w.get("belongs_to"))})
        if not ne: continue
        (qx, qy), ux, uy, L = ne; wd = min(span * 0.06, L * 0.8); nx, ny = -uy, ux; off = span * 0.006
        col = EDIT if (new_win_from is not None and wi >= new_win_from) else WIN_COLOR
        for s in (-1, 1):
            ax.plot([qx - ux * wd / 2 + nx * off * s, qx + ux * wd / 2 + nx * off * s],
                    [qy - uy * wd / 2 + ny * off * s, qy + uy * wd / 2 + ny * off * s], color=col, lw=1.4, zorder=5)
    if numbers:
        for no, nm, a_, k in numbers:
            p = rooms[k].get("polygon") or []
            try: c = Polygon(p).representative_point()
            except Exception: continue
            ax.text(c.x, c.y, str(no), ha="center", va="center", fontsize=6, zorder=7, fontweight="bold",
                    bbox=dict(boxstyle="circle,pad=0.12", fc="white", ec="#161616", lw=0.4, alpha=0.85))
    elif labels and scale:
        for r in rooms.values():
            p = r.get("polygon") or []
            if len(p) < 3: continue
            try: P = Polygon(p); a = P.area * scale ** 2 / 1e6; c = P.representative_point()
            except Exception: continue
            bx = max(q[0] for q in p) - min(q[0] for q in p); by = max(q[1] for q in p) - min(q[1] for q in p)
            if min(bx, by) < span * 0.09: continue
            nm = ROLE_EN.get(r.get("role") or r.get("base"), "")
            ax.text(c.x, c.y, f"{nm}\n{a:.1f} m²", ha="center", va="center", fontsize=4.6, zorder=7,
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.6))
    if scale:
        L = 2000.0 / scale                                     # 2 m in drawing units
        bx0, by0 = x0, y1 + span * 0.06
        ax.plot([bx0, bx0 + L], [by0, by0], color="black", lw=2, zorder=8)
        ax.text(bx0 + L / 2, by0 + span * 0.035, "2 m", ha="center", va="top", fontsize=5.5)
    m = span * 0.04
    ax.set_xlim(x0 - m, x1 + m); ax.set_ylim(y1 + span * 0.13, y0 - m); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(title, fontsize=7, linespacing=1.1)
    if note: ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top", fontsize=5.2, color="#333",
                     linespacing=1.2)


def legend(fig, y=0.005):
    h = [Patch(facecolor=V2_COLOR[k], edgecolor="#161616", label=GROUP_EN[k]) for k in LEGEND_ORDER]
    h += [Line2D([0], [0], color=DOOR_COLOR, lw=2.4, label="Door"), Line2D([0], [0], color=WIN_COLOR, lw=1.4, label="Window"),
          Line2D([0], [0], color=EDIT, lw=2.0, label="Added by correction / invalid room")]
    fig.legend(handles=h, loc="lower center", ncol=6, fontsize=6, frameon=False, bbox_to_anchor=(0.5, y))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True); ap.add_argument("--eval", required=True); ap.add_argument("--vocab", required=True)
    ap.add_argument("--out-dir", required=True); ap.add_argument("--prefix", default="rk")
    ap.add_argument("--nov", default=None, help="novelty_saved per-sample json (marks accepted plans novel / near-copy)")
    ap.add_argument("--n-accepted", type=int, default=8); ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    ev = {r["i"]: r for r in json.load(open(a.eval, encoding="utf-8"))["per_sample"]}
    rows = [json.loads(l) for l in open(a.samples, encoding="utf-8")]
    rows = [r for r in rows if "i" in r]
    nov = {r["i"]: r for r in json.load(open(a.nov, encoding="utf-8"))["per_sample"]} if a.nov else {}
    is_novel = lambda i: (i in nov) and nov[i]["sim_label_open"] < 0.99 and not nov[i]["graph_exact"]
    cats = {"accepted": [], "corrected": [], "failed_selfint": [], "failed_connect": [], "failed_footprint": []}
    picked = {}
    for r in rows:
        e = ev.get(r["i"], {})
        if not e.get("decoded"): continue
        try: g = decode(r["tokens"], vocab)
        except Exception: continue
        for rm in g["rooms"].values():
            if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
        if e.get("drawable_tau0.02"):
            estimate_scale(g)
            rb = rules_rev.verify_rev(g)
            si = rb["L12_opening"].get("pass", True) and rb["L3_egress"].get("pass", True)
            if si and nov:
                key = "accepted_novel" if is_novel(r["i"]) else "accepted_near"
                if len(cats.setdefault(key, [])) < 2: cats[key].append((r["i"], g, None))
            elif si and len(cats["accepted"]) < a.n_accepted:
                cats["accepted"].append((r["i"], g, None))
            elif not si and len(cats["corrected"]) < 4:
                g2 = copy.deepcopy(g); w0 = len(g2.get("windows") or []); d0 = len(g2.get("doors") or [])
                acts = rules_rev.correct_rev(g2); estimate_scale(g2); ra = rules_rev.verify_rev(g2)
                if ra["L12_opening"].get("pass", True) and ra["L3_egress"].get("pass", True):
                    cats["corrected"].append((r["i"], g, (g2, w0, d0, rb, acts)))
        else:
            if e.get("selfint_rooms", 0) > 0:
                ks = set(e.get("selfint_kinds") or [])
                for kind in ("repeat", "spike"):          # the two dominant kinds; first plan whose invalid rooms are all of one kind
                    if ks == {kind} and kind not in [x[2] for x in cats["failed_selfint"]]:
                        cats["failed_selfint"].append((r["i"], g, kind))
            elif (e.get("pieces") or {}).get("0.02", 1) != 1:
                if len(cats["failed_connect"]) < 2: cats["failed_connect"].append((r["i"], g, None))
            elif len(cats["failed_footprint"]) < 2:
                cats["failed_footprint"].append((r["i"], g, None))
        need = {"accepted": 0 if nov else a.n_accepted, "corrected": 4}
        if all(len(cats.get(k, [])) >= need.get(k, 2) for k in
               ["accepted", "corrected", "failed_selfint", "failed_connect", "failed_footprint"]
               + (["accepted_novel", "accepted_near"] if nov else [])):
            break
    # Figure A: accepted plans, numbered rooms + room-area schedule (assumed 84 m2 exclusive area)
    acc = (cats.get("accepted_novel", []) + cats.get("accepted_near", [])) if nov else cats["accepted"][:4]
    fig = plt.figure(figsize=(7.2, 6.2))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 0.85, 1.35, 0.85], wspace=0.04, hspace=0.22,
                          left=0.01, right=0.99, top=0.95, bottom=0.10)
    for n, (i, g, _) in enumerate(acc[:4]):
        g = D(g)
        rr, cc = divmod(n, 2)
        axp = fig.add_subplot(gs[rr, 2 * cc]); axs_ = fig.add_subplot(gs[rr, 2 * cc + 1]); axs_.axis("off")
        s_, _ = estimate_scale(g); sch = room_schedule(g, s_)
        tag = ""
        if nov and i in nov:
            q = nov[i]
            tag = ("below near-copy threshold" if is_novel(i) else "near-copy of a training plan") + f" (label IoU {q['sim_label_open']:.2f})"
        draw(axp, g, f"Sample #{i}\n{tag}" if tag else f"Sample #{i}", scale=s_, numbers=sch)
        lines = [f"{no:>2}  {nm:<16s}{a_:5.1f}" for no, nm, a_, k in sch]
        rooms_ = g.get("rooms") or {}
        exc = sum(a_ for no, nm, a_, k in sch if rooms_[k].get("role") not in ("발코니", "실외기실"))
        bal = sum(a_ for no, nm, a_, k in sch if rooms_[k].get("role") in ("발코니", "실외기실"))
        lines += ["", f"    Exclusive*      {exc:5.1f}", f"    Balcony/service {bal:5.1f}"]
        axs_.text(0.0, 0.93, "No. Room             m²\n" + "\n".join(lines), fontsize=5.6, family="monospace",
                  transform=axs_.transAxes, va="top", linespacing=1.15)
    legend(fig, y=0.0)
    fig.text(0.01, 0.075, f"* Generated plans carry no scale or aspect ratio; drawn with the median width-to-depth ratio of the validation plans "
             f"({envelope_rev.ASPECT:.2f})\nand an assumed exclusive floor area of 84 m² (balconies and service rooms excluded); dimensions and areas are for reading only.",
             fontsize=5.6, color="#333")
    fa = os.path.join(a.out_dir, f"{a.prefix}_accepted.png"); fig.savefig(fa, dpi=a.dpi, facecolor="white"); plt.close(fig)
    # Figure B: corrected (before / after) and failures
    fig, axs = plt.subplots(3, 4, figsize=(7.2, 6.4))
    for c, (i, g, extra) in enumerate(cats["corrected"][:2]):
        g2, nw, nd, rb, acts = extra
        g, g2 = D(g), D(g2)
        s, _ = estimate_scale(g)
        why = []
        if not rb["L12_opening"].get("pass", True): why.append(f"opening: {rb['L12_opening']['fail_rooms']} room(s)")
        if not rb["L3_egress"].get("pass", True): why.append(f"unreachable from entrance: {rb['L3_egress'].get('unreached', 0)} room(s)")
        draw(axs[0, 2 * c], g, f"#{i} before correction", scale=s, labels=False, note="\n".join(why))
        s2, _ = estimate_scale(g2)
        draw(axs[0, 2 * c + 1], g2, f"#{i} after correction", scale=s2, labels=False, new_win_from=nw, new_door_from=nd,
             note=f"added: {len(g2.get('windows') or []) - nw} window(s),\n{len(g2.get('doors') or []) - nd} door(s)")
    for c, (i, g, extra) in enumerate(cats["corrected"][2:4]):
        g2, nw, nd, rb, acts = extra
        g, g2 = D(g), D(g2)
        why = []
        if not rb["L12_opening"].get("pass", True): why.append(f"opening: {rb['L12_opening']['fail_rooms']} room(s)")
        if not rb["L3_egress"].get("pass", True): why.append(f"unreachable from entrance: {rb['L3_egress'].get('unreached', 0)} room(s)")
        s, _ = estimate_scale(g); draw(axs[1, 2 * c], g, f"#{i} before correction", scale=s, labels=False, note="\n".join(why))
        s2, _ = estimate_scale(g2); draw(axs[1, 2 * c + 1], g2, f"#{i} after correction", scale=s2, labels=False,
                                         new_win_from=nw, new_door_from=nd,
                                         note=f"added: {len(g2.get('windows') or []) - nw} window(s),\n{len(g2.get('doors') or []) - nd} door(s)")
    KN = {"repeat": "self-intersecting room (repeated corner)", "spike": "self-intersecting room (spike)"}
    fails = [(KN[x[2]], x) for x in sorted(cats["failed_selfint"], key=lambda x: x[2])] + [("disconnected at τ = 2%", x) for x in cats["failed_connect"]]
    fails += [("footprint fill/convexity", x) for x in cats["failed_footprint"]]
    for ax, (lab, (i, g, _)) in zip(axs[2], fails[:4]):
        g = D(g)
        bad = set()
        if lab.startswith("self-"):
            for k, rm in g["rooms"].items():
                try:
                    if len(rm.get("polygon") or []) >= 3 and not Polygon(rm["polygon"]).is_valid: bad.add(k)
                except Exception: bad.add(k)
        s, _ = estimate_scale(g); draw(ax, g, f"#{i} rejected:\n{lab.replace(' (', chr(10) + '(')}", scale=s, labels=False, bad_rooms=bad)
    for ax in axs.flat:
        if not ax.has_data(): ax.axis("off")
    legend(fig, y=0.0); fig.subplots_adjust(bottom=0.08, top=0.96, wspace=0.05, hspace=0.25)
    fb = os.path.join(a.out_dir, f"{a.prefix}_corrected_failed.png"); fig.savefig(fb, dpi=a.dpi, facecolor="white"); plt.close(fig)
    meta = {k: [x[0] for x in v] for k, v in cats.items()}
    json.dump(meta, open(os.path.join(a.out_dir, f"{a.prefix}_picks.json"), "w"), indent=1)
    print(fa, fb, json.dumps(meta))


if __name__ == "__main__":
    main()
