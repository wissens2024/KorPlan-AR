"""Export generated plans to layered DXF (R1 7.5b: demonstrate CAD interoperability) and render the DXF back to PNG
with ezdxf's own drawing add-on, so the figure shows the file as a CAD program reads it.
Layers: A-ROOM (closed room outlines), A-DOOR, A-GLAZ (window: two parallel lines), A-ANNO (room name + area),
A-DIMS (overall dimensions). Units: millimetres.
The target serialization normalizes each axis separately (audit A4), so the generated plan has no aspect ratio of its own.
Default: the median width-to-depth ratio of the validation plans (envelope_rev.ASPECT) and the assumed 84 m2 exclusive area
(estimate_scale). With --envelope-mm W D the plan is scaled to a W x D mm envelope supplied by the user instead.
Usage: python scripts/dxf_export_rev.py --samples S.jsonl --vocab V --ids 69 13 --out-dir D [--envelope-mm 13300 10200]"""
from __future__ import annotations
import argparse, json, math, os, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
import ezdxf
from ezdxf.addons.drawing import RenderContext, Frontend
from ezdxf.addons.drawing.matplotlib import MatplotlibBackend
from ezdxf.addons.drawing.config import Configuration, BackgroundPolicy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import estimate_scale
from fig_v2_render import ROLE_EN
import envelope_rev

LAYERS = {"A-ROOM": 7, "A-DOOR": 30, "A-GLAZ": 5, "A-ANNO": 7, "A-DIMS": 8}


def _nearest_edge(rooms, pos, keys=None):
    best, bd = None, 1e18
    for k, r in rooms.items():
        if keys is not None and str(k) not in keys: continue
        p = r.get("polygon") or []
        for i in range(len(p)):
            a, b = p[i], p[(i + 1) % len(p)]
            dx, dy = b[0] - a[0], b[1] - a[1]; L2 = dx * dx + dy * dy
            if L2 < 1e-9: continue
            t = max(0, min(1, ((pos[0] - a[0]) * dx + (pos[1] - a[1]) * dy) / L2))
            q = (a[0] + t * dx, a[1] + t * dy); d = (pos[0] - q[0]) ** 2 + (pos[1] - q[1]) ** 2
            if d < bd: L = math.sqrt(L2); bd, best = d, (q, dx / L, dy / L, L)
    return best


TXT_H = 230.0          # room-label height in mm (about 7 pt when the figure is printed 13.7 cm wide)


def place_labels(msp, labels, swings, s, P, xmin):
    """Two-line labels (name / area) inside the room, clear of walls and door swings; a label that does not fit is
    placed left of the plan with a leader line (12-20: the earlier single-line labels overlapped walls and arcs)."""
    blocked = unary_union(swings) if swings else None
    hh = TXT_H / s; out_y = []
    for poly, nm, ar in labels:
        w = max(len(nm), len(ar)) * 0.62 * hh; h = 2.6 * hh
        free = poly.buffer(-0.15 * hh)
        if blocked is not None: free = free.difference(blocked.buffer(0.35 * hh))
        c0 = poly.centroid; best = None
        minx, miny, maxx, maxy = poly.bounds; st = max(hh * 0.25, 0.5)
        y = miny
        while y <= maxy:
            x = minx
            while x <= maxx:
                if free.contains(box(x - w / 2, y - h / 2, x + w / 2, y + h / 2)):
                    d = (x - c0.x) ** 2 + (y - c0.y) ** 2
                    if best is None or d < best[0]: best = (d, x, y)
                x += st
            y += st
        if best:
            _, x, y = best
        else:                                            # outside, left of the plan, with a leader
            rp = poly.representative_point(); x = xmin - w / 2 - 2 * hh; y = rp.y
            while any(abs(y - q) < h for q in out_y): y += h
            out_y.append(y)
            msp.add_line(P(x + w / 2 + 0.3 * hh, y), P(rp.x, rp.y), dxfattribs={"layer": "A-ANNO"})
        for t, dy in ((nm, -0.65 * hh), (ar, 0.65 * hh)):
            msp.add_text(t, height=TXT_H, dxfattribs={"layer": "A-ANNO"}).set_placement(
                P(x, y + dy), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)


def export(g, path, envelope_mm=None):
    if envelope_mm:
        envelope_rev.to_envelope_mm(g, *envelope_mm); s = 1.0
    else:
        envelope_rev.set_aspect(g); s, _ = estimate_scale(g)
    P = lambda x, y: (x * s, -y * s)                    # grid units -> mm, y up
    doc = ezdxf.new("R2010", setup=True); doc.units = ezdxf.units.MM
    for n, c in LAYERS.items(): doc.layers.add(n, color=c)
    msp = doc.modelspace(); rooms = g.get("rooms") or {}
    xs, ys, labels, swings = [], [], [], []
    for k, r in rooms.items():
        p = r.get("polygon") or []
        if len(p) < 3: continue
        msp.add_lwpolyline([P(*q) for q in p], close=True, dxfattribs={"layer": "A-ROOM"})
        xs += [q[0] for q in p]; ys += [q[1] for q in p]
        try: poly = Polygon(p); a = poly.area * s * s / 1e6
        except Exception: continue
        labels.append((poly, ROLE_EN.get(r.get("role") or r.get("base"), r.get("role") or ""), f"{a:.1f} m2"))
    for d in g.get("doors") or []:
        if not d.get("position"): continue
        ne = _nearest_edge(rooms, d["position"])
        if not ne: continue
        (qx, qy), ux, uy, L = ne; w = min(900.0 / s, 0.8 * L)          # 900 mm leaf
        a, b = (qx - ux * w / 2, qy - uy * w / 2), (qx + ux * w / 2, qy + uy * w / 2)
        msp.add_line(P(*a), P(*b), dxfattribs={"layer": "A-DOOR"})
        nx, ny = -uy, ux                                              # leaf drawn open at 90 degrees
        msp.add_line(P(*a), P(a[0] + nx * w, a[1] + ny * w), dxfattribs={"layer": "A-DOOR"})
        cx, cy = P(*a); ang0 = math.degrees(math.atan2(-uy, ux)); ang1 = math.degrees(math.atan2(-ny, nx))
        lo, hi = sorted([ang0, ang1])
        if hi - lo > 180: lo, hi = hi, lo + 360
        msp.add_arc((cx, cy), radius=w * s, start_angle=lo, end_angle=hi, dxfattribs={"layer": "A-DOOR"})
        swings.append(Polygon([a, b, (a[0] + nx * w, a[1] + ny * w)]).union(Point(a).buffer(w)).intersection(
            Polygon([a, b, (b[0] + nx * w, b[1] + ny * w), (a[0] + nx * w, a[1] + ny * w)])))
    for wd in g.get("windows") or []:
        if not wd.get("position"): continue
        ne = _nearest_edge(rooms, wd["position"], {str(wd.get("belongs_to"))})
        if not ne: continue
        (qx, qy), ux, uy, L = ne; w = min(1500.0 / s, 0.8 * L); nx, ny = -uy, ux; o = 60.0 / s
        for sg in (-1, 1):
            msp.add_line(P(qx - ux * w / 2 + nx * o * sg, qy - uy * w / 2 + ny * o * sg),
                         P(qx + ux * w / 2 + nx * o * sg, qy + uy * w / 2 + ny * o * sg), dxfattribs={"layer": "A-GLAZ"})
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys); off = 0.05 * max(x1 - x0, y1 - y0)
    place_labels(msp, labels, swings, s, P, x0)
    msp.add_linear_dim(base=P(x0, y1 + off), p1=P(x0, y1), p2=P(x1, y1), dimstyle="Standard",
                       override={"dimtxt": 300, "dimasz": 200, "dimlfac": 1.0, "dimdec": 0}, dxfattribs={"layer": "A-DIMS"}).render()
    msp.add_linear_dim(base=P(x1 + off, y0), p1=P(x1, y0), p2=P(x1, y1), angle=90, dimstyle="Standard",
                       override={"dimtxt": 300, "dimasz": 200, "dimlfac": 1.0, "dimdec": 0}, dxfattribs={"layer": "A-DIMS"}).render()
    doc.saveas(path)
    return path


def render_dxf_png(path, out, title):
    doc = ezdxf.readfile(path)                       # re-read: proves the file parses as DXF
    fig = plt.figure(figsize=(3.6, 3.6)); ax = fig.add_axes([0, 0, 1, 1])
    ctx = RenderContext(doc); Frontend(ctx, MatplotlibBackend(ax), config=Configuration(background_policy=BackgroundPolicy.WHITE)).draw_layout(doc.modelspace(), finalize=True)
    # no title (12-20 simplification): the caption identifies the plan and the envelope
    fig.savefig(out, dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.02); plt.close(fig)
    return sorted({e.dxf.layer for e in doc.modelspace()}), len(doc.modelspace())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True); ap.add_argument("--vocab", required=True)
    ap.add_argument("--ids", type=int, nargs="+", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prefix", default="rk_grp_s42")
    ap.add_argument("--envelope-mm", type=float, nargs=2, default=None, metavar=("WIDTH", "DEPTH"))
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    rows = {r["i"]: r for r in (json.loads(l) for l in open(a.samples, encoding="utf-8")) if "i" in r}
    for i in a.ids:
        g = wc.canon_to_graph(wc.decode(rows[i]["tokens"], vocab))
        for rm in g["rooms"].values():
            if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
        tag = f"_env{int(a.envelope_mm[0])}x{int(a.envelope_mm[1])}" if a.envelope_mm else ""
        p = export(g, os.path.join(a.out_dir, f"{a.prefix}_{i}{tag}.dxf"), a.envelope_mm)
        how = (f"envelope {a.envelope_mm[0]:.0f} x {a.envelope_mm[1]:.0f} mm" if a.envelope_mm
               else f"width:depth {envelope_rev.ASPECT:.2f}, 84 m² exclusive")
        layers, n = render_dxf_png(p, os.path.join(a.out_dir, f"{a.prefix}_{i}{tag}_dxf.png"), f"Sample #{i} — DXF (mm; {how})")
        print(p, layers, n, "entities")


if __name__ == "__main__":
    main()
