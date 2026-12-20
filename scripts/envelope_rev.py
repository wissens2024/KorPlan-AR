"""Drawing envelope for generated target plans (Buildings revision, audit A4, 2026-12-19).

The target serialization normalizes x and y separately to the 128 grid (canonicalize quantizes against the tight room
bounding box on each axis), so a decoded target plan has no aspect ratio of its own. Evaluation and correction work in
that normalized frame (all reported metrics are computed there). Only for drawing and export, a width-to-depth ratio is
restored here:

  set_aspect(g)          stretch x so that the room bounding box has width / depth = ASPECT (default: ratio of the median
                         width and depth of the validation plans, measured from the source graphs in
                         results_rev/aspect_audit_rev.json: 13.29 m x 10.22 m under the assumed 84 m2 -> 1.30);
                         the assumed exclusive area is applied afterwards by estimate_scale, as before.
  to_envelope_mm(g, W, D) scale x and y separately so that the room bounding box measures W x D millimetres
                         (an envelope supplied by the user at export); coordinates become millimetres.

Area shares of rooms are unchanged by either operation (axis-aligned scaling multiplies every area by the same factor).
"""
from __future__ import annotations
import json

_AUDIT = "results_rev/aspect_audit_rev.json"


def _default_aspect() -> float:
    try:
        d = json.load(open(_AUDIT, encoding="utf-8"))
        return d["width_m_84"]["median"] / d["height_m_84"]["median"]
    except Exception:
        return 13.29 / 10.22


ASPECT = _default_aspect()


def _bbox(g):
    xs = [p[0] for r in (g.get("rooms") or {}).values() for p in (r.get("polygon") or [])]
    ys = [p[1] for r in (g.get("rooms") or {}).values() for p in (r.get("polygon") or [])]
    return min(xs), min(ys), max(xs), max(ys)


def _apply(g, fx, fy, x0, y0, to_origin=False):
    ox, oy = (0.0, 0.0) if to_origin else (x0, y0)
    T = lambda p: [ox + (p[0] - x0) * fx, oy + (p[1] - y0) * fy]
    for r in (g.get("rooms") or {}).values():
        if r.get("polygon"):
            r["polygon"] = [T(p) for p in r["polygon"]]
    for w in g.get("walls") or []:
        if w.get("segment"):
            w["segment"] = [T(p) for p in w["segment"]]
    for key in ("doors", "windows"):
        for o in g.get(key) or []:
            if o.get("position"):
                o["position"] = T(o["position"])
    g.pop("scale_mm_per_px", None)
    return g


def set_aspect(g, aspect: float | None = None):
    """In place: stretch x so that room-bbox width / depth = aspect. Returns g."""
    aspect = aspect or ASPECT
    x0, y0, x1, y1 = _bbox(g)
    W, H = x1 - x0, y1 - y0
    if W <= 0 or H <= 0:
        return g
    g = _apply(g, aspect * H / W, 1.0, x0, y0)
    g["drawing_aspect"] = round(aspect, 3)
    return g


def to_envelope_mm(g, width_mm: float, depth_mm: float):
    """In place: scale x and y separately so that the room bbox is width_mm x depth_mm; coordinates in mm (origin 0,0)."""
    x0, y0, x1, y1 = _bbox(g)
    W, H = x1 - x0, y1 - y0
    g = _apply(g, width_mm / W, depth_mm / H, x0, y0, to_origin=True)
    g["scale_mm_per_px"] = 1.0
    g["drawing_envelope_mm"] = [width_mm, depth_mm]
    return g
