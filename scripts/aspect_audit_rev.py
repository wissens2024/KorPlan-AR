"""Audit (2026-12-19): the target serialization normalizes x and y separately to the 128 grid (tight room bbox), so the
true aspect ratio of each plan is not encoded. Measure the true aspect ratio and dimensions (under the assumed 84 m2
exclusive area) of the validation plans from the source graphs (parsed line, automatic pipeline only)."""
import json, sys
import numpy as np
sys.path.insert(0, "src")
from shapely.geometry import Polygon

ids = [json.loads(l)["id"] for l in open("data/staging/tokens_korean_gated_grouped/val.jsonl", encoding="utf-8")]
EXCL = {"발코니", "실외기실", "exterior", None}
asp, Wm, Hm, Lm, has_bbox = [], [], [], [], 0
for pid in ids:
    try:
        g = json.load(open(f"data/staging/parsed/graphs/{pid}.json", encoding="utf-8"))
    except Exception:
        continue
    if g.get("bbox_px"):
        has_bbox += 1
    xs, ys, tot = [], [], 0.0
    for r in (g.get("rooms") or {}).values():
        p = r.get("polygon") or []
        xs += [q[0] for q in p]; ys += [q[1] for q in p]
        if r.get("role") not in EXCL and len(p) >= 3:
            try:
                tot += Polygon(p).area
            except Exception:
                pass
    if not xs or tot <= 0:
        continue
    W, H = max(xs) - min(xs), max(ys) - min(ys)
    s = (84e6 / tot) ** 0.5 / 1000.0           # m per px
    asp.append(max(W, H) / min(W, H)); Wm.append(W * s); Hm.append(H * s); Lm.append(max(W, H) * s)
asp, Wm, Hm, Lm = map(np.array, (asp, Wm, Hm, Lm))
q = lambda a: {"p10": float(np.percentile(a, 10)), "median": float(np.median(a)), "p90": float(np.percentile(a, 90))}
out = {"n": int(len(asp)), "with_bbox_px": has_bbox, "aspect_long_over_short": q(asp),
       "aspect_ge_1_2_pct": float(100 * (asp >= 1.2).mean()), "aspect_ge_1_5_pct": float(100 * (asp >= 1.5).mean()),
       "width_m_84": q(Wm), "height_m_84": q(Hm), "L_m_84": q(Lm),
       "tau002_m_at_median_L": float(0.02 * np.median(Lm)), "tau001_m_at_median_L": float(0.01 * np.median(Lm))}
json.dump(out, open("results_rev/aspect_audit_rev.json", "w"), indent=1)
print(json.dumps(out, indent=1))
