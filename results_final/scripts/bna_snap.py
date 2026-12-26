# PATCHED COPY of scripts/snap_shift2_rev.py for split (na) + acceptance B; see mk_bna_scripts.py
"""R1 7.2a — exact corner displacement of the coordinate snapping step (wallcycle_codec.snap_split, tol 3.5 cells).
Re-applies the snap's 1D clustering (_cluster_1d, same tolerance) to the unsnapped corners of every validation plan that is
in the serialized split, and records each corner's displacement in grid cells (1 cell = 1/128 of the plan extent)."""
import json, os, sys
import numpy as np
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
TOL = 3.5
KEEPSRC = sys.argv[1]; OUTF = sys.argv[2]
keep = {json.loads(l)["id"] for l in open(KEEPSRC, encoding="utf-8")}
d = "data/staging/tokens_korean_clean_nosnap"
V = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
shift, cheb, plan_max, n = [], [], [], 0
for line in open(os.path.join(d, "val.jsonl"), encoding="utf-8"):
    r = json.loads(line)
    if r["id"] not in keep: continue
    try:
        g = wc.canon_to_graph(wc.decode(r["tokens"], V))
    except Exception:
        continue
    cs = sorted({tuple(map(float, p)) for x in g["rooms"].values() for p in (x.get("polygon") or [])})
    if len(cs) < 3: continue
    xm = wc._cluster_1d([c[0] for c in cs], TOL); ym = wc._cluster_1d([c[1] for c in cs], TOL)
    dx = np.array([abs(xm[c[0]] - c[0]) for c in cs]); dy = np.array([abs(ym[c[1]] - c[1]) for c in cs])
    s = np.hypot(dx, dy); shift += list(s); cheb += list(np.maximum(dx, dy)); plan_max.append(float(s.max())); n += 1
shift = np.array(shift); cheb = np.array(cheb); plan_max = np.array(plan_max)
p = lambda v, q: round(float(np.percentile(v, q)), 2)
res = {"tol_cells": TOL, "n_plans": n, "n_corners": int(len(shift)),
       "corner_shift_cells_euclid": {"mean": round(float(shift.mean()), 2), "median": p(shift, 50), "p95": p(shift, 95), "p99": p(shift, 99), "max": round(float(shift.max()), 2)},
       "corner_shift_cells_per_axis_max": {"median": p(cheb, 50), "p95": p(cheb, 95), "p99": p(cheb, 99), "max": round(float(cheb.max()), 2),
                                           "share_zero": round(100 * float(np.mean(cheb == 0)), 1), "share_le_2": round(100 * float(np.mean(cheb <= 2)), 1),
                                           "share_le_3.5": round(100 * float(np.mean(cheb <= 3.5)), 1)},
       "plan_max_shift_cells": {"median": p(plan_max, 50), "p95": p(plan_max, 95), "max": round(float(plan_max.max()), 2)},
       "note": "1 cell = 1/128 of the plan's longer side (about 0.12 m for a 15 m plan)"}
json.dump(res, open(OUTF, "w"), indent=1)
print(json.dumps(res, indent=1))
