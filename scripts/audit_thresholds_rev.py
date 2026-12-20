"""Audit (2026-12-19): reproduce the threshold-derivation claims of Section 4.2.2 on RPLAN validation ground truth,
(plan dimensions: see aspect_audit_rev.py)."""
import json, sys
import numpy as np
sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
import diag_placement as DP
from survey_outline import footprint_metrics


def graphs(path, vocab, lim=0):
    for i, line in enumerate(open(path, encoding="utf-8")):
        if lim and i >= lim:
            break
        try:
            g = wc.canon_to_graph(wc.decode(json.loads(line)["tokens"], vocab))
        except Exception:
            continue
        for r in g["rooms"].values():
            if r.get("polygon"):
                r["polygon"] = wc.rectify_diagonals(r["polygon"])
        yield g


out = {}
# RPLAN validation ground truth
v = json.load(open("data/staging/tokens_rplan/vocab.json", encoding="utf-8"))
sp, fi, cv, ov = [], [], [], []
for g in graphs("data/staging/tokens_rplan/val.jsonl", v):
    m = DP.metrics(g); fp = footprint_metrics(g)
    if not fp:
        continue
    sp.append(m["span_ratio"]); fi.append(fp["fill"]); cv.append(fp["convex"]); ov.append(m["overlap_frac"])
sp, fi, cv, ov = map(np.array, (sp, fi, cv, ov))
out["rplan_val"] = dict(n=int(len(sp)), span_p99=float(np.percentile(sp, 99)), span_ge8_pct=float(100 * (sp >= 8).mean()),
                        fill_p10=float(np.percentile(fi, 10)), convex_p10=float(np.percentile(cv, 10)),
                        fill_lt060_pct=float(100 * (fi < 0.60).mean()), convex_lt075_pct=float(100 * (cv < 0.75).mean()),
                        overlap_max=float(ov.max()), overlap_mean=float(ov.mean()))
# NOTE: plan dimensions in metres are measured from the source graphs in aspect_audit_rev.py; the serialized target
# frame normalizes x and y separately, so dimensions cannot be measured from the tokens.
json.dump(out, open("results_rev/audit_thresholds_rev.json", "w"), indent=1)
print(json.dumps(out, indent=1))
