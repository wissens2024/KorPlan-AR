"""Compare the revised profile with and without the geometric link check (accept_saved fields *_rev vs *_rev_geo).
C = drawable (tau 2%, paper definition) and L12_opening and L3_egress; rates over all plans in the file (decoded or not)."""
import json, sys
from collections import Counter
for path in sys.argv[1:]:
    R = json.load(open(path, encoding="utf-8"))["per_sample"]
    n = len(R); dec = [r for r in R if r.get("decoded") and "before_rev" in r]
    def rate(f): return round(100 * sum(1 for r in R if f(r)) / n, 1)
    out = {"n": n, "decoded": len(dec)}
    for tag, b, a in (("v1.1", "before_rev", "after_rev"), ("v1.2geo", "before_rev_geo", "after_rev_geo")):
        L12b = rate(lambda r: r.get(b, {}).get("L12_opening", {}).get("pass")); L12a = rate(lambda r: r.get(a, {}).get("L12_opening", {}).get("pass"))
        L3b = rate(lambda r: r.get(b, {}).get("L3_egress", {}).get("pass")); L3a = rate(lambda r: r.get(a, {}).get("L3_egress", {}).get("pass"))
        Cb = rate(lambda r: r.get("drawable_tau0.02") and r.get(b, {}).get("L12_opening", {}).get("pass") and r.get(b, {}).get("L3_egress", {}).get("pass"))
        Ca = rate(lambda r: r.get("drawable_tau0.02") and r.get(a, {}).get("L12_opening", {}).get("pass") and r.get(a, {}).get("L3_egress", {}).get("pass"))
        acts = Counter()
        key = "actions_rev" if tag == "v1.1" else "actions_rev_geo"
        edited = 0
        for r in dec:
            ac = r.get(key) or {}
            acts.update(ac); edited += bool(ac)
        out[tag] = {"L12": f"{L12b} -> {L12a}", "L3": f"{L3b} -> {L3a}", "C": f"{Cb} -> {Ca}", "edited_plans_pct": round(100 * edited / max(len(dec), 1), 1),
                    "actions": dict(acts)}
    ln = sum(r.get("links", {}).get("n", 0) for r in dec); lb = sum(r.get("links", {}).get("not_geometric", 0) for r in dec)
    out["links_not_geometric_pct"] = round(100 * lb / max(ln, 1), 1)
    out["drawable_tau2"] = rate(lambda r: r.get("drawable_tau0.02"))
    print(path.split("/")[-1], json.dumps(out, ensure_ascii=False, indent=1))
