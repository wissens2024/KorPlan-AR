"""Canonical real-plan (grouped validation) reference values from the evaluation pipeline (accept_saved output).
Denominator = decodable validation plans (491 of 492). Output: results_rev/gt_summary_rev.json"""
import json
a = json.load(open("results_rev/gt_acc_grouped_val.json"))["per_sample"]
N = len(a); dec = [p for p in a if p and p.get("decoded")]; nd = len(dec)
P = lambda p, ph, r: p[ph][r].get("pass", True)
pct = lambda k: round(100.0 * k / nd, 1)
out = {"n_serialized": N, "n_decodable": nd, "denominator": "decodable plans"}
out["drawable_tau002"] = pct(sum(p["drawable_tau0.02"] for p in dec))
for ph in ("before_rev", "after_rev", "before_rev_geo", "after_rev_geo"):
    out[ph] = {"L12_opening": pct(sum(P(p, ph, "L12_opening") for p in dec)),
               "L3_egress": pct(sum(P(p, ph, "L3_egress") for p in dec)),
               "C": pct(sum(p["drawable_tau0.02"] and P(p, ph, "L12_opening") and P(p, ph, "L3_egress") for p in dec))}
def edits(d):
    return sum(v for k, v in (d or {}).items() if isinstance(v, int) and "fail" not in k)
e = [edits(p.get("actions_rev")) for p in dec]
out["correction_v11"] = {"plans_edited": sum(1 for x in e if x > 0), "plans_edited_pct": pct(sum(1 for x in e if x > 0)),
                         "edits_total": sum(e), "edit_types": {}}
for p in dec:
    for k, v in (p.get("actions_rev") or {}).items():
        if isinstance(v, int):
            out["correction_v11"]["edit_types"][k] = out["correction_v11"]["edit_types"].get(k, 0) + v
out["submitted_correction_actions_total"] = sum(len(p.get("actions") or []) for p in dec)
ln = [p.get("links") or {} for p in dec]
out["links_not_geometric_pct"] = round(100.0 * sum(x.get("not_geometric", 0) for x in ln) / max(1, sum(x.get("n", 0) for x in ln)), 1)
json.dump(out, open("results_rev/gt_summary_rev.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
