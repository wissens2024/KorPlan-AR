"""c9 (12-23): share of decoded plans edited by correction (Table 9 setting: correction applied to every decoded plan),
same definition as bna_real.edits(): successful actions only (keys without fail), over decoded plans; and action totals."""
import json, sys
sys.path.insert(0, "/home/ju/rev_docx/meas_final")
R = "/home/ju/plan2graph/results_rev/"
def edits(d): return sum(v for k, v in (d or {}).items() if isinstance(v, int) and "fail" not in k)
out = {}
for key, name in [("RK_s42", "korplan_ar_rk_grp_s42_ep180"), ("K80_s42", "korplan_ar_k_grp_s42_ep80"), ("K100_s42", "korplan_ar_k_grp_s42_ep100")]:
    ev = {r["i"]: r for r in json.load(open(R + f"ev_{name}.json"))["per_sample"]}
    acc = {r["i"]: r for r in json.load(open(R + f"acc_{name}.json"))["per_sample"] if r}
    dec = [i for i, r in ev.items() if r.get("decoded")]
    ed = [i for i in dec if edits(acc.get(i, {}).get("actions_rev")) > 0]
    tot = {}
    for i in dec:
        for k, v in (acc.get(i, {}).get("actions_rev") or {}).items():
            if isinstance(v, int): tot[k] = tot.get(k, 0) + v
    out[key] = {"decoded": len(dec), "edited": len(ed), "pct": round(100 * len(ed) / len(dec), 1), "action_totals": tot}
json.dump(out, open("/home/ju/rev_docx/meas_final/edited_c9.json", "w"), indent=1); print(json.dumps(out))
