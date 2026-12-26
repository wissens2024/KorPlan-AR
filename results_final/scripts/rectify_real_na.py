"""Share of real validation plans with a raw diagonal edge (Section 3.3.x rectification sentence), as
scripts/rectify_effect_rev.py (same has_diag, same denominator = all records), full 492 as a check and the (na) 342.
Read-only; prints only."""
import json, sys
sys.path.insert(0, "src")
from plan2graph import wallcycle_codec as wc
V = json.load(open("data/staging/tokens_korean_gated_grouped/vocab.json", encoding="utf-8"))
def has_diag(p, tol=0.5):
    q = [tuple(map(float, x)) for x in p]
    if len(q) > 1 and q[0] == q[-1]: q = q[:-1]
    return any(abs(q[(i + 1) % len(q)][0] - q[i][0]) > tol and abs(q[(i + 1) % len(q)][1] - q[i][1]) > tol for i in range(len(q)))
keep = {json.loads(l)["id"] for l in open("/home/ju/rev_docx/meas_bna/tok/val.jsonl", encoding="utf-8")}
raw = {}
for line in open("results_rev/winside/gt_val_as_samples.jsonl", encoding="utf-8"):
    r = json.loads(line)
    if "_meta" in r: continue
    try:
        g = wc.canon_to_graph(wc.decode(r["tokens"], V))
        raw[r["id"]] = any(has_diag(x.get("polygon") or []) for x in g["rooms"].values() if len(x.get("polygon") or []) >= 3)
    except Exception:
        raw[r["id"]] = None
full = [k for k, v in raw.items() if v]; na = [k for k in full if k in keep]
print("full n", len(raw), "diag", len(full), round(100 * len(full) / len(raw), 1), full)
nk = sum(1 for k in raw if k in keep)
print("na n", nk, "diag", len(na), round(100 * len(na) / nk, 1), na)
json.dump({"full": {"n": len(raw), "diag": len(full), "pct": round(100 * len(full) / len(raw), 1), "ids": full},
           "na": {"n": nk, "diag": len(na), "pct": round(100 * len(na) / nk, 1), "ids": na}},
          open(sys.argv[1], "w", encoding="utf-8"), indent=1)
