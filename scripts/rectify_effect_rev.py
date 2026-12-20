"""Effect of the undisclosed construction step wc.rectify_diagonals (diagonal edge -> L-corner) on the reported rates.
A plan with no diagonal edge is unchanged by rectification, so 'without rectification' = metric AND no raw diagonal
(a raw diagonal edge fails the rectilinearity condition of drawable-clean)."""
import json, sys
sys.path.insert(0, "src")
from plan2graph import wallcycle_codec as wc
V = json.load(open("data/staging/tokens_korean_gated_grouped/vocab.json", encoding="utf-8"))

def has_diag(p, tol=0.5):
    q = [tuple(map(float, x)) for x in p]
    if len(q) > 1 and q[0] == q[-1]: q = q[:-1]
    return any(abs(q[(i + 1) % len(q)][0] - q[i][0]) > tol and abs(q[(i + 1) % len(q)][1] - q[i][1]) > tol for i in range(len(q)))

res = {}
for samples, ev, acc in [a.split(",") for a in sys.argv[1:]]:
    raw = {}
    for line in open(samples, encoding="utf-8"):
        r = json.loads(line)
        if "_meta" in r: continue
        try:
            g = wc.canon_to_graph(wc.decode(r["tokens"], V))
            raw[r["i"]] = any(has_diag(x.get("polygon") or []) for x in g["rooms"].values() if len(x.get("polygon") or []) >= 3)
        except Exception:
            raw[r["i"]] = None
    E = {r["i"]: r for r in json.load(open(ev, encoding="utf-8"))["per_sample"]}
    A = {r["i"]: r for r in json.load(open(acc, encoding="utf-8"))["per_sample"]} if acc != "-" else {}
    n = len(E)
    d = sum(1 for i, r in E.items() if r.get("drawable_tau0.02")); dn = sum(1 for i, r in E.items() if r.get("drawable_tau0.02") and raw.get(i) is False)
    out = {"n": n, "plans_with_raw_diagonal_pct": round(100 * sum(1 for v in raw.values() if v) / n, 1),
           "drawable_tau2_rectified": round(100 * d / n, 1), "drawable_tau2_without_rectification": round(100 * dn / n, 1)}
    if A:
        def C(r): return r.get("drawable_tau0.02") and r.get("after_rev", {}).get("L12_opening", {}).get("pass") and r.get("after_rev", {}).get("L3_egress", {}).get("pass")
        c = sum(1 for i, r in A.items() if C(r)); cn = sum(1 for i, r in A.items() if C(r) and raw.get(i) is False)
        out.update({"C_rectified": round(100 * c / n, 1), "C_without_rectification": round(100 * cn / n, 1)})
    res[samples] = out
    print(samples.split("/")[-1], json.dumps(out), flush=True)
json.dump(res, open("results_rev/rectify_effect_rev.json", "w"), indent=1)
