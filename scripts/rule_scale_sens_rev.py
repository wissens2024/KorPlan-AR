"""Rule checks on real (built) apartment plans and their sensitivity to the assumed dwelling area
(Buildings revision, R2-5 / R1-5.6 / R1-9).

Ground-truth plans of the grouped split are real apartment designs from AI-Hub; no real scale is stored, so the same
scale assumption as for generated plans is applied (estimate_scale: dwelling area = ref m2) with ref in
{59, 74, 84, 101, 114} m2 (common Korean unit sizes; 84 = paper). Reports per-rule applicability and pass rates
before any correction, the all-rules pass rate with and without L5, and the share of plans whose bedrooms are
below 7 m2 at each assumed size. Optionally the same for saved generated samples (--samples).
"""
import argparse, json, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import verify_plan, estimate_scale
from plan2graph.rules_legal import RULES
REFS = [59.0, 74.0, 84.0, 101.0, 114.0]
IDS = [r.id for r in RULES]

def graphs(path, vocab):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "_meta" in r: continue
        try: g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
        except Exception: continue
        if len(g.get("rooms") or {}) < 2: continue
        for rm in g["rooms"].values():
            if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
        yield g

def run(path, vocab):
    res = {}
    gs = list(graphs(path, vocab))
    for ref in REFS:
        appl, ok, all_ok, all_ok_noL5 = Counter(), Counter(), 0, 0
        for g in gs:
            estimate_scale(g, ref_m2=ref); v = verify_plan(g)
            viol = {x["rule"] for x in v["legal_violations"]}
            for rid in v["legal_applied"]:
                appl[rid] += 1; ok[rid] += rid not in viol
            all_ok += v["legal_ok"]; all_ok_noL5 += not (viol - {"L5_dwelling_min_area"})
        n = len(gs)
        res[str(int(ref))] = {"n": n, "pass_all": round(100 * all_ok / n, 1), "pass_all_without_L5": round(100 * all_ok_noL5 / n, 1),
                              "rules": {rid: {"applicable": appl[rid], "pass_pct": round(100 * ok[rid] / appl[rid], 1) if appl[rid] else None} for rid in IDS}}
    return res

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="data/staging/tokens_korean_gated_grouped/vocab.json")
    ap.add_argument("--data", default="data/staging/tokens_korean_gated_grouped/val.jsonl")
    ap.add_argument("--samples", default=None); ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    out = {"ground_truth": {"source": a.data, "by_assumed_area_m2": run(a.data, vocab)}}
    if a.samples: out["generated"] = {"source": a.samples, "by_assumed_area_m2": run(a.samples, vocab)}
    json.dump(out, open(a.json_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
