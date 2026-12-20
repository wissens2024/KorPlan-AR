"""Rule validation on real apartment plans (Buildings revision, R2-5 'validate each rule', 'trivial baseline').
Applies the submitted profile (gen_verify.verify_plan) and the revised profile (rules_rev.verify_rev) to the
ground-truth validation plans, before and after the same localized correction used for generated plans, at assumed
dwelling areas of 59/74/84/101/114 m2. Real plans are permitted designs, so their pass rate measures how often a rule
implementation flags a design that was actually built (its conservatism), and the after-correction rate is the
'correction on real plans' reference for generated plans."""
import argparse, copy, json, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import verify_plan, legal_repair, egress_repair, snap_windows, estimate_scale
import rules_rev
REFS = [59.0, 74.0, 84.0, 101.0, 114.0]

def graphs(path, vocab, lim):
    out = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if "_meta" in r: continue
        try: g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
        except Exception: continue
        if len(g.get("rooms") or {}) < 2: continue
        for rm in g["rooms"].values():
            if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
        out.append(g)
        if lim and len(out) >= lim: break
    return out

def tally(rows):
    n = len(rows); sub = Counter(); subapp = Counter(); rev = Counter(); revapp = Counter(); pa = Counter()
    for v, r in rows:
        viol = {x["rule"] for x in v["legal_violations"]}
        for rid in v["legal_applied"]:
            subapp[rid] += 1; sub[rid] += rid not in viol
        pa["submitted_all"] += v["legal_ok"]; pa["submitted_all_without_L5"] += not (viol - {"L5_dwelling_min_area"})
        for rid in rules_rev.RULES_REV:
            if r[rid].get("applicable"): revapp[rid] += 1; rev[rid] += bool(r[rid]["pass"])
        pa["revised_all"] += r["pass_all"]; pa["revised_all_own_window"] += r["pass_all_own_window"]
        pa["revised_L12_via_balcony_rooms"] += r["L12_opening"].get("via_balcony", 0)
    pct = lambda a, b: round(100 * a / b, 1) if b else None
    return {"n": n,
            "submitted": {rid: {"applicable": subapp[rid], "pass_pct": pct(sub[rid], subapp[rid])} for rid in subapp},
            "revised": {rid: {"applicable": revapp[rid], "pass_pct": pct(rev[rid], revapp[rid])} for rid in rules_rev.RULES_REV},
            "pass_all_pct": {k: pct(v, n) for k, v in pa.items() if not k.endswith("rooms")},
            "rooms_credited_via_balcony": pa["revised_L12_via_balcony_rooms"]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default="data/staging/tokens_korean_gated_grouped/vocab.json")
    ap.add_argument("--data", default="data/staging/tokens_korean_gated_grouped/val.jsonl")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    gs = graphs(a.data, vocab, a.limit)
    out = {"source": a.data, "by_assumed_area_m2": {}}
    for ref in REFS:
        before, after, after_t = [], [], []
        acts = Counter(); acts_t = Counter()
        for g0 in gs:
            g = copy.deepcopy(g0)
            estimate_scale(g, ref_m2=ref); before.append((verify_plan(g), rules_rev.verify_rev(g)))
            g2 = copy.deepcopy(g)
            for x in rules_rev.correct_rev(g2): acts_t[f"{x['kind']}_{'ok' if x.get('ok') else 'failed'}"] += 1
            estimate_scale(g2, ref_m2=ref); after_t.append((verify_plan(g2), rules_rev.verify_rev(g2)))
            try:
                for x in (legal_repair(g) or []) + (egress_repair(g) or []):
                    acts["ok" if x.get("ok") else "not_ok"] += 1
                snap_windows(g)
            except Exception:
                acts["error"] += 1
            estimate_scale(g, ref_m2=ref); after.append((verify_plan(g), rules_rev.verify_rev(g)))
        out["by_assumed_area_m2"][str(int(ref))] = {"before": tally(before), "after": tally(after), "correction_actions": dict(acts),
                                                    "after_targeted": tally(after_t), "targeted_actions": dict(acts_t)}
        print(int(ref), json.dumps(out["by_assumed_area_m2"][str(int(ref))]["before"]["pass_all_pct"]),
              json.dumps(out["by_assumed_area_m2"][str(int(ref))]["before"]["revised"], ensure_ascii=False), flush=True)
    json.dump(out, open(a.json_out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

if __name__ == "__main__":
    main()
