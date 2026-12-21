"""For accepted plans whose correction reconstructed an entrance (the only correction that edits room geometry),
re-evaluate geometric validity (tau 2%) on the corrected plan. Mirrors accept_saved.py (decode, rectify,
estimate_scale, correct_rev) and eval_saved.plan_record (aspect 10, fill 0.60, convexity 0.70)."""
import copy, json, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import estimate_scale
import rules_rev, eval_saved

vocab = json.load(open("data/staging/tokens_korean_gated_grouped/vocab.json", encoding="utf-8"))
runs = ([f"korplan_ar_rk_grp_s{s}_ep180" for s in range(42, 47)] + [f"korplan_ar_k_grp_s{s}_ep100" for s in range(42, 47)]
        + [f"korplan_ar_k_grp_s{s}_ep80" for s in range(42, 47)])
out = {}
for m in runs:
    acc = {r["i"]: r for r in json.load(open(f"results_rev/acc_{m}.json"))["per_sample"]}
    tgt = set()
    for i, r in acc.items():
        if "after_rev" not in r:
            continue
        a2 = r["after_rev"]
        ok = bool(r.get("drawable_tau0.02")) and a2["L12_opening"].get("pass", True) and a2["L3_egress"].get("pass", True)
        if ok and (r.get("actions_rev") or {}).get("entrance_ok", 0):
            tgt.add(i)
    res = []
    if tgt:
        for line in open(f"results_rev/samples/{m}.jsonl", encoding="utf-8"):
            s = json.loads(line)
            if "_meta" in s or s["i"] not in tgt:
                continue
            g = wc.canon_to_graph(wc.decode(s["tokens"], vocab))
            for rm in g["rooms"].values():
                if rm.get("polygon"):
                    rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
            pre = eval_saved.plan_record(copy.deepcopy(g), 10.0, 0.60, 0.70)["drawable_tau0.02"]
            estimate_scale(g)
            g2 = copy.deepcopy(g)
            acts = rules_rev.correct_rev(g2)
            post = eval_saved.plan_record(g2, 10.0, 0.60, 0.70)
            res.append({"i": s["i"], "valid_before": bool(pre), "valid_after": bool(post["drawable_tau0.02"]),
                        "overlap_after": post["overlap"], "selfint_after": post.get("selfint_rooms"),
                        "connected_tau0.02_after": post["pieces"]["0.02"] == 1, "span_after": post["span"],
                        "fill_after": post["fill"], "convex_after": post["convex"],
                        "entrance_action": any(a.get("kind") == "entrance" and a.get("ok") for a in acts)})
    out[m] = {"accepted_with_entrance": len(tgt), "rechecked": len(res),
              "still_valid_after": sum(x["valid_after"] for x in res), "plans": res}
    print(m, len(tgt), len(res), out[m]["still_valid_after"],
          [x for x in res if not (x["valid_after"] and x["valid_before"] and x["entrance_action"])])
json.dump(out, open("results_rev/postcorr_geom_rev.json", "w"), indent=1)
