"""Rule checks, local correction and acceptance on saved samples (Buildings revision; CPU).

Per plan, exactly as scripts/eval_acceptance.py: decode -> rectify -> estimate_scale -> verify (before) ->
legal_repair + egress_repair + snap_windows -> estimate_scale -> verify (after). Records, per plan, the applied rules and
violated rules before/after, the correction actions (including habitable rooms without an exterior wall, where no
window can be added), and the drawable flags of eval_saved.py, so acceptance can be aggregated with or without
by-construction checks and joined with novelty (accept_aggregate in the numbers script).
Also records the revised rule profile (scripts/rules_rev.py, validated on real plans) before and after correction.
"""
from __future__ import annotations
import argparse, copy, json, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import verify_plan, legal_repair, egress_repair, snap_windows, estimate_scale
import rules_rev

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True); ap.add_argument("--eval", required=True)
    ap.add_argument("--vocab", required=True); ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    ev = {r["i"]: r for r in json.load(open(a.eval, encoding="utf-8"))["per_sample"]}
    recs = []; meta = {}
    for line in open(a.samples, encoding="utf-8"):
        r = json.loads(line)
        if "_meta" in r: meta = r["_meta"]; continue
        i = r["i"]; e = ev.get(i, {})
        rec = {"i": i, "decoded": bool(e.get("decoded")),
               **{k: e.get(k) for k in ("drawable", "drawable_tau0.02", "drawable_door")}}
        if rec["decoded"]:
            g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
            for rm in g["rooms"].values():
                if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
            estimate_scale(g); vb = verify_plan(g)
            g2 = copy.deepcopy(g); rb = rules_rev.verify_rev(g2)          # revised profile, targeted correction
            try:
                acts2 = rules_rev.correct_rev(g2)
            except Exception as ex:
                acts2 = [{"kind": f"error {type(ex).__name__}", "ok": False}]
            estimate_scale(g2); ra = rules_rev.verify_rev(g2)
            g3 = copy.deepcopy(g); rb3 = rules_rev.verify_rev(g3, geom=True)   # same, links checked geometrically
            try:
                acts3 = rules_rev.correct_rev(g3, geom=True)
            except Exception as ex:
                acts3 = [{"kind": f"error {type(ex).__name__}", "ok": False}]
            estimate_scale(g3); ra3 = rules_rev.verify_rev(g3, geom=True)
            ok3 = rules_rev.link_filter(g)
            n_link = n_bad = 0
            for e in g.get("edges") or []:
                if e.get("via") == "open":
                    n_link += 1; n_bad += not ok3(str(e.get("from")), str(e.get("to")))
            for d in g.get("doors") or []:
                cn = d.get("connects") or []
                n_link += 1; n_bad += not (len(cn) == 2 and ok3(str(cn[0]), str(cn[1]), d))
            acts = []
            try:
                acts += legal_repair(g) or []; acts += egress_repair(g) or []; snap_windows(g)
            except Exception as ex:
                acts.append({"ok": False, "msg": f"repair error {type(ex).__name__}"})
            estimate_scale(g); va = verify_plan(g); ra_sub = rules_rev.verify_rev(g)
            rec.update({"before": {"ok": vb["legal_ok"], "applied": vb["legal_applied"],
                                   "viol": sorted({x["rule"] for x in vb["legal_violations"]})},
                        "after": {"ok": va["legal_ok"], "applied": va["legal_applied"],
                                  "viol": sorted({x["rule"] for x in va["legal_violations"]})},
                        "before_rev": rb, "after_rev": ra, "after_rev_submitted_correction": ra_sub,
                        "before_rev_geo": rb3, "after_rev_geo": ra3,
                        "actions_rev_geo": dict(Counter(f"{x['kind']}_{'ok' if x.get('ok') else 'failed'}" for x in acts3)),
                        "links": {"n": n_link, "not_geometric": n_bad},
                        "actions_rev": dict(Counter(f"{x['kind']}_{'ok' if x.get('ok') else 'failed'}" for x in acts2)),
                        "n_windows_added": sum(1 for x in acts if x.get("ok") and "창" in str(x.get("msg"))),
                        "hab_rooms_no_exterior_wall": sum(1 for x in acts if not x.get("ok") and "외벽 없음" in str(x.get("msg"))),
                        "actions": [x.get("msg") for x in acts][:20]})
        recs.append(rec)
    n = len(recs); acc = sum(1 for r in recs if r.get("drawable") and r.get("after", {}).get("ok"))
    print(json.dumps({"n": n, "accepted_original_definition": acc}, ensure_ascii=False))
    json.dump({"samples": a.samples, "gen_meta": meta, "per_sample": recs}, open(a.json_out, "w", encoding="utf-8"), ensure_ascii=False)

if __name__ == "__main__":
    main()
