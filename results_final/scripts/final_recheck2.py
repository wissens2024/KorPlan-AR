"""Final-plan recheck, full scope (2026-12-23): for every decoded plan that is geometrically valid (tau 2%) and passes
the layout check BEFORE correction (the plans that Algorithm 1 corrects), apply the correction exactly as
scripts/accept_saved.py does, once with the plain link predicate (after_rev) and once with links checked geometrically
(after_rev_geo), and re-evaluate geometric validity (tau 2%) and the layout check (overlap < 0.05, no nested room) on
the corrected plan p'. Generated runs (all runs of results_rev/nested_rev.json) and the real validation and evaluation
plans (all 492 / 272; the split (na) subset is taken later by the consumers).

Writes ~/rev_docx/meas_final/final_recheck2.json:
  runs[name] / gt[split] = {checked, geometry_edited, post_fail: [i...], post_fail_geo: [i...], details, mismatch}
post_fail lists the plans whose corrected geometry fails validity or the layout check; acceptance under the revised
Eq. (9) = old acceptance B and i not in post_fail (geo variant: post_fail_geo).

Consistency checks (counted, all must be 0): recomputed pre-correction validity, overlap and nested flag equal the
ev / nested_rev files; recomputed after-correction L12/L3 equal the acc file (both link predicates); for plans accepted
under the old Eq. (9), the result equals final_recheck.json (first recheck, accepted plans only).
usage: cd ~/plan2graph && CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 nice python ~/rev_docx/meas_final/final_recheck2.py
"""
from __future__ import annotations
import copy, json, os, sys
from multiprocessing import Pool

sys.path.insert(0, "scripts"); sys.path.insert(0, "src")
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import verify_plan, estimate_scale
import rules_rev, eval_saved, nested_rev

R = "results_rev/"
OUT = "/home/ju/rev_docx/meas_final/"
VOCAB = json.load(open("data/staging/tokens_korean_gated_grouped/vocab.json", encoding="utf-8"))
NJ = json.load(open(R + "nested_rev.json"))
FR1 = json.load(open("/home/ju/rev_docx/meas_bna/final_recheck.json"))["runs"]
TOK = "data/staging/tokens_korean_gated_grouped/"


def ok_rules(ph):
    return ph["L12_opening"].get("pass", True) and ph["L3_egress"].get("pass", True)


def polys(g):
    return [tuple(map(tuple, rm.get("polygon") or [])) for rm in g["rooms"].values()]


def post_eval(g2):
    post = eval_saved.plan_record(copy.deepcopy(g2), 10.0, 0.60, 0.70)
    post_nest = nested_rev.nested(copy.deepcopy(g2))
    return bool(post["drawable_tau0.02"]), post["overlap"], post_nest


def job(args):
    kind, name = args
    if kind == "run":
        ev = {r["i"]: r for r in json.load(open(R + f"ev_{name}.json"))["per_sample"] if "i" in r}
        acc = {r["i"]: r for r in json.load(open(R + f"acc_{name}.json"))["per_sample"] if r}
        ns = set(NJ["runs"][name]["nested"])
        src = [json.loads(l) for l in open(R + f"samples/{name}.jsonl", encoding="utf-8")]
        src = [s for s in src if "_meta" not in s]
        toks = {s["i"]: s["tokens"] for s in src}
    else:
        ev = {r["i"]: r for r in json.load(open(R + f"gt_grouped_{name}.json"))["per_sample"]}
        acc = {r["i"]: r for r in json.load(open(R + f"gt_acc_grouped_{name}.json"))["per_sample"] if r}
        ns = set(NJ["gt"][name]["nested"])
        tl = [json.loads(l) for l in open(TOK + f"{name}.jsonl", encoding="utf-8")]
        toks = {i: t["tokens"] for i, t in enumerate(tl)}
        assert all(ev[i]["id"] == tl[i]["id"] for i in range(len(tl)))
    mism = {"pre_valid": 0, "pre_overlap": 0, "pre_nested": 0, "post_rules": 0, "post_rules_geo": 0, "geo_geometry_differs": 0,
            "first_recheck": 0}
    checked = 0; n_edit = 0; fail = []; fail_geo = []; det = []
    for i, r in sorted(acc.items()):
        e = ev.get(i, {})
        if not (r.get("decoded") and e.get("decoded") and "after_rev" in r):
            continue
        lay = e.get("overlap") is not None and e["overlap"] < 0.05 and i not in ns
        if not (bool(r.get("drawable_tau0.02")) and lay):
            continue
        checked += 1
        g = wc.canon_to_graph(wc.decode(toks[i], VOCAB))
        for rm in g["rooms"].values():
            if rm.get("polygon"):
                rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
        pre = eval_saved.plan_record(copy.deepcopy(g), 10.0, 0.60, 0.70)
        mism["pre_valid"] += bool(pre["drawable_tau0.02"]) != bool(e.get("drawable_tau0.02"))
        mism["pre_overlap"] += abs(pre["overlap"] - e["overlap"]) > 1e-9
        mism["pre_nested"] += nested_rev.nested(copy.deepcopy(g)) != (i in ns)
        estimate_scale(g); verify_plan(g)
        g2 = copy.deepcopy(g); rules_rev.verify_rev(g2)
        try:
            a2 = rules_rev.correct_rev(g2)
        except Exception as ex:
            a2 = [{"kind": f"error {type(ex).__name__}", "ok": False}]
        estimate_scale(g2); ra = rules_rev.verify_rev(g2)
        g3 = copy.deepcopy(g); rules_rev.verify_rev(g3, geom=True)
        try:
            a3 = rules_rev.correct_rev(g3, geom=True)
        except Exception as ex:
            a3 = [{"kind": f"error {type(ex).__name__}", "ok": False}]
        estimate_scale(g3); ra3 = rules_rev.verify_rev(g3, geom=True)
        mism["post_rules"] += ok_rules(ra) != ok_rules(r["after_rev"])
        mism["post_rules_geo"] += ok_rules(ra3) != ok_rules(r["after_rev_geo"])
        mism["geo_geometry_differs"] += polys(g2) != polys(g3)
        edited = polys(g) != polys(g2)
        n_edit += edited
        v2, o2, n2 = post_eval(g2)
        bad2 = not (v2 and o2 < 0.05 and not n2)
        v3, o3, n3 = post_eval(g3)
        bad3 = not (v3 and o3 < 0.05 and not n3)
        if bad2:
            fail.append(i)
        if bad3:
            fail_geo.append(i)
        if bad2 or bad3:
            det.append({"i": i, "edited": edited, "valid_after": v2, "overlap_after": o2, "nested_after": n2,
                        "rules_after": ok_rules(ra), "rules_after_geo": ok_rules(ra3),
                        "kinds": sorted({x.get("kind", "?") for x in a2 if x.get("ok")})})
    if kind == "run":
        old = FR1[name]
        f1 = {f["i"] for f in old["fails"]}
        acc_old = {i for i, r in acc.items() if r.get("decoded") and "after_rev" in r and bool(r.get("drawable_tau0.02"))
                   and ok_rules(r["after_rev"]) and ev.get(i, {}).get("overlap") is not None and ev[i]["overlap"] < 0.05 and i not in ns}
        assert len(acc_old) == old["accepted_eq9"], (name, len(acc_old), old["accepted_eq9"])
        mism["first_recheck"] = len(f1 ^ (set(fail) & acc_old))
    return (kind, name), {"checked": checked, "geometry_edited": n_edit, "post_fail": fail, "post_fail_geo": fail_geo,
                          "details": det, "mismatch": mism}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [("run", n) for n in sorted(NJ["runs"])] + [("gt", "val"), ("gt", "test")]
    with Pool(8) as p:
        res = dict(p.map(job, jobs))
    runs = {n: v for (k, n), v in res.items() if k == "run"}
    gt = {n: v for (k, n), v in res.items() if k == "gt"}
    tot = {k: sum(v["mismatch"][k] for v in res.values()) for k in next(iter(res.values()))["mismatch"]}
    json.dump({"definition": "post_fail = plans valid (tau 2%) with the layout check before correction whose corrected plan p' "
               "is not geometrically valid (tau 2%) or has overlap >= 0.05 or a nested room; acceptance (revised Eq. 9) = "
               "old acceptance and i not in post_fail (links checked geometrically: post_fail_geo)",
               "mismatch_total": tot, "runs": runs, "gt": gt}, open(OUT + "final_recheck2.json", "w"), indent=1)
    print("mismatch_total", tot)
    for (k, n), v in sorted(res.items()):
        if v["post_fail"] or v["post_fail_geo"]:
            print(k, n, "checked", v["checked"], "edited", v["geometry_edited"], "fail", v["post_fail"], "fail_geo", v["post_fail_geo"],
                  [(d["i"], d["valid_after"], round(d["overlap_after"], 4), d["nested_after"], d["rules_after"], d["rules_after_geo"]) for d in v["details"]])
