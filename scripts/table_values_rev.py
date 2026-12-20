"""Collect the seed-42 / real-plan values used in the revised manuscript tables -> results_rev/table_values_rev.json."""
import json, math
R = "results_rev/"
num = json.load(open(R + "numbers_rev.json"))["variants"]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return round(100 * (c - h) / d, 1), round(100 * (c + h) / d, 1)
def budget(a):
    return (round(1 / a, 1), math.ceil(math.log(0.05) / math.log(1 - a))) if 0 < a < 1 else (None, None)
def geo(evfile, denom=None):
    d = json.load(open(R + evfile)); s = d["per_sample"]; n = denom or len(s)
    dec = [r for r in s if r.get("decoded")]
    f = lambda c: round(100.0 * sum(1 for r in dec if c(r)) / n, 1)
    return {"n": n, "decoded": f(lambda r: True),
            "conn0": f(lambda r: r["pieces"]["0.0"] == 1), "conn2": f(lambda r: r["pieces"]["0.02"] == 1),
            "door_conn": f(lambda r: r.get("door_connected")), "selfint_free": f(lambda r: r["selfint_rooms"] == 0),
            "overlap_pass": f(lambda r: r["overlap"] < 0.25),
            "geo_clean": f(lambda r: r["selfint_rooms"] == 0 and r["overlap"] < 0.25 and r["span"] < 10),
            "drawable2": f(lambda r: r.get("drawable_tau0.02")), "drawable0": f(lambda r: r.get("drawable_tau0.0")),
            "drawable_door_and2": f(lambda r: r.get("drawable_door_and_tau0.02")),
            "selfint_main": d.get("selfint_plan_main_kind"), "selfint_rooms": d.get("selfint_room_kinds")}
out = {}
for name in ["korplan_ar_k_grp_s42_ep80", "korplan_ar_k_grp_s42_ep100", "korplan_ar_rk_grp_s42_ep180",
             "korplan_ar_k_grp_s42_ep80_xmask", "korplan_ar_rk_grp_s42_ep180_xmask", "korplan_ar_rk_grp_s42_ep180_T1.2k40",
             "korplan_ar_k_grp_s42_long_ep300", "korplan_ar_rk_grp_s42_long_ep380"]:   # 300 target-domain epochs (Table 8)
    v = num[name]; g = geo("ev_" + name + ".json"); n = v["n"]
    C = v.get("accept_C_primary"); Cb = v.get("accept_C_before_correction")
    rec = {"geo": g, "rules_rev": v.get("rules_rev"), "C_before": Cb, "C_after": C,
           "C_after_wilson": wilson(round(C * n / 100), n) if C else None, "C_after_ED_B95": budget(C / 100) if C else None,
           "drawable_wilson": wilson(round(g["drawable2"] * n / 100), n), "drawable_ED_B95": budget(g["drawable2"] / 100),
           "C_area84": v.get("accept_C_area84"), "C_novel": v.get("accept_C_novel"), "C_geo": v.get("accept_C_geo_links"),
           "links_not_geometric_pct": v.get("links_not_geometric_pct"), "targeted_actions": v.get("targeted_actions"),
           "plans_edited": v.get("plans_edited_by_targeted_correction"),
           "hab_no_ext_wall": v.get("plans_with_habitable_room_without_exterior_wall"), "cost": v.get("cost"),
           "nov": {k: (v.get("novelty") or {}).get(k) for k in ("generated_all", "generated_drawable_tau0.02", "generated_drawable_tau0.02_novel_count", "diversity_drawable_tau0.02", "validation_ground_truth")}}
    out[name] = rec
out["gt_val"] = {"geo": geo("gt_grouped_val.json", denom=491), "summary": json.load(open(R + "gt_summary_rev.json"))}
for f in ["rules_scale_gt_val.json", "conn_negative_control.json", "connectivity_calibration_rev.json", "connectivity_calibration_cubicasa.json", "descriptive_stats.json", "snap_shift_rev.json", "funnel_gate_breakdown.json"]:
    try: out[f] = json.load(open(R + f))
    except Exception as e: out[f] = str(e)
json.dump(out, open(R + "table_values_rev.json", "w"), indent=1, ensure_ascii=False)
print("ok")
