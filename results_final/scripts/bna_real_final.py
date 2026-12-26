# FINAL COPY of /home/ju/rev_docx/meas_bna/bna_real.py (mk_final_scripts.py, 2026-12-23): acceptance also requires p' valid + layout
"""Split (na) + acceptance B: real-plan reference values (Buildings revision, 2026-12-22).

(na)  validation 492 -> 342 (341 decodable) and evaluation 272 -> 132: held-out plans traced from the same source drawing
      as a plan of an earlier partition are dropped (~/rev_docx/split_na/ids.json, round3_split_na.py).
B     acceptance (Eq. 9) also requires inter-room overlap o(p) < 0.05 and no nested room (results_rev/nested_rev.json).
Only filters the canonical per-plan files (results_rev/gt_grouped_*, gt_acc_grouped_*, area/area_gt_val.json, nested_rev);
first reproduces the canonical full-partition values (asserted), then writes ~/rev_docx/meas_bna/bna_real.json.
usage: cd ~/plan2graph && python ~/rev_docx/meas_bna/bna_real.py
"""
from __future__ import annotations
import json, math, os
import numpy as np

os.chdir("/home/ju/plan2graph")
R = "results_rev/"; OUT = "/home/ju/rev_docx/meas_bna/"
TOK = "data/staging/tokens_korean_gated_grouped/"
IDS = json.load(open("/home/ju/rev_docx/split_na/ids.json"))
NEST = json.load(open(R + "nested_rev.json"))["gt"]
LAYOUT_OV = 0.05
_FG = json.load(open("/home/ju/rev_docx/meas_final/final_recheck2.json"))["gt"]
PF_GT = {k: set(v["post_fail"]) for k, v in _FG.items()}
PFG_GT = {k: set(v["post_fail_geo"]) for k, v in _FG.items()}
AREAS = ["59", "74", "84", "101", "114"]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (c - h) / d, 1), round(100 * (c + h) / d, 1)]


def wilson_max_half(n, z=1.96):
    return round(100 * z * math.sqrt(0.25 / n + z * z / (4 * n * n)) / (1 + z * z / n), 1)


def budget(a):
    return [round(1 / a, 1), math.ceil(math.log(0.05) / math.log(1 - a))] if 0 < a < 1 else [None, None]


def edits(d):
    return sum(v for k, v in (d or {}).items() if isinstance(v, int) and "fail" not in k)


_prov = {}
def spa_source(pid):
    if pid not in _prov:
        fp = f"data/staging/parsed/graphs/{pid}.json"
        _prov[pid] = json.load(open(fp)).get("provenance", {}).get("spa") if os.path.exists(fp) else None
    return _prov[pid]


def aspect(pids):
    """as scripts/aspect_audit_rev.py, for the given plan identifiers"""
    from shapely.geometry import Polygon
    EXCL = {"발코니", "실외기실", "exterior", None}
    Wm, Hm, Lm = [], [], []
    for pid in pids:
        try:
            g = json.load(open(f"data/staging/parsed/graphs/{pid}.json", encoding="utf-8"))
        except Exception:
            continue
        xs, ys, tot = [], [], 0.0
        for r in (g.get("rooms") or {}).values():
            p = r.get("polygon") or []
            xs += [q[0] for q in p]; ys += [q[1] for q in p]
            if r.get("role") not in EXCL and len(p) >= 3:
                try:
                    tot += Polygon(p).area
                except Exception:
                    pass
        if not xs or tot <= 0:
            continue
        W, H = max(xs) - min(xs), max(ys) - min(ys)
        s = (84e6 / tot) ** 0.5 / 1000.0
        Wm.append(W * s); Hm.append(H * s); Lm.append(max(W, H) * s)
    Wm, Hm, Lm = map(np.array, (Wm, Hm, Lm))
    return {"n": int(len(Wm)), "W_med": float(np.median(Wm)), "H_med": float(np.median(Hm)),
            "ratio_Wmed_over_Hmed": float(np.median(Wm) / np.median(Hm)), "L_med": float(np.median(Lm)),
            "m_per_cell_at_median_L": float(np.median(Lm) / 128), "tau002_m_at_median_L": float(0.02 * np.median(Lm))}


def load(split):
    ev = {r["i"]: r for r in json.load(open(R + f"gt_grouped_{split}.json"))["per_sample"]}
    acc = {r["i"]: r for r in json.load(open(R + f"gt_acc_grouped_{split}.json"))["per_sample"] if r}
    toks = [json.loads(l) for l in open(TOK + f"{split}.jsonl", encoding="utf-8")]
    assert len(ev) == len(toks)
    for i, t in enumerate(toks):
        assert ev[i]["id"] == t["id"], (split, i)
    return {"ev": ev, "acc": acc, "toks": toks, "nested": set(NEST[split]["nested"])}


DATA = {s: load(s) for s in ("val", "test")}
AREA = {r["i"]: r for r in json.load(open(R + "area/area_gt_val.json"))["per_sample"]}


def summarize(split, sel):
    d = DATA[split]; ev, acc, toks, nested = d["ev"], d["acc"], d["toks"], d["nested"]
    sel = sorted(sel)
    D = [i for i in sel if ev[i].get("decoded")]
    assert all(acc.get(i, {}).get("decoded") for i in D)
    assert all(bool(acc[i]["drawable_tau0.02"]) == bool(ev[i]["drawable_tau0.02"]) for i in D)
    nd = len(D); pct = lambda k: round(100.0 * k / nd, 1)
    lay = lambda i: ev[i]["overlap"] is not None and ev[i]["overlap"] < LAYOUT_OV and i not in nested
    P = lambda i, ph, r: acc[i][ph][r].get("pass", True)
    e = lambda c: pct(sum(1 for i in D if c(ev[i])))
    out = {"n_partition": len(sel), "n_decodable": nd, "wilson_max_halfwidth": wilson_max_half(nd)}
    out["table5"] = {"conn0": e(lambda r: r["pieces"]["0.0"] == 1), "conn2": e(lambda r: r["pieces"]["0.02"] == 1),
                     "door_conn": e(lambda r: r.get("door_connected")), "selfint_free": e(lambda r: r["selfint_rooms"] == 0),
                     "overlap_pass": e(lambda r: r["overlap"] < 0.25),
                     "geo_clean": e(lambda r: r["selfint_rooms"] == 0 and r["overlap"] < 0.25 and r["span"] < 10),
                     "drawable2": e(lambda r: r.get("drawable_tau0.02")), "drawable0": e(lambda r: r.get("drawable_tau0.0")),
                     "drawable2_count": sum(1 for i in D if ev[i].get("drawable_tau0.02"))}
    out["nested_plans"] = sum(1 for i in D if i in nested); out["overlap_max"] = max(ev[i]["overlap"] for i in D)
    out["overlap_ge_0.05"] = sum(1 for i in D if ev[i]["overlap"] >= LAYOUT_OV)
    for ph in ("before_rev", "after_rev", "before_rev_geo", "after_rev_geo"):
        _pf = set() if ph.startswith("before") else (PFG_GT if ph.endswith("_geo") else PF_GT)[split]
        cb = sum(bool(acc[i]["drawable_tau0.02"]) and lay(i) and i not in _pf and P(i, ph, "L12_opening") and P(i, ph, "L3_egress") for i in D)
        out[ph] = {"L12": pct(sum(P(i, ph, "L12_opening") for i in D)), "L3": pct(sum(P(i, ph, "L3_egress") for i in D)),
                   "C_old": pct(sum(bool(acc[i]["drawable_tau0.02"]) and P(i, ph, "L12_opening") and P(i, ph, "L3_egress") for i in D)),
                   "C_B_count": cb, "C_B": pct(cb)}
    ed = [edits(acc[i].get("actions_rev")) for i in D]
    out["correction"] = {"plans_edited": sum(1 for x in ed if x > 0), "plans_edited_pct": pct(sum(1 for x in ed if x > 0)), "edits_total": sum(ed)}
    k = out["after_rev"]["C_B_count"]
    out["table10_B"] = {"k": k, "n": nd, "rate": pct(k), "wilson": wilson(k, nd), "ED_B95": budget(k / nd)}
    ko = sum(bool(acc[i]["drawable_tau0.02"]) and P(i, "after_rev", "L12_opening") and P(i, "after_rev", "L3_egress") for i in D)
    out["table10_old"] = {"k": ko, "n": nd, "rate": pct(ko), "wilson": wilson(ko, nd), "ED_B95": budget(ko / nd)}
    # profile v1.0 (submitted) before correction
    v10 = {}
    for rule in ("L1_daylight_window", "L2_ventilation_window", "L3_egress_reachable"):
        app = [i for i in D if rule in acc[i]["before"]["applied"]]
        v10[rule] = {"applicable": len(app), "pass_pct": round(100.0 * sum(rule not in acc[i]["before"]["viol"] for i in app) / len(app), 1)}
    out["v10_before"] = v10
    out["refuge_applicable"] = sum(1 for i in D if acc[i]["before_rev"]["L6_refuge"].get("applicable"))
    # threshold evidence on the real plans (Section 4.2.2)
    sp = np.array([ev[i]["span"] for i in D], float)
    fi = np.array([ev[i]["fill"] for i in D if ev[i].get("fill") is not None], float)
    cv = np.array([ev[i]["convex"] for i in D if ev[i].get("convex") is not None], float)
    out["thresholds"] = {"span_p99": round(float(np.percentile(sp, 99)), 2), "span_ge10_pct": round(100 * float((sp >= 10).mean()), 1),
                         "fill_p10": round(float(np.percentile(fi, 10)), 2), "convex_p10": round(float(np.percentile(cv, 10)), 2),
                         "fill_p10_raw": float(np.percentile(fi, 10)), "convex_p10_raw": float(np.percentile(cv, 10)),
                         "fill_lt060_pct": round(100 * float((fi < 0.60).mean()), 1), "convex_lt070_pct": round(100 * float((cv < 0.70).mean()), 1)}
    # sequence lengths (all plans of the partition, as appendix_vocab_rev.py)
    L = [toks[i]["n_tokens"] for i in sel]
    out["seq_len"] = {"n": len(L), "mean": round(float(np.mean(L)), 1), "median": float(np.median(L)), "min": min(L), "max": max(L)}
    # room source (Table B2 note), all plans of the partition (as data_stats_rev.py)
    s = [spa_source(toks[i]["id"]) for i in sel]
    out["rooms_detected"] = {"n": len(s), "detected": sum(1 for x in s if x is not None and x != "label"),
                             "missing": sum(1 for x in s if x is None)}
    out["rooms_detected"]["pct"] = round(100 * out["rooms_detected"]["detected"] / len(s), 1)
    if split == "val":
        ar = {}
        for A in AREAS:
            ar[A] = {"C_old": pct(sum(bool(AREA[i][f"C_area{A}"]) for i in D)),
                     "C_B": pct(sum(bool(AREA[i][f"C_area{A}"]) and lay(i) and i not in PF_GT[split] for i in D))}
        assert all(bool(AREA[i]["drawable_tau0.02"]) == bool(ev[i]["drawable_tau0.02"]) for i in D)
        out["area"] = ar
    return out


res = {"definition": {"split_na": "/home/ju/rev_docx/split_na/ids.json", "B": "overlap < 0.05 and no nested room (nested_rev.json gt)"}}
# 1. reproduce the canonical full-partition values
full_val = summarize("val", range(492)); full_test = summarize("test", range(272))
GTS = json.load(open(R + "gt_summary_rev.json")); GTT = json.load(open(R + "gt_summary_rev_test.json"))
assert full_val["n_decodable"] == 491 and full_val["table5"]["drawable2"] == GTS["drawable_tau002"] == 89.4
for ph in ("before_rev", "after_rev", "before_rev_geo", "after_rev_geo"):
    for a, b in (("L12", "L12_opening"), ("L3", "L3_egress"), ("C_old", "C")):
        assert full_val[ph][a] == GTS[ph][b], (ph, a, full_val[ph][a], GTS[ph][b])
assert full_val["correction"]["plans_edited_pct"] == GTS["correction_v11"]["plans_edited_pct"] == 16.7
assert full_val["correction"]["edits_total"] == GTS["correction_v11"]["edits_total"] == 211
assert full_test["table5"]["drawable2"] == GTT["drawable_tau002"] == 92.3 and full_test["after_rev"]["C_old"] == GTT["after_rev"]["C"] == 88.2
TV = json.load(open(R + "table_values_rev.json"))["gt_val"]["geo"]
for k in ("conn0", "conn2", "door_conn", "selfint_free", "overlap_pass", "geo_clean", "drawable2", "drawable0"):
    assert full_val["table5"][k] == TV[k], (k, full_val["table5"][k], TV[k])
assert full_val["table10_old"]["k"] == 430 and full_val["table10_old"]["wilson"] == [84.4, 90.2]
assert full_val["v10_before"]["L1_daylight_window"]["pass_pct"] == 54.8 and full_val["v10_before"]["L3_egress_reachable"]["pass_pct"] == 0.0
assert full_val["refuge_applicable"] == 51
assert full_val["area"]["59"]["C_old"] == 9.4 and full_val["area"]["114"]["C_old"] == 82.1
AV = json.load(open(R + "appendix_vocab_rev.json"))["seq_len_grouped"]
for sp_, f in (("val", full_val), ("test", full_test)):
    assert (round(f["seq_len"]["mean"]), f["seq_len"]["min"], f["seq_len"]["max"]) == (round(AV[sp_]["mean"]), AV[sp_]["min"], AV[sp_]["max"])
DS = json.load(open(R + "data_stats_rev.json"))["grouped"]
assert full_val["rooms_detected"]["pct"] == DS["val"]["rooms_detected_pct"] and full_test["rooms_detected"]["pct"] == DS["test"]["rooms_detected_pct"]
assert full_val["wilson_max_halfwidth"] == 4.4
res["reproduced_full"] = {"val": full_val, "test": full_test}
# 2. (na)
vk = set(IDS["val_keep"]); tk = set(IDS["test_keep"])
selv = [i for i, t in enumerate(DATA["val"]["toks"]) if t["id"] in vk]
selt = [i for i, t in enumerate(DATA["test"]["toks"]) if t["id"] in tk]
assert len(selv) == 342 and len(selt) == 132
res["val_na"] = summarize("val", selv); res["test_na"] = summarize("test", selt)
res["aspect"] = {"val_all": aspect([t["id"] for t in DATA["val"]["toks"]]),
                 "val_na": aspect([DATA["val"]["toks"][i]["id"] for i in selv])}
AA = json.load(open(R + "aspect_audit_rev.json"))
assert abs(res["aspect"]["val_all"]["W_med"] - AA["width_m_84"]["median"]) < 1e-9 and abs(res["aspect"]["val_all"]["L_med"] - AA["L_m_84"]["median"]) < 1e-9
json.dump(res, open("/home/ju/rev_docx/meas_final/bna_real_final.json", "w"), indent=1, ensure_ascii=False)
for k in ("val_na", "test_na"):
    v = res[k]
    print(k, "n", v["n_partition"], "dec", v["n_decodable"], "T5", v["table5"], "nested", v["nested_plans"], "ovmax", v["overlap_max"])
    print("  before", v["before_rev"], "\n  after", v["after_rev"], "\n  after_geo", v["after_rev_geo"])
    print("  corr", v["correction"], "T10B", v["table10_B"], "v10", v["v10_before"], "refuge", v["refuge_applicable"])
    print("  thr", v["thresholds"], "seq", v["seq_len"], "det", v["rooms_detected"], "area", v.get("area"))
print("aspect", res["aspect"])
print("full val B:", full_val["after_rev"]["C_B_count"], full_val["after_rev"]["C_B"], "| thresholds full", full_val["thresholds"])
