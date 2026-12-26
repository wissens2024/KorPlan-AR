# FINAL COPY of /home/ju/rev_docx/meas_bna/bna_gen.py (mk_final_scripts.py, 2026-12-23): acceptance also requires p' valid + layout
"""Acceptance B for generated plans: every manuscript value that depends on acceptance (2026-12-22).

Source: ~/rev_docx/meas/numbers_rev_strict.json (copy of numbers_rev.py whose acceptance also requires overlap < 0.05
and no nested room; made by meas/mk_numbers_strict.py) and the canonical per-plan files in results_rev/.
Checks first that the strict aggregate equals the canonical one in everything that does not depend on acceptance and
that the canonical acceptance values are those printed in the current draft (asserted), then derives the B values.
Writes ~/rev_docx/meas_bna/bna_gen.json.
"""
from __future__ import annotations
import json, math, os
import numpy as np

os.chdir("/home/ju/plan2graph")
R = "results_rev/"; OUT = "/home/ju/rev_docx/meas_bna/"
S = json.load(open("/home/ju/rev_docx/meas_final/numbers_rev_final.json"))
N = json.load(open(R + "numbers_rev.json"))
NJ = json.load(open(R + "nested_rev.json"))["runs"]
_FR = json.load(open("/home/ju/rev_docx/meas_final/final_recheck2.json"))["runs"]
PF = {k: set(v["post_fail"]) for k, v in _FR.items()}
T975 = {4: 2.776}
SV, NV = S["variants"], N["variants"]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round(100 * (c - h) / d, 1), round(100 * (c + h) / d, 1)]


def budget(a):
    return [round(1 / a, 1), math.ceil(math.log(0.05) / math.log(1 - a))] if 0 < a < 1 else [None, None]


# 0. strict == canonical outside acceptance
for name in NV:
    for k in ("drawable_tau2", "drawable_0gap", "drawable_door", "selfint_plans", "decoded", "accept_A_original", "accept_B_revised"):
        assert SV[name].get(k) == NV[name].get(k), (name, k)
for g in N["seeds"]:
    assert S["seeds"][g]["drawable_tau2"] == N["seeds"][g]["drawable_tau2"]


def lay_set(name):
    ev = {r["i"]: r for r in json.load(open(R + f"ev_{name}.json"))["per_sample"]}
    ns = set(NJ[name]["nested"])
    return {i for i, r in ev.items() if r.get("decoded") and r.get("overlap") is not None and r["overlap"] < 0.05 and i not in ns}, ev, ns


def flags(name):
    """per-sample acceptance (canonical C and B), before and after correction"""
    lay, ev, ns = lay_set(name)
    acc = {r["i"]: r for r in json.load(open(R + f"acc_{name}.json"))["per_sample"]}
    out = {}
    for i, r in acc.items():
        if not r.get("decoded") or "after_rev" not in r:
            out[i] = dict(C=False, C_before=False, B=False, B_old=False, B_before=False, nested=i in ns, overlap=ev.get(i, {}).get("overlap"),
                          valid=bool(ev.get(i, {}).get("drawable_tau0.02"))); continue
        d = bool(r.get("drawable_tau0.02"))
        ok = lambda ph: r[ph]["L12_opening"].get("pass", True) and r[ph]["L3_egress"].get("pass", True)
        out[i] = dict(C=d and ok("after_rev"), C_before=d and ok("before_rev"), B=d and ok("after_rev") and i in lay and i not in PF.get(name, ()), B_old=d and ok("after_rev") and i in lay,
                      B_before=d and ok("before_rev") and i in lay, nested=i in ns, overlap=ev[i]["overlap"], valid=d)
    return out


res = {}
# 1. five-seed summaries
SEED_KEYS = ("accept_C_primary", "accept_C_novel", "accept_C_before_correction", "accept_C_area84", "accepted_near_copy_share", "accept_C_geo_after")
res["seeds"] = {g: {k: S["seeds"][g].get(k) for k in SEED_KEYS} for g in ("K_ep80", "K_ep100", "RK_ep180", "K_long300", "RK_long300")}
res["seeds_old"] = {g: {k: N["seeds"][g].get(k) for k in SEED_KEYS} for g in ("K_ep80", "K_ep100", "RK_ep180", "K_long300", "RK_long300")}
assert res["seeds_old"]["RK_ep180"]["accept_C_primary"]["mean"] == 40.0 and res["seeds_old"]["K_ep100"]["accept_C_primary"]["mean"] == 19.0
res["paired100"] = {k: S["paired_RK_minus_K100"][k] for k in ("accept_C_primary", "accept_C_novel", "boot2_paired_accept_C")}
res["paired80"] = {k: S["paired_RK_minus_K"][k] for k in ("accept_C_primary", "accept_C_novel")}
res["paired_long"] = {k: S["paired_long_RK_minus_K"][k] for k in ("accept_C_primary", "accept_C_novel")}
res["paired_rk_len"] = S["paired_RK300_minus_RK100"]
a = res["seeds"]["RK_ep180"]["accept_C_novel"]["per_seed"]; b = res["seeds"]["K_ep100"]["accept_C_novel"]["per_seed"]
res["novel_RK_gt_K100_seeds"] = sum(x > y for x, y in zip(a, b))
a = S["seeds"]["RK_ep180"]["drawable_tau2"]["per_seed"]
# 2. budgets from the exact five-seed mean = accepted total / 5000 (12-22 rounding audit: the stored mean is rounded
#    to 0.1, and 100 / 3.8 = 26.3 where 5000 / 189 = 26.5 for K_ep80; compute from raw values, round once at display)
for g in ("K_ep80", "K_ep100", "RK_ep180"):
    ps = res["seeds"][g]["accept_C_primary"]["per_seed"]
    assert all(abs(x * 10 - round(x * 10)) < 1e-6 for x in ps), (g, ps)   # per-seed = k / 10, exact for n = 1000
    tot = int(round(sum(x * 10 for x in ps)))
    res["seeds"][g]["accepted_total_of_5000"] = tot
    res["seeds"][g]["ED_B95_from_mean"] = budget(tot / 5000)
res["Bmax"] = res["seeds"]["RK_ep180"]["ED_B95_from_mean"][1]
res["rejected_share_RK_five_seed"] = round(100 - res["seeds"]["RK_ep180"]["accepted_total_of_5000"] / 50, 1)
# 3. seed-42 variants
VAR = {"K80": "korplan_ar_k_grp_s42_ep80", "K100": "korplan_ar_k_grp_s42_ep100", "RK": "korplan_ar_rk_grp_s42_ep180",
       "K300": "korplan_ar_k_grp_s42_long_ep300", "RK300": "korplan_ar_rk_grp_s42_long_ep380",
       "K_reg80": "korplan_ar_k_grp_reg_s42_ep80", "K_reg100": "korplan_ar_k_grp_reg_s42_ep100",
       "K_small10": "korplan_ar_k_grp_small10m_s42_ep100", "K_small22": "korplan_ar_k_grp_small21m_s42_ep100",
       "RK_shuf10": "korplan_ar_rk_grp_rshuf10_s42_ep110", "RK_r10": "korplan_ar_rk_grp_r10_s42_ep110",
       "RK_r20": "korplan_ar_rk_grp_r20_s42_ep120", "RK_r40": "korplan_ar_rk_grp_r40_s42_ep140",
       "RK_sub10": "korplan_ar_rk_grp_rsub10_s42_ep200", "RK_ptfull": "korplan_ar_rk_grp_ptfull_s42_ep100",
       "RK_ptnoemb": "korplan_ar_rk_grp_ptnoemb_s42_ep100", "RK_ptlow12": "korplan_ar_rk_grp_ptlow12_s42_ep100",
       "T0.8": "korplan_ar_rk_grp_s42_ep180_T0.8k40", "T1.2": "korplan_ar_rk_grp_s42_ep180_T1.2k40",
       "k20": "korplan_ar_rk_grp_s42_ep180_T1.0k20", "k0": "korplan_ar_rk_grp_s42_ep180_T1.0k0",
       "RK_mask": "korplan_ar_rk_grp_s42_ep180_xmask", "K80_mask": "korplan_ar_k_grp_s42_ep80_xmask"}
# draft values (valid, acceptance) of Tables 6, C1, E2 - asserted against the canonical aggregate
OLD = {"K80": (9.2, 9.1), "K100": (20.2, 19.4), "K300": (53.0, 50.4), "K_reg80": (1.8, 1.8), "K_reg100": (4.0, 3.7),
       "K_small10": (0.0, 0.0), "K_small22": (0.9, 0.9), "RK": (42.0, 40.7), "RK300": (63.4, 60.8),
       "RK_shuf10": (19.4, 19.1), "RK_r10": (32.2, 31.2), "RK_r20": (39.2, 38.1), "RK_r40": (40.3, 39.0),
       "RK_sub10": (41.7, 40.9), "RK_ptfull": (44.8, 43.2), "RK_ptnoemb": (44.2, 42.9), "RK_ptlow12": (39.8, 38.6),
       "T0.8": (61.7, 59.2), "T1.2": (25.5, 25.2), "k20": (46.1, 43.9), "k0": (39.2, 38.2),
       "RK_mask": (48.0, 47.3), "K80_mask": (14.0, 13.9)}
res["variants"] = {}
for lab, name in VAR.items():
    assert (NV[name]["drawable_tau2"], NV[name]["accept_C_primary"]) == OLD[lab], (lab, NV[name]["drawable_tau2"], NV[name]["accept_C_primary"])
    v = SV[name]; C = v["accept_C_primary"]; k = int(round(C * 10))
    res["variants"][lab] = {"name": name, "valid": v["drawable_tau2"], "C": C, "C_old": NV[name]["accept_C_primary"], "k": k,
                            "wilson": wilson(k, 1000), "ED_B95": budget(C / 100), "C_before": v["accept_C_before_correction"],
                            "C_before_old": NV[name]["accept_C_before_correction"], "C_novel": v["accept_C_novel"],
                            "C_novel_old": NV[name]["accept_C_novel"], "C_geo_after": v.get("accept_C_geo_after"),
                            "C_area84": v.get("accept_C_area84")}
assert res["variants"]["RK"]["C_before_old"] == 23.3 and res["variants"]["K80"]["C_before_old"] == 3.6
assert NV[VAR["RK"]]["accept_C_geo_after"] == 40.2
# 4. sampling budget check, RK seed 42
res["budget_RK_s42"] = SV[VAR["RK"]]["budget"]
# 5. cost per accepted plan, five RK seeds (as verify_key_numbers 15c-15f)
cs = [SV[f"korplan_ar_rk_grp_s{s}_ep180"]["cost"] for s in range(42, 47)]
assert all(c["source"].startswith("clean re-measurement") for c in cs)
accs = res["seeds"]["RK_ep180"]["accept_C_primary"]["per_seed"]
per_acc = [c["gen_seconds_per_1000"] / (10 * x) for c, x in zip(cs, accs)]
wh_acc = [c["energy_Wh_run"] / (10 * x) for c, x in zip(cs, accs)]
res["cost"] = {"gen_s_per_1000": [c["gen_seconds_per_1000"] for c in cs], "s_per_accepted": [round(x, 2) for x in per_acc],
               "s_per_accepted_range": [round(min(per_acc), 1), round(max(per_acc), 1)],
               "Wh_per_accepted_range": [round(min(wh_acc), 2), round(max(wh_acc), 2)], "Wh_per_accepted": [round(x, 3) for x in wh_acc]}
# 6. entrance reconstruction raising overlap, among B-accepted plans (postcorr_geom_rev.json, filtered)
PCG = json.load(open(R + "postcorr_geom_rev.json"))
pc = {}
for m in [f"korplan_ar_rk_grp_s{s}_ep180" for s in range(42, 47)] + [f"korplan_ar_k_grp_s{s}_ep100" for s in range(42, 47)]:
    F = flags(m)
    plans = [x for x in PCG[m]["plans"] if F[x["i"]]["B_old"]]
    pc[m] = {"accepted_B": sum(1 for f in F.values() if f["B"]), "accepted_B_old": sum(1 for f in F.values() if f["B_old"]),
             "removed_by_recheck": sorted(i for i, f in F.items() if f["B_old"] and not f["B"]), "accepted_B_with_entrance": len(plans),
             "invalid_after": sum(1 for x in plans if not x["valid_after"]),
             "invalid_after_old": sum(1 for x in PCG[m]["plans"] if not x["valid_after"]),
             "overlap_ge025_after": sum(1 for x in plans if x["overlap_after"] >= 0.25)}
res["postcorr"] = pc
# 6b. final recheck over every run: accepted under the old Eq. (9) and under the revised one
fr = {}
for m in sorted(NJ):
    F = flags(m)
    fr[m] = {"B_old": sum(1 for f in F.values() if f["B_old"]), "B": sum(1 for f in F.values() if f["B"]),
             "removed": sorted(i for i, f in F.items() if f["B_old"] and not f["B"])}
res["final_recheck"] = {"runs": fr, "max_removed_per_run": max(len(v["removed"]) for v in fr.values()),
                        "runs_with_removal": sorted(m for m, v in fr.items() if v["removed"])}
# 7. area sensitivity, RK seed 42 (area/area_*.json per_sample, filtered by the layout conditions)
lay, ev, ns = lay_set(VAR["RK"])
AR = json.load(open(R + "area/area_korplan_ar_rk_grp_s42_ep180.json"))
res["area_RK_s42"] = {A: {"old": AR["accept_C_area"][A],
                          "B": round(100 * sum(1 for r in AR["per_sample"] if r.get("decoded") and r.get(f"C_area{A}") and r["i"] in lay and r["i"] not in PF.get(VAR["RK"], ())) / 1000, 1)}
                      for A in ("59", "74", "84", "101", "114")}
assert res["area_RK_s42"]["84"]["B"] == res["variants"]["RK"]["C_area84"]
# 8. figure panels: acceptance under B
FIG = {"fig4a": ("korplan_ar_rk_grp_s43_ep180", 653), "fig4b": (VAR["RK"], 918), "fig4c": (VAR["RK"], 5), "fig4d": (VAR["RK"], 9),
       "fig5ab": (VAR["RK"], 60), "fig5cd": ("korplan_ar_rk_grp_s43_ep180", 896),
       "fig5e": (VAR["RK"], 344), "fig5f": (VAR["RK"], 87), "fig5g": (VAR["RK"], 233), "figE1": (VAR["RK"], 69)}
res["figure_panels"] = {}
cache = {}
for k, (m, i) in FIG.items():
    if m not in cache: cache[m] = flags(m)
    res["figure_panels"][k] = {"run": m, "i": i, **cache[m][i]}
for k in ("fig4a", "fig4b", "fig4c", "fig4d"):
    assert res["figure_panels"][k]["B"] and res["figure_panels"][k]["B_before"], k     # accepted, needed no correction
for k in ("fig5ab", "fig5cd"):
    assert res["figure_panels"][k]["B"] and not res["figure_panels"][k]["B_before"], k  # accepted after correction only
for k in ("fig5e", "fig5f", "fig5g"):
    assert not res["figure_panels"][k]["B"], k
assert res["figure_panels"]["figE1"]["B"]
# 9. status counts over the five RK seeds (failure types under B)
json.dump(res, open("/home/ju/rev_docx/meas_final/bna_gen_final.json", "w"), indent=1, ensure_ascii=False)
# report
for g, v in res["seeds"].items():
    print(g, {k: (x["mean"], x["sd"], x.get("ci95_t"), x["per_seed"]) if isinstance(x, dict) and "mean" in x else x for k, x in v.items()})
print("paired100", res["paired100"]); print("paired80", res["paired80"]); print("paired_long", res["paired_long"])
print("novel RK>K100 seeds", res["novel_RK_gt_K100_seeds"], "Bmax", res["Bmax"], "rejected share", res["rejected_share_RK_five_seed"])
for lab, v in res["variants"].items():
    print(f"{lab:10s} valid {v['valid']:5} C {v['C_old']:5}->{v['C']:5} k {v['k']} W {v['wilson']} EDB {v['ED_B95']} before {v['C_before_old']}->{v['C_before']} novel {v['C_novel_old']}->{v['C_novel']} geo {v['C_geo_after']} a84 {v['C_area84']}")
print("budget", res["budget_RK_s42"]); print("cost", res["cost"]); print("postcorr", res["postcorr"]); print("area", res["area_RK_s42"])
print("panels", {k: (v["B"], v["B_before"], v["valid"], v["nested"], v["overlap"]) for k, v in res["figure_panels"].items()})
