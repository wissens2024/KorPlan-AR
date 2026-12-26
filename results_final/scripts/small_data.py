# Small values for c9 (2026-12-23): Table 9 denominators, L12 not-applicable counts, seeds 43-46 paired long, per-seed B0.95.
import json, glob, math, os
os.chdir(os.path.expanduser("~/plan2graph"))
R = "results_rev/"
KEEP = set(json.load(open("/home/ju/rev_docx/meas_bna/keep_line_idx.json"))["val"])
out = {}
def t9(path, keep=None):
    rs = json.load(open(path))["per_sample"]
    if keep is not None: rs = [r for r in rs if r["i"] in keep]
    dec = [r for r in rs if r.get("decoded")]
    o = {"records": len(rs), "decoded": len(dec)}
    for ph in ("before_rev", "after_rev"):
        for rule, key in (("L12", "L12_opening"), ("L3", "L3_egress")):
            app = [r for r in dec if (r.get(ph) or {}).get(key, {}).get("applicable")]
            ps = sum(1 for r in app if r[ph][key]["pass"])
            o[f"{rule}_{ph}"] = {"applicable": len(app), "pass": ps, "pct": round(100 * ps / len(app), 1) if app else None}
    return o
out["table9"] = {"RK_s42": t9(R + "acc_korplan_ar_rk_grp_s42_ep180.json"),
                 "K80_s42": t9(R + "acc_korplan_ar_k_grp_s42_ep80.json"),
                 "real_val341": t9(R + "gt_acc_grouped_val.json", KEEP)}
# L12 not applicable among decoded, all generated acc files
na = {}
for f in sorted(glob.glob(R + "acc_korplan_ar_*.json")):
    rs = json.load(open(f))["per_sample"]
    dec = [r for r in rs if r.get("decoded")]
    n_na = sum(1 for r in dec if not (r.get("before_rev") or {}).get("L12_opening", {}).get("applicable"))
    n_na3 = sum(1 for r in dec if not (r.get("before_rev") or {}).get("L3_egress", {}).get("applicable"))
    na[os.path.basename(f)[4:-5]] = (len(rs), len(dec), n_na, n_na3)
out["L12_not_applicable"] = {"max": max(v[2] for v in na.values()), "max_L3_na": max(v[3] for v in na.values()),
                             "runs": len(na), "by_run_nonzero": {k: v for k, v in na.items() if v[2] or v[3]}}
# seeds 43-46 paired long (raw per-seed values are counts/10, exact at one decimal)
NR = json.load(open("/home/ju/rev_docx/meas_final/numbers_rev_final.json"))
S = NR["seeds"]
def tci(x):
    n = len(x); m = sum(x) / n; sd = math.sqrt(sum((v - m) ** 2 for v in x) / (n - 1))
    tq = {3: 3.182446305284263, 4: 2.7764451051977987}[n - 1]
    return {"per_seed": x, "mean": m, "sd": sd, "ci95_t": [m - tq * sd / math.sqrt(n), m + tq * sd / math.sqrt(n)]}
pl = {}
for key in ("drawable_tau2", "accept_C_primary", "accept_C_novel"):
    rk = S["RK_long300"][key]["per_seed"]; k = S["K_long300"][key]["per_seed"]
    d = [round(a - b, 1) for a, b in zip(rk, k)]
    pl[key] = {"five": tci(d), "s43_46": tci(d[1:])}
out["paired_long_raw"] = pl
# per-seed B0.95 under final acceptance
def b95(p): return math.ceil(math.log(0.05) / math.log(1 - p)) if 0 < p < 1 else None
bs = {}
for lab in ("RK_ep180", "K_ep100", "K_ep80"):
    ps = S[lab]["accept_C_primary"]["per_seed"]
    bs[lab] = {"rates": ps, "B95": [b95(p / 100) for p in ps], "ED": [round(100 / p, 1) if p else None for p in ps]}
out["per_seed_B95"] = bs
json.dump(out, open("/home/ju/rev_docx/meas_final/small_data_c9.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(out["table9"], indent=0)[:3000])
print("L12 NA:", json.dumps(out["L12_not_applicable"])[:1500])
for k, v in pl.items():
    print(k, "five", [round(x, 3) for x in [v["five"]["mean"], v["five"]["sd"]] + v["five"]["ci95_t"]],
          "s43_46", [round(x, 3) for x in [v["s43_46"]["mean"], v["s43_46"]["sd"]] + v["s43_46"]["ci95_t"]], v["five"]["per_seed"])
print(json.dumps(bs))
