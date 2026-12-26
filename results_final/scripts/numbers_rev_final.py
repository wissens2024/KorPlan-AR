# FINAL COPY of /home/ju/rev_docx/meas/numbers_rev_strict.py (mk_final_scripts.py, 2026-12-23): acceptance also requires p' valid + layout
"""Aggregate the Buildings-revision results (results_rev/ev_*, nov_*, acc_*) into one JSON + markdown tables.

Per checkpoint/variant (one saved file of 1,000 samples each):
  geometry   : drawable-clean under the zero-gap footprint (original headline), the paper's tau = 2% definition
               (d <= tau*L), the door graph, and the legacy 2%-buffer value (= tau 4% under the paper's definition);
               self-intersection share and its main kind; connected share per tau.
  novelty    : near-copy rates among drawable plans (label, label+openings, graph), novel drawable count, exact copies,
               distinct layouts / graphs.
  rules      : per rule, applicable and passing plans before and after correction; acceptance variants
               A  original : drawable (zero gap) and every applicable rule passes after correction (as in the manuscript)
               B  revised  : drawable (tau 2%, paper definition) and every applicable rule except L5 passes after correction
               B_novel     : B and not a near copy (label+openings < 0.99 and no exact graph match)
               C  primary  : drawable (tau 2%) and the revised scale-independent checks (L12 opening presence incl.
                             balcony-mediated openings, L3 egress over door/open boundaries) pass after the targeted
                             correction (scripts/rules_rev.py); C_area84 adds L4/L6 at the assumed 84 m2; C_novel = C
                             and not a near copy
  cost       : generation seconds, peak GPU memory, seconds and energy per accepted plan. Where a clean re-measurement
               exists (results_rev/timing_rev, scripts/timing_rev.sh: same checkpoint and seed on an otherwise idle GPU,
               regenerated samples identical to the saved ones), its seconds are used and energy = mean GPU board power
               over the run (nvidia-smi, 1-s samples) x generation seconds; otherwise the saved file's seconds.
Across seeds (K = k_grp_s{S}_ep80, RK = rk_grp_s{S}_ep180): per-seed values, mean, SD, 95% t interval over seeds, the
paired RK - K difference, and a two-level bootstrap (seeds, then layout clusters within a seed; a cluster = the nearest
training plan by label+openings, so samples that copy the same training plan are resampled together).
Usage: python scripts/numbers_rev.py [--dir results_rev] [--boot 2000]
"""
from __future__ import annotations
import argparse, glob, json, math, os, re
from collections import Counter, defaultdict
import numpy as np

RULES = ["L1_daylight_window", "L2_ventilation_window", "L1_daylight_ratio", "L3_egress_reachable",
         "L4_bedroom_min_area", "L5_dwelling_min_area", "L6_refuge_area"]
BY_CONSTRUCTION = {"L5_dwelling_min_area"}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
LAYOUT_OV = 0.05
NESTED = {}
OUTD = "/home/ju/rev_docx/meas_final"
_FR = json.load(open("/home/ju/rev_docx/meas_final/final_recheck2.json"))["runs"]
PF = {k: set(v["post_fail"]) for k, v in _FR.items()}
PFG = {k: set(v["post_fail_geo"]) for k, v in _FR.items()}
POWER_W = 250.0                       # power limit; used only where no clean timing exists (flagged in the output)
TIMING_DIR = "timing_rev"


def clean_timing(d, name):
    """Clean generation time and measured GPU energy for variant `name`, or None."""
    import csv, datetime as dt
    p = f"{d}/{TIMING_DIR}/{name}.jsonl"
    pm = f"{d}/{TIMING_DIR}/{name}.meta.json"       # header line of the .jsonl (released; the samples are not)
    if os.path.exists(p):
        meta = json.loads(open(p, encoding="utf-8").readline())["_meta"]
    elif os.path.exists(pm):
        meta = json.load(open(pm, encoding="utf-8"))["_meta"]
    else:
        return None
    t0 = t1 = None
    for line in open(f"{d}/{TIMING_DIR}/timing.log", encoding="utf-8"):
        m = re.match(r"\[(\d\d-\d\d \d\d:\d\d:\d\d)\] (start|end) (\S+)", line)
        if m and m.group(3) == name:
            t = dt.datetime.strptime("2026-" + m.group(1), "%Y-%m-%d %H:%M:%S")
            if m.group(2) == "start": t0 = t
            else: t1 = t
    ws = []
    for r in csv.reader(open(f"{d}/{TIMING_DIR}/gpu0_power.csv", encoding="utf-8")):
        if not r or r[0].startswith("timestamp"):
            continue
        try:
            t = dt.datetime.strptime(r[0].strip()[:19], "%Y/%m/%d %H:%M:%S")
        except ValueError:
            continue
        if t0 and t1 and t0 <= t <= t1:
            ws.append(float(r[2].strip().split()[0]))
    if not ws:
        return None
    return {"gen_seconds": meta["gen_seconds"], "peak_mem_mb": meta.get("peak_mem_mb"), "device": meta.get("device"),
            "mean_board_power_W": round(sum(ws) / len(ws), 1), "power_samples": len(ws),
            "energy_Wh_run": sum(ws) / len(ws) * meta["gen_seconds"] / 3600}


def load(p):
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def per_variant(d, name):
    ev = load(f"{d}/ev_{name}.json")
    if ev is None:
        return None
    nov = load(f"{d}/nov_{name}.json"); acc = load(f"{d}/acc_{name}.json")
    t = ev["tally"]; n = t["n"]; pct = lambda x: round(100.0 * x / n, 1)
    out = {"name": name, "n": n, "gen": ev.get("gen_meta", {}),
           "drawable_0gap": pct(t["drawable"]), "drawable_tau2": pct(t["drawable_tau0.02"]),
           "drawable_door": pct(t["drawable_door"]), "drawable_door_and_tau2": pct(t["drawable_door_and_tau0.02"]),
           "drawable_legacy2pct_eq_tau4": pct(t["drawable_legacy2pct"]),
           "selfint_plans": pct(t["decoded"] - t["selfint0"]), "decoded": pct(t["decoded"]),
           "door_connected": pct(t["door_connected"]),
           "connected": {k.split("tau")[1]: pct(v) for k, v in t.items() if k.startswith("connected_tau")},
           "drawable_by_tau": {k.split("tau")[1]: pct(v) for k, v in t.items() if k.startswith("drawable_tau")},
           "selfint_plan_main_kind": ev.get("selfint_plan_main_kind"), "selfint_room_kinds": ev.get("selfint_room_kinds")}
    ps = {r["i"]: r for r in ev["per_sample"]}
    NS = set(NESTED[name]["nested"]) if name in NESTED else None
    lay = lambda i: NS is not None and (ps.get(i, {}).get("overlap") is not None) and ps[i]["overlap"] < LAYOUT_OV and i not in NS
    # share of drawable (tau 2%) failures, undecoded included, that contain a self-intersecting room
    fails = [r for r in ev["per_sample"] if not r.get("drawable_tau0.02")]
    si = sum(1 for r in fails if r.get("decoded") and (r.get("selfint_rooms") or 0) > 0)
    out["selfint_share_of_drawable_failures"] = round(100.0 * si / len(fails), 1) if fails else None
    out["drawable_failures"] = len(fails)
    # drawable (tau 2%) over a grid of the overlap and elongation thresholds, rebuilt from the per-sample fields
    th = ev.get("thresholds", {}); fill_t = th.get("fp_fill", 0.6); conv_t = th.get("fp_convex", 0.7)
    def _base(r, ovt, aspt):
        return (r.get("decoded") and r["selfint_rooms"] == 0 and r["minverts_ok"] and not r["diag"]
                and r.get("fill") is not None and r["fill"] >= fill_t and r["convex"] >= conv_t
                and r["overlap"] < ovt and r["span"] < aspt and r["pieces"].get("0.02") == 1)
    grid = {}
    for ovt in (0.10, 0.25, 0.50):
        for aspt in (6, 8, 10, 12):
            grid[f"ov{ovt}_el{aspt}"] = pct(sum(1 for r in ev["per_sample"] if _base(r, ovt, aspt)))
    dflt = grid.get(f"ov0.25_el{int(th.get('aspect_max', 10))}")
    # per-sample fill/convex/overlap/span are stored rounded, so a plan at a threshold can flip; exact for the Korean runs
    out["grid_default_minus_reported"] = round(dflt - out["drawable_tau2"], 1)
    assert abs(dflt - out["drawable_tau2"]) <= 0.2, (name, dflt, out["drawable_tau2"])
    out["drawable_tau2_grid"] = grid
    nrec = {r["i"]: r for r in (nov or {}).get("per_sample", [])}
    if nov:
        out["novelty"] = {k: nov.get(k) for k in nov if k.startswith(("generated_", "diversity_", "validation_"))}
    if acc:
        ar = acc["per_sample"]
        app_b, app_a, pass_b, pass_a = Counter(), Counter(), Counter(), Counter()
        A = B = Bn = 0; nwin = Counter(); nohab = 0
        C = C84 = Cn = 0; rb_app, rb_ok, ra_app, ra_ok = Counter(), Counter(), Counter(), Counter(); actr = Counter(); nact = 0
        Cg = Cgb = Cb = 0; ngeo = 0; lnk = lbad = 0                  # geometric-link sensitivity (accept_saved *_rev_geo)
        for r in ar:
            if not r.get("decoded") or "before" not in r:
                continue
            for k, s in (("before", (app_b, pass_b)), ("after", (app_a, pass_a))):
                for rule in r[k]["applied"]:
                    s[0][rule] += 1
                    if rule not in r[k]["viol"]:
                        s[1][rule] += 1
            okA = bool(r.get("drawable")) and r["after"]["ok"]
            okB = bool(r.get("drawable_tau0.02")) and not (set(r["after"]["viol"]) - BY_CONSTRUCTION)
            A += okA; B += okB
            nv = nrec.get(r["i"])
            novel = nv is not None and nv["sim_label_open"] < 0.99 and not nv["graph_exact"]
            Bn += okB and novel
            nwin[r.get("n_windows_added", 0)] += 1; nohab += (r.get("hab_rooms_no_exterior_wall", 0) > 0)
            ps.setdefault(r["i"], {})["accB"] = okB
            if "after_rev" in r:
                for k, (app, ok) in (("before_rev", (rb_app, rb_ok)), ("after_rev", (ra_app, ra_ok))):
                    for rule, v in r[k].items():
                        if isinstance(v, dict) and v.get("applicable"):
                            app[rule] += 1; ok[rule] += bool(v.get("pass"))
                a2 = r["after_rev"]
                si = a2["L12_opening"].get("pass", True) and a2["L3_egress"].get("pass", True)
                okC = bool(r.get("drawable_tau0.02")) and si and lay(r["i"]) and r["i"] not in PF.get(name, ())
                okC84 = okC and all(a2[x].get("pass", True) for x in ("L4_bedroom", "L6_refuge") if a2[x].get("applicable"))
                C += okC; C84 += okC84; Cn += okC and novel
                b2 = r["before_rev"]
                Cb += bool(r.get("drawable_tau0.02")) and lay(r["i"]) and b2["L12_opening"].get("pass", True) and b2["L3_egress"].get("pass", True)
                if "after_rev_geo" in r:
                    ngeo += 1
                    ag, bg = r["after_rev_geo"], r["before_rev_geo"]
                    Cg += bool(r.get("drawable_tau0.02")) and lay(r["i"]) and r["i"] not in PFG.get(name, ()) and ag["L12_opening"].get("pass", True) and ag["L3_egress"].get("pass", True)
                    Cgb += bool(r.get("drawable_tau0.02")) and lay(r["i"]) and bg["L12_opening"].get("pass", True) and bg["L3_egress"].get("pass", True)
                    lnk += (r.get("links") or {}).get("n", 0); lbad += (r.get("links") or {}).get("not_geometric", 0)
                ps[r["i"]]["accC"] = okC
                for k, v in (r.get("actions_rev") or {}).items(): actr[k] += v
                nact += sum((r.get("actions_rev") or {}).values()) > 0
        ndec = sum(1 for r in ar if r.get("decoded") and "before" in r)
        rate = lambda c, a: round(100.0 * c / a, 1) if a else None
        out["rules"] = {rule: {"applicable_before": app_b[rule], "pass_before": rate(pass_b[rule], app_b[rule]),
                               "applicable_after": app_a[rule], "pass_after": rate(pass_a[rule], app_a[rule])}
                        for rule in RULES}
        out["rules_decoded_n"] = ndec
        out["accept_A_original"] = pct(A); out["accept_B_revised"] = pct(B); out["accept_B_novel"] = pct(Bn)
        out["plans_with_habitable_room_without_exterior_wall"] = pct(nohab)
        if ra_app:
            out["rules_rev"] = {rule: {"applicable_before": rb_app[rule], "pass_before": rate(rb_ok[rule], rb_app[rule]),
                                       "applicable_after": ra_app[rule], "pass_after": rate(ra_ok[rule], ra_app[rule])}
                                for rule in sorted(set(rb_app) | set(ra_app))}
            out["accept_C_primary"] = pct(C); out["accept_C_area84"] = pct(C84); out["accept_C_novel"] = pct(Cn)
            out["accept_C_before_correction"] = pct(Cb)
            if ngeo:
                out["accept_C_geo_links"] = {"before": pct(Cgb), "after": pct(Cg)}; out["accept_C_geo_after"] = pct(Cg)
                out["links_not_geometric_pct"] = round(100.0 * lbad / lnk, 1) if lnk else None
            out["targeted_actions"] = dict(actr); out["plans_edited_by_targeted_correction"] = pct(nact)
        g = out["gen"]
        AC = C if ra_app else B
        ct = clean_timing(d, name)
        if ct and AC:
            out["cost"] = {"source": "clean re-measurement (timing_rev)", "gen_seconds_per_1000": round(ct["gen_seconds"] * 1000 / n),
                           "acceptance": "C" if ra_app else "B", "seconds_per_candidate": round(ct["gen_seconds"] / n, 2),
                           "seconds_per_accepted": round(ct["gen_seconds"] / AC, 1),
                           "mean_board_power_W": ct["mean_board_power_W"], "power_samples": ct["power_samples"],
                           "energy_Wh_run": round(ct["energy_Wh_run"], 2), "energy_Wh_per_accepted_measured": round(ct["energy_Wh_run"] / AC, 3),
                           "peak_mem_mb": ct["peak_mem_mb"], "device": ct["device"], "sampler": g.get("sampler", "uncached")}
        elif g.get("gen_seconds") and AC:
            out["cost"] = {"source": "saved file (GPU possibly shared)", "gen_seconds_per_1000": round(g["gen_seconds"] * 1000 / n),
                           "acceptance": "C" if ra_app else "B",
                           "seconds_per_accepted": round(g["gen_seconds"] / AC, 1),
                           "energy_Wh_per_accepted_at_power_limit": round(POWER_W * g["gen_seconds"] / AC / 3600, 2),
                           "peak_mem_mb": g.get("peak_mem_mb"), "sampler": g.get("sampler", "uncached")}
    # layout clusters for the bootstrap
    clus = []
    for i in range(n):
        nv = nrec.get(i)
        clus.append(nv["train_nn_label_open"] if nv else f"_solo{i}")
    out["_flags"] = {"drawable_tau2": [bool(ps.get(i, {}).get("drawable_tau0.02")) for i in range(n)],
                     "drawable_0gap": [bool(ps.get(i, {}).get("drawable")) for i in range(n)],
                     "accept_B": [bool(ps.get(i, {}).get("accB")) for i in range(n)],
                     "accept_C": [bool(ps.get(i, {}).get("accC")) for i in range(n)], "cluster": clus}
    # sampling budget: empirical P(at least one accepted in a batch of b) vs the geometric assumption
    fl = out["_flags"]["accept_C"] if any(out["_flags"]["accept_C"]) else out["_flags"]["accept_B"]
    p = sum(fl) / n if n else 0
    if p > 0:
        b95 = math.ceil(math.log(0.05) / math.log(1 - p)) if p < 1 else 1
        emp = {}
        for b in sorted({x for x in (1, 2, 4, 8, b95) if x <= n}):
            wins = [any(fl[s:s + b]) for s in range(0, n - b + 1, b)]
            emp[b] = {"empirical": round(sum(wins) / len(wins), 3), "geometric": round(1 - (1 - p) ** b, 3), "windows": len(wins)}
        gaps, last = [], -1
        for i, f in enumerate(fl):
            if f: gaps.append(i - last); last = i
        out["budget"] = {"acceptance": "C" if any(out["_flags"]["accept_C"]) else "B", "p_accept": round(p, 4), "B95_geometric": b95, "batch_check": emp,
                         "draws_until_accept_mean": round(float(np.mean(gaps)), 2), "geometric_mean": round(1 / p, 2),
                         "draws_until_accept_p95": int(np.percentile(gaps, 95))}
    return out


def boot_two_level(items, key, rng, nb):
    """items: list of variant dicts (one per seed). Resample seeds, then clusters within each seed."""
    vals = []
    prep = []
    for it in items:
        f = np.array(it["_flags"][key], float); c = it["_flags"]["cluster"]
        groups = defaultdict(list)
        for j, cc in enumerate(c): groups[cc].append(j)
        sums = np.array([f[g].sum() for g in groups.values()]); sizes = np.array([len(g) for g in groups.values()])
        prep.append((sums, sizes))
    for _ in range(nb):
        tot = []
        for s in rng.integers(0, len(prep), len(prep)):
            sums, sizes = prep[s]; k = rng.integers(0, len(sums), len(sums))
            tot.append(sums[k].sum() / sizes[k].sum())
        vals.append(100 * np.mean(tot))
    return [round(float(np.percentile(vals, 2.5)), 1), round(float(np.percentile(vals, 97.5)), 1)]


def boot_two_level_paired(items_a, items_b, key, rng, nb):
    """Paired two-level bootstrap of mean(a) - mean(b): resample seed indices once per replicate (the same seeds for
    both models), then layout clusters within each seed and model independently. Returns the 95% percentile interval
    of the difference in percentage points and the share of replicates with a positive difference."""
    def prep(items):
        out = []
        for it in items:
            f = np.array(it["_flags"][key], float); c = it["_flags"]["cluster"]
            groups = defaultdict(list)
            for j, cc in enumerate(c): groups[cc].append(j)
            out.append((np.array([f[g].sum() for g in groups.values()]), np.array([len(g) for g in groups.values()])))
        return out
    pa, pb = prep(items_a), prep(items_b); k = len(pa); vals = []
    for _ in range(nb):
        da = []; db = []
        for s in rng.integers(0, k, k):
            for P, acc in ((pa, da), (pb, db)):
                sums, sizes = P[s]; j = rng.integers(0, len(sums), len(sums))
                acc.append(sums[j].sum() / sizes[j].sum())
        vals.append(100 * (np.mean(da) - np.mean(db)))
    vals = np.array(vals)
    return {"ci95": [round(float(np.percentile(vals, 2.5)), 1), round(float(np.percentile(vals, 97.5)), 1)],
            "share_positive": round(float((vals > 0).mean()), 4), "k": k}


def seed_summary(vals):
    v = np.array(vals, float); k = len(v)
    if k == 0: return None
    m = float(v.mean()); sd = float(v.std(ddof=1)) if k > 1 else 0.0
    h = T975.get(k - 1, 1.96) * sd / math.sqrt(k) if k > 1 else None
    return {"per_seed": [round(x, 1) for x in v], "mean": round(m, 1), "sd": round(sd, 1),
            "ci95_t": [round(m - h, 1), round(m + h, 1)] if h is not None else None, "k": k}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results_rev"); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(); d = a.dir
    NESTED.update(json.load(open(f"{d}/nested_rev.json"))["runs"])
    names = sorted(os.path.basename(p)[3:-5] for p in glob.glob(f"{d}/ev_*.json"))
    V = {nm: per_variant(d, nm) for nm in names}
    V = {k: v for k, v in V.items() if v}
    rng = np.random.default_rng(0)
    seeds = {}
    for label, pat in (("K_ep80", r"^korplan_ar_k_grp_s(\d+)_ep80$"), ("K_ep100", r"^korplan_ar_k_grp_s(\d+)_ep100$"),
                       ("RK_ep180", r"^korplan_ar_rk_grp_s(\d+)_ep180$"),
                       # longer training, both at 300 target-domain epochs (RK: R epoch 80 + 300); CONTROLS_INTERPRETATION.md section 6
                       ("K_long300", r"^korplan_ar_k_grp_s(\d+)_long_ep300$"), ("RK_long300", r"^korplan_ar_rk_grp_s(\d+)_long_ep380$")):
        its = sorted(((int(re.match(pat, k).group(1)), v) for k, v in V.items() if re.match(pat, k)), key=lambda x: x[0])
        if not its: continue
        s = {"seeds": [x[0] for x in its]}
        for key in ("drawable_tau2", "drawable_0gap", "drawable_door", "drawable_legacy2pct_eq_tau4", "selfint_plans",
                    "accept_A_original", "accept_B_revised", "accept_B_novel", "accept_C_primary", "accept_C_area84", "accept_C_novel",
                    "accept_C_before_correction", "accept_C_geo_after", "links_not_geometric_pct",
                    "selfint_share_of_drawable_failures"):
            s[key] = seed_summary([x[1][key] for x in its if key in x[1]])
        for key in ("drawable_tau2", "drawable_0gap", "accept_B", "accept_C"):
            need = {"accept_B": "accept_B_revised", "accept_C": "accept_C_primary"}.get(key)
            sub = [x[1] for x in its if need is None or need in x[1]]      # only seeds whose acceptance file exists
            if sub: s[f"boot2_{key}"] = boot_two_level(sub, key, rng, a.boot)
        # share of accepted plans (C) that are near copies, per seed: 100 * (1 - C_novel / C)
        ncs = [100.0 * (1.0 - x[1]["accept_C_novel"] / x[1]["accept_C_primary"]) for x in its
               if x[1].get("accept_C_primary") and "accept_C_novel" in x[1]]
        if ncs: s["accepted_near_copy_share"] = seed_summary(ncs)
        seeds[label] = s
    paired = {}
    if "K_ep80" in seeds and "RK_ep180" in seeds:
        common = sorted(set(seeds["K_ep80"]["seeds"]) & set(seeds["RK_ep180"]["seeds"]))
        for key in ("drawable_tau2", "drawable_0gap", "drawable_door", "accept_B_revised", "accept_B_novel", "accept_C_primary", "accept_C_novel"):
            diffs = [V[f"korplan_ar_rk_grp_s{s}_ep180"][key] - V[f"korplan_ar_k_grp_s{s}_ep80"][key] for s in common
                     if key in V[f"korplan_ar_rk_grp_s{s}_ep180"] and key in V[f"korplan_ar_k_grp_s{s}_ep80"]]
            paired[key] = seed_summary(diffs)
        rk_its = [V[f"korplan_ar_rk_grp_s{s}_ep180"] for s in common]
        k_its = [V[f"korplan_ar_k_grp_s{s}_ep80"] for s in common]
        for key in ("drawable_tau2", "drawable_0gap", "accept_C"):
            keep = [j for j in range(len(common)) if key != "accept_C" or
                    ("accept_C_primary" in rk_its[j] and "accept_C_primary" in k_its[j])]
            if keep: paired[f"boot2_paired_{key}"] = boot_two_level_paired([rk_its[j] for j in keep], [k_its[j] for j in keep], key, rng, a.boot)
        paired["common_seeds"] = common
    # paired RK - K after 300 target-domain epochs each (section 6 rule: mean >= delta and t interval above 0 -> higher)
    paired_long = {}
    if "K_long300" in seeds and "RK_long300" in seeds:
        common = sorted(set(seeds["K_long300"]["seeds"]) & set(seeds["RK_long300"]["seeds"]))
        kl = lambda sd: V[f"korplan_ar_k_grp_s{sd}_long_ep300"]; rl = lambda sd: V[f"korplan_ar_rk_grp_s{sd}_long_ep380"]
        for key in ("drawable_tau2", "accept_C_primary", "accept_C_novel"):
            paired_long[key] = seed_summary([rl(sd)[key] - kl(sd)[key] for sd in common if key in rl(sd) and key in kl(sd)])
        tc = lambda v: ((v.get("novelty") or {}).get("generated_drawable_tau0.02") or {}).get("exact_token_copy")
        for lab, f in (("K", kl), ("RK", rl)):
            xs = [tc(f(sd)) for sd in common if tc(f(sd)) is not None]
            if xs: paired_long[f"token_copy_{lab}"] = seed_summary(xs)
        paired_long["common_seeds"] = common
    # paired RK - K at equal target-domain epochs: K epoch 100 vs RK after 100 fine-tuning epochs (cumulative 180);
    # the main comparison of the revision (K epoch 80 = the original checkpoint, kept as paired_RK_minus_K)
    paired100 = {}
    if "K_ep100" in seeds and "RK_ep180" in seeds:
        common = sorted(set(seeds["K_ep100"]["seeds"]) & set(seeds["RK_ep180"]["seeds"]))
        k1 = lambda sd: V[f"korplan_ar_k_grp_s{sd}_ep100"]; r1 = lambda sd: V[f"korplan_ar_rk_grp_s{sd}_ep180"]
        for key in ("drawable_tau2", "drawable_0gap", "drawable_door", "accept_C_primary", "accept_C_novel"):
            paired100[key] = seed_summary([r1(sd)[key] - k1(sd)[key] for sd in common if key in r1(sd) and key in k1(sd)])
        rk_its, k_its = [r1(sd) for sd in common], [k1(sd) for sd in common]
        for key in ("drawable_tau2", "accept_C"):
            keep = [j for j in range(len(common)) if key != "accept_C" or
                    ("accept_C_primary" in rk_its[j] and "accept_C_primary" in k_its[j])]
            if keep: paired100[f"boot2_paired_{key}"] = boot_two_level_paired([rk_its[j] for j in keep], [k_its[j] for j in keep], key, rng, a.boot)
        paired100["common_seeds"] = common
    # RK after 300 vs after 100 fine-tuning epochs, same run per seed (continued from the epoch-100 checkpoint, constant lr)
    paired_rk_len = {}
    if "RK_ep180" in seeds and "RK_long300" in seeds:
        common = sorted(set(seeds["RK_ep180"]["seeds"]) & set(seeds["RK_long300"]["seeds"]))
        r1 = lambda sd: V[f"korplan_ar_rk_grp_s{sd}_ep180"]; r3 = lambda sd: V[f"korplan_ar_rk_grp_s{sd}_long_ep380"]
        for key in ("drawable_tau2", "accept_C_primary", "accept_C_novel"):
            paired_rk_len[key] = seed_summary([r3(sd)[key] - r1(sd)[key] for sd in common if key in r3(sd) and key in r1(sd)])
        nc = lambda v: 100.0 * (1.0 - v["accept_C_novel"] / v["accept_C_primary"])
        paired_rk_len["accepted_near_copy_share"] = seed_summary([nc(r3(sd)) - nc(r1(sd)) for sd in common])
        paired_rk_len["common_seeds"] = common
    out = {"variants": {k: {kk: vv for kk, vv in v.items() if kk != "_flags"} for k, v in V.items()},
           "seeds": seeds, "paired_RK_minus_K": paired, "paired_long_RK_minus_K": paired_long,
           "paired_RK_minus_K100": paired100,
           "paired_RK300_minus_RK100": paired_rk_len}
    json.dump(out, open(f"{OUTD}/numbers_rev_final.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # markdown
    L = ["| variant | drawable τ2% | 0-gap | door | door∧τ2% | legacy(=τ4%) | self-int | accept A | accept B | C before corr. | accept C | C geo-links | links non-geom % | C area84 | C novel | novel drawable | gen s/1000 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in V.items():
        nv = (v.get("novelty") or {}).get("generated_drawable_tau0.02_novel_count", "")
        L.append(f"| {k} | {v['drawable_tau2']} | {v['drawable_0gap']} | {v['drawable_door']} | {v['drawable_door_and_tau2']} | "
                 f"{v['drawable_legacy2pct_eq_tau4']} | {v['selfint_plans']} | {v.get('accept_A_original', '')} | "
                 f"{v.get('accept_B_revised', '')} | {v.get('accept_C_before_correction', '')} | {v.get('accept_C_primary', '')} | {v.get('accept_C_geo_after', '')} | {v.get('links_not_geometric_pct', '')} | {v.get('accept_C_area84', '')} | {v.get('accept_C_novel', '')} | {nv} | {(v.get('cost') or {}).get('gen_seconds_per_1000', '')} |")
    L.append("")
    for lab, s in seeds.items():
        L.append(f"**{lab}** seeds {s['seeds']}")
        for key, val in s.items():
            if key != "seeds" and val: L.append(f"- {key}: {json.dumps(val)}")
    if paired:
        L.append("**paired RK - K (per seed)**")
        for key, val in paired.items(): L.append(f"- {key}: {json.dumps(val)}")
    if paired100:
        L.append("**paired RK - K at epoch 100 (equal target-domain epochs; per seed)**")
        for key, val in paired100.items(): L.append(f"- {key}: {json.dumps(val)}")
    if paired_rk_len:
        L.append("**RK after 300 minus after 100 fine-tuning epochs (same run per seed)**")
        for key, val in paired_rk_len.items(): L.append(f"- {key}: {json.dumps(val)}")
    open(f"{OUTD}/numbers_rev_final.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
