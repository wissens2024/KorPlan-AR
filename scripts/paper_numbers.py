"""Recompute every number reported in the paper from the result files in results/ and compare it with the
published value. No data, checkpoints or GPU are needed:

    python scripts/paper_numbers.py            # exit code 0 if every value matches

Each line shows the value recomputed from the raw tallies, the value printed in the paper, and the location.
"""
import json, math, os, statistics as st, sys

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
L = lambda *p: json.load(open(os.path.join(R, *p)))
rows, bad = [], 0


def check(where, name, got, paper):
    global bad
    ok = got == paper
    bad += not ok
    rows.append((ok, where, name, got, paper))


def pct(x, n=1000, d=1):   # percentages rounded half up, as in the paper
    from decimal import Decimal, ROUND_HALF_UP
    return str((Decimal(100 * x) / Decimal(n)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))
def wilson(k, n, z=1.959964):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return f"{100 * (c - h):.1f}–{100 * (c + h):.1f}"
def ztest(a, b, n=1000):
    p = (a + b) / (2 * n); return (b - a) / n / math.sqrt(p * (1 - p) * 2 / n)


M = {(m, s): L("main_3seed", f"{m}_s{s}.json")["tally"] for m in ("k", "rk") for s in (42, 43, 44)}
D = {(m, s): L("dedup", f"{m}_s{s}.json")["tally"] for m in ("k", "rk") for s in (42, 43, 44)}

# ---- Table 5 (seed 42) ----
for m, col in (("k", "K"), ("rk", "RK")):
    t = M[(m, 42)]
    for key, label, paper in (("single_strict", "connectivity, zero-gap", {"k": "68", "rk": "79"}),
                              ("single_2pct", "connectivity, 2% allowance", {"k": "75", "rk": "86"}),
                              ("selfint0", "self-intersection-free", {"k": "35", "rk": "54"}),
                              ("overlap_ok", "overlap-pass (o < 0.25)", {"k": "59", "rk": "79"}),
                              ("geo_clean", "geometric-clean", {"k": "35", "rk": "54"}),
                              ("drawable", "drawable-clean", {"k": "30", "rk": "49"})):
        check("Table 5", f"{col} {label} (%)", pct(t[key], d=0), paper[m])
k42, r42 = M[("k", 42)]["drawable"], M[("rk", 42)]["drawable"]
check("4.4.1", "drawable-clean K / RK, seed 42 (%)", f"{pct(k42)} / {pct(r42)}", "30.2 / 49.0")
check("4.4.1", "difference (pp)", f"{(r42 - k42) / 10:.1f}", "18.8")
check("4.4.1", "two-proportion z", f"{ztest(k42, r42):.2f}", "8.60")
check("4.4.1", "Wilson 95% CI, K", wilson(k42, 1000), "27.4–33.1")
check("4.4.1", "Wilson 95% CI, RK", wilson(r42, 1000), "45.9–52.1")
check("4.4.1", "per-seed improvement (pp)", ", ".join(f"{(M[('rk', s)]['drawable'] - M[('k', s)]['drawable']) / 10:.1f}" for s in (42, 43, 44)), "18.8, 21.0, 19.6")
for m, paper in (("k", "31.5 ± 1.4"), ("rk", "51.3 ± 2.0")):
    v = [M[(m, s)]["drawable"] / 10 for s in (42, 43, 44)]
    check("Abstract, 4.4.1", f"{m.upper()} mean drawable-clean, 3 seeds (%)", f"{st.mean(v):.1f} ± {st.stdev(v):.1f}", paper)
check("4.4.1", "mean improvement (pp)", f"{st.mean([(M[('rk', s)]['drawable'] - M[('k', s)]['drawable']) / 10 for s in (42, 43, 44)]):.1f}", "19.8")
sk, sr = L("main_3seed", "k_s42.json")["sensitivity_shapeok"], L("main_3seed", "rk_s42.json")["sensitivity_shapeok"]
diffs = [(sr[c] - sk[c]) / 10 for c in sk]
check("4.4.1", "sensitivity grid, RK − K range (pp)", f"{min(diffs):.1f}–{max(diffs):.1f}", "13.4–19.0")
# failure attribution: failures of the drawable-clean criterion, self-intersection share
def fails(t): return 1000 - t["drawable"], t["decoded"] - t["selfint0"]
fr, fk = [fails(M[("rk", s)]) for s in (42, 43, 44)], [fails(M[("k", s)]) for s in (42, 43, 44)]
sh = [100 * b / a for a, b in fr]
check("Abstract, 4.4.1", "self-intersection share of RK failures (%)", f"{round(100 * sum(b for _, b in fr) / sum(a for a, _ in fr))}", "86")
check("4.4.1", "per-seed range (%)", f"{round(min(sh))}–{round(max(sh))}", "83–89")
check("4.4.1", "self-intersection share of K failures (%)", f"{round(100 * sum(b for _, b in fk) / sum(a for a, _ in fk))}", "94")
G = L("main_3seed", "gt_corpus_train.json")
check("4.4.1", "training plans: n / drawable-clean (%)", f"{G['n']} / {G['pct']['drawable']:.1f}", "9393 / 86.7")
check("4.4.1", "training plans: self-intersection-free / footprint-piece failures (%)", f"{G['pct']['selfint0']:.0f} / {100 - G['pct']['fp_pieces_ok']:.1f}", "100 / 12.7")
check("4.4.1", "R drawable-clean (RPLAN criteria, %)", pct(L("main_3seed", "r_s42.json")["tally"]["drawable"]), "45.8")

# ---- relation to the training data (seed 42) ----
def nov(d):
    ps = d["per_sample"]; dr = [p for p in ps if p["drawable"]]; hit = [p for p in dr if p["sim"] >= 0.99]
    return (f"{100 * len(hit) / len(dr):.1f}", len({p["train_id"] for p in hit}), len(dr) - len(hit),
            f"{100 * d['exact_token_copies'] / len(ps):.1f}", f"{d['val_ground_truth']['ge0.99']:.1f}")
nk, nr = nov(L("main_3seed", "novelty_k_s42.json")), nov(L("main_3seed", "novelty_rk_s42.json"))
check("4.4.1", "near-copy share of drawable-clean plans K / RK (%)", f"{nk[0]} / {nr[0]}", "69.2 / 83.5")
check("4.4.1", "validation ground truth near-copy share (%)", nr[4], "77.6")
check("4.4.1", "distinct training layouts reproduced RK / K", f"{nr[1]} / {nk[1]}", "164 / 86")
check("4.4.1", "drawable-clean plans without a near copy RK / K", f"{nr[2]} / {nk[2]}", "81 / 93")
check("4.4.1", "sequences identical to a training sequence RK / K (%)", f"{nr[3]} / {nk[3]}", "10.0 / 4.3")

# ---- deduplicated training set ----
for m, paper in (("k", "15.8 ± 0.6"), ("rk", "44.3 ± 0.8")):
    v = [D[(m, s)]["drawable"] / 10 for s in (42, 43, 44)]
    check("4.4.1", f"dedup {m.upper()} drawable-clean, 3 seeds (%)", f"{st.mean(v):.1f} ± {st.stdev(v):.1f}", paper)
g = [(D[("rk", s)]["drawable"] - D[("k", s)]["drawable"]) / 10 for s in (42, 43, 44)]
check("4.4.1", "dedup RK − K range (pp)", f"{min(g):.1f}–{max(g):.1f}", "28.4–28.9")
zs = [ztest(D[("k", s)]["drawable"], D[("rk", s)]["drawable"]) for s in (42, 43, 44)]
check("4.4.1", "dedup minimum z (floor)", f"{math.floor(min(zs) * 10) / 10:.1f}", "13.8")
dk, dr_ = L("dedup", "novelty_k_s42.json"), L("dedup", "novelty_rk_s42.json")
check("4.4.1", "dedup near-copy share K / RK, validation (%)",
      f"{dk['generated_drawable']['ge0.99']:.1f} / {dr_['generated_drawable']['ge0.99']:.1f}, {dr_['val_ground_truth']['ge0.99']:.1f}", "52.1 / 69.2, 13.8")
check("4.4.1", "dedup distinct training layouts RK / K", f"{dr_['distinct_train_layouts_hit_ge099']} / {dk['distinct_train_layouts_hit_ge099']}", "256 / 62")

# ---- Table 6 and connectivity sensitivity ----
C = L("connectivity", "connectivity_calibration.json")
for key, label, paper in (("target_before_snap", "target, before snapping", "0, 5, 36, 81"),
                          ("target_serialized", "target, serialized", "87, 91, 91, 96"),
                          ("rplan", "RPLAN", "100, 100, 100, 100")):
    check("Table 6", f"{label} (%)", ", ".join(f"{v:.0f}" for v in C[key]["connected_pct"].values()), paper)
C2 = {m: L("connectivity", f"{m}_s42.json")["tally"] for m in ("k", "rk")}
check("4.4.2", "drawable-clean zero-gap -> 2% allowance, K (%)", f"{pct(C2['k']['drawable'])} -> {pct(C2['k']['drawable_2pct'])}", "30.2 -> 32.9")
check("4.4.2", "drawable-clean zero-gap -> 2% allowance, RK (%)", f"{pct(C2['rk']['drawable'])} -> {pct(C2['rk']['drawable_2pct'])}", "49.0 -> 52.0")
check("4.4.2", "RK − K under the 2% allowance (pp)", f"{(C2['rk']['drawable_2pct'] - C2['k']['drawable_2pct']) / 10:.1f}", "19.1")
check("4.4.2", "training plans under the 2% allowance (%)", f"{L('connectivity', 'gt_train.json')['drawable_2pct']:.1f}", "94.5")

# ---- Tables 7 and 8 (RK seed 42) and acceptance across seeds ----
A = {s: L("main_3seed", f"acceptance_rk_s{s}.json") for s in (42, 43, 44)}
ru = A[42]["rules"]; r_ = lambda k, w: f"{100 * ru[k][w] / ru[k]['applicable']:.0f}"
check("Table 7", "L1 / L2 before -> after (%)", f"{r_('L1_daylight_window', 'before')} -> {r_('L1_daylight_window', 'after')} / {r_('L2_ventilation_window', 'before')} -> {r_('L2_ventilation_window', 'after')}", "44 -> 79 / 44 -> 79")
check("Table 7", "L3 after / L4 / L5 / L6 (%)", f"{r_('L3_egress_reachable', 'after')} / {r_('L4_bedroom_min_area', 'after')} / {r_('L5_dwelling_min_area', 'after')} / {r_('L6_refuge_area', 'after')}", "94 / 43 / 100 / 99")
check("Table 7", "overall profile pass after correction (%)", pct(A[42]["legal_ok_after"], A[42]["n"], 0), "37")
check("Table 8", "drawable-clean gate: n, rate, CI", f"{A[42]['drawable']}, {pct(A[42]['drawable'])}, {wilson(A[42]['drawable'], 1000)}", "490, 49.0, 45.9–52.1")
check("Table 8", "combined gate: n, rate, CI, draws, B0.95", f"{A[42]['accepted']}, {pct(A[42]['accepted'])}, {wilson(A[42]['accepted'], 1000)}, {1000 / A[42]['accepted']:.1f}, {math.ceil(math.log(0.05) / math.log(1 - A[42]['accepted'] / 1000))}", "250, 25.0, 22.4–27.8, 4.0, 11")
check("4.4.3", "seeds 43 / 44: acceptance (drawable-clean) (%)", f"{pct(A[43]['accepted'])} ({pct(A[43]['drawable'])}) / {pct(A[44]['accepted'])} ({pct(A[44]['drawable'])})", "26.6 (52.4) / 22.4 (52.5)")
v = [100 * A[s]["accepted"] / A[s]["n"] for s in (42, 43, 44)]
check("Abstract, 4.4.3", "acceptance, 3 seeds (%) / expected draws", f"{st.mean(v):.1f} ± {st.stdev(v):.1f} / {100 / st.mean(v):.1f}", "24.7 ± 2.1 / 4.1")

w = max(len(r[2]) for r in rows)
for ok, where, name, got, paper in rows:
    print(f"{'OK ' if ok else 'XX '} {where:16s} {name:{w}s}  recomputed {got:28s} paper {paper}")
print(f"\n{len(rows) - bad}/{len(rows)} values match the paper")
sys.exit(1 if bad else 0)
