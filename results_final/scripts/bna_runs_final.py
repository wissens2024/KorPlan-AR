# FINAL COPY of /home/ju/rev_docx/meas_bna/bna_runs.py (mk_final_scripts.py, 2026-12-23): acceptance also requires p' valid + layout
# PATCHED COPY of scripts/runs_test_rev.py for split (na) + acceptance B; see mk_bna_scripts.py
"""Independence check of successive candidates (Section 4.2.3): Wald-Wolfowitz runs test and lag-1 autocorrelation of
the accepted/rejected sequence, in sample order, for the five seeds of RK (epoch 180) and of K at epoch 100.
Acceptance per candidate is computed exactly as in numbers_rev.py (accept_C_primary): geometrically valid at tau = 2%
before correction, and L12 and L3 passing after correction. Writes results_rev/runs_test_rev.json."""
import json, math

RUNS = [f"korplan_ar_rk_grp_s{s}_ep180" for s in range(42, 47)] + [f"korplan_ar_k_grp_s{s}_ep100" for s in range(42, 47)]


NJ = json.load(open("results_rev/nested_rev.json"))["runs"]
PF = {k: set(v["post_fail"]) for k, v in json.load(open("/home/ju/rev_docx/meas_final/final_recheck2.json"))["runs"].items()}


def accepted(r, EV, NS, PFS=frozenset()):
    if not r.get("decoded") or "after_rev" not in r:
        return False
    e = EV.get(r["i"], {})
    if e.get("overlap") is None or e["overlap"] >= 0.05 or r["i"] in NS:
        return False
    if r["i"] in PFS:
        return False
    a2 = r["after_rev"]
    return bool(r.get("drawable_tau0.02")) and a2["L12_opening"].get("pass", True) and a2["L3_egress"].get("pass", True)


def runs_test(x):
    n1 = sum(x); n0 = len(x) - n1
    runs = 1 + sum(1 for a, b in zip(x, x[1:]) if a != b)
    mu = 2 * n1 * n0 / (n1 + n0) + 1
    var = 2 * n1 * n0 * (2 * n1 * n0 - n1 - n0) / ((n1 + n0) ** 2 * (n1 + n0 - 1))
    z = (runs - mu) / math.sqrt(var)
    p = math.erfc(abs(z) / math.sqrt(2))
    return runs, round(mu, 1), round(z, 2), round(p, 3)


def lag1(x):
    m = sum(x) / len(x)
    num = sum((a - m) * (b - m) for a, b in zip(x, x[1:])); den = sum((a - m) ** 2 for a in x)
    return round(num / den, 3)


out = {}
for name in RUNS:
    ps = sorted(json.load(open(f"results_rev/acc_{name}.json", encoding="utf-8"))["per_sample"], key=lambda r: r["i"])
    EV = {e["i"]: e for e in json.load(open(f"results_rev/ev_{name}.json"))["per_sample"]}
    NS = set(NJ[name]["nested"])
    x = [int(accepted(r, EV, NS, PF.get(name, set()))) for r in ps]
    runs, mu, z, p = runs_test(x)
    out[name] = {"n": len(x), "accepted": sum(x), "acceptance_pct": round(100 * sum(x) / len(x), 1),
                 "runs": runs, "expected_runs": mu, "z": z, "p_two_sided": p, "lag1_r": lag1(x)}
    print(name, out[name], flush=True)
zs = [v["z"] for v in out.values()]
out["summary"] = {"max_abs_z": max(abs(z) for z in zs), "runs_below_p05": sum(v["p_two_sided"] < 0.05 for k, v in out.items() if k != "summary"),
                  "max_abs_lag1": max(abs(v["lag1_r"]) for k, v in out.items() if k != "summary")}
print(out["summary"])
json.dump(out, open("/home/ju/rev_docx/meas_final/runs_test_final.json", "w"), indent=1)
