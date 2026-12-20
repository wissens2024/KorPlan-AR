"""Table 6 for the revision: ground-truth connectivity under the paper's definition (rooms connected when d <= tau*L,
scripts/eval_saved.pieces_tau), on an extended tau grid, for the first 300 validation plans (as in the manuscript) and for
all validation plans. Sets: RPLAN, target before coordinate snapping, target serialized (original gated split) and the
layout-grouped split. Also records, per plan, the smallest grid tau at which the plan becomes connected."""
import json, os, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from eval_saved import pieces_tau
SETS = {"rplan": "data/staging/tokens_rplan", "target_before_snap": "data/staging/tokens_korean_clean_nosnap",
        "target_serialized": "data/staging/tokens_korean_gated", "target_grouped": "data/staging/tokens_korean_gated_grouped"}
TAUS = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
out = {}
for name, d in SETS.items():
    V = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
    rows = []
    for line in open(os.path.join(d, "val.jsonl"), encoding="utf-8"):
        try:
            g = wc.canon_to_graph(wc.decode(json.loads(line)["tokens"], V))
            for r in g["rooms"].values():
                if r.get("polygon"): r["polygon"] = wc.rectify_diagonals(r["polygon"])
        except Exception:
            continue
        if len(g.get("rooms") or {}) < 2: continue
        c = [pieces_tau(g, t) == 1 for t in TAUS]
        rows.append(c)
    res = {"dir": d}
    for lab, sub in (("first300", rows[:300]), ("all", rows)):
        n = len(sub)
        crit = Counter(next((str(TAUS[i]) for i, ok in enumerate(c) if ok), ">0.10") for c in sub)
        res[lab] = {"n": n, "connected_pct": {str(t): round(100 * sum(c[i] for c in sub) / n, 1) for i, t in enumerate(TAUS)},
                    "critical_tau_counts": dict(crit)}
    out[name] = res
    print(name, res["first300"]["n"], res["first300"]["connected_pct"], "| all", res["all"]["n"], res["all"]["connected_pct"], flush=True)
json.dump(out, open("results_rev/connectivity_calibration_rev.json", "w"), indent=1)
