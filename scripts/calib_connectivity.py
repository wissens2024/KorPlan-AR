"""Table 6 (version B): ground-truth connectivity under normalized wall-gap allowances, measured with the same
function as the generated-plan evaluation (eval_3seed.single_pieces) on the first 300 validation plans.
Target: drawing-derived geometry before coordinate snapping (tokens_korean_clean_nosnap) and the serialized
representation used for training and evaluation (tokens_korean_gated)."""
import json, os, sys
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from eval_3seed import single_pieces
SETS = {"rplan": "data/staging/tokens_rplan", "target_before_snap": "data/staging/tokens_korean_clean_nosnap",
        "target_serialized": "data/staging/tokens_korean_gated"}
TAUS = [0.0, 0.005, 0.01, 0.02]
out = {}
for name, d in SETS.items():
    V = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
    T = [0] * len(TAUS); n = 0
    for line in open(os.path.join(d, "val.jsonl"), encoding="utf-8"):
        if n >= 300: break
        try:
            g = wc.canon_to_graph(wc.decode(json.loads(line)["tokens"], V))
            for r in g["rooms"].values():
                if r.get("polygon"): r["polygon"] = wc.rectify_diagonals(r["polygon"])
        except Exception:
            continue
        if len(g.get("rooms") or {}) < 2: continue
        n += 1
        for i, t in enumerate(TAUS): T[i] += single_pieces(g, t) == 1
    out[name] = {"dir": d, "n": n, "connected_pct": {str(t): round(100 * c / n, 1) for t, c in zip(TAUS, T)}}
    print(name, out[name]["n"], out[name]["connected_pct"])
json.dump(out, open("results_3seed/connectivity_calibration.json", "w"), indent=1)
