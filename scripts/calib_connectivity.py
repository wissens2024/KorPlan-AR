"""Table 6: ground-truth connectivity under normalized wall-gap allowances, measured with the same function as the
generated-plan evaluation (eval_3seed.single_pieces) on the first 300 validation plans of each token corpus:

    python scripts/calib_connectivity.py --rplan <rplan_tokens> --target <target_tokens> \
        [--target-before-snap <target_tokens_without_snapping>] --json-out results/connectivity/connectivity_calibration.json

--target is the serialized corpus used for training and evaluation; --target-before-snap is the same plans serialized
without coordinate snapping (build_token_dataset.py without --snap).
"""
import argparse, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from plan2graph import wallcycle_codec as wc
from eval_3seed import single_pieces

TAUS = [0.0, 0.005, 0.01, 0.02]
ap = argparse.ArgumentParser()
ap.add_argument("--rplan"); ap.add_argument("--target", required=True); ap.add_argument("--target-before-snap")
ap.add_argument("--n", type=int, default=300); ap.add_argument("--json-out", required=True)
a = ap.parse_args()
sets = {"rplan": a.rplan, "target_before_snap": a.target_before_snap, "target_serialized": a.target}
out = {}
for name, d in sets.items():
    if not d:
        continue
    V = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
    T = [0] * len(TAUS); n = 0
    for line in open(os.path.join(d, "val.jsonl"), encoding="utf-8"):
        if n >= a.n: break
        try:
            g = wc.canon_to_graph(wc.decode(json.loads(line)["tokens"], V))
            for r in g["rooms"].values():
                if r.get("polygon"): r["polygon"] = wc.rectify_diagonals(r["polygon"])
        except Exception:
            continue
        if len(g.get("rooms") or {}) < 2: continue
        n += 1
        for i, t in enumerate(TAUS): T[i] += single_pieces(g, t) == 1
    out[name] = {"n": n, "connected_pct": {str(t): round(100 * c / n, 1) for t, c in zip(TAUS, T)}}
    print(name, n, out[name]["connected_pct"])
json.dump(out, open(a.json_out, "w"), indent=1)
