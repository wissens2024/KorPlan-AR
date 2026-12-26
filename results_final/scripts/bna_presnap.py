# PATCHED COPY of scripts/calib_presnap_same_rev.py for split (na) + acceptance B; see mk_bna_scripts.py
"""Table 8 'before snapping' row on the same plans as the serialized row (12-21 full-read fix).

calib_connectivity_rev.py took the first 300 plans of tokens_korean_clean_nosnap/val.jsonl, which is the validation file
before the geometric gate (637 plans; 236 of the first 300 are validation plans of the grouped split). This script uses
the pre-snap geometry of exactly the decodable plans of the grouped validation partition (the 491 plans of the
serialized row), with the same decode, rectification and connectivity function (eval_saved.pieces_tau)."""
import json, os, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from eval_saved import pieces_tau
TAUS = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10]
PID = lambda d: d.get("plan_id") or d.get("id")


def load(d, keep=None):
    V = json.load(open(os.path.join(d, "vocab.json"), encoding="utf-8"))
    out = {}
    for line in open(os.path.join(d, "val.jsonl"), encoding="utf-8"):
        rec = json.loads(line)
        if keep is not None and PID(rec) not in keep: continue
        try:
            g = wc.canon_to_graph(wc.decode(rec["tokens"], V))
            for r in g["rooms"].values():
                if r.get("polygon"): r["polygon"] = wc.rectify_diagonals(r["polygon"])
        except Exception:
            continue
        if len(g.get("rooms") or {}) < 2: continue
        out[PID(rec)] = [pieces_tau(g, t) == 1 for t in TAUS]
    return out


ser = load("/home/ju/rev_docx/meas_bna/tok")
pre = load("data/staging/tokens_korean_clean_nosnap", keep=set(ser))
ids = [i for i in ser if i in pre]
res = {"note": __doc__.splitlines()[0], "n_serialized_decodable": len(ser), "n_presnap_decodable_same_ids": len(pre), "n_common": len(ids)}
for lab, rows in (("before_snap", [pre[i] for i in ids]), ("serialized", [ser[i] for i in ids])):
    n = len(rows)
    res[lab] = {"n": n, "connected_pct": {str(t): round(100 * sum(c[k] for c in rows) / n, 1) for k, t in enumerate(TAUS)},
                "critical_tau_counts": dict(Counter(next((str(TAUS[k]) for k, ok in enumerate(c) if ok), ">0.10") for c in rows))}
    print(lab, n, res[lab]["connected_pct"], flush=True)
json.dump(res, open("/home/ju/rev_docx/meas_bna/connectivity_presnap_val_na.json", "w"), indent=1)
