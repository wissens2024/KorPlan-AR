"""Exact edit counts of the submitted correction (gen_verify.legal_repair + egress_repair) - Buildings revision, Appendix C.

accept_saved.py stores at most 20 action messages per plan and mixes successful and failed actions, so
sum(len(actions)) (used for the earlier "3,026") is not an edit count. This script re-runs the submitted correction
exactly as accept_saved.py does (decode -> rectify -> estimate_scale(84) -> legal_repair + egress_repair + snap_windows)
and counts successful and failed actions separately, without truncation.
Usage: python scripts/submitted_edits_rev.py (--samples S | --data D) --vocab V --json-out O
"""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import legal_repair, egress_repair, snap_windows, estimate_scale, verify_plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples"); ap.add_argument("--data"); ap.add_argument("--vocab", required=True)
    ap.add_argument("--json-out", required=True)
    a = ap.parse_args()
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    n = ndec = 0; ok = bad = err = 0; plans_edited = 0; kinds = Counter(); after_ok = 0; legacy_msgs = 0
    for line in open(a.samples or a.data, encoding="utf-8"):
        r = json.loads(line)
        if "_meta" in r: continue
        n += 1
        try:
            g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
        except Exception:
            continue
        if len(g.get("rooms") or {}) < 2: continue
        ndec += 1
        for rm in g["rooms"].values():
            if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
        estimate_scale(g)
        acts = []
        try:
            acts += legal_repair(g) or []; acts += egress_repair(g) or []; snap_windows(g)
        except Exception:
            err += 1
        k_ok = sum(1 for x in acts if x.get("ok")); ok += k_ok; bad += len(acts) - k_ok
        legacy_msgs += min(20, len(acts))
        plans_edited += k_ok > 0
        for x in acts:
            if x.get("ok"): kinds["window" if "창" in str(x.get("msg")) else "door_or_other"] += 1
        estimate_scale(g); after_ok += verify_plan(g)["legal_ok"]
    out = {"source": a.samples or a.data, "n": n, "decoded": ndec, "successful_edits": ok, "failed_actions": bad,
           "errors": err, "plans_edited": plans_edited, "plans_edited_pct_of_decoded": round(100.0 * plans_edited / ndec, 1),
           "successful_by_kind": dict(kinds), "legacy_sum_len_actions_trunc20": legacy_msgs,
           "all_submitted_checks_after_pct_of_decoded": round(100.0 * after_ok / ndec, 1)}
    json.dump(out, open(a.json_out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
