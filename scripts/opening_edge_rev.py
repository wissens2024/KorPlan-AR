"""Openings whose corner pair is not a room edge (found 2026-12-19, R2-6 / Table 4 correction).

The decoding mask only range-checks opening tokens (the referenced corners and rooms exist); it does not check that the two
corners of a door or window form an edge of a room polygon. After decoding, the codec attaches each opening to the room
edge given by its corner pair (`on_wall`); `on_wall is None` means the pair is not an edge of any room ("off-edge").
Such windows are credited to no room by the rule verifier.

This is the measurement cited in the manuscript change list (4.5.3b) and the response (R2-6): seed 42, grouped split —
RK doors 9.4% / windows 13.3%, K ep80 29.1% / 37.6%, real validation plans 0% / 0%.
(`opening_validity_rev.py` measures a different, distance-based criterion and is not cited.)

Usage (from the repo root):
  python scripts/opening_edge_rev.py [FILE.jsonl ...] [--out results_rev/opening_edge_rev.json]
Each line of a file is a JSON record with the token sequence in "tokens".
"""
import argparse, json, os, sys
sys.path.insert(0, "src")
from plan2graph import wallcycle_codec as wc

DEFAULT = ["results_rev/samples/korplan_ar_rk_grp_s42_ep180.jsonl",
           "results_rev/samples/korplan_ar_k_grp_s42_ep80.jsonl",
           "data/staging/tokens_korean_gated_grouped/val.jsonl"]


def stats(path, vocab, key="tokens"):
    n = undecodable = nd = nw = bd = bw = plans_any = 0
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        try:
            g = wc.canon_to_graph(wc.decode(r[key], vocab))
        except Exception:
            undecodable += 1
            continue
        n += 1; bad = False
        for d in g["doors"]:
            nd += 1; off = d["on_wall"] is None; bd += off; bad |= off
        for w in g["windows"]:
            nw += 1; off = w["on_wall"] is None; bw += off; bad |= off
        plans_any += bad
    pct = lambda a, b: round(100.0 * a / b, 1) if b else None
    return {"plans_decoded": n, "undecodable": undecodable,
            "doors": nd, "doors_off_edge": bd, "doors_off_edge_pct": pct(bd, nd),
            "windows": nw, "windows_off_edge": bw, "windows_off_edge_pct": pct(bw, nw),
            "plans_with_any_off_edge": plans_any, "plans_with_any_off_edge_pct": pct(plans_any, n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=DEFAULT)
    ap.add_argument("--vocab", default="data/staging/tokens_korean_gated_grouped/vocab.json")
    ap.add_argument("--out", default="results_rev/opening_edge_rev.json")
    a = ap.parse_args()
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    res = {"definition": "opening off-edge = codec on_wall is None (corner pair is not an edge of any room polygon)",
           "vocab": a.vocab}
    for f in a.files:
        res[f] = stats(f, vocab)
        s = res[f]
        print(f"{os.path.basename(f)}: plans {s['plans_decoded']} doors {s['doors']} off-edge {s['doors_off_edge']} "
              f"({s['doors_off_edge_pct']}%) windows {s['windows']} off-edge {s['windows_off_edge']} "
              f"({s['windows_off_edge_pct']}%) plans with any {s['plans_with_any_off_edge']}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
