"""Share of axis-parallel room edges in the original vs corner-shuffled RPLAN training sequences (corner-shuffle control).
Also confirms that rooms keep their corner references (room/opening sections identical). Output: results_rev/shuffle_axis_check_rev.json"""
import json, sys
sys.path.insert(0, "src")
from plan2graph import wallcycle_codec as wc
V = json.load(open("data/staging/tokens_rplan/vocab.json"))
C0, R0, RO0, RE = V["coord"], V["cref"], V["role"], wc.V.ROOM_END
def stats(path):
    ax = tot = n = 0; secs = []
    for line in open(path, encoding="utf-8"):
        t = json.loads(line)["tokens"]; n += 1
        i0 = t.index(wc.V.SEC_CORNERS) + 1; i1 = t.index(wc.V.SEC_ROOMS)
        body = t[i0:i1]; pts = [(body[k] - C0, body[k + 1] - C0) for k in range(0, len(body), 2)]
        j = i1 + 1; cyc = []
        tail = t[i1:]; secs.append(hash(tuple(tail)))
        while j < len(t) and t[j] != wc.V.SEC_OPEN:
            x = t[j]
            if x == RE:
                for a, b in zip(cyc, cyc[1:] + cyc[:1]):
                    if a < len(pts) and b < len(pts):
                        tot += 1; ax += (pts[a][0] == pts[b][0] or pts[a][1] == pts[b][1])
                cyc = []
            elif R0 <= x < RO0: cyc.append(x - R0)
            j += 1
    return n, tot, ax, secs
n1, t1, a1, s1 = stats("data/staging/tokens_rplan/train.jsonl")
n2, t2, a2, s2 = stats("data/staging/tokens_rplan_cornershuf/train.jsonl")
out = {"n_original": n1, "n_shuffled": n2, "axis_parallel_pct_original": round(100 * a1 / t1, 2),
       "axis_parallel_pct_shuffled": round(100 * a2 / t2, 2), "room_and_opening_sections_identical": sum(x == y for x, y in zip(s1, s2)),
       "edges_original": t1, "edges_shuffled": t2}
json.dump(out, open("results_rev/shuffle_axis_check_rev.json", "w"), indent=1); print(out)
