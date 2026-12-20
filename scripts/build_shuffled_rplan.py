"""Geometry-scrambled RPLAN for the pretraining control (Buildings revision, Reviewer 2 point 1).

Each RPLAN sequence keeps its token grammar, length, metadata, room roles, room-to-corner references and openings;
only the order of the corner list is permuted at random within the plan. Room cycles therefore point to the same
number of corners drawn from the plan's own coordinate set, but the polygons no longer form a floor plan
(rectilinearity, adjacency and room shapes are destroyed). Pretraining on this file isolates format/syntax
familiarity from architectural content.
"""
import json, os, random, shutil, sys
sys.path.insert(0, "src")
from plan2graph import wallcycle_codec as wc
src, out = "data/staging/tokens_rplan", "data/staging/tokens_rplan_cornershuf"
os.makedirs(out, exist_ok=True)
rng = random.Random(0); n = bad = 0
with open(f"{out}/train.jsonl", "w", encoding="utf-8") as fo:
    for line in open(f"{src}/train.jsonl", encoding="utf-8"):
        r = json.loads(line); t = r["tokens"]
        i0 = t.index(wc.V.SEC_CORNERS) + 1; i1 = t.index(wc.V.SEC_ROOMS)
        body = t[i0:i1]
        if len(body) % 2: bad += 1; fo.write(line); continue
        pairs = [body[k:k + 2] for k in range(0, len(body), 2)]; rng.shuffle(pairs)
        r["tokens"] = t[:i0] + [x for p in pairs for x in p] + t[i1:]; r["id"] = r["id"] + "_cshuf"
        fo.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
shutil.copy(f"{src}/vocab.json", f"{out}/vocab.json")
print({"shuffled": n, "odd_corner_section_kept": bad})
