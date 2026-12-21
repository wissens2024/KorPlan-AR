"""Corpus statistics for the Buildings revision (2026-12-21) -> results_rev/data_stats_rev.json.
  * plans whose room polygons were detected from the images rather than taken from AI-Hub labels
    (parsed graph provenance.spa != 'label'), per layout-grouped partition, and doors / windows per plan for the
    plans with annotated rooms (Table B2 note);
  * serialized plans that contain neither a door nor a window (all 10,430 serialized plans and per grouped partition).
Token ids: <DOOR> = 6, <WINDOW> = 7 (Appendix A, Table A1)."""
import json, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repository root
G = "data/staging/tokens_korean_gated_grouped/"
ALL = "data/staging/tokens_korean_gated/"
PG = "data/staging/parsed/graphs/"
DOOR, WIN = 6, 7


def rows(path):
    with open(path) as f:
        for line in f:
            if line.strip(): yield json.loads(line)


_prov = {}
def spa_source(pid):
    sheet = pid
    if sheet not in _prov:
        fp = PG + sheet + ".json"
        _prov[sheet] = json.load(open(fp)).get("provenance", {}).get("spa") if os.path.exists(fp) else None
    return _prov[sheet]


out = {"source": "scripts/data_stats_rev.py", "token_ids": {"door": DOOR, "window": WIN}, "grouped": {}, "all_serialized": {}}
for part in ("train", "val", "test"):
    n = det = miss = no_open = 0; ann_d = ann_w = ann_n = 0
    for r in rows(G + part + ".jsonl"):
        n += 1; t = r["tokens"]; nd, nw = t.count(DOOR), t.count(WIN)
        if nd == 0 and nw == 0: no_open += 1
        s = spa_source(r["id"])
        if s is None: miss += 1
        elif s != "label": det += 1
        else: ann_n += 1; ann_d += nd; ann_w += nw
    out["grouped"][part] = {"n": n, "rooms_detected": det, "rooms_detected_pct": round(100 * det / n, 1), "provenance_missing": miss,
                            "annotated_room_plans": ann_n, "annotated_doors_per_plan": round(ann_d / ann_n, 1),
                            "annotated_windows_per_plan": round(ann_w / ann_n, 1), "no_door_no_window": no_open}
files = [f for f in sorted(os.listdir(ALL)) if f.endswith(".jsonl")]
n = no_open = 0
for f in files:
    for r in rows(ALL + f):
        n += 1; t = r["tokens"]
        if t.count(DOOR) == 0 and t.count(WIN) == 0: no_open += 1
out["all_serialized"] = {"files": files, "n": n, "no_door_no_window": no_open, "no_door_no_window_pct": round(100 * no_open / n, 1)}
json.dump(out, open("results_rev/data_stats_rev.json", "w"), indent=1)
print(json.dumps(out, indent=1))
