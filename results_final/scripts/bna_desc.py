# PATCHED COPY of scripts/descriptive_stats_rev.py for split (na) + acceptance B; see mk_bna_scripts.py
"""Descriptive statistics per dataset/partition with harmonised room categories (Buildings revision, R1-5.2/5.3/6.1).
Both datasets are serialized with the same role vocabulary (RPLAN roles mapped in scripts/_tokenize_rplan_rb.py), so
counts are harmonised by grouping roles into nine categories. Areas are reported as scale-free shares of the plan's
total room area (the drawings carry no reliable scale)."""
import json, statistics as st, sys
from collections import Counter
sys.path.insert(0, "src")
from shapely.geometry import Polygon
from plan2graph import wallcycle_codec as wc
CAT = {"거실": "living", "안방": "bedroom", "침실": "bedroom", "주방": "kitchen_dining",
       "화장실": "bathroom", "욕실": "bathroom", "전용욕실": "bathroom", "전용화장실": "bathroom", "파우더룸": "bathroom",
       "발코니": "balcony_outdoor", "실외기실": "balcony_outdoor", "대피공간": "balcony_outdoor", "테라스": "balcony_outdoor",
       "현관": "entrance", "전실": "entrance", "복도": "circulation",
       "드레스룸": "storage_utility", "펜트리": "storage_utility", "세탁실": "storage_utility", "다목적공간": "storage_utility",
       "알파룸": "storage_utility", "기타": "other", "구조물": "other", "엘리베이터홀": "other", "계단실": "other"}
CATS = ["living", "bedroom", "kitchen_dining", "bathroom", "balcony_outdoor", "entrance", "circulation", "storage_utility", "other"]
SETS = [("Korean grouped", "data/staging/tokens_korean_gated_grouped", ["val", "test"]),
        ("Korean grouped na", "/home/ju/rev_docx/meas_bna/tok", ["val", "test"])]
out = {}
for name, d, parts in SETS:
    V = json.load(open(f"{d}/vocab.json", encoding="utf-8"))
    for p in parts:
        nr, cats, beds, doors, wins, opens, share, deg = [], Counter(), Counter(), [], [], [], Counter(), []
        n = 0
        for line in open(f"{d}/{p}.jsonl", encoding="utf-8"):
            try: g = wc.canon_to_graph(wc.decode(json.loads(line)["tokens"], V))
            except Exception: continue
            R = g.get("rooms") or {}
            if len(R) < 2: continue
            n += 1; nr.append(len(R))
            c = Counter(CAT.get(r.get("role") or r.get("base"), "other") for r in R.values())
            for k in CATS: cats[k] += c.get(k, 0)
            b = c.get("bedroom", 0); beds[str(b) if b < 5 else "5+"] += 1
            doors.append(len(g.get("doors") or [])); wins.append(len(g.get("windows") or []))
            E = g.get("edges") or []
            opens.append(sum(1 for e in E if e.get("via") == "open"))
            deg.append(2 * len(E) / len(R))
            ar = Counter(); tot = 0.0
            for r in R.values():
                pp = r.get("polygon") or []
                if len(pp) >= 3:
                    try: a = Polygon(pp).area
                    except Exception: a = 0.0
                    ar[CAT.get(r.get("role") or r.get("base"), "other")] += a; tot += a
            if tot > 0:
                for k in CATS: share[k] += ar.get(k, 0) / tot
        if n == 0: continue
        out[f"{name} {p}"] = {"n": n, "rooms_mean": round(st.mean(nr), 1), "rooms_sd": round(st.pstdev(nr), 1),
                              "per_plan_by_category": {k: round(cats[k] / n, 2) for k in CATS},
                              "area_share_pct_by_category": {k: round(100 * share[k] / n, 1) for k in CATS},
                              "bedrooms_distribution_pct": {k: round(100 * v / n, 1) for k, v in sorted(beds.items())},
                              "doors_mean": round(st.mean(doors), 1), "windows_mean": round(st.mean(wins), 1),
                              "open_boundaries_mean": round(st.mean(opens), 1), "mean_degree_door_open_graph": round(st.mean(deg), 2)}
        print(name, p, json.dumps(out[f"{name} {p}"], ensure_ascii=False), flush=True)
json.dump(out, open("/home/ju/rev_docx/meas_bna/descriptive_stats_na.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
