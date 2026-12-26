"""c9 (12-23): Table B2 note - plans whose room polygons were not taken from AI-Hub labels, per layout-grouped partition
(all partition plans: 1,889 / 342 / 132), read from provenance.spa of data/staging/parsed/graphs/<pid>.json (as bna_real.spa_source)."""
import json, os, collections
IDS = json.load(open("/home/ju/rev_docx/split_na/ids.json"))
print({k: len(v) for k, v in IDS.items() if isinstance(v, list)})
out = {}
PARTS = {"train": [r["id"] for r in json.load(open("results_rev/gt_grouped_train.json"))["per_sample"]],
         "val": [r["id"] for r in json.load(open("results_rev/gt_grouped_val.json"))["per_sample"] if r["id"] in set(IDS["val_keep"])],
         "test": [r["id"] for r in json.load(open("results_rev/gt_grouped_test.json"))["per_sample"] if r["id"] in set(IDS["test_keep"])]}
assert [len(PARTS[k]) for k in ("train", "val", "test")] == [1889, 342, 132], {k: len(v) for k, v in PARTS.items()}
assert set(PARTS["val"]) == set(IDS["val_keep"]) and set(PARTS["test"]) == set(IDS["test_keep"])
for part in ("train", "val", "test"):
    c = collections.Counter()
    for pid in PARTS[part]:
        fp = f"data/staging/parsed/graphs/{pid}.json"
        c[json.load(open(fp)).get("provenance", {}).get("spa") if os.path.exists(fp) else "<missing>"] += 1
    out[part] = dict(c)
json.dump(out, open("/home/ju/rev_docx/meas_final/prov_c9.json", "w"), indent=1); print(json.dumps(out))
