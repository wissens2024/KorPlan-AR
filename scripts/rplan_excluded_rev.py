"""List the RPLAN records that are not in the serialized RPLAN corpus (Section 3 / data statement).

Universe  = every RPLAN record in the annotation scan (80,788), with its scan status and reason.
Used      = plan identifiers in the serialized corpus (80,729 = 72,555 / 4,104 / 4,070).
Excluded  = universe - used (59). For each record: the partition it would fall into (same deterministic
            hash as build_token_dataset._bucket), the scan status, and the reason:
              quarantine  -> the scan reason (a room disconnected from the rest of the plan)
              success     -> skipped by the converter version used for the corpus (June 2026)

usage: python scripts/rplan_excluded_rev.py --status data/staging/rplan/_cache_scan_status.json \
           --used data/staging/tokens_rplan --out data/splits/rplan_excluded.csv
"""
import argparse, csv, json, os, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_token_dataset import _bucket  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--status", required=True, help="RPLAN annotation scan status (JSON: v.by_id[id] = [status, reason])")
    ap.add_argument("--used", required=True, help="directory of the serialized RPLAN corpus ({train,val,test}.jsonl)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    by_id = json.load(open(a.status, encoding="utf-8"))["v"]["by_id"]
    used, used_split = set(), Counter()
    for sp in ("train", "val", "test"):
        for line in open(os.path.join(a.used, f"{sp}.jsonl"), encoding="utf-8"):
            gid = json.loads(line)["id"]
            assert _bucket(gid) == sp, (gid, sp)          # corpus partitions follow the hash
            used.add(gid); used_split[sp] += 1
    assert used <= set(by_id), "corpus has identifiers outside the scan"

    all_split = Counter(_bucket(g) for g in by_id)
    rows = []
    for gid in sorted(set(by_id) - used, key=lambda g: int(g.split("_")[1])):
        status, reason = by_id[gid]
        rows.append({"plan_id": gid, "split": _bucket(gid), "scan_status": status,
                     "reason": reason if status == "quarantine" else "skipped_by_converter_2026_06"})
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["plan_id", "split", "scan_status", "reason"])
        w.writeheader(); w.writerows(rows)

    print(f"scan {len(by_id)} ({dict(all_split)}) -> corpus {len(used)} ({dict(used_split)}) -> excluded {len(rows)}")
    print("  by status:", dict(Counter(r["scan_status"] for r in rows)))
    print("  by reason:", dict(Counter(r["reason"] for r in rows)))
    print("  by split :", dict(Counter(r["split"] for r in rows)))


if __name__ == "__main__":
    main()
