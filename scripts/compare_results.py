"""Compare a reproduced results folder (written by scripts/reproduce.sh) with the released results/.

    python scripts/compare_results.py --repro results_repro [--tol 0]

For each released value the reproduced value is printed with the difference in percentage points. With the released
checkpoints and the same software stack, evaluation reproduces the counts exactly (--tol 0). After retraining, or on
a different GPU / library version, sampling differs, so compare with a tolerance (e.g. --tol 3) and check that the
conclusions hold: RK above K in every seed, and the size of the gaps.
Files that are missing in the reproduced folder are reported and skipped.
"""
import argparse, json, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
ap = argparse.ArgumentParser()
ap.add_argument("--repro", required=True); ap.add_argument("--released", default=os.path.join(ROOT, "results"))
ap.add_argument("--tol", type=float, default=0.0, help="allowed difference in percentage points")
a = ap.parse_args()

rows, bad, missing = [], 0, []
def load(path):
    try: return json.load(open(path, encoding="utf-8"))
    except FileNotFoundError: missing.append(os.path.relpath(path)); return None

def cmp(group, label, rel, rep):
    global bad
    d = rep - rel; ok = abs(d) <= a.tol + 1e-9; bad += not ok
    rows.append((ok, group, label, rel, rep, d))

TALLY = [("drawable", "drawable-clean"), ("geo_clean", "geometric-clean"), ("selfint0", "self-intersection-free"),
         ("overlap_ok", "overlap-pass"), ("single_strict", "connectivity zero-gap"), ("single_2pct", "connectivity 2%")]
def tallies(group, rel_path, rep_path):
    R, P = load(rel_path), load(rep_path)
    if not (R and P): return
    for k, lab in TALLY:
        if k in R["tally"] and k in P["tally"]:
            cmp(group, lab, 100 * R["tally"][k] / R["n"], 100 * P["tally"][k] / P["n"])

rel = lambda *p: os.path.join(a.released, *p); rep = lambda f: os.path.join(a.repro, f)
tallies("R (Section 4.4.1)", rel("main_3seed", "r_s42.json"), rep("r_s42.json"))
for s in (42, 43, 44):
    for m in ("k", "rk"):
        tallies(f"{m.upper()} seed {s} (Table 5)", rel("main_3seed", f"{m}_s{s}.json"), rep(f"{m}_s{s}.json"))
        tallies(f"dedup {m.upper()} seed {s}", rel("dedup", f"{m}_s{s}.json"), rep(f"dedup_{m}_s{s}.json"))
    R, P = load(rel("main_3seed", f"acceptance_rk_s{s}.json")), load(rep(f"acceptance_rk_s{s}.json"))
    if R and P:
        cmp(f"RK seed {s} (Tables 7-8)", "combined acceptance", 100 * R["accepted"] / R["n"], 100 * P["accepted"] / P["n"])
        cmp(f"RK seed {s} (Tables 7-8)", "profile pass after correction", 100 * R["legal_ok_after"] / R["n"], 100 * P["legal_ok_after"] / P["n"])
for m in ("k", "rk"):
    R, P = load(rel("main_3seed", f"novelty_{m}_s42.json")), load(rep(f"novelty_{m}_s42.json"))
    if R and P and P["generated_drawable"].get("n"):
        cmp(f"{m.upper()} relation to training data", "near-copy share (IoU >= 0.99)",
            R["generated_drawable"]["ge0.99"], P["generated_drawable"]["ge0.99"])
R, P = load(rel("main_3seed", "gt_corpus_train.json")), load(rep("gt_corpus_train.json"))
if R and P:
    cmp("training plans (reference)", "drawable-clean", R["pct"]["drawable"], P["pct"]["drawable"])

if not rows:
    sys.exit("no comparable files found in " + a.repro)
w = max(len(r[1]) for r in rows); v = max(len(r[2]) for r in rows)
for ok, g, lab, x, y, d in rows:
    print(f"{'OK ' if ok else 'XX '} {g:{w}s}  {lab:{v}s}  released {x:6.1f}  reproduced {y:6.1f}  diff {d:+5.1f} pp")
print(f"\n{len(rows) - bad}/{len(rows)} values within {a.tol:g} pp" + (f"; not found: {len(missing)} files" if missing else ""))
sys.exit(1 if bad else 0)
