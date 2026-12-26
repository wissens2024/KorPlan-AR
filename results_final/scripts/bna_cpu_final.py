# FINAL COPY of /home/ju/rev_docx/meas_bna/bna_cpu.py (mk_final_scripts.py, 2026-12-23): acceptance also requires p' valid + layout
# PATCHED COPY of scripts/cpu_time_rev.py for split (na) + acceptance B; see mk_bna_scripts.py
"""Single-core time of the verification stage per candidate (Buildings revision, Section 4.4.3).

Times, per generated sequence, the operational path of Figure 1 after generation:
  construct : decode the token sequence into the typed vector graph and rectify diagonal edges
  geometric : drawable-clean check at tau = 2% (self-intersection, distinct vertices, diagonals, footprint fill and
              convexity, overlap, elongation, connectivity at tau = 2%) - the operational verifier, without the extra
              tau values and door-graph columns that eval_saved.py computes for reporting
  rules     : for drawable plans only, revised verification, targeted correction and re-verification (L12, L3)
Run pinned to one core:  OMP_NUM_THREADS=1 taskset -c 7 python scripts/cpu_time_rev.py --samples S --vocab V --json-out O
"""
from __future__ import annotations
import argparse, copy, json, os, statistics, sys, time
sys.path.insert(0, "src"); sys.path.insert(0, "scripts")
from plan2graph import wallcycle_codec as wc
from plan2graph.gen_verify import estimate_scale
import diag_placement as DP
from survey_outline import footprint_metrics
from render_geomclean import _min_unique_verts, _has_diagonal
from eval_saved import pieces_tau
import rules_rev
from nested_rev import nested


def drawable(g, asp=10.0, fill=0.60, conv=0.70):
    m = DP.metrics(g); fp = footprint_metrics(g)
    base = (m["selfint_rooms"] == 0 and _min_unique_verts(g) >= 4 and not _has_diagonal(g) and bool(fp)
            and fp["fill"] >= fill and fp["convex"] >= conv and m["overlap_frac"] < 0.25 and m["span_ratio"] < asp)
    return bool(base and pieces_tau(g, 0.02) == 1 and m["overlap_frac"] < 0.05 and not nested(g))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True); ap.add_argument("--vocab", required=True)
    ap.add_argument("--json-out", required=True); ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()
    vocab = json.load(open(a.vocab, encoding="utf-8"))
    seqs = [json.loads(l) for l in open(a.samples, encoding="utf-8")]
    seqs = [r for r in seqs if "_meta" not in r]
    T = {"construct": [], "geometric": [], "rules": [], "total": []}; ndraw = 0; nacc = 0; nrecheck = 0
    for _ in range(a.repeat):
        for r in seqs:
            t0 = time.perf_counter()
            try:
                g = wc.canon_to_graph(wc.decode(r["tokens"], vocab))
                ok = len(g.get("rooms") or {}) >= 2
            except Exception:
                ok = False
            if ok:
                for rm in g["rooms"].values():
                    if rm.get("polygon"): rm["polygon"] = wc.rectify_diagonals(rm["polygon"])
            t1 = time.perf_counter()
            d = drawable(g) if ok else False
            t2 = time.perf_counter()
            if d:
                estimate_scale(g); g2 = copy.deepcopy(g); rules_rev.verify_rev(g2)
                try: rules_rev.correct_rev(g2)
                except Exception: pass
                v = rules_rev.verify_rev(g2)
                okr = bool(v["L12_opening"].get("pass", True) and v["L3_egress"].get("pass", True))
                if okr and [rm.get("polygon") for rm in g2["rooms"].values()] != [rm.get("polygon") for rm in g["rooms"].values()]:
                    okr = drawable(g2)          # corrected geometry: validity and layout check again (revised Eq. 9)
                    nrecheck += 1
                nacc += okr
                ndraw += 1
            t3 = time.perf_counter()
            T["construct"].append(t1 - t0); T["geometric"].append(t2 - t1); T["total"].append(t3 - t0)
            if d: T["rules"].append(t3 - t2)
    ms = lambda xs: {"mean_ms": round(1000 * statistics.mean(xs), 1), "median_ms": round(1000 * statistics.median(xs), 1),
                     "p95_ms": round(1000 * sorted(xs)[int(0.95 * (len(xs) - 1))], 1), "n": len(xs)} if xs else None
    out = {"samples": a.samples, "repeat": a.repeat, "affinity": sorted(os.sched_getaffinity(0)),
           "omp_threads": os.environ.get("OMP_NUM_THREADS"), "per_candidate": {k: ms(v) for k, v in T.items() if k != "rules"},
           "rules_per_drawable_plan": ms(T["rules"]), "drawable_per_pass": ndraw // a.repeat, "accepted_per_pass": nacc // a.repeat, "rechecked_per_pass": nrecheck // a.repeat}
    json.dump(out, open(a.json_out, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
