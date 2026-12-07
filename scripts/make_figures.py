"""Figures 2 and 3 of the paper, with a fixed selection rule (no hand-picking).

Generation repeats the seed-42 evaluation of the RK model exactly (same seed, prefix, batch size and decoding as
eval_3seed.py / eval_acceptance.py), so the plans come from the 1000-plan sample reported in Table 5 and Tables 7-8.
  Figure 2: the first six drawable-clean plans in generation order, as generated (before correction).
  Figure 3: the first drawable-clean plan in generation order that fails the daylighting check (L1) before
            localized correction and passes every check of the prototype profile after correction.
The selected plans are written to results/figures/ so the figures can be re-rendered without the checkpoint:

    python scripts/make_figures.py --ckpt <RK checkpoint> --vocab data/vocab/tokens_korean_gated.json   # select + render
    python scripts/make_figures.py --render-only                                                       # render from results/figures
"""
import argparse, copy, io, json, os, sys
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from PIL import Image, ImageDraw
from plan2graph import wallcycle_codec as wc, cadrender as CR
import fig_v2_render as FR

OUT = os.path.join(ROOT, "results", "figures")
N_FIG2 = 6


def select(args):
    import torch
    from plan2graph.generators.wall_cycle import WallCycleLM, make_constraint_mask
    from plan2graph.gen_verify import verify_plan, legal_repair, egress_repair, snap_windows, estimate_scale
    import diag_placement as DP
    from survey_outline import footprint_metrics
    from render_geomclean import _min_unique_verts, _has_diagonal
    torch.manual_seed(42); torch.cuda.manual_seed_all(42)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vocab = json.load(open(args.vocab, encoding="utf-8"))
    ck = torch.load(args.ckpt, map_location=dev); a = ck["args"]
    model = WallCycleLM(vocab["size"], d_model=a["d_model"], n_layer=a["n_layer"], n_head=a.get("n_head", 8),
                        max_len=a["max_len"], dim_ff=ck["model"]["blocks.0.mlp.w1.weight"].shape[0]).to(dev)
    model.load_state_dict(ck["model"]); model.eval()
    mask_fn = make_constraint_mask(vocab, orthogonal=True)
    pre = [wc.V.BOS, vocab["meta"] + 0, vocab["meta"] + len(wc.COUNTRIES) + 0,
           vocab["meta"] + len(wc.COUNTRIES) + len(wc.HOUSING) + 0, vocab["scope"] + 0, vocab["units"] + 1]
    fig2, fig3, idx = [], None, 0
    while (len(fig2) < N_FIG2 or fig3 is None) and idx < 1000:
        out = model.generate(torch.tensor([pre] * 4, device=dev), max_new=650, eos=wc.V.EOS,
                             temperature=1.0, top_k=40, mask_fn=mask_fn)
        for row in out.tolist():
            idx += 1
            row = row[:row.index(wc.V.EOS) + 1] if wc.V.EOS in row else row
            try:
                g = wc.canon_to_graph(wc.decode(row, vocab))
            except Exception:
                continue
            if len(g.get("rooms") or {}) < 2:
                continue
            for r in g["rooms"].values():
                if r.get("polygon"): r["polygon"] = wc.rectify_diagonals(r["polygon"])
            m, fp = DP.metrics(g), footprint_metrics(g)
            drawable = (m and m["selfint_rooms"] == 0 and m["overlap_frac"] < 0.25 and m["span_ratio"] < 10
                        and _min_unique_verts(g) >= 4 and not _has_diagonal(g) and fp and fp["pieces"] == 1
                        and fp["fill"] >= 0.60 and fp["convex"] >= 0.70)
            if not drawable:
                continue
            if len(fig2) < N_FIG2:
                fig2.append({"sample": idx, "graph": copy.deepcopy(g)})
            if fig3 is None:
                before = copy.deepcopy(g); estimate_scale(g); vb = verify_plan(g)
                try:
                    legal_repair(g); egress_repair(g); snap_windows(g)
                except Exception:
                    pass
                estimate_scale(g); va = verify_plan(g)
                if any(x["rule"].startswith("L1") for x in vb["legal_violations"]) and va["legal_ok"]:
                    fig3 = {"sample": idx, "before": before, "after": g}
    os.makedirs(OUT, exist_ok=True)
    json.dump({"rule": "first six drawable-clean plans in generation order, RK seed-42 evaluation run", "plans": fig2},
              open(os.path.join(OUT, "fig2_plans.json"), "w"), ensure_ascii=False)
    json.dump(dict(fig3, rule="first drawable-clean plan failing L1 before and passing all checks after correction"),
              open(os.path.join(OUT, "fig3_correction.json"), "w"), ensure_ascii=False)
    print("Figure 2 samples:", [p["sample"] for p in fig2], "| Figure 3 sample:", fig3["sample"])


def png(g, labels=False):
    geom = CR.autocorrect(CR.from_geomgraph(g))
    return Image.open(io.BytesIO(FR.render_plan_png(geom, dpi=300, doors=True, windows=True, labels=labels))).convert("RGB")


def grid(imgs, cols, cell_h, gap=60, pad=40):
    ims = [im.resize((int(im.width * cell_h / im.height), cell_h), Image.LANCZOS) for im in imgs]
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    W = max(sum(im.width for im in r) + gap * (len(r) - 1) for r in rows) + 2 * pad
    H = len(rows) * cell_h + gap * (len(rows) - 1) + 2 * pad
    canvas = Image.new("RGB", (W, H), "white"); y = pad
    for r in rows:
        x = pad + (W - 2 * pad - (sum(im.width for im in r) + gap * (len(r) - 1))) // 2
        for im in r:
            canvas.paste(im, (x, y)); x += im.width + gap
        y += cell_h + gap
    return canvas


def stack(top, bottom, gap=30):
    bottom = bottom.resize((min(bottom.width, top.width), int(bottom.height * min(bottom.width, top.width) / bottom.width)), Image.LANCZOS)
    c = Image.new("RGB", (top.width, top.height + gap + bottom.height), "white")
    c.paste(top, (0, 0)); c.paste(bottom, ((top.width - bottom.width) // 2, top.height + gap)); return c


def render():
    f2 = json.load(open(os.path.join(OUT, "fig2_plans.json"), encoding="utf-8"))["plans"]
    FR.GROUP_EN.setdefault("other", "Other")   # light grey: rooms labelled 'other' in the source data
    fig2 = stack(grid([png(p["graph"]) for p in f2], cols=3, cell_h=900), FR.legend_png(FR.LEGEND_ORDER + ["other"]))
    fig2.save(os.path.join(OUT, "Figure2.png"))
    f3 = json.load(open(os.path.join(OUT, "fig3_correction.json"), encoding="utf-8"))
    a, b = png(f3["before"], labels=True), png(f3["after"], labels=True)
    g3 = grid([a, b], cols=2, cell_h=1000, pad=40)
    head = Image.new("RGB", (g3.width, 90), "white"); d = ImageDraw.Draw(head); F = FR._font(44)
    for k, t in enumerate(("(a) Before correction", "(b) After correction")):
        w = d.textbbox((0, 0), t, font=F)[2]
        d.text((g3.width * (2 * k + 1) // 4 - w // 2, 25), t, font=F, fill="black")
    fig3 = Image.new("RGB", (g3.width, g3.height + 90), "white"); fig3.paste(head, (0, 0)); fig3.paste(g3, (0, 90))
    fig3.save(os.path.join(OUT, "Figure3.png"))
    print("rendered", os.path.join(OUT, "Figure2.png"), os.path.join(OUT, "Figure3.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt"); ap.add_argument("--vocab", default=os.path.join(ROOT, "data/vocab/tokens_korean_gated.json"))
    ap.add_argument("--render-only", action="store_true")
    a = ap.parse_args()
    if not a.render_only:
        select(a)
    render()
