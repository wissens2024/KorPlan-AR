"""Data-free checks of the released code (CPU, no dataset, no checkpoint). Run from the repository root:

    python tests/test_smoke.py        (or: python -m pytest tests)
"""
import json, os, subprocess, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "src")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

import torch
from plan2graph import wallcycle_codec as wc
from plan2graph.generators.wall_cycle import WallCycleLM, make_constraint_mask
import diag_placement as DP
from survey_outline import footprint_metrics
from eval_3seed import single_pieces

VOCAB = json.load(open("data/vocab/tokens_korean_gated.json", encoding="utf-8"))

# A synthetic three-room plan (not taken from any dataset): living room, bedroom and bathroom sharing walls.
PLAN = {"bbox_px": [0, 0, 1000, 800], "meta": {"country": "KR", "plan_scope": "unit", "units": 1},
        "rooms": {"1": {"role": "거실", "polygon": [[0, 0], [600, 0], [600, 800], [0, 800]]},
                  "2": {"role": "침실", "polygon": [[600, 0], [1000, 0], [1000, 400], [600, 400]]},
                  "3": {"role": "욕실", "polygon": [[600, 400], [1000, 400], [1000, 800], [600, 800]]}}}


def test_codec_roundtrip():
    canon = wc.canonicalize(PLAN, grid=128)
    tokens = wc.encode(canon, VOCAB)
    assert all(0 <= t < VOCAB["size"] for t in tokens)
    back = wc.decode(tokens, VOCAB)
    assert len(back.rooms) == 3 and sorted(r["role_id"] for r in back.rooms) == sorted(r["role_id"] for r in canon.rooms)
    assert wc.encode(back, VOCAB) == tokens          # the serialization is stable
    g = wc.canon_to_graph(back)
    assert len(g["rooms"]) == 3


def test_geometric_checks():
    g = wc.canon_to_graph(wc.decode(wc.encode(wc.canonicalize(PLAN, grid=128), VOCAB), VOCAB))
    m = DP.metrics(g)
    fp = footprint_metrics(g)
    assert m["selfint_rooms"] == 0 and m["overlap_frac"] < 0.25
    assert fp["pieces"] == 1 and single_pieces(g, 0.0) == 1 and single_pieces(g, 0.02) == 1
    assert fp["fill"] > 0.99 and fp["convex"] > 0.99


def test_constrained_generation_untrained():
    torch.manual_seed(0)
    model = WallCycleLM(VOCAB["size"], d_model=64, n_layer=2, n_head=4, max_len=1152, dim_ff=128).eval()
    mask_fn = make_constraint_mask(VOCAB, orthogonal=True)
    pre = [wc.V.BOS, VOCAB["meta"] + 0, VOCAB["meta"] + len(wc.COUNTRIES) + 0,
           VOCAB["meta"] + len(wc.COUNTRIES) + len(wc.HOUSING) + 0, VOCAB["scope"] + 0, VOCAB["units"] + 1]
    with torch.no_grad():
        out = model.generate(torch.tensor([pre] * 2), max_new=120, eos=wc.V.EOS, temperature=1.0, top_k=40, mask_fn=mask_fn)
    assert out.shape[0] == 2 and out.shape[1] > len(pre)
    assert int(out.max()) < VOCAB["size"]


def test_paper_numbers():
    r = subprocess.run([sys.executable, "scripts/paper_numbers.py"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]



def test_figures_render():
    r = subprocess.run([sys.executable, "scripts/make_figures.py", "--render-only"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("passed", name)
