# KorPlan-AR

**Transfer-Learned Autoregressive Generation of Vector Floor Plans with Representation-Aware and Regulatory Verification**

Reference implementation for the KorPlan paper. A decoder-only Transformer is pretrained on serialized
RPLAN plans and fine-tuned on Korean apartment plans (AI-Hub Architectural Drawing Data) using a unified
markup-like vocabulary. Generated sequences are converted into typed vector graphs and checked by a
geometric verifier and a prototype rule profile; eligible opening and circulation violations are corrected
locally, and other failures are regenerated.

> Clean-room implementation; no third-party generator source code is reused.

## Contents

| Path | Content |
|---|---|
| `src/plan2graph/wallcycle_codec.py` | Serialization (token sequence ⇄ typed vector graph) |
| `src/plan2graph/generators/wall_cycle.py` | Decoder-only autoregressive model and constrained decoding |
| `src/plan2graph/gen_verify.py`, `rules_legal.py` | Geometric and regulatory verification, localized correction |
| `src/plan2graph/geomgraph.py`, `graph_repair.py`, `cadrender.py` | Typed vector graph, rendering, SVG/DXF output |
| `data/vocab/` | Unified vocabulary (520 tokens) |
| `data/splits/` | Plan identifiers of every data partition (see *Data*) |
| `scripts/` | Serialization, training, evaluation and analysis scripts (see *Reproducing the results*) |
| `results/` | Result files behind the reported numbers |
| `legal/` | Rule records: statute articles and Korea Law Information Center serial numbers (MST), cached statute texts |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=src
```

## Verifying the reported results

Two checks run on a CPU without any dataset, checkpoint or GPU:

```bash
python scripts/paper_numbers.py   # recomputes every value reported in the paper (53 values) from results/
                                  # and compares it with the published value; exit code 0 if all match
python tests/test_smoke.py        # codec round trip, geometric checks and constrained generation
                                  # on a synthetic plan with an untrained model
python scripts/make_figures.py --render-only   # re-renders Figures 2 and 3 from results/figures/
```

`results/` holds the raw tallies written by the evaluation scripts (counts per criterion for each model and seed,
per-sample similarity values, rule pass counts), so every rate, confidence interval, test statistic and
mean ± standard deviation in the paper can be recomputed from them. Rerunning training and generation requires the
token corpora and, for the reported numbers, the trained checkpoints (see *Data*); `scripts/reproduce.sh` lists the
commands. Evaluation uses fixed sampling seeds, so rerunning `scripts/eval_3seed.py` on a provided checkpoint
reproduces the reported counts on the same GPU software stack.

Tested with Python 3.11 and PyTorch 2.5.1 (CUDA 12.1), NumPy 2.4, Shapely 2.1, Matplotlib 3.10, Pillow 12.2,
NetworkX 3.6 and ezdxf 1.4 (the versions used for the paper), and in a clean environment with the latest versions
installed by `pip install -r requirements.txt` (PyTorch 2.15, Shapely 2.2, Matplotlib 3.11, Pillow 13.0).

## Data

The source datasets are not redistributed. RPLAN and the AI-Hub Architectural Drawing Data are available from
their providers under their terms of use.

- `data/splits/korean_{train,val,test}.txt` — the 9397 / 492 / 541 target plans (AI-Hub plan identifiers).
- `data/splits/korean_dedup_train.txt` — the 2324-plan deduplicated training set: one plan per group of repeated
  drawings, excluding groups with a copy in the validation or evaluation partition.
- `data/splits/rplan_{train,val,test}.txt` — the 72555 / 4104 / 4070 RPLAN plans.

`scripts/build_token_dataset.py` serializes typed vector graphs into token corpora (`--grid 128 --max-rooms 25`;
the partition is a deterministic hash of the plan identifier). The conversion of the AI-Hub drawings into typed
vector graphs, which uses an instance-segmentation model trained by the authors, is not part of this repository;
because the converted graphs have since been revised, rebuilding the corpus from current graphs does not reproduce
the paper's token sequences exactly, although the partitions are identical. The token corpora used in the paper
(target and RPLAN) and the trained checkpoints (R, K, RK) are available from the corresponding author upon reasonable request,
subject to the data providers' terms.

## Reproducing the results

`scripts/reproduce.sh` lists the full sequence (one GPU). The main steps:

| Result in the paper | Script |
|---|---|
| Drawable-clean, connectivity, self-intersection and overlap rates of K and RK, three seeds (Table 5, Section 4.4.1) | `scripts/eval_3seed.py` |
| Rule-based pass rates before/after localized correction, acceptance and sampling budget (Tables 7–8) | `scripts/eval_acceptance.py` |
| Relation of generated plans to the training data (label-map IoU, Section 4.4.1) | `scripts/novelty_nn.py` |
| Deduplicated training set (Section 4.4.1) | `scripts/subset_by_ids.py` + the same training/evaluation |
| Drawable-clean rate of the training plans (ground-truth reference) | `scripts/measure_corpus.py` |
| Connectivity calibration on ground-truth plans (Table 6) | `scripts/calib_connectivity.py` |
| Figures 2 and 3 (fixed selection rule; selected plans stored in `results/figures/`) | `scripts/make_figures.py` (`--render-only` re-renders without a checkpoint) |

Evaluation settings: 1000 plans per model, sampling seed 42, temperature 1.0, top-k 40, constrained decoding;
target thresholds `--aspect-max 10 --fp-fill 0.60 --fp-convex 0.70`, RPLAN `--aspect-max 8 --fp-fill 0.60 --fp-convex 0.75`.
In `eval_3seed.py`, `drawable` applies the zero-gap footprint condition used for the reported rates, and
`drawable_2pct` applies the calibrated 2% wall-gap allowance (Section 4.4.2).

## Rule profile

`legal/rules.json` maps each implemented check (L1–L6) to its statute article and serial number; the retrieved statute
texts are cached in `legal/law_cache/`. The checks are prototype proxies (opening presence, graph reachability, and
areas under an assumed scale), not a full assessment of statutory compliance; non-statutory design references are
marked as such. `src/plan2graph/law_api.py` retrieves statutes from the Korea Law Information Center Open API and reads
the API user identifier from the environment variable `LAW_API_OC`.

## License

MIT (see `LICENSE`). Source datasets and trained models are governed by their providers' terms.

## Citation

```
Oh, J.C.; Park, J.W. KorPlan: Transfer-Learned Autoregressive Generation of Vector Floor Plans with
Representation-Aware and Regulatory Verification. Buildings (submitted).
```
