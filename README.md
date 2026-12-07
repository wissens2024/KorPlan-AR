# KorPlan-AR

**Transfer-Learned Autoregressive Generation of Vector Floor Plans with Representation-Aware and Regulatory Verification**

Reference implementation for the KorPlan paper (Buildings, submitted). A decoder-only Transformer is pretrained on
serialized RPLAN plans and fine-tuned on Korean apartment plans (AI-Hub Architectural Drawing Data). Generated
sequences are converted into typed vector graphs and checked by a geometric verifier and a prototype rule profile;
eligible opening and circulation violations are corrected locally, and other failures are regenerated.

> Clean-room implementation; no third-party generator source code is reused.

## Reproducing the paper — three levels

| Level | What you need | What it reproduces | Time (one RTX 3080, 10 GB) |
|---|---|---|---|
| **1. No data** | this repository, CPU | every number in the paper (53 values) recomputed from the released evaluation tallies; Figures 2 and 3 re-rendered; code tests | about 5 minutes |
| **2. Checkpoints** | GPU + trained checkpoints (on request) | evaluation re-run for Tables 5–8, the relation to the training data and the deduplication experiment, compared automatically with `results/` | about 30 minutes per model for Table 5; about 1–1.5 hours each for acceptance and the training-data analysis |
| **3. Token corpora** | GPU + token corpora (on request) | everything from training onwards with `scripts/reproduce.sh` | R about 8.4 h; K and RK about 3.2 h each per seed; about 2 days in total with three seeds and the deduplicated set |

### Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # a GPU build of PyTorch is needed only for levels 2 and 3
export PYTHONPATH=src
```

### Level 1 — no data (CPU)

```bash
python scripts/paper_numbers.py           # expected last line: "53/53 values match the paper"
python tests/test_smoke.py                # expected: five "passed ..." lines
python scripts/make_figures.py --render-only   # writes results/figures/Figure2.png and Figure3.png
```

`results/` contains the raw tallies written by the evaluation scripts (counts per criterion for each model and seed,
per-sample similarity values, rule pass counts), from which every rate, confidence interval, test statistic and
mean ± standard deviation in the paper is recomputed. Figures 2 and 3 are rendered from the plans stored in
`results/figures/` (selection rule: see the figure captions and `scripts/make_figures.py`).

### Level 2 — re-run the evaluation from the checkpoints

```bash
V=data/vocab/tokens_korean_gated.json
EV="--vocab $V --n 1000 --seed 42 --country 0 --constrained --orthogonal --aspect-max 10 --fp-fill 0.60 --fp-convex 0.70"
mkdir -p results_repro
python scripts/eval_3seed.py $EV --ckpt <rk_s42 checkpoint> --json-out results_repro/rk_s42.json           # Table 5
python scripts/eval_acceptance.py --ckpt <rk_s42 checkpoint> --vocab $V --n 1000 --seed 42 \
       --json-out results_repro/acceptance_rk_s42.json                                                     # Tables 7-8
python scripts/novelty_nn.py --ckpt <rk_s42 checkpoint> --vocab $V --data <target token corpus> \
       --json-out results_repro/novelty_rk_s42.json                                                        # Section 4.4.1
python scripts/compare_results.py --repro results_repro                                                    # compares with results/
```

File names follow `scripts/reproduce.sh` (`k_s43.json`, `dedup_rk_s44.json`, ...), so any subset of models can be
compared. Sampling uses fixed seeds: with the same software stack (Python 3.11, PyTorch 2.5.1 with CUDA 12.1) the
counts are reproduced exactly; `compare_results.py` should report every value within 0 pp.

### Level 3 — retrain from the token corpora

```bash
KDIR=<target token corpus> RDIR=<RPLAN token corpus> bash scripts/reproduce.sh      # paper settings (about 2 days)
python scripts/compare_results.py --repro results_repro --tol 3
```

To check the whole pipeline in a few minutes before a full run, use small settings, e.g. on a copy of the corpora
reduced to a few dozen plans:

```bash
EP_R=1 SEL_R=1 EP_K=1 SEL_K=1 EP_RK=2 SEL_RK=2 N=8 DIAG_N=2 SEEDS=42 \
KDIR=<small target corpus> RDIR=<small RPLAN corpus> bash scripts/reproduce.sh
```

Training uses batch size 32 with gradient checkpointing and bfloat16 mixed precision and fits in 10 GB of GPU memory.

### Expected differences

* Levels 1 and 2 (same software stack): identical values.
* Retraining, or a different GPU, CUDA or PyTorch version: sampling and training differ in the last digits, so the
  individual rates change by a few percentage points. Compare the conclusions rather than the exact counts: RK above K
  in every seed (about 20 pp on the full training set, about 28 pp on the deduplicated set), self-intersection as the
  main cause of failure, and the acceptance rate around one in four.
* Figures rendered with other Matplotlib or Pillow versions can differ in anti-aliasing; the plans are the same.

## Data

The source datasets are not redistributed. RPLAN and the AI-Hub Architectural Drawing Data are available from
their providers under their terms of use.

* `data/splits/korean_{train,val,test}.txt` — the 9397 / 492 / 541 target plans (AI-Hub plan identifiers).
* `data/splits/korean_dedup_train.txt` — the 2324-plan deduplicated training set (one plan per group of repeated
  drawings, excluding groups with a copy in the validation or evaluation partition).
* `data/splits/rplan_{train,val,test}.txt` — the 72555 / 4104 / 4070 RPLAN plans.
* `data/vocab/` — the 520-token vocabulary.

**Available on request** from the corresponding author (jaewan.park@ssu.ac.kr), for research use and subject to the
providers' terms (requesters confirm that they may use the AI-Hub and RPLAN data):

* token corpora used in the paper: target (serialized, and before coordinate snapping, for Table 6) and RPLAN;
* trained checkpoints: R, K and RK for seeds 42–44 and K and RK trained on the deduplicated set (about 0.9 GB each).

`scripts/build_token_dataset.py` serializes typed vector graphs into token corpora (`--grid 128 --max-rooms 25`;
the partition is a deterministic hash of the plan identifier). The conversion of the AI-Hub drawings into typed
vector graphs, which uses an instance-segmentation model trained by the authors, is not part of this repository;
because the converted graphs have since been revised, rebuilding the corpus from current graphs does not reproduce
the paper's token sequences exactly, although the partitions are identical.

## Paper ↔ scripts

| Result in the paper | Script |
|---|---|
| Table 5, three-seed drawable-clean rates, failure attribution (Section 4.4.1) | `scripts/eval_3seed.py` |
| Tables 7–8, acceptance across seeds | `scripts/eval_acceptance.py` |
| Relation of generated plans to the training data (Section 4.4.1) | `scripts/novelty_nn.py` |
| Deduplicated training set (Section 4.4.1) | `scripts/subset_by_ids.py` + training and evaluation |
| Drawable-clean rate of the training plans | `scripts/measure_corpus.py` |
| Table 6, connectivity calibration | `scripts/calib_connectivity.py --rplan ... --target ... --target-before-snap ...` |
| Drawable-clean under the calibrated 2% allowance (Section 4.4.2) | `scripts/eval_3seed.py` (`drawable_2pct`) |
| Figures 2 and 3 | `scripts/make_figures.py` |
| All reported values | `scripts/paper_numbers.py`; comparison with a re-run: `scripts/compare_results.py` |

Evaluation settings: 1000 plans per model, sampling seed 42, temperature 1.0, top-k 40, constrained decoding;
target thresholds `--aspect-max 10 --fp-fill 0.60 --fp-convex 0.70`, RPLAN `--aspect-max 8 --fp-fill 0.60 --fp-convex 0.75`.
In `eval_3seed.py`, `drawable` applies the zero-gap footprint condition used for the reported rates, and
`drawable_2pct` applies the calibrated 2% wall-gap allowance.

## Contents

| Path | Content |
|---|---|
| `src/plan2graph/wallcycle_codec.py` | serialization (token sequence ⇄ typed vector graph) |
| `src/plan2graph/generators/wall_cycle.py` | decoder-only autoregressive model and constrained decoding |
| `src/plan2graph/gen_verify.py`, `rules_legal.py` | geometric and regulatory verification, localized correction |
| `src/plan2graph/geomgraph.py`, `graph_repair.py`, `cadrender.py` | typed vector graph, rendering, SVG/DXF output |
| `scripts/` | serialization, training, evaluation, figures, verification |
| `results/` | evaluation tallies behind the reported numbers; plans used in Figures 2 and 3 |
| `data/` | vocabulary and partition identifiers |
| `legal/` | rule records: statute articles and Korea Law Information Center serial numbers (MST), cached statute texts |
| `tests/` | data-free tests |

## Troubleshooting

* `ModuleNotFoundError: plan2graph` — run from the repository root with `export PYTHONPATH=src`.
* CUDA out of memory during training — keep `--grad-ckpt --amp` (set in `reproduce.sh`); 10 GB is sufficient.
* Level 1 on a machine without a GPU — supported; the scripts fall back to the CPU.
* A run of `reproduce.sh` on a very small corpus may yield no drawable-clean plan; the scripts then report empty
  summaries instead of failing.

## Rule profile

`legal/rules.json` maps each implemented check (L1–L6) to its statute article and serial number; the retrieved statute
texts are cached in `legal/law_cache/`. The checks are prototype proxies (opening presence, graph reachability, and
areas under an assumed scale), not a full assessment of statutory compliance. `src/plan2graph/law_api.py` retrieves
statutes from the Korea Law Information Center Open API and reads the API user identifier from `LAW_API_OC`.

## License

MIT (see `LICENSE`). Source datasets and trained models are governed by their providers' terms.

## Citation

```
Oh, J.C.; Park, J.W. KorPlan: Transfer-Learned Autoregressive Generation of Vector Floor Plans with
Representation-Aware and Regulatory Verification. Buildings (submitted).
```
