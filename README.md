# KorPlan-AR

**Transfer-Learned Autoregressive Generation of Vector Floor Plans with Representation-Aware and Rule-Based Verification**

Reference implementation for the KorPlan paper (Buildings, under review). A decoder-only Transformer is pretrained on
serialized RPLAN plans and fine-tuned on Korean apartment plans (AI-Hub Architectural Drawing Data). Generated
sequences are converted into typed vector graphs and checked by a geometric verifier and a prototype rule profile;
eligible opening and circulation violations are corrected locally, and other failures are regenerated.

> Clean-room implementation; no third-party generator source code is reused.

This repository has been public since 7 December 2026. Releases: `v1.0-buildings` and `v1.0.1-buildings` belong to the
original submission; `rev1-buildings`, `rev1.1-buildings` and `rev1.2-buildings` (this version) belong to the revised
manuscript. rev1.1 has the changes of 21 December 2026 listed under [What changed](#what-changed); rev1.2 adds the
results of the final revised manuscript ([Final revised manuscript (rev1.2)](#final-revised-manuscript-rev12)).

* [Final revised manuscript (rev1.2)](#final-revised-manuscript-rev12): final partitions, acceptance definition and
  result files
* [Revised manuscript (rev1)](#revised-manuscript-rev1): layout-grouped split, revised rule profile, controls
* [Original submission (v1.0)](#original-submission-v10): the three reproduction levels of the submitted version
* [Data](#data) · [Contents](#contents) · [License](#license)

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # a GPU build of PyTorch is needed only for generation and training
export PYTHONPATH=src
```

## Final revised manuscript (rev1.2)

The numbers of the final revised manuscript are in `results_final/`. Two definitions changed after rev1.1:

* **Partitions.** Automatic parsing can read identical drawings into different room geometries, which the IoU
  criterion of the layout-grouped split does not link. Validation plans with an identical drawing in the training
  partition (150) and evaluation plans with one in the training or validation partition (140) are therefore also
  removed. The split has 1,889 training, 342 validation and 132 evaluation plans
  (`data/splits/korean_grouped_train.txt`, `korean_grouped_val_final.txt`, `korean_grouped_test_final.txt`; counts in
  `data/splits/grouped_split_final_summary.json`). The training partition is unchanged.
* **Acceptance.** A candidate is accepted when it is geometrically valid and passes a layout check (room overlap
  below 0.05 and no room with at least 95% of its area inside another room), and its corrected version passes opening
  presence (L12) and entrance reachability (L3) and is again geometrically valid and passes the layout check
  (Equation (9) of the manuscript).

| Result in the final revised manuscript | File in `results_final/` |
|---|---|
| Generated plans: acceptance, rule pass rates before and after correction, sampling budgets, per-seed values, sampling settings, edge-intersection mask (Abstract; Tables 6, 7, 9, 10, C1, D1, D2, E2) | `bna_gen_final.json`, `numbers_rev_final.json` (readable summary: `numbers_rev_final.md`), `step2_values.json`, `small_data_c9.json` |
| Real plans as the reference (Tables 5, 7, 9, 10) | `bna_real_final.json`; rule pass rates by assumed dwelling area: `rules_gt_val_na.json`; plans with diagonal edges: `rectify_real_na.json`; positions of the kept plans in the validation and evaluation corpora: `keep_line_idx.json` |
| Layout check: rooms lying inside another room | `nested_rev.json` |
| Corrected plans checked again (Equation (9)); plans edited by correction | `final_recheck2.json`, `edited_c9.json`, `submitted_edits_gt_val_na.json` |
| Doors added by correction, by room-type pair (Section 4.4.3) | `doorpairs/` |
| Wall that carries the windows credited by the opening-presence check | `winside/` |
| Connectivity of the target plans before snapping and as serialized (Table 8, Section 4.4.2) | `connectivity_presnap_val_na.json`, `snap_shift_na.json`, `snap_gap.json`, `gaps_na.log` |
| Negative control (Table E1) | `conn_negative_control_na.json` |
| Descriptive statistics and the source of the room annotations (Table A2) | `descriptive_stats_na.json`, `prov_c9.json` |
| Similarity to the training plans and distinct layouts (Table 7) | `nov_val_na.json`, `step2_distinct.json`, `item3_distinct.json` |
| Batches that contain an accepted plan against the prediction; runs test | `item4_batches.json`, `runs_test_final.json` |
| Area checks L4–L6 under assumed dwelling areas | `item2_l4l6.json` |
| Verification and correction time on one CPU core | `cpu_time_final.json`, `cpu_time_final2.json` |
| Plans excluded at serialization; rooms lost to snapping | `serial_excl_c11.json`, `collapse_decodable.json`, `collapse_na.json` |

Results that did not change after rev1.1 (geometric validity of the generated plans, transfer controls, learning
curves, the CubiCasa5K calibration and the detector accuracy) remain in `results_rev/`.

`results_final/scripts/` contains scripts that produced these files, as they were run. They read the token corpora,
generated samples and checkpoints from absolute paths of the authors' environment, none of which are distributed (see
[Data](#data)), and the two run scripts also call analyses that are not part of this repository; they are provided as
a record of the computation. The result files contain rates, counts, per-plan pass flags and plan identifiers, and no
plan geometry or token sequences.

## Revised manuscript (rev1)

The revised manuscript re-evaluates all models on a layout-grouped split with a revised rule profile and adds control
experiments. Its results are in `results_rev/`; the per-sample evaluation files (204 files, 300 MB unpacked) are
attached to the `rev1.1-buildings` release as `korplan_ar_rev1.1_results_per_sample.zip`.

### What changed

* **Layout-grouped split.** Built from the deduplicated training set (2,324 plans): training plans whose room-type maps
  (64 × 64, best of the eight rotations and reflections) have a similarity of at least 0.99 are clustered, one plan per
  cluster is kept, and clusters similar to a validation or evaluation plan are dropped; evaluation plans with a
  similarity of at least 0.99 to a validation plan are then removed (269). 1,889 / 492 / 272 plans
  (`data/splits/korean_grouped_train.txt`, `korean_val.txt`, `korean_grouped_test.txt`, `grouped_split_report.json`;
  `scripts/build_grouped_tokens.py`, `scripts/group_heldout_rev.py`).
* **Connectivity with a calibrated allowance.** Rooms count as connected when every gap satisfies d ≤ τL with τ = 0.02
  (L = longer side of the plan's bounding box), calibrated on real plans of both corpora and on CubiCasa5K.
* **Revised rule profile v1.1 and localized correction** (`scripts/rules_rev.py`). Acceptance C = geometrically valid
  before correction (τ = 2%) ∧ L1/L2 opening presence ∧ L3 entrance reachability after correction (Equation (9));
  area checks are reported separately under an assumed floor area. The submitted profile is still evaluated for
  comparison.
* **Sampling with a key/value cache** (`scripts/kvgen.py`), giving the same tokens as the uncached sampler under the
  same random state. Plans are generated once (`scripts/gen_save.py`) and scored on the CPU (`scripts/eval_saved.py`,
  `scripts/novelty_saved.py`, `scripts/accept_saved.py`).
* **Controls.** Smaller and regularized K, longer training of K and RK, RK started from R at epochs 10, 20 and 40,
  pretraining on corner-shuffled RPLAN or on 10% of RPLAN, partial transfer (`--init-from`, `--init-skip-embed`,
  `--init-layers` in `scripts/train_wall_cycle.py`), sampling settings, and an inference-time edge-intersection mask
  (`scripts/xmask.py`). Every run is listed in `results_rev/jobs.txt`.
* **RPLAN exclusions.** The 59 RPLAN records that are not in the serialized corpus, with partition and reason
  (`data/splits/rplan_excluded.csv`, `scripts/rplan_excluded_rev.py`).
* **Changes of 21 December 2026 (rev1.1).** (i) The evaluation partition is reduced from 541 to 272 plans (layout-grouped
  split above). (ii) A window counts for every room whose edge carries it; before, a decoded window on an edge shared by
  two rooms counted only for the first of them by room number. (iii) A window added by correction is placed on the
  longest exterior part of the room's edges, found geometrically; before, an edge meeting another room at a T-junction
  could be taken as exterior. All acceptance files and the analyses that depend on them were recomputed with
  `PYTHONHASHSEED=0` (`scripts/rerun_accept_1221.sh`, `scripts/rerun_deps_1221.sh`; logs in `results_rev/logs/acc1221/`).
  (iv) Added checks: the geometry of accepted plans after entrance reconstruction, the only edit that changes room
  geometry (`postcorr_geom_rev.py`); the window side of L12 (`window_side_rev.py`); independence of accepted samples
  (`runs_test_rev.py`); connectivity before snapping on the same plans (`calib_presnap_same_rev.py`); corpus statistics
  (`data_stats_rev.py`); the corner-shuffle control (`shuffle_axis_check_rev.py`); generation time re-measured on an
  idle GPU (`timing_rev.sh`).

### Level 1: no data (CPU)

```bash
unzip korplan_ar_rev1.1_results_per_sample.zip -d results_rev   # from the rev1.1-buildings release
python scripts/numbers_rev.py --dir results_rev --boot 2000   # rewrites results_rev/numbers_rev.json and numbers_rev.md
python scripts/table_values_rev.py                            # rewrites results_rev/table_values_rev.json
git status --short results_rev                                # expected: only the unpacked per-sample files are new
```

`numbers_rev.json` holds every rate, interval, seed summary and bootstrap value of the revised manuscript;
`table_values_rev.json` collects the values of its tables. Both are recomputed from the per-sample files and are
identical to the released versions.

### Level 2: re-run generation and scoring from a checkpoint

```bash
V=data/vocab/tokens_korean_gated.json; M=korplan_ar_rk_grp_s42_ep180; O=results_repro; mkdir -p $O
export PYTHONHASHSEED=0                                                     # see "Expected differences"
python scripts/gen_save.py --ckpt <checkpoint $M.pt> --vocab $V --out $O/$M.jsonl          # 1000 plans, seed 42 (GPU)
python scripts/eval_saved.py --samples $O/$M.jsonl --vocab $V --json-out $O/ev_$M.json     # Table 5
python scripts/accept_saved.py --samples $O/$M.jsonl --eval $O/ev_$M.json --vocab $V \
       --json-out $O/acc_$M.json                                                           # Tables 9 and 10
python scripts/novelty_saved.py --samples $O/$M.jsonl --eval $O/ev_$M.json --vocab $V \
       --data <grouped token corpus> --json-out $O/nov_$M.json                             # Table 7
python scripts/numbers_rev.py --dir $O                                      # compare with results_rev/numbers_rev.json
```

Generation of 1000 plans takes about 20 minutes on one RTX 3080; scoring takes about 8 minutes on the CPU, most of
it the similarity search of `novelty_saved.py`. Options for the
controls: `--xmask`, `--temperature`, `--top-k` (`results_rev/jobs.txt`). For the real-plan reference values, score the
validation plans themselves: `scripts/gt_as_samples_rev.py` writes them in the sample format (usage in its header);
the commands for the evaluation plans are in `scripts/rerun_accept_1221.sh`.

### Level 3: retrain from the token corpora

```bash
# token corpora in data/staging/ (tokens_korean_gated_dedup, tokens_rplan) and R checkpoints of the original
# submission (epochs 10, 20, 40, 80) in ckpts/ (not distributed, see Data); run in a fresh clone, the workers write to results_rev/
python scripts/build_grouped_tokens.py        # -> data/staging/tokens_korean_gated_grouped
python scripts/build_shuffled_rplan.py        # -> data/staging/tokens_rplan_cornershuf (control)
python scripts/build_rplan_subset_rev.py      # -> data/staging/tokens_rplan_sub10 (control)
export PYTHON=python PYTHONHASHSEED=0
bash scripts/rev_worker.sh 0 &                # one worker per GPU; each takes the next runnable job in results_rev/jobs.txt
bash scripts/rev_worker.sh 1 &
```

The three build scripts reproduce the corpora used in the paper byte for byte. `scripts/rev_env.sh` holds the shared
settings (model size, batch, learning rate, evaluation thresholds) and the `ge` command (generate, then score).

### Expected differences

* Level 1: identical values.
* Level 2, same software stack (Python 3.11, PyTorch 2.5.1 with CUDA 12.1): the generated tokens (checked on 16 plans) and
  the `ev_` and `nov_` files (checked on all 1000 plans of RK seed 42) are identical. In `acc_`, the correction step breaks ties between equally suitable
  neighbouring rooms in an order that depends on Python's hash seed; the released files were produced with
  `PYTHONHASHSEED=0` (rescoring the saved samples of RK seed 42 under it reproduces its `acc_` file byte for byte). Under
  another hash seed, which room receives an added door can differ in individual
  plans (rev1 check, RK seed 42 under three hash seeds: all 24 summary rates, the rule pass rates and the edit counts
  identical).
* Figure 5 depends on the hash seed through the same tie-breaking; the manuscript figure was rendered with
  `PYTHONHASHSEED=39` and `--dpi 400`.
* Retraining, or a different GPU, CUDA or PyTorch version: individual rates change by a few percentage points.

### Paper ↔ scripts (revised manuscript)

| Result in the revised manuscript | Script | Result file in `results_rev/` |
|---|---|---|
| Figure 1 | `fig_pipeline_rev.py` | `figs/fig_pipeline_rev.png` (release) |
| Figure 2, data selection; RPLAN exclusions; held-out grouping | `fig_funnel_rev.py`, `funnel_breakdown_rev.py`, `rplan_excluded_rev.py`, `group_heldout_rev.py` | `funnel_gate_breakdown.json`, `data/splits/rplan_excluded.csv`, `data/splits/grouped_split_report.json` |
| Table 4, rule profile v1.1; localized correction | `rules_rev.py` | – |
| Tables 5, 6, C1, D1, D2 and E2 | `gen_save.py`, `eval_saved.py`, `novelty_saved.py`, `accept_saved.py`; `numbers_rev.py`, `table_values_rev.py` | `numbers_rev.json`, `table_values_rev.json` |
| Section 4.4.1, references under the RPLAN criteria (R, public GSDiff checkpoint, RPLAN validation plans) | `eval_3seed.py`; the GSDiff evaluation runs the GSDiff code and is not included | `../results/main_3seed/r_s42.json`, `gsdiff_drawable.json`, `ev_gt_rplan_val_rplancrit.json` (release) |
| Figure 3, learning curve | `fig_learning_curve_rev.py` | `figs/fig_learning_curve_rev.png` (release) |
| Table 7, similarity to the training plans | `novelty_saved.py` | `nov_*.json` (release) |
| Figures 4 and 5 | `fig_rev.py` | `figs/*_picks.json` |
| Table 8, connectivity calibration | `calib_connectivity_rev.py`, `calib_cubicasa_rev.py`, `calib_presnap_same_rev.py` | `connectivity_calibration_rev.json`, `connectivity_calibration_cubicasa.json`, `connectivity_presnap_val_rev.json` |
| Table 9, rule pass rates | `accept_saved.py`; real plans: `gt_as_samples_rev.py`, `rules_gt_rev.py`, `gt_summary_rev.py` | `acc_*.json`, `gt_acc_grouped_val.json` (release), `rules_gt_rev_val.json`, `gt_summary_rev.json` |
| Table 10, acceptance and sampling budgets; independence of samples; geometry after correction | `accept_saved.py`, `numbers_rev.py`, `runs_test_rev.py`, `postcorr_geom_rev.py` | `numbers_rev.json`, `table_values_rev.json`, `runs_test_rev.json`, `postcorr_geom_rev.json` |
| Real plans of the evaluation partition (272) | `eval_saved.py`, `accept_saved.py`, `gt_summary_rev.py` (commands in `rerun_accept_1221.sh`) | `gt_grouped_test.json`, `gt_acc_grouped_test.json` (release), `gt_summary_rev_test.json` |
| Window side of L12 (Section 4.4.3) | `window_side_rev.py`, `window_side_all_rev.sh` | `winside/*.json` |
| Figure E1, DXF export | `dxf_export_rev.py`, `envelope_rev.py` | `figs/*.dxf` (release) |
| Table A1, vocabulary | `appendix_vocab_rev.py` | `appendix_vocab_rev.json` |
| Table B1, detector | `yolo_val_rev.py`, `detector_versions_rev.py` (detector not released) | `yolo_str_val.json`, `detector_versions_rev.json` |
| Table B2, descriptive statistics | `descriptive_stats_rev.py`, `data_stats_rev.py` | `descriptive_stats.json`, `data_stats_rev.json` |
| Table E1, negative control | `conn_negctrl_rev.py` | `conn_negative_control.json` |
| Corner-shuffle control (Table 6) | `build_shuffled_rplan.py`, `shuffle_axis_check_rev.py` | `shuffle_axis_check_rev.json` |
| Computational cost | `cpu_time_rev.py`, `compute_tokens_rev.py`, `timing_rev.sh` | `cpu_time_rev.json`, `compute_tokens.json`, `timing_rev/` |
| Further analyses (area scale, thresholds, openings, links, diagonal rectification, snapping, edits of the submitted correction) | `rule_scale_sens_rev.py`, `area_accept_rev.py`, `audit_thresholds_rev.py`, `aspect_audit_rev.py`, `opening_edge_rev.py`, `opening_validity_rev.py`, `gt_window_audit_rev.py`, `link_adjacency_rev.py`, `geo_compare_rev.py`, `rectify_effect_rev.py`, `snap_shift2_rev.py`, `submitted_edits_rev.py` | corresponding JSON files, e.g. `rules_scale_gt_val.json`, `snap_shift_rev.json`, `submitted_edits_*.json`; `area/`; geometric-link sensitivity (Table 9 note): fields `*_rev_geo` of `acc_*.json` (release) |

Training and generation logs of every run are in `results_rev/logs/`. Files marked "(release)" are in the release zip.

## Original submission (v1.0)

This section reproduces the submitted manuscript (tables and figures numbered as submitted). rev1 uses the codec and
privacy table of the revision: the pantry role is spelled differently (same token id), alternative role names are
mapped when encoding, and three roles were added to the privacy table used by the correction step. For an exact
Level 2 or Level 3 re-run of the original submission, check out tag `v1.0.1-buildings`. Level 1 is unchanged (53/53).

| Level | What you need | What it reproduces | Time (one RTX 3080, 10 GB) |
|---|---|---|---|
| **1. No data** | this repository, CPU | every number in the paper (53 values) recomputed from the released evaluation tallies; code tests | about 5 minutes |
| **2. Checkpoints** | GPU + trained checkpoints (not distributed, see [Data](#data)) | evaluation re-run for Tables 5–8, the relation to the training data and the deduplication experiment, compared automatically with `results/` | about 30 minutes per model for Table 5; about 1–1.5 hours each for acceptance and the training-data analysis |
| **3. Token corpora** | GPU + token corpora (not distributed, see [Data](#data)) | everything from training onwards with `scripts/reproduce.sh` | R about 8.4 h; K and RK about 3.2 h each per seed; about 2 days in total with three seeds and the deduplicated set |

### Level 1 — no data (CPU)

```bash
python scripts/paper_numbers.py           # expected last line: "53/53 values match the paper"
python tests/test_smoke.py                # expected: four "passed ..." lines
```

`results/` contains the raw tallies written by the evaluation scripts (counts per criterion for each model and seed,
per-sample similarity values, rule pass counts), from which every rate, confidence interval, test statistic and
mean ± standard deviation in the paper is recomputed. The plan files from which Figures 2 and 3 of the original
submission were rendered (`results/figures/fig2_plans.json`, `fig3_correction.json`) were removed in rev1.2, because
the data provider does not permit sharing data derived from the AI-Hub drawings; `scripts/make_figures.py` documents
the selection rule, and its `--render-only` mode needs those files.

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

### Paper ↔ scripts (original submission)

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

## Data

The source datasets are not redistributed. RPLAN and the AI-Hub Architectural Drawing Data are available from
their providers under their terms of use.

* `data/splits/korean_{train,val,test}.txt` — the 9397 / 492 / 541 target plans (AI-Hub plan identifiers).
* `data/splits/korean_dedup_train.txt` — the 2324-plan deduplicated training set (one plan per group of repeated
  drawings, excluding groups with a copy in the validation or evaluation partition).
* `data/splits/korean_grouped_train.txt`, `korean_grouped_test.txt` — the 1889-plan training and 272-plan evaluation
  partitions of the layout-grouped split of rev1 and rev1.1 (validation partition: `korean_val.txt`);
  construction summary in `data/splits/grouped_split_report.json` (`heldout_grouping`: the 269 evaluation plans
  removed).
* `data/splits/korean_grouped_val_final.txt`, `korean_grouped_test_final.txt` — the 342-plan validation and 132-plan
  evaluation partitions of the final revised manuscript (training partition: `korean_grouped_train.txt`); counts in
  `data/splits/grouped_split_final_summary.json`.
* `data/splits/rplan_{train,val,test}.txt` — the 72555 / 4104 / 4070 RPLAN plans.
* `data/splits/rplan_excluded.csv` — the 59 RPLAN records not in the serialized corpus (20 with a room disconnected
  from the rest of the plan, 39 skipped by the converter version used at the time), with the partition they belong to.
* `data/vocab/` — the 520-token vocabulary.

The AI-Hub terms of use do not permit the release, sharing or redistribution of data derived from the AI-Hub
drawings. The vector graphs, the token corpora and generated samples are therefore not distributed, also not on
request. The trained checkpoints are not released either, because the models can reproduce training layouts.
Reproduction levels 2 and 3 in the sections above describe how the results were computed; they cannot be re-run without
these files. Level 1 (recomputation from the released result files) needs no data.

`scripts/build_token_dataset.py` serializes typed vector graphs into token corpora (`--grid 128 --max-rooms 25`;
the partition is a deterministic hash of the plan identifier). The conversion of the AI-Hub drawings into typed
vector graphs, which uses an instance-segmentation model trained by the authors, is not part of this repository;
because the converted graphs have since been revised, rebuilding the corpus from current graphs does not reproduce
the paper's token sequences exactly, although the partitions are identical.

## Contents

| Path | Content |
|---|---|
| `src/plan2graph/wallcycle_codec.py` | serialization (token sequence ⇄ typed vector graph) |
| `src/plan2graph/generators/wall_cycle.py` | decoder-only autoregressive model and constrained decoding |
| `src/plan2graph/gen_verify.py`, `rules_legal.py` | geometric and regulatory verification, localized correction (submitted profile) |
| `src/plan2graph/geomgraph.py`, `graph_repair.py`, `cadrender.py` | typed vector graph, rendering, SVG/DXF output |
| `src/plan2graph/adapters/` | CubiCasa5K adapter (connectivity calibration on a second dataset) |
| `scripts/` | serialization, training, evaluation, figures, verification |
| `scripts/*_rev.py`, `gen_save.py`, `kvgen.py`, `xmask.py`, `eval_saved.py`, `novelty_saved.py`, `accept_saved.py`, `rules_rev.py`, `build_grouped_tokens.py`, `build_shuffled_rplan.py`, `rev_env.sh`, `rev_worker*.sh`, `*_rev.sh`, `rerun_*_1221.sh` | experiments of the revised manuscript |
| `results/` | evaluation tallies behind the numbers of the original submission |
| `results_rev/` | results of the revised manuscript: summaries, rule and calibration results, job list, logs |
| `results_final/` | results of the final revised manuscript (final partitions and acceptance definition), with the scripts as run |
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
statutes from the Korea Law Information Center Open API and reads the API user identifier from `LAW_API_OC`. The
revised profile (v1.1) of the revised manuscript is implemented in `scripts/rules_rev.py`; its header lists the
corrections made to the submitted profile.

## License

The source code is released under the PolyForm Noncommercial License 1.0.0 (see `LICENSE`): it may be used, modified
and redistributed for research and other noncommercial purposes; commercial use requires a separate licence from the
authors. Source datasets and trained models are governed by their providers' terms.

## Citation

```
Oh, J.C.; Park, J.W. KorPlan: Transfer-Learned Autoregressive Generation of Vector Floor Plans with
Representation-Aware and Rule-Based Verification. Buildings (under review).
```
