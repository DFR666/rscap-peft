# rscap-peft

Low-resource adaptation of a small vision-language model for remote sensing
image captioning, with an evaluation study.

Preprint manuscript: `paper/RSCap-PEFT_ResearchSquare_manuscript.docx`
(tag [`v1.0-preprint`](https://github.com/DFR666/rscap-peft/releases/tag/v1.0-preprint),
which pins the commit; its hash is shown on the tag page).

The repository contains a complete, reproducible study of LoRA fine-tuning of
BLIP-base (224M) on UCM-Captions, Sydney-Captions and RSICD:

1. **PEFT study**: LoRA (placement A/B/C/D, rank, learning rate, MLM head,
   precision) compared with full fine-tuning, a linear probe and zero-shot;
   few-shot (1-50% of UCM); cross-dataset zero-shot transfer and 1-epoch
   target adaptation; efficiency (parameters, memory, checkpoint size, latency).
2. **Evaluation study**: reference-free metrics (CLIPScore, retrieval-based
   ReconRet) vs reference-based metrics (CIDEr, BLEU-4, ROUGE-L) on 300
   captions from 50 UCM images (6 candidates each, single rater — the author —
   with system labels hidden and order shuffled), a controlled
   perturbation test (truncation, duplication, shuffling, mismatch, template,
   generic captions), caption-length/repetition bias analysis and a
   cross-dataset system-level meta-analysis.

## Layout

```
src/data/        dataset reader and BLIP collator
src/models/      LoRA assembly (placements A/B/C/D)
src/metrics/     reference metrics (PTB-style normalisation) and reference-free metrics
src/train.py     training entry (full / lora / linear, few-shot, AMP)
src/evaluate.py  evaluation entry (beam search, metric scoring)
scripts/         training queues, diagnostics and analysis scripts (see below)
outputs/         runs, predictions, metrics, figures (generated)
data/            processed datasets and images (not tracked)
```

## Setup

Python 3.10+ with PyTorch 2.6 (CUDA 12.4), transformers 5.20, PEFT,
pycocoevalcap, scipy, matplotlib (for figures).

```
python -m venv .venv
.venv/Scripts/python.exe -m pip install torch transformers peft accelerate datasets einops pycocoevalcap pyyaml scipy matplotlib
```

For the official-scorer cross-check (`scripts/verify_official_scorer.py`) also
install the portable Java runtime: `.venv/Scripts/python.exe -m pip install jdk4py`.

All commands below use `.venv\Scripts\python.exe` on Windows.

## Data

- RSICD: https://github.com/abenual/RSICD_optimal (`RSICD_images.zip` + `dataset_rsicd.json`).
  The official json is used to rebuild `data/processed/rsicd/{train,val,test}.json`
  (`scripts/rebuild_rsicd_official.py`); old parquet-derived splits are archived
  under `data/processed/rsicd/parquet_v1/`.
- UCM-Captions / Sydney-Captions: links in the same README.

Official splits are used: RSICD 8734/1094/1093, UCM 1680/210/210,
Sydney 497/58/58 (the public Sydney mirror has 613 images, not 889).

## Commands

Train (example: LoRA main config on UCM):

```
.venv/Scripts/python.exe src/train.py --data ucm --mode lora --placements ABCD --r 16 --alpha 32 \
  --dropout 0.05 --epochs 15 --batch_size 8 --grad_accum 4 --lr 1e-3 --weight_decay 0.01 \
  --image_size 256 --seed 42 --patience 15 --run_name ucm_lora_ABCD_lr1e-3
```

Full fine-tuning: `--mode full --lr 2e-5 --weight_decay 0.05` (otherwise same).
Linear probe: `--mode linear --lr 1e-4 --weight_decay 0.01`.
Few-shot: add `--subset_ratio 0.1 --subset_seed 42`.

Evaluate (test, beam 3):

```
.venv/Scripts/python.exe src/evaluate.py --data ucm --split test --lora outputs/runs/ucm_lora_ABCD_lr1e-3 \
  --image_size 256 --batch_size 16 --num_beams 3 --max_new_tokens 30 --out outputs/eval_ucm_lora_ABCD_lr1e-3_test.json
```

Use `--model_dir` instead of `--lora` for full / linear / zero-shot runs.

Training queues (sequential, skip finished runs automatically):
`scripts/run_queue2.sh` (E1/E2), `run_queue3.sh` (E3 grid + RSICD probe),
`run_queue5.sh` (E3 refinement + confirmation + E5), `run_queue6.sh` (E4
few-shot), `run_queue7.sh` (E5b adaptation).

Analysis / aggregation scripts:

```
scripts/summarize_runs.py        all runs -> outputs/summary_runs.json
scripts/export_tables.py         all tables -> ../output/paper/TABLES.md
scripts/md2tex_tables.py         LaTeX tables -> ../output/paper/TABLES.tex
scripts/make_figures.py          figures -> outputs/figures/
scripts/fewshot_analysis.py      E4 summary + curve
scripts/e5_transfer_table.py     E5 transfer table
scripts/efficiency_table.py      E7 efficiency table
scripts/bench_inference.py       E7 inference latency (GPU)
scripts/error_analysis.py        E8 error/style profile per dataset
scripts/significance.py          paired bootstrap on per-image CIDEr
scripts/qualitative_cases.py     E8 examples -> ../output/paper/CASES.md
scripts/make_human_eval.py       E6 human-evaluation package (labels hidden, order shuffled)
scripts/human_eval_analysis.py   E6 human-score correlations
scripts/e6_perturbation.py       E6 perturbation test
scripts/e6_length_bias.py        E6 length/repetition bias
scripts/e6_system_meta.py        E6 cross-dataset system-level meta-analysis
scripts/compute_ref_free.py      CLIPScore / ReconRet for prediction files
scripts/check_refs.py            in-text citations vs reference list consistency
scripts/verify_official_scorer.py rescore seed-42 systems with the official COCO-caption
                                 scorer (pycocoevalcap + Java PTBTokenizer via jdk4py)
scripts/make_docx_html.py        manuscript -> HTML (title page, 14 tables, 8 figures)
scripts/clean_docx_meta.py       strip converter-added hidden custom properties
scripts/fix_docx_pagination.py   keep table captions/lead-ins/figures with their blocks
```

The submission manuscript is `paper/RSCap-PEFT_ResearchSquare_manuscript.docx`
(21 pages, A4, Tables 1-9 with sub-tables 5b, 6b-6d, 7b, 8 figures, page
numbers) built from `paper/DRAFT.md` and `paper/TABLES.md` via
`make_docx_html.py`.

## Metrics and tokenization

Reference-based scores use a pure-Python PTB-style normalization (punctuation
detached, case preserved). This differs from the COCO-caption default
(Stanford PTBTokenizer, which lowercases and removes punctuation), so absolute
values are not directly comparable to papers using the official scorer.
`scripts/verify_official_scorer.py` rescored the seed-42 main-table systems
with the official pipeline (`outputs/scorer_check.json`): all rankings are
unchanged, UCM full-FT CIDEr is 3.64 (ours) vs 4.34 (official), RSICD 0.97 vs
0.94, and the LoRA-full gap is 0.81/0.27/0.26 (ours) vs 1.04/0.35/0.24
(official) on UCM/Sydney/RSICD. Parameter percentages in the tables are
trainable parameters over the adapted model (224.0M backbone plus adapters;
229.9M for A+B+C+D, i.e. 5.90M = 2.57%).

## Main results (test CIDEr, 3 seeds mean)

| Method | UCM | Sydney | RSICD |
|---|---|---|---|
| zero-shot | 0.1364 | 0.0672 | 0.0812 |
| linear probe (0.62M) | 0.3119 | 0.3266 | 0.0730 |
| LoRA A+B, lr 1e-4 (2.36M) | 0.6677 | 0.7488 | 0.1422 |
| **LoRA A+B+C+D, lr 1e-3 (5.90M, 2.57%)** | **2.6406** | **1.3404** | **0.5856** |
| full fine-tuning (224M) | 3.6663 | 2.0376 | 0.9850 |

LoRA adapter checkpoint 23.6 MB vs 895.9 MB (full; the merged deployment has
the full backbone size), peak training memory 3.09 GB vs 5.43 GB. Few-shot on
UCM shows no LoRA advantage at 1-10% data; cross-dataset transfer drops 52-95%;
1-epoch adaptation recovers 85% for RSICD->UCM only. Reference-free metrics
(CLIPScore) are insensitive to repetition errors (ρ = 0.06 with human fluency)
and can rank the weakest system first on UCM.

## Status

- [x] E0 environment and data sanity
- [x] E1 baselines (zero-shot, full FT, linear)
- [x] E2 LoRA main runs (3 datasets x 3 seeds)
- [x] E3 LoRA ablations (placement / rank / lr / head / precision)
- [x] E4 few-shot (UCM 1-50%)
- [x] E5 cross-dataset transfer + E5b target adaptation
- [x] E6 reference-free meta-evaluation (human + perturbation + bias analysis)
- [x] E7 efficiency (train + inference)
- [x] E8 error analysis and qualitative cases
