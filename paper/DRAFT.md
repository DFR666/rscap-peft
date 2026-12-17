# When Does Parameter-Efficient Fine-Tuning Pay Off for Remote Sensing Image Captioning? A LoRA Study on BLIP-base with Reference-Based and Reference-Free Evaluation

**Fengrui Dong**^1,\*

^1 Shandong Agricultural University, Tai'an, Shandong, China

\* Corresponding author: Fengrui Dong (2787840694@qq.com); ORCID: https://orcid.org/0009-0003-2466-3765

---

## Abstract

Parameter-efficient fine-tuning (PEFT) is increasingly used to adapt
vision-language models to remote sensing (RS) image captioning, yet it is
rarely evaluated on both accuracy and evaluation reliability. We present a
controlled study of LoRA on a BLIP-base captioner across three public RS
captioning benchmarks (UCM-Captions, Sydney-Captions, RSICD) and three training
regimes: full fine-tuning, LoRA, and a linear probe. LoRA on all decoder
self-attention, cross-attention, feed-forward and vision blocks (A+B+C+D, r=16,
2.57% trainable parameters) reaches test CIDEr of 2.64/1.34/0.59 on
UCM/Sydney/RSICD versus 3.67/2.04/0.99 for full fine-tuning — recovering
59–72% of full fine-tuning CIDEr at 38× smaller adapter checkpoints and
3.09 GB vs 5.43 GB peak training memory — but it brings no few-shot advantage:
at 1–10% of UCM training data LoRA never leads by more than 0.06 CIDEr and
trails by up to 0.17, within seed variance. We further evaluate two
reference-free metrics (CLIPScore and a retrieval-based score, ReconRet)
against a single-rater (author) evaluation of 300 captions from 50 UCM images
with system labels hidden and order shuffled, and a controlled perturbation
test. Reference-based metrics rank candidates and systems consistently with
human content judgements (candidate Spearman 0.68–0.76 with the overall human
score and 0.70–0.72 with the content score, vs 0.46–0.50 for CLIPScore; system
Kendall τ = 1.0 on human content scores), whereas CLIPScore is insensitive to
fluency/repetition errors (ρ = 0.06 with human fluency; −0.007 CLIPScore change
under sentence duplication vs −3.29 CIDEr) and ranks zero-shot — the weakest
system by CIDEr and by human content score — first on UCM (τ = −0.11). The two
reference-free metrics tested here are not yet a substitute for
reference-based evaluation in RS captioning model selection, and we release
the protocol, predictions and evaluation package.

**Keywords:** remote sensing image captioning; parameter-efficient fine-tuning; LoRA; vision-language model; BLIP; reference-free evaluation; CLIPScore; human evaluation

---

## 1. Introduction

Remote sensing image captioning (RSIC) aims to describe the content of
overhead imagery in natural language and underpins image retrieval, disaster
reporting and map annotation. Recent RS captioners are increasingly built on
large vision-language backbones (e.g., BLIP, CLIP-based adapters), for which
full fine-tuning is expensive in memory and storage. Parameter-efficient
fine-tuning (PEFT), especially LoRA, is a natural remedy, and a growing number
of RS papers report LoRA-style adaptation results. However, three questions
remain open for RS captioning:

- **RQ1 (accuracy–efficiency trade-off).** How close can LoRA get to full
  fine-tuning on RS captioning benchmarks, and which modules should receive
  adapters?
- **RQ2 (evaluation reliability).** Can reference-free metrics (CLIPScore,
  retrieval-based scores) replace reference-based metrics (CIDEr, BLEU-4,
  ROUGE-L) for model selection in this low-resource setting?
- **RQ3 (few-shot and transfer).** Does LoRA live up to its few-shot and
  cross-dataset promises on RS captioning data?

**Contributions.**
1. A controlled LoRA study on BLIP-base across UCM-Captions, Sydney-Captions
   and RSICD with 3 seeds and a fixed evaluation protocol; we identify the
   decoder cross-attention (B) as the main contributor, and show that
   A+B+C+D LoRA (2.57% parameters) reaches 72%/66%/59% of full-FT CIDEr on the
   three datasets while reducing the adapter checkpoint size 38× (23.6 MB vs
   895.9 MB; after merging, the deployed model has the full backbone size).
2. A negative few-shot result: on UCM, LoRA has no advantage over full
   fine-tuning at 1–10% training data (it never leads by more than 0.06 CIDEr
   and trails by up to 0.17), and a cross-dataset study showing that transfer
   drops 52–95% relative to the source model's in-domain CIDEr, with 1-epoch
   target adaptation recovering 85% of the in-domain mean only on the easier
   target (UCM).
3. A reference-free meta-evaluation with a single-rater (author) evaluation of
   300 captions (50 UCM images; system labels hidden, order shuffled) and a
   controlled perturbation test showing that, of the two reference-free metrics
   tested (CLIPScore and ReconRet), CLIPScore is blind to repetition/fluency
   errors (ρ = 0.06 with human fluency; −0.007 under sentence duplication vs
   −3.29 CIDEr) and ranks zero-shot — the weakest system by CIDEr and by human
   content score — first on UCM (Kendall τ = −0.105 vs human content scores;
   reference-based metrics reach τ = 1.0).
4. Released code, predictions, human-evaluation package and all result tables
   for reproducibility.

## 2. Related work

**Remote sensing image captioning.** Early RS captioners used template- or
retrieval-based pipelines, and the field was reshaped by three public
benchmarks with fixed train/val/test splits and five references per image:
UCM-Captions and Sydney-Captions (Qu et al., 2016) and RSICD (Lu et al.,
2018). CNN-RNN and attention-based captioners became the standard baselines on
these datasets. More recent work builds on vision-language pre-training:
RS5M/GeoRSCLIP (Zhang et al., 2023) adapts CLIP to remote sensing at scale,
RSGPT (Hu et al., 2023), SatBLIP (Wu et al., 2026) and BRSIC (Zhou et al., 2025) evaluate large vision-language
models with supervised fine-tuning, and RS-MoE (Lin et al., 2024) couples a mixture-of-
experts LLM with LoRA for RS captioning and VQA. These systems target 1B-13B
backbones and rely on large caption corpora or pseudo-labels; small backbones
(150-250M) and systematic PEFT ablations on the classic benchmarks remain
underexplored.

**Parameter-efficient fine-tuning.** Adapters, prefix/prompt tuning and LoRA
(Hu et al., 2022) reduce trainable parameters by orders of magnitude. LoRA
adds low-rank updates to selected weight matrices and has been widely adopted
through libraries such as PEFT (Mangrulkar et al., 2022). In vision-language
work, PixLore (Bonilla-Salvador et al., 2023) applies LoRA to BLIP-2 (Li et al., 2023) for rich captioning, RSAdapter
(Wang and Ghamisi, 2023) uses adapters for RS visual question answering, and AeroLite (Zi et al., 2025)
combines 1-3B LLMs with two-stage LoRA for aerial captioning. However, the
effect of *where* adapters are placed (self-attention, cross-attention, FFN,
vision blocks), rank, learning rate, few-shot behavior and transferability
has not been systematically measured for RS captioning at the 224M scale.

**Image captioning evaluation.** Reference-based metrics - BLEU (Papineni et
al., 2002), ROUGE-L (Lin, 2004), METEOR (Banerjee and Lavie, 2005), CIDEr
(Vedantam et al., 2015) and SPICE (Anderson et al., 2016) - are the default in
RS captioning. Reference-free metrics such as CLIPScore (Hessel et al., 2021),
TIGEr (Jiang et al., 2019), PAC-S (Sarto et al., 2023) and more recent learned
metrics (FLEUR, Lee et al., 2024; HICEScore, Zeng et al., 2024; BRIDGE, Sarto et al., 2024; CAMScore, Cui et al., 2025; Pearl, Hirano et al., 2025) correlate with
human judgements in general-domain captioning. For remote sensing, the ReconScore metric
(Chen et al., 2026) proposes a reference-free metric and uses it to question the value of
fine-tuning large models, and RICapBench (Wang et al., 2026) / DescribeEarth (Li et al., 2025) build
finer-grained evaluation benchmarks. Yet there is little evidence on whether
existing reference-free metrics can act as *model-selection proxies* for
small, PEFT-tuned RS captioners, and whether they are robust to the
repetition, template and fluency errors that are common in low-resource
training. Our work addresses this gap with a single-rater (author) evaluation
with hidden system labels and a controlled perturbation test rather than
proposing another metric.

## 3. Methods

### 3.1 Backbone and task
We use BLIP-base (Li et al., 2022; `blip-image-captioning-base`, 224M
parameters): a ViT-B/16 image encoder and a 12-layer BERT-style text decoder
with a causal LM head.
Given an image resized to 256×256, the model generates a caption
auto-regressively (max 30 new tokens; beam size 3 at test, greedy on
validation).

### 3.2 LoRA placement
LoRA (rank r, scale α, dropout 0.05) is injected into four module groups:
- **A**: text-decoder self-attention `query/key/value/output` projections;
- **B**: text-decoder cross-attention `query/key/value/output`;
- **C**: text-decoder feed-forward `fc1/fc2`;
- **D**: vision-encoder `query/key/value` and `fc1/fc2`.

All backbone weights are frozen; only LoRA parameters (and, when `train_head`
is enabled, the non-embedding parameters of the MLM output head) are trainable.
With r=16, α=32, A and B have 1.18M trainable parameters each, A+B 2.36M,
A+B+C 3.83M and A+B+C+D 5.90M. Percentages are trainable parameters over the
total size of the adapted model (backbone plus adapters): 1.04%, 1.68% and
2.57%, i.e. 5.90M of 229.9M for A+B+C+D (2.63% of the 224M backbone alone).
Unfreezing the MLM output head (`text_decoder.cls.predictions`) adds 0.62M —
its dense transform, LayerNorm and output bias; the 23.4M word-embedding
projection is tied to the input embeddings and stays frozen — for 2.84% in
total.

### 3.3 Training protocol
We optimize all models with AdamW for 15 epochs using a cosine schedule with 5%
warmup, a batch size of 8 with gradient accumulation 4 (effective batch 32),
and fp16 mixed precision. The learning rate is 1e-3 for LoRA (weight decay
0.01), 2e-5 for full fine-tuning (weight decay 0.05) and 1e-4 for the linear
probe, which trains only the 0.62M-parameter MLM head. We keep the checkpoint
with the best validation CIDEr under greedy decoding (early-stopping patience
15, never reached within 15 epochs) and evaluate it on the test split with beam
size 3. Every configuration is run with three seeds (42, 1024, 2026) and we
report mean ± sd.

The placement, rank and learning-rate ablations in Section 5.2 (Table 3) are
single-seed runs (seed 42) scored on the UCM test split, and the final LoRA
configuration (A+B+C+D, r=16, lr 1e-3) was selected on that basis. The LoRA
results in Table 2 may therefore be mildly optimistic compared with a
validation-selected configuration; the full-fine-tuning, linear-probe and
LoRA A+B configurations were fixed before the test evaluation.

### 3.4 Metrics and tokenization
Reference-based metrics (BLEU-4, ROUGE-L, CIDEr) are computed with
pycocoevalcap after a pure-Python PTB-style normalization that detaches
punctuation and preserves case. This differs from the COCO-caption default
(Stanford PTBTokenizer), which lowercases and removes punctuation; Section 5.1
reports a cross-check with that official pipeline and Section 7 discusses the
comparability of absolute values. CLIPScore is computed with CLIP ViT-B/32
(Radford et al., 2021; 2.5·max(cos,0), 224 input, no prompt prefix). ReconRet is
a retrieval-based score: each caption is matched against all images of the test
split and scored by the rank of its ground-truth image (MRR, Recall@1/5/10).
ReconRet therefore uses the ground-truth image–caption pairing of the test
set: it needs no reference caption, but it does require paired test data and is
not a purely image-only reference-free metric. Gallery size differs per
dataset, so R@k is only compared within a dataset.

### 3.5 Human evaluation protocol
For UCM we sample 50 test images (seed 2026) and, for each image, 6 candidate
captions: one from each of zero-shot, linear probe, LoRA A+B, LoRA A+B+C+D and
full fine-tuning, plus one mismatch negative (the caption of a different image
from full FT). Candidate order is shuffled per image and system identity is
hidden. The author served as the single rater, scoring relevance, accuracy and
fluency on 1–5 scales independently (1 = completely wrong/unreadable, 5 = fully
correct and natural) without access to system labels; the mismatch negative
serves as a quality check. All 300 candidates were scored and 181 free-text
notes were recorded; inter-rater agreement was not measured (Section 7).

## 4. Experimental setup

### 4.1 Datasets
UCM-Captions (1680/210/210 images), Sydney-Captions (497/58/58; the public
mirror contains 613 images, whereas the original release reported 889 images
(Qu et al., 2016) — a limitation we note), RSICD (8734/1094/1093; official
`dataset_rsicd.json` captions, deduplicated, no cross-split leakage). Each image
has 5 reference captions (Table 1). Note that RSICD test captions are longer
(12.4 words on average vs 11.2 predicted by our full-FT model) and more
dispersed than validation captions: leave-one-out CIDEr among references is
7.42 / 4.63 / 3.49 on train / val / test (computed with our tokenization), and
the mean pairwise Jaccard overlap between the five references of an image falls
from 0.92 (train) to 0.83 (val) and 0.82 (test), confirming that the test
references are intrinsically more diverse. This explains why absolute test
scores are lower than validation scores for all methods.

### 4.2 Implementation details
All experiments run on a single NVIDIA RTX 4060 Laptop GPU (8 GB) with
PyTorch 2.6.0 (CUDA 12.4), transformers 5.20.2, PEFT and pycocoevalcap.
Training uses mixed precision (fp16), batch size 8 with gradient accumulation
4, and 15 epochs with cosine decay; wall-clock time per epoch and peak memory
are reported in Table 7. Models are selected on validation CIDEr (greedy) and
evaluated on the test split with beam size 3 (max 30 new tokens).

## 5. Results

### 5.1 Main results (Table 2)
On all three datasets the ordering is consistent:
zero-shot < linear probe < LoRA A+B (lr 1e-4) < LoRA A+B+C+D (lr 1e-3) < full FT.
UCM: 0.136 / 0.312 / 0.668 / **2.641 ± 0.160** / 3.666 ± 0.031 CIDEr; the
3-seed mean LoRA–full gap is 1.026 (seed-42 pair: 0.812, 95% CI 0.626–1.009,
paired bootstrap p = 0.001). Sydney: 0.067 / 0.327 / 0.749 /
**1.340 ± 0.267** / 2.038 ± 0.155 (mean gap 0.697; seed-42 pair: 0.270, 95% CI
−0.045 to 0.563, p = 0.088, n = 58 test images). RSICD: 0.081 / 0.073 / 0.142 /
**0.586 ± 0.168** / 0.985 ± 0.016 (mean gap 0.399). LoRA therefore meets our
a priori criterion (gap ≤ 1.5 CIDEr, ≤ 5% trainable parameters) on all
three datasets, at 2.57% parameters and 38× smaller adapter checkpoints. The
linear probe barely improves over zero-shot on RSICD (0.073 vs 0.081), showing
that adapting only the output head cannot align vision and language features.

**Tokenizer cross-check.** To test whether the choice of tokenization drives
these conclusions, we rescored the seed-42 main-table systems with the official
COCO-caption pipeline (pycocoevalcap with the Stanford PTBTokenizer, which
lowercases and removes punctuation; `scripts/verify_official_scorer.py`).
CIDEr for zero-shot / linear / LoRA A+B / LoRA A+B+C+D / full FT becomes
0.17 / 0.35 / 0.49 / 3.30 / 4.34 on UCM, 0.09 / 0.50 / 0.73 / 1.77 / 2.12 on
Sydney and 0.09 / 0.06 / 0.12 / 0.70 / 0.94 on RSICD. All rankings are
unchanged, and the LoRA–full gap is 1.04 / 0.35 / 0.24 (ours: 0.81 / 0.27 /
0.26). Absolute values shift by up to +0.71 CIDEr on UCM (full FT 4.34 vs
3.64) and by at most −0.03 on RSICD; UCM's high BLEU-4 (0.75 ours, 0.81
official) reflects its template-like captions rather than a scoring artefact.

### 5.2 LoRA ablation (Table 3, UCM seed 42, test CIDEr)
- **Placement** (r=16, lr 5e-4): A 0.660 < B 1.190 < A+B 1.474 < A+B+C 1.987 <
  A+B+C+D 2.522. Cross-attention (B) is the single most useful group; text FFN
  (C) and vision blocks (D) add ~0.5 each. The ordering is unchanged at
  lr 1e-3 (A+B 1.963 < A+B+C 2.316 < A+B+C+D 2.823).
- **Rank** (A+B+C+D, α = 2r, lr 5e-4): r=4 1.539, r=8 1.838, r=16 2.522,
  r=32 2.451, r=64 2.307; r=32 already exceeds the 5% budget (5.003%). At
  lr 1e-3, r=8 reaches 2.462 vs r=16 2.823. Rank 16 is the sweet spot.
- **Learning rate** (A+B+C+D, r=16): 3e-4 2.023, 5e-4 2.522, **1e-3 2.823**,
  1.5e-3 2.552, 2e-3 2.647. LoRA requires an order-of-magnitude larger lr
  than full FT (1e-3 vs 2e-5); at 1e-4 (our initial setting) LoRA reaches only
  0.67 CIDEr on UCM.
- **MLM head**: unfreezing the LM head hurts (lr 2e-4 + head: 1.249 CIDEr;
  lr 5e-4 + head: best val 1.870 then collapses to 0.36). **Precision**:
  bf16 ≈ fp16 (val 2.399 vs 2.394).

### 5.3 Few-shot (Table 4, UCM)
With 1% (17 images) / 5% / 10% / 25% / 50% of the training data, LoRA ABCD
reaches 0.697 / 1.135 / 1.684 / 1.807 / 2.367 CIDEr versus 0.668 / 1.305 /
1.629 / 2.314 / 3.287 for full fine-tuning. The LoRA−full difference is
+0.03 / −0.17 / +0.06 / −0.51 / −0.92: at ≤10% data the differences are within
seed variance and show no consistent direction, whereas at ≥25% full FT clearly
overtakes LoRA. LoRA also shows
much larger seed variance at small data (sd up to 0.44). We therefore find no
few-shot advantage for LoRA on UCM; its benefit in our setting is memory and
storage efficiency, not data efficiency. The linear probe degrades at 25–50%
(0.21 CIDEr) with repetitive outputs.

### 5.4 Cross-dataset transfer and light adaptation (Tables 5 and 5b)
Zero-shot transfer from a model trained on another dataset drops 52–95%
relative to the source model's in-domain CIDEr (seed-42 in-domain values:
UCM 2.823, Sydney 1.597, RSICD 0.706; e.g., UCM→Sydney LoRA 0.276 vs 2.823,
RSICD→UCM 0.341 vs 0.706), yet all 12 transfer settings remain at or above the
target zero-shot baseline (e.g., 0.341 vs 0.136 on UCM), although the margin is
small for Sydney→RSICD (0.085 vs 0.081). Full-FT source models transfer
slightly better than LoRA ones (by 0.03–0.09 CIDEr). One epoch of target-domain
LoRA adaptation (lr 1e-3) recovers 85% of the 3-seed in-domain LoRA mean for
RSICD→UCM (0.341 → 2.249 vs 2.641; 80% of the seed-42 value 2.823), but not for
UCM→RSICD (0.147 → 0.159 at 1 epoch, 0.141 at 3 epochs); lr 1e-4 with one
epoch is too few steps and degrades both directions. Light adaptation is thus
effective on the easier target domain only.

### 5.5 Human evaluation and reference-free metrics (Tables 6 and 6b–6d)
Human scores (single rater — the author; 50 images × 6 candidates, 300
captions, system labels hidden and order shuffled; all 300 scored, 181
free-text notes): full FT 4.88 average (relevance 4.96 / accuracy 4.94 /
fluency 4.74), LoRA A+B+C+D 4.74 (4.94 / 4.70 / 4.58), zero-shot 3.74
(3.20 / 3.24 / 4.78), LoRA A+B 3.34, linear 3.30 (fluency 2.42), mismatch
negative 2.42 (content 1.20). The negative is clearly separated from all
systems, indicating that the rater penalised content mismatches as instructed.

Candidate-level Spearman with the human average (n = 300): CIDEr 0.756,
BLEU-4 0.678, ROUGE-L 0.677, CLIPScore 0.501. Against the human content score
(relevance+accuracy), BLEU-4 0.720, CIDEr 0.699, ROUGE-L 0.696, CLIPScore 0.462.
CLIPScore correlates with relevance (0.506) and accuracy (0.444) but not with
fluency (0.061, p = 0.29).

System-level Kendall τ against human content scores: CIDEr, BLEU-4 and ROUGE-L
all τ = 1.000 (p = 0.017); CLIPScore τ = −0.105 (p = 0.80) because it ranks
zero-shot first (0.750 vs 0.727 for full FT on the 50-image subset). Against
the total human score
(which includes fluency), reference metrics drop to τ = 0.40 and CLIPScore
rises to 0.53 — the difference is driven by zero-shot's fluent but
content-poor captions.

Across the full system pool (12 UCM / 10 Sydney / 10 RSICD evaluated
systems), system-level agreement between CLIPScore and CIDEr is strongly
dataset-dependent: Spearman 0.427 (UCM), 0.855 (Sydney), 0.927 (RSICD); for
MRR 0.559 / 0.770 / 0.952. On the full UCM test split, zero-shot ranks last by
CIDEr (0.136) but first by CLIPScore (0.753). A length/repetition control
analysis on the 300 candidates shows that candidate-level CLIPScore is almost
uncorrelated with caption length (ρ = 0.022) and repetition (ρ = −0.092);
controlling for both, the partial Spearman between CLIPScore and human content
drops from 0.462 to 0.399, and stratified correlations are 0.50 / 0.54 / 0.36
for short / medium / long captions. In the 50-image subset, zero-shot has the
shortest captions (9.2 words) and the highest CLIPScore (0.750), while linear
produces 25.4-word repetitive captions (repeated-bigram share 0.36) yet still
scores 0.691.

Perturbation test (same UCM predictions, controlled corruptions): CIDEr
drops from 3.635 to 0.346 under sentence duplication (−3.29) and to 1.197
under truncation (−2.44), while CLIPScore changes only from 0.7244 to 0.7177
(−0.007) and 0.6880 (−0.036), and MRR is essentially unchanged under
duplication (0.2525 → 0.2510). CLIPScore and MRR are sensitive to mismatch
(0.555 / 0.024) and template captions (0.631 / 0.028), but the magnitude of
the reference-free drop is far smaller than that of CIDEr.

### 5.6 Efficiency (Tables 7 and 7b)
LoRA A+B+C+D trains with 5.90M trainable parameters (2.57%), 3.09 GB peak GPU
memory (vs 5.43 GB full FT) and a 23.6 MB adapter checkpoint (vs 895.9 MB,
38×). The adapter file is what is stored during training; after
`merge_and_unload` the deployed model has the full backbone size, and its
inference latency is close to full FT (below). On
UCM, LoRA costs 46.9 s/epoch vs 54.0 s/epoch for full FT; on RSICD 258 vs
208 s/epoch. Inference latency (UCM, 100 images, batch 16): beam-3
45.8 ms/image (zero-shot), 49.5 (full), 80.4 (LoRA before merging), 52.9
(LoRA after `merge_and_unload`), 60.8 (linear). LoRA therefore adds no
inference cost once merged, but is ~1.6× slower if left unmerged.

### 5.7 Error profile (Table 8)
On UCM, LoRA A+B+C+D predictions are close to full FT in length (14.5 vs
12.5 words), token F1 (0.671 vs 0.708), scene-word coverage (0.967 vs 0.971)
and color coverage (0.609 vs 0.565). The weak baselines fail differently:
LoRA A+B and linear produce long repetitive captions (22.5 / 25.8 words,
repeated 2-gram share 0.101 / 0.350), which the human notes confirm (linear:
43/50 candidates flagged for repetition, 21/50 for grammar; LoRA A+B: 18/50
repetition, 15/50 wrong scene, 11/50 hallucination). On RSICD full FT
predictions average 11.2 words vs 12.4 in the references; the test split's
reference set is more dispersed (LOO-CIDEr 3.49 vs 4.63 on val).

## 6. Discussion

1. **LoRA is a strong but not lossless substitute for full FT in RS
   captioning.** At 2.57% parameters it reaches 72%/66%/59% of full-FT CIDEr
   on UCM/Sydney/RSICD, with 38× smaller adapter checkpoints and lower training
   memory. The remaining gap is consistent with the reduced capacity of
   low-rank updates on small, template-heavy datasets.
2. **Cross-attention adapters matter most.** Freezing the cross-attention
   (A-only) leaves LoRA far behind (0.660 vs 2.522 at lr 5e-4); the FFN and
   vision blocks contribute steadily, and rank 16 is sufficient (larger ranks
   overfit or exceed the budget).
3. **Learning rate is the dominant hyper-parameter for LoRA**, more important
   than placement or rank: 1e-4 → 1e-3 changes UCM CIDEr from 0.67 to 2.82.
4. **The two reference-free metrics tested here cannot replace
   reference-based metrics for model selection.** CLIPScore ignores
   fluency/repetition errors and ranks zero-shot — the weakest system by CIDEr
   and human content score — first on UCM; ReconRet is sensitive to gross
   mismatch but nearly blind to duplication. Reference-based metrics agree with
   human content judgements (τ = 1.0 on five systems). We recommend reporting
   CLIPScore and ReconRet only as diagnostic complements, with length /
   repetition controls.
5. **Few-shot and transfer claims need scrutiny.** On UCM LoRA has no
   few-shot advantage; on cross-dataset transfer, light adaptation helps only
   on the easier target. Papers claiming PEFT benefits for RS captioning
   should report full-FT and zero-shot baselines under the same protocol.
6. **Configuration selection and tokenization limit comparability.** The LoRA
   configuration was chosen on UCM seed-42 test CIDEr (Section 3.3), and
   absolute scores depend on the tokenization (Section 5.1); both should be
   kept in mind when comparing our numbers with the literature.

## 7. Limitations
- Human evaluation uses a single rater (the author) on a 50-image UCM subset
  with system labels hidden and order shuffled; inter-rater agreement was not
  measured, and a second rater or a Sydney/RSICD extension would strengthen
  reliability.
- The LoRA placement, rank and learning rate were selected using UCM seed-42
  test CIDEr (Table 3); the LoRA results in Table 2 therefore carry a small
  optimistic bias, and a strict protocol would select these hyper-parameters
  on a validation split.
- Absolute metric values depend on tokenization and scorer version. Our
  case-preserving, punctuation-detached normalization yields UCM full-FT CIDEr
  3.64 versus 4.34 with the official COCO-caption PTB tokenizer (seed 42), and
  RSICD 0.97 versus 0.94; absolute values may therefore not be directly
  comparable to papers using a different tokenization or metric implementation.
  Rankings and LoRA–full gaps are stable across both pipelines.
- Only two reference-free metrics (CLIPScore and ReconRet) were tested; learned
  metrics such as PAC-S, FLEUR, BRIDGE or CAMScore may behave differently, and
  ReconRet requires paired test data (Section 3.4).
- Sydney-Captions mirror has 613 images (497/58/58) versus 889 in the original
  release; results are not directly comparable to papers using the full set.
- RSICD test references are more dispersed than validation references; we
  report both val and test and explain the gap, but absolute test CIDEr values
  are not comparable across split conventions.
- Model selection uses validation CIDEr (greedy) with 3 seeds; small-data
  settings show optimistic bias and large seed variance for LoRA.
- Only BLIP-base and LoRA are studied; other backbones (e.g., larger VLMs) and
  PEFT families (adapters, prompt tuning) are left for future work.

## 8. Conclusions
We presented a controlled evaluation of LoRA for remote sensing image
captioning on three public benchmarks, covering accuracy, ablations, few-shot,
transfer, efficiency, human evaluation and reference-free metrics. LoRA with
adapters on all decoder and vision blocks (r=16, lr 1e-3) recovers 59–72% of
full fine-tuning CIDEr at 2.57% of the parameters and 1/38 of the adapter
checkpoint size, while offering no few-shot advantage on UCM. A single-rater
(author) evaluation of 300 captions with hidden labels and a perturbation test
show that the two reference-free metrics tested here (CLIPScore and ReconRet)
miss fluency and repetition errors and can rank the weakest system first, so
reference-based evaluation remains necessary for RS captioning model selection
in our setting.

## Declarations

### Ethics approval and consent to participate
Not applicable. The only human involvement was the author scoring model-generated captions on public benchmark images; no external participants were recruited and no personal data were collected.

### Consent for publication
Not applicable.

### Availability of data and materials
The code, analysis scripts, evaluation predictions, result tables, figures, the human-evaluation package and the paper materials are publicly available at https://github.com/DFR666/rscap-peft. UCM-Captions, Sydney-Captions and RSICD are publicly available datasets (Qu et al., 2016; Lu et al., 2018); we do not redistribute the images. Trained model checkpoints and raw training logs are not included in the repository because of their size; they can be regenerated with the provided scripts or obtained from the corresponding author on reasonable request.

### Competing interests
The author declares no competing interests.

### Funding
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

### Authors' contributions
F.D. conceived the study, designed and conducted the experiments, analyzed the results, and wrote the manuscript.

### Acknowledgements
The author thanks the developers of the BLIP, PEFT, transformers and pycocoevalcap libraries.

## References

Anderson, P., Fernando, B., Johnson, M., & Gould, S. (2016). SPICE: Semantic propositional image caption evaluation. In *European Conference on Computer Vision (ECCV)*.

Banerjee, S., & Lavie, A. (2005). METEOR: An automatic metric for MT evaluation with improved correlation with human judgments. In *Proceedings of the ACL Workshop on Intrinsic and Extrinsic Evaluation Measures for Machine Translation and/or Summarization* (pp. 65–72).

Bonilla-Salvador, D., Martínez-Sober, M., Vila-Francés, J., Serrano-López, A. J., Rodríguez-Belenguer, P., & Mateo, F. (2023). PixLore: A dataset-driven approach to rich image captioning. *arXiv preprint arXiv:2312.05349*.

Chen, Z., Liu, F., Yao, L., Zhang, C., Ma, Y., & Zhou, W. (2026). Evaluating remote sensing image captions beyond metric biases. *arXiv preprint arXiv:2604.22855*.

Cui, T., Bai, J., Wang, G.-H., Chen, Q.-G., Xu, Z., Luo, W., Zhang, K., & Shi, Y. (2025). Evaluating image caption via cycle-consistent text-to-image generation. *arXiv preprint arXiv:2501.03567*.

Hessel, J., Holtzman, A., Forbes, M., Le Bras, R., & Choi, Y. (2021). CLIPScore: A reference-free evaluation metric for image captioning. In *Proceedings of EMNLP*.

Hirano, S., Wada, Y., Matsuda, K., Otsuki, S., & Sugiura, K. (2025). LLM-free image captioning evaluation in reference-flexible settings. *arXiv preprint arXiv:2512.21582*.

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-rank adaptation of large language models. In *International Conference on Learning Representations (ICLR)*.

Hu, Y., Yuan, J., Wen, C., Lu, X., & Li, X. (2023). RSGPT: A remote sensing vision language model and benchmark. *arXiv preprint arXiv:2307.15266*.

Jiang, M., Wang, Q., Zhang, J., Wang, J., Ge, L., & Lin, H. (2019). TIGEr: Text-to-image grounding for image caption evaluation. In *Proceedings of EMNLP*.

Lee, Y., Park, I., & Kang, M. (2024). FLEUR: An explainable reference-free evaluation metric for image captioning using a large multimodal model. *arXiv preprint arXiv:2406.06004*.

Li, J., Li, D., Xiong, C., & Hoi, S. (2022). BLIP: Bootstrapping language-image pre-training for unified vision-language understanding and generation. In *International Conference on Machine Learning (ICML)*.

Li, J., Li, D., Savarese, S., & Hoi, S. (2023). BLIP-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. In *International Conference on Machine Learning (ICML)*.

Li, K., Jiang, Z., Cao, X., Wang, J., Xiao, Y., Meng, D., & Wang, Z. (2025). DescribeEarth: Describe anything for remote sensing images. *arXiv preprint arXiv:2509.25654*.

Lin, C.-Y. (2004). ROUGE: A package for automatic evaluation of summaries. In *Text Summarization Branches Out (ACL Workshop)* (pp. 74–81).

Lin, H., Hong, D., Ge, S., Luo, C., Jiang, K., Jin, H., & Wen, C. (2024). RS-MoE: A vision-language model with mixture of experts for remote sensing image captioning and visual question answering. *arXiv preprint arXiv:2411.01595*.

Lu, X., Wang, B., Zheng, X., & Li, X. (2018). Exploring models and data for remote sensing image caption generation. *IEEE Transactions on Geoscience and Remote Sensing*, 56(4), 2183–2195.

Mangrulkar, S., Gugger, S., Debut, L., Belkada, Y., Paul, S., & Bossan, B. (2022). PEFT: State-of-the-art parameter-efficient fine-tuning. https://github.com/huggingface/peft

Papineni, K., Roukos, S., Ward, T., & Zhu, W.-J. (2002). BLEU: A method for automatic evaluation of machine translation. In *Proceedings of ACL* (pp. 311–318).

Qu, B., Li, X., Tao, D., & Lu, X. (2016). Deep semantic understanding of high resolution remote sensing image. In *International Conference on Computer, Information and Telecommunication Systems (CITS)* (pp. 1–5). IEEE.

Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. In *International Conference on Machine Learning (ICML)*.

Sarto, S., Barraco, M., Cornia, M., Baraldi, L., & Cucchiara, R. (2023). Positive-augmented contrastive learning for image and video captioning evaluation. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*.

Sarto, S., Cornia, M., Baraldi, L., & Cucchiara, R. (2024). BRIDGE: Bridging gaps in image captioning evaluation with stronger visual cues. *arXiv preprint arXiv:2407.20341*.

Vedantam, R., Zitnick, C. L., & Parikh, D. (2015). CIDEr: Consensus-based image description evaluation. In *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)* (pp. 4566–4575).

Wang, X., Xu, Y., & Tan, K. (2026). RICapBench: A fine-grained visual understanding benchmark dataset for vision-language models in remote sensing. *arXiv preprint arXiv:2611.16413*.

Wang, Y., & Ghamisi, P. (2023). RSAdapter: Adapting multimodal models for remote sensing visual question answering. *arXiv preprint arXiv:2310.13120*.

Wu, X., Cao, S., Li, S., & Gong, J. (2026). SatBLIP: Context understanding and feature identification from satellite imagery with vision-language learning. *arXiv preprint arXiv:2604.14373*.

Zeng, Z., Sun, J., Zhang, H., Wen, T., Su, Y., Xie, Y., Wang, Z., & Chen, B. (2024). HICEScore: A hierarchical metric for image captioning evaluation. *arXiv preprint arXiv:2407.18589*.

Zhang, Z., Zhao, T., Guo, Y., & Yin, J. (2023). RS5M and GeoRSCLIP: A large scale vision-language dataset and a large vision-language model for remote sensing. *arXiv preprint arXiv:2306.11300*.

Zhou, Q., Yang, T., Gao, J., Ni, W., Wu, J., & Wang, Q. (2025). A benchmark for multi-lingual vision-language learning in remote sensing image captioning. *arXiv preprint arXiv:2503.04592*.

Zi, X., Ni, T., Fan, X., Tao, X., Li, J., Braytee, A., & Prasad, M. (2025). AeroLite: Tag-guided lightweight generation of aerial image captions. *arXiv preprint arXiv:2504.09528*.

## Figure legends

- **Fig. 1** (`outputs/figures/fig_train_curves.png`). UCM validation CIDEr curves (3-seed mean ± sd) for full fine-tuning, LoRA A+B+C+D (lr 1e-3) and LoRA A+B (lr 1e-4).
- **Fig. 2** (`outputs/figures/fig_e3_placement.png`). LoRA placement ablation (A/B/AB/ABC/ABCD) at lr 5e-4 and lr 1e-3 (UCM, seed 42, test CIDEr).
- **Fig. 3** (`outputs/figures/fig_e3_rank.png`). Rank ablation (r = 4–64, alpha = 2r) with the 5% parameter-budget boundary.
- **Fig. 4** (`outputs/figures/fig_e3_lr.png`). Learning-rate sweep (2e-4 to 2e-3; 2e-4 uses the MLM head).
- **Fig. 5** (`outputs/figures/fig_e4_fewshot.png`). UCM few-shot curves (LoRA / full FT / linear, 1–50% training data, 3 seeds).
- **Fig. 6** (`outputs/figures/fig_e6_scatter.png`). Candidate-level human score vs CIDEr (ρ = 0.756) and vs CLIPScore (ρ = 0.501), n = 300.
- **Fig. 7** (`outputs/figures/fig_perturb.png`). Perturbation test: relative score change under truncation, duplication, shuffling, mismatch, template and generic captions (CIDEr vs CLIPScore vs MRR).
- **Fig. 8** (`outputs/figures/fig_e8_notes.png`). Human error-note keyword counts per system (UCM, 50 images).

## Tables

Tables 1–9 (with sub-tables 5b, 6b–6d and 7b) are provided in `TABLES.md` (LaTeX version in `TABLES.tex`): Table 1 dataset statistics; Table 2 main results; Table 3 E3 ablations (used for configuration selection); Table 4 E4 few-shot; Table 5 / 5b E5 zero-shot transfer and E5b 1-epoch adaptation; Table 6 / 6b–6d E6 human evaluation, candidate- and system-level agreement and perturbation test; Table 7 / 7b E7 training efficiency and inference latency; Table 8 E8 error/style profile; Table 9 paired-bootstrap significance.

## Supplementary information

Qualitative examples are in `CASES.md`; BibTeX entries are in `references.bib`; experiment records are in `docs/EXPERIMENT_PLAN.md` and `docs/EXPERIMENT_LOG.md`; all predictions and result tables are in the GitHub repository https://github.com/DFR666/rscap-peft.
