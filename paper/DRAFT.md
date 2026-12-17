# When Does Parameter-Efficient Fine-Tuning Pay Off for Remote Sensing Image Captioning? A LoRA Study on BLIP-base with Reference-Based and Reference-Free Evaluation

**Fengrui Dong**^1,\*

^1 Shandong Agricultural University, Tai'an, Shandong, China

\* Corresponding author: Fengrui Dong (2787840694@qq.com); ORCID: https://orcid.org/0009-0003-2466-3765

---

## Abstract

Parameter-efficient fine-tuning (PEFT) has become a standard way to adapt
vision-language models to remote sensing (RS) image captioning, but its
accuracy–efficiency trade-off and the reliability of the metrics used to judge
it are rarely examined together. This paper reports a controlled study of LoRA
on a BLIP-base captioner across three public RS benchmarks (UCM-Captions,
Sydney-Captions and RSICD), comparing full fine-tuning, LoRA and a linear
probe under one training and evaluation protocol. Placing adapters on all
decoder self-attention, cross-attention, feed-forward and vision blocks
(configuration A+B+C+D, r = 16, 2.57% trainable parameters) yields test CIDEr
of 2.64, 1.34 and 0.59 on UCM, Sydney and RSICD, against 3.67, 2.04 and 0.99
for full fine-tuning. That is 59–72% of the full-fine-tuning score with 38×
smaller adapter checkpoints and 3.09 GB instead of 5.43 GB of peak training
memory. The same configuration matches full fine-tuning at 1–10% of UCM
training data (differences within seed variance, |ΔCIDEr| ≤ 0.17) and falls
behind at larger fractions, so the gain from LoRA here is memory and storage
rather than data efficiency. On the evaluation side we compare two
reference-free metrics, CLIPScore and a retrieval-based score (ReconRet), with
a single-rater (author) evaluation of 300 captions drawn from 50 UCM images
with system labels hidden and order shuffled, and with a controlled
perturbation test. Reference-based metrics follow human content judgements
closely: candidate Spearman 0.68–0.76 with the overall human score and
0.70–0.72 with the content score, and system Kendall τ = 1.0 on human content
scores (five systems). CLIPScore does less well (0.46–0.50 at candidate level;
ρ = 0.06 with human fluency), changes by only −0.007 when captions are
duplicated while CIDEr falls by 3.29, and ranks zero-shot, the weakest system
by CIDEr and by human content score, first on UCM (τ = −0.11). For RS
captioning model selection, the two reference-free metrics tested here are
therefore best used as diagnostic complements to reference-based scores rather
than as replacements. The protocol, predictions and evaluation package are
released.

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
- **RQ3 (few-shot and transfer).** How does LoRA behave when training data
  are scarce or when a model trained on one dataset is applied to another?

**Contributions.**
1. A controlled LoRA study on BLIP-base across UCM-Captions, Sydney-Captions
   and RSICD with 3 seeds and a fixed evaluation protocol. The decoder
   cross-attention (B) is the main contributor, and A+B+C+D LoRA (2.57% of
   parameters) reaches 72%, 66% and 59% of full-FT CIDEr on the three datasets
   with 38× smaller adapter checkpoints (23.6 MB vs 895.9 MB; after merging,
   the deployed model has the full backbone size).
2. A few-shot and transfer analysis that maps where the efficiency advantage
   stops. On UCM, LoRA matches full fine-tuning at 1–10% of the training data
   (differences within seed variance) and falls behind at 25–50%; in
   cross-dataset transfer, source models lose 52–95% of their in-domain CIDEr,
   and one epoch of target adaptation recovers 85% of the in-domain mean on the
   easier target (UCM) but not on RSICD.
3. A reference-free meta-evaluation with a single-rater (author) evaluation of
   300 captions (50 UCM images; system labels hidden, order shuffled) and a
   controlled perturbation test. Of the two reference-free metrics tested
   (CLIPScore and ReconRet), CLIPScore is blind to repetition and fluency errors
   (ρ = 0.06 with human fluency; −0.007 under sentence duplication vs −3.29
   CIDEr) and ranks zero-shot, the weakest system by CIDEr and by human content
   score, first on UCM (Kendall τ = −0.105 vs human content scores;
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
Unfreezing the MLM output head (`text_decoder.cls.predictions`) adds 0.62M
for 2.84% in total: its dense transform, LayerNorm and output bias become
trainable, while the 23.4M word-embedding projection is tied to the input
embeddings and stays frozen.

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
(Qu et al., 2016); see Section 7), RSICD (8734/1094/1093; official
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
On all three datasets the five configurations fall in the same order:
zero-shot, linear probe, LoRA A+B (lr 1e-4), LoRA A+B+C+D (lr 1e-3) and full
fine-tuning. On UCM the test CIDEr values are 0.136, 0.312, 0.668,
**2.641 ± 0.160** and 3.666 ± 0.031. The 3-seed mean gap between LoRA and full
FT is 1.026 CIDEr (seed-42 pair: 0.812, 95% CI 0.626–1.009, paired bootstrap
p = 0.001). Sydney gives 0.067, 0.327, 0.749, **1.340 ± 0.267** and
2.038 ± 0.155 (mean gap 0.697; seed-42 pair 0.270, 95% CI −0.045 to 0.563,
p = 0.088, n = 58 test images), and RSICD 0.081, 0.073, 0.142,
**0.586 ± 0.168** and 0.985 ± 0.016 (mean gap 0.399). LoRA thus meets our a
priori criterion (gap ≤ 1.5 CIDEr, ≤ 5% trainable parameters) on all three
datasets at 2.57% of parameters and with adapter checkpoints 38× smaller. The
linear probe stays close to zero-shot on RSICD (0.073 vs 0.081), which
indicates that adapting only the output head is not enough to align vision and
language features.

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
**Placement** (r = 16, lr 5e-4). Test CIDEr rises from 0.660 (A) to 1.190 (B),
1.474 (A+B), 1.987 (A+B+C) and 2.522 (A+B+C+D). Cross-attention (B) is the
single most useful group, and the text FFN (C) and vision blocks (D) each add
about 0.5 CIDEr. The same order holds at lr 1e-3 (A+B 1.963, A+B+C 2.316,
A+B+C+D 2.823).

**Rank** (A+B+C+D, α = 2r, lr 5e-4). r = 4 gives 1.539, r = 8 gives 1.838,
r = 16 gives 2.522, r = 32 gives 2.451 and r = 64 gives 2.307; r = 32 already
exceeds the 5% budget (5.003%). At lr 1e-3, r = 8 reaches 2.462 against 2.823
for r = 16, so rank 16 is the best trade-off.

**Learning rate** (A+B+C+D, r = 16). 3e-4 gives 2.023, 5e-4 gives 2.522,
1e-3 gives 2.823, 1.5e-3 gives 2.552 and 2e-3 gives 2.647. LoRA needs a
learning rate an order of magnitude above full fine-tuning (1e-3 vs 2e-5); at
1e-4, the setting we started from, it reaches only 0.67 CIDEr on UCM.

**MLM head and precision.** Unfreezing the output head did not improve results
(lr 2e-4 with head: 1.249 CIDEr; lr 5e-4 with head: best validation 1.870
before dropping to 0.36). bf16 and fp16 were equivalent (validation 2.399 vs
2.394).

### 5.3 Few-shot (Table 4, UCM)
With 1% (17 images), 5%, 10%, 25% and 50% of the UCM training data, LoRA
A+B+C+D reaches 0.697, 1.135, 1.684, 1.807 and 2.367 CIDEr, against 0.668,
1.305, 1.629, 2.314 and 3.287 for full fine-tuning. The LoRA−full differences
are +0.03, −0.17, +0.06, −0.51 and −0.92. Up to 10% of the data they stay
within seed variance and have no consistent sign; from 25% on, full fine-tuning
clearly leads. Seed variance is also larger for LoRA at small data (sd up to
0.44). In our setting, then, LoRA's benefit is memory and storage efficiency
rather than data efficiency. The linear probe falls to 0.21 CIDEr at 25–50% of
the data with repetitive outputs.

### 5.4 Cross-dataset transfer and light adaptation (Tables 5 and 5b)
Zero-shot transfer from a model trained on another dataset retains only 5–48%
of the source model's in-domain CIDEr (seed-42 in-domain values: UCM 2.823,
Sydney 1.597, RSICD 0.706). UCM→Sydney LoRA, for instance, reaches 0.276
against 2.823 in-domain, and RSICD→UCM 0.341 against 0.706. Even so, all 12
transfer settings stay at or above the target zero-shot baseline (0.341 vs
0.136 on UCM), although the margin is small for Sydney→RSICD (0.085 vs 0.081).
Full-FT source models transfer slightly better than LoRA ones, by 0.03–0.09
CIDEr. One epoch of target-domain LoRA adaptation at lr 1e-3 recovers 85% of
the 3-seed in-domain LoRA mean for RSICD→UCM (0.341 → 2.249 against 2.641; 80%
of the seed-42 value 2.823), but not for UCM→RSICD (0.147 → 0.159 after one
epoch, 0.141 after three). With lr 1e-4 the same single epoch amounts to too
few updates and lowers CIDEr in both directions, so light adaptation pays off
only on the easier target domain.

### 5.5 Human evaluation and reference-free metrics (Tables 6 and 6b–6d)
Human scores come from a single rater (the author) on 50 images × 6
candidates, 300 captions in total, with system labels hidden and order
shuffled; all 300 were scored and 181 free-text notes recorded. Full
fine-tuning averages 4.88 (relevance 4.96, accuracy 4.94, fluency 4.74) and
LoRA A+B+C+D 4.74 (4.94, 4.70, 4.58). Zero-shot follows at 3.74 (3.20, 3.24,
4.78), then LoRA A+B at 3.34 and the linear probe at 3.30 (fluency 2.42); the
mismatch negative sits at 2.42 (content 1.20). The negative is clearly
separated from all systems, indicating that the rater penalised content
mismatches as instructed.

At candidate level (n = 300), Spearman correlation with the human average is
0.756 for CIDEr, 0.678 for BLEU-4, 0.677 for ROUGE-L and 0.501 for CLIPScore.
Against the human content score (relevance plus accuracy) the values are 0.720
for BLEU-4, 0.699 for CIDEr, 0.696 for ROUGE-L and 0.462 for CLIPScore.
CLIPScore correlates with relevance (0.506) and accuracy (0.444) but not with
fluency (0.061, p = 0.29).

At system level, Kendall τ against human content scores is 1.000 (p = 0.017)
for CIDEr, BLEU-4 and ROUGE-L, and −0.105 (p = 0.80) for CLIPScore, which
ranks zero-shot first (0.750 against 0.727 for full FT on the 50-image
subset). Against the total human score, which includes fluency, the reference
metrics drop to τ = 0.40 while CLIPScore rises to 0.53. The difference comes
from zero-shot captions that are fluent but thin on content.

Across the full system pool (12 UCM, 10 Sydney and 10 RSICD evaluated
systems), system-level agreement between CLIPScore and CIDEr is strongly
dataset-dependent: Spearman 0.427 on UCM, 0.855 on Sydney and 0.927 on RSICD,
and 0.559, 0.770 and 0.952 for MRR. On the full UCM test split, zero-shot ranks
last by CIDEr (0.136) but first by CLIPScore (0.753). A length and repetition
control on the 300 candidates shows that candidate-level CLIPScore is almost
uncorrelated with caption length (ρ = 0.022) and repetition (ρ = −0.092).
Controlling for both, the partial Spearman between CLIPScore and human content
drops from 0.462 to 0.399, and stratified correlations are 0.50, 0.54 and 0.36
for short, medium and long captions. In the 50-image subset, zero-shot has the
shortest captions (9.2 words) and the highest CLIPScore (0.750), while the
linear probe produces 25.4-word repetitive captions (repeated-bigram share
0.36) and still scores 0.691.

In the perturbation test, run on the same UCM predictions, CIDEr falls from
3.635 to 0.346 under sentence duplication (−3.29) and to 1.197 under truncation
(−2.44), while CLIPScore moves only from 0.7244 to 0.7177 (−0.007) and 0.6880
(−0.036), and MRR is essentially unchanged under duplication (0.2525 → 0.2510).
CLIPScore and MRR do respond to mismatch (0.555 and 0.024) and to template
captions (0.631 and 0.028), but the reference-free drop is far smaller than
that of CIDEr.

### 5.6 Efficiency (Tables 7 and 7b)
LoRA A+B+C+D trains with 5.90M trainable parameters (2.57%), 3.09 GB peak GPU
memory against 5.43 GB for full FT, and a 23.6 MB adapter checkpoint against
895.9 MB (38×). The adapter file is what training stores; after
`merge_and_unload` the deployed model has the full backbone size and inference
latency close to full fine-tuning. On UCM, LoRA costs 46.9 s/epoch against
54.0 s/epoch for full FT, and on RSICD 258 against 208 s/epoch. Inference on
UCM (100 images, batch 16) takes 45.8 ms/image for zero-shot, 49.5 for full
FT, 80.4 for unmerged LoRA, 52.9 for merged LoRA and 60.8 for the linear
probe. Merging therefore removes the inference overhead; left unmerged, LoRA
is about 1.6× slower.

### 5.7 Error profile (Table 8)
On UCM, LoRA A+B+C+D predictions are close to full FT in length (14.5 vs 12.5
words), token F1 (0.671 vs 0.708), scene-word coverage (0.967 vs 0.971) and
color coverage (0.609 vs 0.565). The two weakest configurations fail in
different ways: LoRA A+B and the linear probe produce long repetitive captions
(22.5 and 25.8 words, repeated 2-gram share 0.101 and 0.350), and the human
notes agree (linear: 43/50 candidates flagged for repetition and 21/50 for
grammar; LoRA A+B: 18/50 repetition, 15/50 wrong scene, 11/50 hallucination).
On RSICD, full-FT predictions average 11.2 words against 12.4 in the
references, and the test references are more dispersed (LOO-CIDEr 3.49 vs 4.63
on validation).

## 6. Discussion

1. **LoRA is an effective substitute for full fine-tuning at 2.57% of the
   parameters.** It reaches 72%, 66% and 59% of full-FT CIDEr on UCM, Sydney
   and RSICD, with 38× smaller adapter checkpoints and lower training memory.
   The residual gap of 0.40–1.03 CIDEr fits the reduced capacity of low-rank
   updates on small, template-heavy datasets.
2. **Cross-attention adapters matter most.** With adapters on self-attention
   only (A), LoRA stays far behind (0.660 vs 2.522 at lr 5e-4); the FFN and
   vision blocks contribute steadily, and rank 16 is sufficient, since larger
   ranks either overfit or exceed the budget.
3. **Learning rate is the dominant hyper-parameter for LoRA**, more important
   than placement or rank: moving from 1e-4 to 1e-3 changes UCM CIDEr from 0.67
   to 2.82.
4. **Reference-based metrics remain the safer choice for model selection.**
   CLIPScore ignores fluency and repetition errors and ranks zero-shot, the
   weakest system by CIDEr and human content score, first on UCM; ReconRet
   responds to gross mismatch but is nearly blind to duplication.
   Reference-based metrics agree with human content judgements (τ = 1.0 on five
   systems). We recommend reporting CLIPScore and ReconRet as diagnostic
   complements, together with length and repetition controls.
5. **Where the efficiency case is strongest.** LoRA's advantage in our setting
   lies in memory and storage. At 1–10% of UCM data it matches full fine-tuning,
   and from 25% on full fine-tuning leads; transfer is limited in both
   directions, and light target adaptation helps mainly on the easier target.
   Reporting zero-shot and full-FT baselines under the same protocol makes PEFT
   claims easier to compare.
6. **Comparability notes.** The LoRA configuration was chosen on UCM seed-42
   test CIDEr (Section 3.3), and absolute scores depend on tokenization
   (Section 5.1); both matter when our numbers are set against the literature.

## 7. Limitations
- Human evaluation uses a single rater (the author) on a 50-image UCM subset
  with system labels hidden and order shuffled; inter-rater agreement was not
  measured, and a second rater or a Sydney/RSICD extension would strengthen
  reliability.
- The LoRA placement, rank and learning rate were selected on UCM seed-42 test
  CIDEr (Table 3), so the LoRA results in Table 2 carry a small optimistic
  bias; a strict protocol would select these hyper-parameters on a validation
  split.
- Absolute metric values depend on tokenization and scorer version: our
  case-preserving, punctuation-detached normalization gives UCM full-FT CIDEr
  of 3.64 against 4.34 with the official COCO-caption PTB tokenizer (seed 42),
  and RSICD 0.97 against 0.94. Values are therefore not directly comparable to
  papers using a different tokenization or metric implementation, although
  rankings and LoRA–full gaps are stable across both pipelines.
- Only two reference-free metrics (CLIPScore and ReconRet) were tested; learned
  metrics such as PAC-S, FLEUR, BRIDGE or CAMScore may behave differently, and
  ReconRet requires paired test data (Section 3.4).
- The Sydney-Captions mirror has 613 images (497/58/58) against 889 in the
  original release, and RSICD test references are more dispersed than
  validation references, so absolute test CIDEr values are not comparable
  across split conventions.
- Model selection uses validation CIDEr (greedy) with 3 seeds; small-data
  settings show optimistic bias and large seed variance for LoRA.
- Only BLIP-base and LoRA are studied; other backbones (e.g., larger VLMs) and
  PEFT families (adapters, prompt tuning) are left for future work.

## 8. Conclusions
LoRA on BLIP-base offers an efficient route to strong remote sensing image
captioning. With adapters on all decoder and vision blocks (r = 16, lr 1e-3)
it recovers 59–72% of full fine-tuning CIDEr at 2.57% of the parameters and
1/38 of the adapter checkpoint size, and at 1–10% of UCM training data it
matches full fine-tuning within seed variance. Its advantage in this setting
is memory and storage rather than data efficiency or transfer. On the
evaluation side, a single-rater (author) evaluation of 300 captions with hidden
labels and a perturbation test shows that the two reference-free metrics tested
here (CLIPScore and ReconRet) miss fluency and repetition errors and can rank
the weakest system first; reference-based evaluation therefore remains
necessary for RS captioning model selection, with reference-free scores as
diagnostic complements.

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

### Use of AI-assisted technologies
During the preparation of this work the author used an AI assistant solely for language polishing and copy-editing of the manuscript. The author reviewed and edited all content and takes full responsibility for the content of the publication.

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
