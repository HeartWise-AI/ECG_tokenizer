# 05 - Cross-domain analogies: speech/audio, time-series, radiology and document LLMs

Literature sweep 2026-12-21 (written 16:40 ET). Agent 5 of 5. Scope: what worked OUTSIDE cardiology
(2023 to Dec 2026) for "a language model must answer detailed questions about a signal, including a
continuous measurement, a set of 10+ findings, and rare events", mapped onto DeepECG-Tok.

## How to read this note

- **VERIFIED** = I read it in the primary source during this sweep. Two sources were read directly from
  the PDF text (MAIRA-2 Tables B.1 and D.9; RAFT Tables 3 and 4). All other sources were read through
  the web-fetch tool, which returns a model-written extraction of the arXiv HTML page: numbers are as
  extracted, and any cell I quote should be re-opened before manuscript use. Where the extractor
  itself flagged a garbled table I say so.
- **INFERRED** = my mapping, estimate or reasoning; not stated in a source.
- **LOCAL** = something I checked in this repo or on this server (no patient data read; only code,
  docs and probe summary JSONs).
- GPU-day estimates are INFERRED from CONTEXT.md (one Stage-3 epoch = 2-4 days on 2-3 GPUs, so 4-12
  GPU-days; Stage 1 = about 1 day on 2 GPUs per `STEP32_TIME_AXIS_BRIDGE_DESIGN.md`). A "short
  screen" means continuing from the current checkpoint for roughly 20k steps (about 1 GPU-day).
- Expected gains for our model are my estimates, not measurements. None of this has been run.
- Venues and years are from memory or the search listing and were not individually checked; arXiv
  ids are the reliable handle.
- 2026 preprints cited here are unreviewed (same caution as hazard R7): EntangleCodec 2606.02739,
  2606.12199, 2601.01461, LLaSO 2508.15418.

## Local facts that shaped the mapping (LOCAL)

1. MedGemma's tokenizer splits numbers into single digits: `LVEF is 55%` becomes
   `... '▁', '5', '5', '%'`, `QRS 142 ms` becomes `'1','4','2'`. Checked with the cached
   `google/medgemma-4b-it` tokenizer. This is the precondition for the number-token methods (method 2).
2. The tokenizer latent is `z` = (128 channels x 82 time steps), about 122 ms per step; the 12 leads are
   mixed into channels by the conv encoder, so there is no lead axis to tile. `ScalableEncoder` has a
   stride-2 stem, stride-2 stages, then `adaptive_avg_pool1d` to 82: earlier stages exist at a higher
   time resolution than the bridge ever sees (`models/scalable_encoder.py`).
3. Waveform normalisation uses dataset-level per-lead mean/std (`data/ecg_dataset.py`), not per-ECG
   statistics, so absolute amplitude survives. The "value-preserved normalisation" trick from the
   time-series LLM literature is therefore not needed here.
4. Frozen linear probes already in `docs/tokenizer_aux_loss/` show the lab's SSL encoder (WCRv2,
   pre-trained only, mean-pooled) is LESS linearly readable than the supervised tokenizer: 77-label
   macro AUROC 0.820 vs 0.865, LVEF<=40 0.80 vs 0.85, AFib-5y 0.63 vs 0.78. This argues against a
   "second frozen SSL encoder" (method 8). In the same tokenizer probe the weakest labels are the
   time-local events: PAC 0.77, PVC 0.81, regularly irregular 0.71, Mobitz I 0.80 (method 4).
5. Multi-ECG input plumbing already exists (`ecg_counts`, flat-concatenated ECGs in
   `models/ecg_tokenizer_wrapper.py`); I found no day-stamp formatting. A parallel pre-quantisation
   Perceiver path also exists in code (`use_continuous_features` in `medgemma_decoder.py`) with no
   config or result recorded in the repo; CONTEXT.md lists "continuous bridge" as tried. Confirm what
   was actually run before method 5.
6. Caution for any method that trains a head: `scripts/probe_wcrv2.py` and the sibling probe harness
   fit their probes on a patient-grouped split of a TEST parquet
   (`combined_test_qa_m25k_h25k.REGEN.parquet`). That is fine as a diagnostic but must not be reused to
   train a deployable head if that parquet overlaps DeepECG-Bench (I did not check the overlap). Train
   on `tokenizer_aux_targets_train.parquet`-side data only.

---

## Methods, best first

### 1. Findings-as-prompt: a calibrated detector head on the frozen tokenizer feeds the LLM (radiology)

**What it is.** A small multi-label head on the encoder features predicts the structured findings, and
its thresholded output is written into the LLM prompt (as text, or as one state token per finding)
next to the image tokens. The LLM then verbalises and reasons rather than having to "decide" each
finding through greedy decoding.

**Sources.**
- RaDialog: a large vision-language model for radiology report generation and conversational
  assistance (Pellegrini et al., 2023, arXiv 2311.18681).
- PromptMRG: Diagnosis-Driven Prompts for Medical Report Generation (Jin et al., AAAI 2024, arXiv
  2308.12604).

**Effect reported (VERIFIED).**
- RaDialog Table 2, MIMIC-CXR, clinical efficacy (CheXbert macro F1): image tokens + structured
  findings 39.4; image tokens only 26.1 (-13.3 points); structured findings only 37.3. So the
  findings text carried almost all of the clinical-efficacy gain; BLEU-4 9.5 vs 9.0, ROUGE-L unchanged.
- PromptMRG Table 2, MIMIC-CXR: baseline CE precision/recall/F1 0.430/0.368/0.370; + diagnosis-driven
  prompts 0.487/0.461/0.444; full model with the self-adaptive logit-adjusted loss for rare diseases
  0.501/0.509/0.476. Recall is where the gain is. NLG metrics fell about 0.8% with the prompts. Each
  disease gets one of four new vocabulary tokens ([BLA]/[POS]/[NEG]/[UNC]).

**Why it fits our failure mode (INFERRED, with LOCAL support).** Our readout gap is the same shape:
a non-linear probe on the frozen tokenizer reaches 0.958 macro AUROC while the generated text sits at
label micro-F1 0.645 and labeler macro-F1 0.338, and for ACS greedy text gives sensitivity 0.48 where a
train-calibrated margin on the same model gives 0.70 (NEXT_STEPS Step A). Greedy decoding is an
uncalibrated threshold near 0.5 per finding, which under-calls rare findings. A head with per-label
thresholds chosen on train-side validation moves the operating point; the LLM only has to copy and
phrase. This also gives rare events an explicit lever (logit-adjusted loss, per-label thresholds)
that template QA does not.

**Mapping.**
- Module: new `findings_head` (2-3 layer MLP or one attention-pool layer over the 82 time slices of
  `z`; 77 diagnosis labels plus the outcome endpoints). Frozen tokenizer unchanged, bridge unchanged.
- Injection, cheapest first: (a) text prefix "Detector findings: ..." listing positives (RaDialog);
  (b) one state token per label (PromptMRG; 77 extra tokens, or positives only); (c) soft tokens =
  probability-weighted label embeddings, which keeps uncertainty.
- Training details that matter (INFERRED): feed the head's own out-of-fold predictions during Stage 3,
  not ground truth, so train and test prompts match; drop the prefix for 20-30% of samples so the LLM
  keeps reading the bridge tokens (RaDialog trains with context dropping for a similar reason).
- Data: existing label files; no new data.
- This is one model and one forward pass (head and LLM share the tokenizer pass). It is not the banned
  best-of-N, but whether a detector head inside the model fits the "one deployable model" rule and
  the paper's tokenizer-to-LLM story is a decision for Robert, not for me.

**Cost.** Head training plus caching predictions: under 1 GPU-day. Short Stage-3 screen from the
current checkpoint: 1-2 GPU-days. Full Stage 3: 4-12 GPU-days.

**Expected gain (INFERRED, low confidence).** JSON label micro-F1 0.645 to roughly 0.70-0.78; labeler
macro-F1 0.338 to roughly 0.40-0.45; text-readout AUROCs move toward the P(Yes) values (ACS 0.71
toward 0.85, SHD 0.65 toward 0.72). Judge overall +0.01 to +0.03.

**Why it may not transfer.** (i) In RaDialog the image contributed only 2.1 CE points once findings
were present: the LLM may stop using the bridge for anything outside the 77 labels (culprit artery,
fine detail). (ii) About 23% of reference answers contradict the report, so a better detector can
lower judge scores against noisy references. (iii) Auxiliary heads on the LLM already traded
generation for discrimination here; this variant sends no head gradient into the LLM, but the risk
is the same family. (iv) It does not raise the tokenizer ceiling (hazard R4). (v) PromptMRG lost a
little NLG quality.

---

### 2. Number-aware training and decoding for LVEF and intervals (LLM regression literature)

**What it is.** Cross-entropy treats "45" and "55" as equally wrong as "45" and "46". Either add a
regression-like loss on the digit-token distribution (Number Token Loss) or train and decode on the
expected value under the model's number-token distribution (RAIL at inference, RAFT in fine-tuning).

**Sources.**
- Regress, Don't Guess: A Regression-like Loss on Number Tokens for Language Models (Zausinger et al.,
  ICML 2025, arXiv 2411.02083).
- Better autoregressive regression with LLMs via regression-aware fine-tuning, RAFT (Lukasik et al.,
  ICLR 2025).
- Regression-aware Inference with LLMs, RAIL (Lukasik et al., EMNLP Findings 2024, arXiv 2403.04182).
- Supporting, time-series LLMs: ChatTS (VLDB 2025, arXiv 2412.03104), OpenTSLM (arXiv 2510.02410),
  PH-LLM (arXiv 2406.06474).

**Effect reported (VERIFIED).**
- RAFT Table 3, Gemma-2 2B, RMSE (lower is better), in order zero-shot / CE fine-tune greedy / CE
  fine-tune + RAIL decoding / predictive head / RAFT: Amazon Wireless 0.88 / 0.70 / 0.67 / 0.51 /
  0.47; Personal care 1.00 / 0.77 / 0.74 / 0.52 / 0.49; Music 1.30 / 1.16 / 0.88 / 0.52 / 0.50; STSB
  1.10 / 0.59 / 0.57 / 0.54 / 0.54. RAFT "tends to work well when the grid corresponds to digit
  tokens". Table 4: RAFT 0.47 vs special-token regression head 0.51 and pooled-embedding head 0.50.
- NTL: loss = CE + 0.3 x NTL; rJokes regression RMSE 2.01 (CE) vs 1.81 (NTL-WAS) vs 1.82 (regression
  head); T5-base arithmetic accuracy 0.64 to 0.75; about 1% extra loss-compute; the authors recommend
  digit-level tokenisation.
- OpenTSLM authors' own limitation: generating text "does not guarantee the model prioritizes the
  correct label". PH-LLM abstract: "multimodal encoding is required to match performance of
  specialized discriminative models" (abstract only). ChatTS and OpenTSLM both pass scale and offset
  as text; ChatTS reports numerical-attribute scores of 0.788 vs 0.371-0.436 for GPT-4o text/vision
  baselines, with no ablation of the normalisation itself.

**Mapping.**
- Step 0, no training: expected-value readout for LVEF. With digit tokens, E[EF] = sum over tens
  digits d1 of p(d1) x (10 x d1 + E[d2 | d1]); needs the first-digit distribution plus 3-5 one-token
  continuations on the cached prefix. It is a log-prob readout of the same model, the kind CONTEXT.md
  allows. Evaluate on train-side validation: MAE, category accuracy, and LVEF<=40 AUROC using E[EF]
  as the score.
- Step 1: add NTL-WAS (lambda 0.3) on digit positions in Stage 3 for LVEF and MUSE measurement
  answers (`ntloss` package or about 30 lines in the loss). Step 2 if step 1 helps: RAFT-style squared
  error on E[EF] for the EF questions.
- Data: none new.

**Cost.** Step 0: about 0.1 GPU-day. Step 1: 1-2 GPU-days as a short screen, or free inside the next
Stage-3 run.

**Expected gain (INFERRED).** LVEF MAE 8.0 to about 6.5-7.5 EF points and category accuracy 51% to
about 54-58%; small AUROC gain for LVEF<=40 from a continuous score. Interval answers (conduction
category) may benefit from NTL as well.

**Why it may not transfer.** RAFT/NTL were shown on text regression, not on a perception bottleneck:
if the residual LVEF error is information the tokenizer lacks (linear probe 0.85 vs 0.91-0.94 for
dedicated models), a better loss only removes the "always say 55" collapse. RAIL on a CE-trained
model gave 3-24% RMSE reductions on Gemma-2 2B, largest where the model was uncertain, and on one
9B run it was worse than greedy (Wireless 0.78 to 0.86), so screen it on validation first. The judge may score a
non-round expected value ("47%") differently from a report-style value.

---

### 3. Prior studies and day stamps as interleaved inputs (radiology longitudinal reporting)

**What it is.** Feed the prior study's tokens (and optionally its report) before the current study in
one prompt, remove the block when no prior exists, and train on a mix so the model neither ignores
priors nor invents comparisons.

**Sources.**
- MAIRA-2: Grounded Radiology Report Generation (Bannur et al., 2024, arXiv 2406.04449).
- Libra: Leveraging Temporal Images for Biomedical Radiology Analysis (2024, arXiv 2411.19378).
- HERGen: history-enhanced radiology report generation (2024, arXiv 2407.15158).
- Survey of longitudinal radiology report generation (Zhou et al., Oct 2025, arXiv 2510.12444).

**Effect reported (VERIFIED).**
- MAIRA-2 Table D.9 (MIMIC-CXR test cases that have a prior, n=2181; read from the PDF): full model
  CheXbert macro-F1-14 43.7, RadFact logical precision/recall 52.6/48.6. Trained without the prior
  study: 40.0 (-3.7 points), 52.5/47.4. Trained with priors but prior withheld at inference: 39.2,
  51.5/47.1. Comparison mentions when no prior is supplied: 82.8% for the model trained without
  priors vs 72.9% for the model trained with them. Dropping the Comparison text costs lexical metrics
  (ROUGE-L 38.4 to 34.9 when removed in training) more than clinical ones.
- MAIRA-2 prompt (Table B.1): "Given the current frontal image {tokens} the current lateral image
  {tokens} and the prior frontal image {tokens} PRIOR_REPORT: {text}" then the instruction; when a
  view or prior is missing "we entirely remove that part of the prompt". Frozen RAD-DINO encoder, 1369
  tokens per image, adapter and all LLM parameters trained.
- Libra Table 2: removing the temporal fusion module -2.5% temporal-entity F1 and -1.4% RadGraph-F1;
  removing the whole temporal connector -4.65% and -4.5%. A missing prior is replaced by a copy of the
  current image plus a learned bias.
- HERGen adds a learnable relative-time embedding to each study's visual tokens and uses up to 5
  studies; longitudinal MIMIC-CXR CE F1 0.295 vs 0.261 for its baseline. There is no ablation of the
  time embedding alone, so the value of an explicit time encoding is not established.
- Survey: HIST-AID found the most recent prior usually helps while older studies can mislead.

**Mapping.**
- Prompt: `Prior ECG (412 days earlier): <32 ECG tokens> Prior ECG (3 days earlier): <32 tokens>
  Current ECG: <32 tokens>` then the question. Day stamps as plain text (digits are single tokens).
  At 32 tokens per ECG, four ECGs cost 128 tokens, against 1369 per image in MAIRA-2, so context is
  not a constraint. The `ecg_counts` path already concatenates ECGs.
- No prior: drop the block (MAIRA-2), do not duplicate the current ECG (Libra's workaround).
- Train on a mix of with-prior and without-prior samples for the same patients.
- Check the single-ECG targets for comparison language ("no significant change since previous
  tracing" and similar): MAIRA-2 shows that training on such targets without the prior teaches
  invented comparisons. Either strip them from single-ECG targets or only keep them when the prior is
  supplied. This is a zero-GPU text audit and may also remove some reference noise (INFERRED).
- Optional second step: prior report text in the prompt; a "change" query group in the Q-Former that
  cross-attends over both ECGs' slices (Libra-style).
- Data: patient-linked ECG sequences with acquisition-day offsets (MHI and MIMIC-IV-ECG both carry
  patient IDs and times), plus change-type QA targets. Mind hazard R9 when joining patient IDs.

**Cost.** Data assembly on CPU. Stage-3 continuation with mixed single and multi-ECG samples: 2-4
GPU-days; full run 4-12.

**Expected gain (INFERRED).** On the longitudinal benchmark, the MAIRA-2 analogue is roughly +9%
relative on finding-level F1 for cases with a prior, plus fewer invented comparisons; no effect or a
small gain on single-ECG questions.

**Why it may not transfer.** CXR priors help partly because reports are written as comparisons; if
our longitudinal questions are about trend in a measurement, the gain depends on method 2. The model
can learn to copy the prior answer. HIST-AID-style degradation from old priors. Small n (hazard R5).

---

### 4. Global plus time-local tokens: the "any-resolution" layout for a 10-s signal (document VLMs, SALMONN)

**What it is.** High-resolution VLMs keep a low-resolution overview and add local tiles in reading
order with separator tokens; SALMONN does the 1-D version with a window-level Q-Former that emits
tokens per 0.33 s window. The ECG analogue keeps the 32 global queries and adds queries that each see
only one time window, in order.

**Sources.**
- LLaVA-UHD (Xu et al., ECCV 2024, arXiv 2403.11703); LLaVA-NeXT ablations blog (May 2024).
- What matters when building vision-language models? Idefics2 (Laurencon et al., NeurIPS 2024, arXiv
  2405.02246).
- Honeybee (Cha et al., CVPR 2024, arXiv 2312.06742); Cambrian-1 (Tong et al., NeurIPS 2024, arXiv
  2406.16860).
- SALMONN (Tang et al., ICLR 2024, arXiv 2310.13289); Connecting speech encoder and LLM for ASR (Yu
  et al., ICASSP 2024, arXiv 2309.13963).

**Effect reported (VERIFIED).**
- LLaVA-UHD Table 1-2: TextVQA 61.3 to 67.7 (+6.4), POPE +3.2, at 94% of the compute, with 64 tokens
  per slice from a resampler plus an overview image; removing the row/column separator schema costs
  2.3 on TextVQA and 2.4 on VQAv2.
- Idefics2 (LoRA-trained backbones, perceiver resampler, our regime): same weights with 64 vs 320
  tokens (overview + 4 crops): TextVQA 70.4 to 73.0, DocVQA 67.3 to 74.0, MMBench 76.8 to 76.7,
  MMMU 43.5 to 43.0. "No gains when using more than 64 visual tokens" for a single image. So tiling
  buys fine-detail tasks and nothing on coarse ones.
- Honeybee Table 3, equal 144 tokens: resampler 43.9 vs locality-preserving abstractor 53.5 on
  spatial sub-tasks; adding positional embeddings to the resampler did not help. Caveat: full LLM
  fine-tuning; their LoRA runs collapsed (MMBench 35-47 vs 69).
- Cambrian-1 Table 4: resampler 27.1 vs spatially-aware aggregator 55.5 on OCR and chart tasks.
- LLaVA-NeXT blog: pooling to a quarter of the tokens drops DocVQA 58.8 to 46.9.
- SALMONN: 17-frame (0.33 s) windows, 1 query each, 88 tokens per 30 s; no ablation of window-level
  vs whole-clip in the paper. Yu et al. (abstract): Q-Former beats FC and cross-attention connectors;
  segment-level Q-Former gives 17% relative WER reduction on 90-s speech.
- Counter-evidence: a 2026 Speech-LLM study (arXiv 2601.01461, LoRA LLM) found a linear projector
  better than a window-level Q-Former (Eval WER 11.05 vs 11.51).

**Mapping.**
- Module: Q-Former attention mask only. Keep G global queries over all 82 slices; add W windows of
  about 1 s (8 slices) with 2-3 queries each restricted to their window, emitted in time order with a
  separator embedding. Total 56-64 tokens.
- Run it as an arm of the already-planned q64 rerun (Step C.1): "64 global" vs "32 global + 30
  windowed" at equal token count. That makes the comparison nearly free and isolates locality from
  capacity.
- Lead-wise tiles are not available: this tokenizer mixes leads into channels (LOCAL fact 2).

**Cost.** Stage 1 about 2 GPU-days, Stage 3 4-12 GPU-days; marginal cost is zero if it replaces one
of the two q64 arms.

**Expected gain (INFERRED).** Mostly on time-local events (ectopy, pauses, second-degree AV block,
paced beats), which are the weakest labels in the tokenizer probe; +0.02-0.04 on the conduction and
rhythm-detail judge categories, flat elsewhere.

**Why it may not transfer.** The Step 3.1 axis probe found mean-pooling over time ties learned
temporal selection ("findings recur every beat"), so ST and Q-wave findings should not benefit.
Hazard R3: more local resolution has hurt coarse tasks before; the global queries are kept for that
reason. Most VLM evidence is under full LLM fine-tuning.

---

### 5. Multi-level, pre-bottleneck encoder features into the same bridge (audio and vision connectors)

**What it is.** Instead of only the last (most compressed) encoder output, concatenate intermediate
and final-layer features channel-wise before the connector; no extra LLM tokens and the encoder stays
frozen.

**Sources.**
- Dense Connector for MLLMs (Yao et al., NeurIPS 2024, arXiv 2405.13800).
- GAMA (Ghosh et al., EMNLP 2024, arXiv 2406.11768).
- Libra's layer-wise feature extractor (arXiv 2411.19378); WavLLM (Hu et al., arXiv 2404.00656);
  PaM (arXiv 2502.15178).
- Discrete vs continuous on the same encoder: arXiv 2508.17863 (EMNLP 2025), DASB (arXiv 2406.14294).

**Effect reported (VERIFIED).**
- Dense Connector, frozen CLIP-L, Vicuna-7B, same data as LLaVA-1.5: GQA +1.8, VQAv2 +1.0, SQA +2.7,
  TextVQA +1.0, MMBench +2.5, MM-Vet +1.6, with no added tokens or parameters.
- GAMA Table 1: last-layer features only vs multi-layer aggregator: classification average 51.7 vs
  53.9, ClothoAQA 69.5 vs 71.6.
- Libra: without the all-layer extractor, RadGraph-F1 -2.2%, macro-F1 -2.0%.
- PaM: learned per-layer, per-encoder weights; the audio-captioning expert weights shallow layers
  most, the speaker-count expert middle layers (qualitative, Fig. 3).
- Same encoder, quantised vs not (2508.17863, HuBERT + Llama-3.1-8B): intent accuracy 63.4 vs 86.8,
  emotion 39.8 vs 64.5, WER on noisy CHiME-4 10.6 vs 5.7.

**Mapping.**
- Today the bridge sees `z` rebuilt from the codes (8 x 128 x 9 bits per ECG) at 122 ms per step.
  Add to the Q-Former key/value input, channel-concatenated and projected (identity-init so step 0
  equals the current model): (a) the pre-quantisation encoder output, i.e. what the VQ rounds away;
  (b) one earlier stage of `ScalableEncoder` pooled to 82 steps, or kept at about 2-4x the rate if
  combined with method 4.
- Different from the existing `use_continuous_features` path, which adds a separate randomly
  initialised Perceiver and extra tokens. Find out what that path scored first (LOCAL fact 5).
- Step A0 (axis vs content 2x2) answers part of this; read its verdict before spending compute.
- Screen: non-linear probe on the candidate feature stack for Q-wave/ST and ectopy labels, on train-side
  data, as a go/no-go only (hazard R2: accept on generated output, never on the probe).

**Cost.** Probe screen under 0.5 GPU-day. Stage 1 2 GPU-days plus Stage 3 4-12.

**Expected gain (INFERRED).** +0.01-0.03 judge on fine-morphology categories if the VQ residual
carries usable detail; this is the only cheap lever here that could move the "tokenizer-capped"
endpoints without retraining the tokenizer, but I would not count on it.

**Why it may not transfer.** The tokenizer was trained to put label information into codebooks 0-1;
what is left in the residual may be mostly noise for these tasks (the depth probe saturating at
cb1-2 points that way). Dense-connector gains were measured with full LLM fine-tuning.

---

### 6. Encoder adaptation that does not degrade: late, partial, low-rank, slow (VLM and speech evidence)

**What it is.** Full unfreezing was rejected here on Prismatic's evidence. The literature that reports
gains from touching the perception encoder does it in restricted ways: LoRA rather than full weights,
only the later half of the encoder, a 5-10x smaller learning rate with a slow warm-up, or adapting the
encoder on its own task first and then freezing it.

**Sources.** Idefics2 (arXiv 2405.02246); ShareGPT4V (ECCV 2024, arXiv 2311.12793); PaliGemma (arXiv
2407.07726); LLaVA-NeXT ablations blog (2024); Cambrian-1 (arXiv 2406.16860); arXiv 2601.01461
(Speech-LLM, 2026); LLaSO (arXiv 2508.15418).

**Effect reported (VERIFIED).**
- Idefics2 Table 3: frozen backbones 60.3 average; LoRA on vision encoder and LLM 69.5. Full
  unfreezing diverged and could not be stabilised by lower learning rate or gradual unfreezing.
- ShareGPT4V Table 6: unlocking only the latter half of the ViT during alignment is best: MME-P
  1515 (frozen) to 1567, MMBench 66.6 to 68.8, SEED 68.1 to 69.7; unlocking everything is worse than
  the latter half (1546 / 68.5 / 69.2).
- PaliGemma: "a slow linear warm-up for the image encoder's learning-rate" to avoid destructive
  gradients from the initially unaligned LLM; no freezing was best in pre-training, and freezing the
  encoder at transfer made no difference.
- LLaVA-NeXT blog: vision-encoder learning rate "should always be 10x or 5x smaller" than the LLM's
  (default 2e-6 vs 2e-5); no frozen-vs-trained table.
- Cambrian-1 Finding 4: unfreezing is "widely beneficial" (figure only).
- Speech, 2601.01461: a LoRA-adapted Whisper encoder generalises better than a fully fine-tuned one
  inside the Speech-LLM (CV-Test WER 14.91 vs 15.37; the authors call LoRA "preferable for
  generalization"); adapt the encoder first, then freeze.
- Counter-evidence, LLaSO: unfreezing the audio encoder during instruction tuning worsened ASR (WER
  0.08 to 0.14) while some QA settings improved (extractor flagged the table as partly garbled).

**Mapping.** Only meaningful on the continuous key/value path, since code ids must stay valid for
the frozen tokenizer. Keep a frozen copy for ids; give the bridge a LoRA-adapted (or last-stage-only,
1/10 learning rate, warm-up over the first 5-10% of steps) copy of the encoder's final stages, and
switch it on only in the last third of Stage 3. Accept only if LVEF or AFib endpoints move, since the
bridge alone has not moved them (hazard R4).

**Cost.** One Stage-3 continuation, 2-4 GPU-days; adds a 6M-parameter second pass, negligible.

**Expected gain (INFERRED).** Uncertain; possibly +0.01-0.02 AUROC on LVEF<=40 and fine-morphology
F1. The 6M conv encoder is far smaller than the ViTs and Whisper encoders these results come from.

**Why it may not transfer.** With 23% label noise an unfrozen encoder can fit noise; LLaSO and
Prismatic both show low-level perception degrading; the tokenizer is the paper's fixed object.

---

### 7. Break template over-fitting: paraphrased targets and skill-targeted QA (SALMONN, MAIRA-1, Audio Flamingo 2, SensorLM)

**What it is.** Models trained on deterministic templated targets learn the templates; the fix
reported across audio and radiology is to paraphrase targets with an LLM and to add QA built for the
specific skills that are weak, not more of the same captions.

**Sources.** SALMONN (arXiv 2310.13289); MAIRA-1 (arXiv 2311.13668); Audio Flamingo 2 (ICML 2025,
arXiv 2503.03983); SensorLM (arXiv 2506.09108); LLaVA-Rad (arXiv 2403.08002).

**Effect reported (VERIFIED).**
- SALMONN: after instruction tuning on simple prompts with deterministic targets the model ignores
  new instructions ("task over-fitting"); 12 steps of activation tuning on long diverse targets raise
  speech-QA accuracy 0.19 to 0.41 with ASR unchanged.
- MAIRA-1 Appendix B (step-matched control): GPT paraphrase augmentation raises CheXbert macro-F1-14
  36.7 to 38.6 and RadGraph-F1 22.8 to 24.3; lexical metrics fall slightly.
- Audio Flamingo 2 Table 4: removing the skill-specific QA set (AudioSkills) drops MMAU 69.0 to 48.6
  with captioning unchanged (0.58).
- SensorLM Table 4: caption type matters more than volume: zero-shot activity AUROC 0.84 with
  structural + semantic captions, 0.66 when statistical captions are added, 0.51 with statistical only.
- LLaVA-Rad Suppl. Table 2: mixed result for LLM-cleaned reports (micro-F1 56.2 vs 55.7, macro-F1 38.6
  vs 39.1 against rule-based only).

**Mapping.** Data-side only. (a) Paraphrase 10-20% of free-text and interpretation targets with an
open-weights LLM run locally (DUA: nothing leaves the server). (b) Add lead-level "structural" QA
derived from measurements (which leads show ST shift, Q-wave location, interval values in context),
aimed at infarct/ischemia and conduction where we trail. (c) Keep purely statistical QA small.
Confounds architecture comparisons, so schedule it like Step E, after the architecture is frozen.

**Cost.** Generation 1-3 GPU-days on one card; then one Stage-3 run, 4-12 GPU-days.

**Expected gain (INFERRED).** +0.01-0.03 judge on free-text, conduction and infarct categories; none
on endpoints.

**Why it may not transfer.** Paraphrasing noisy references keeps the noise; lexical metrics drop; our
benchmark answers may be template-shaped, in which case paraphrase diversity is penalised.

---

### 8. A second encoder, but only a supervised one (dual-encoder audio LLMs, in-domain radiology encoders)

**What it is.** SALMONN, WavLLM and PaM concatenate a "semantic" encoder with an "acoustic" one;
radiology models swap general encoders for in-domain ones. The analogue is to concatenate features
from the lab's fine-tuned ECG classifier trunk with the tokenizer latent on the time axis.

**Sources.** WavLLM (arXiv 2404.00656); PaM (arXiv 2502.15178); Cambrian-1 (arXiv 2406.16860);
MAIRA-1 (arXiv 2311.13668); LLaVA-Rad (arXiv 2403.08002).

**Effect reported (VERIFIED).**
- WavLLM Table 7, removing the second (WavLM) encoder: ASR WER 2.0 to 2.3, speaker verification 0.91
  to 0.89, emotion and spoken QA unchanged or slightly better. A small effect.
- PaM Table 1: three frozen encoders with learned layer weights vs best single encoder: LibriSpeech
  WER 4.30 to 3.65, AMI 16.27 to 12.79; plain concatenation or averaging gave less.
- Cambrian-1 Table 3: adding DINOv2 to SigLIP + ConvNeXt left the average unchanged (54.53 vs 54.52).
- MAIRA-1 Table 4b: in-domain RAD-DINO vs CLIP: macro-F1-14 29.4 to 33.4, RadGraph-F1 20.3 to 23.0
  (resolution and token count changed at the same time). LLaVA-Rad: general CLIP or BiomedCLIP 49.6-49.8
  micro-F1 vs 57.3 with its CXR-specific encoder (also confounded with a training stage).

**Mapping and why it ranks low.** LOCAL fact 4: the frozen SSL encoder is linearly worse than our
tokenizer on most labels, so the usual "add an SSL encoder" move has no support here. The only
candidate carrying information the tokenizer lacks is a supervised trunk (DeepECG-SL at 0.979 macro
AUROC; the EF heads at 0.91-0.94). That is a bigger change (a second, larger encoder in the deployed
model) and overlaps with method 1, which gets much of the same information through a head.

**Cost.** Feature plumbing plus Stage 1 and Stage 3: 8-14 GPU-days.

**Expected gain (INFERRED).** LVEF<=40 text AUROC toward 0.88-0.90 if the bridge can pass it on;
otherwise nothing.

**Why it may not transfer.** Endpoint gains would come from the second encoder, which weakens the
tokenizer claim; WavLLM and Cambrian show small or zero average gains from an extra encoder.

---

## What the speech literature says about continuous vs discrete inputs for understanding

VERIFIED unless marked. Controlled comparisons agree that, for understanding, continuous encoder
features fed through an adapter beat discretised versions of the same features. With the same
HuBERT/WavLM encoder and the same LLM (arXiv 2508.17863, EMNLP 2025; earlier 2411.08742), k-means
tokens lose 19-23 points of intent accuracy (63.4 vs 86.8 with HuBERT + Llama-3.1-8B), 18-30 points
of emotion accuracy, roughly double the WER in noise (CHiME-4 10.6 vs 5.7) and 4-10 BLEU in translation;
discrete tokens win only on phoneme recognition and on cost (4-5 epochs to converge instead of
10-15). DASB (arXiv 2406.14294) states "across all domains and tasks, continuous representations
outperform discrete tokens", finds semantic tokens better than acoustic codec tokens (ASR WER 4.3 vs
16.3 vs 2.3 continuous), and finds that adding codebooks beyond a medium bitrate improves
reconstruction but lowers downstream scores (EnCodec WER 16.8 at 8 codebooks, 50.8 at 32), which
matches the local decision to stop at 8. The same pattern holds outside speech: NeuroLM (ICLR 2025)
feeds VQ EEG tokens to an LLM and trails the continuous LaBraM encoder (TUAB AUROC 0.78 vs 0.90), and
in OpenTSLM the text-tokenised baselines stay at 0-9 F1 on sleep staging even after fine-tuning and
run out of memory on ECG-QA, where learned continuous encoders reach 69.9 and 33-40 F1. The audio
understanding models read here (SALMONN, WavLLM, GAMA, Audio Flamingo 2, PaM) all feed continuous
encoder features; that the Qwen-Audio family does the same and that discrete tokens are mainly kept
for generation (Moshi, SpeechGPT) is background knowledge, not re-read in this sweep. Two
qualifications: a June 2026 preprint (EntangleCodec, arXiv 2606.02739, abstract only read) claims a
caption-aligned tokenizer lets a 0.6B discrete-token model match continuous-input models over 13B on
audio understanding, so the gap is about how much task-relevant information survives quantisation,
not discreteness as such; and a second 2026 preprint (arXiv 2606.12199, abstract only) reports a best
frame rate near 4 Hz for speech QA with a frozen LLM, close to our 3.2 tokens per second.
INFERRED for us: the supervised tokenizer is already "semantic", which is why its codes work at all;
keep the bridge on continuous inputs (the Step D open question), keep discrete codes for what they are
good at (compact storage, generation), and do not expand the LLM vocabulary with code ids.

## Top 3 picks for DeepECG-Tok

1. **Findings-as-prompt with a calibrated detector head (method 1).** Targets the largest measured
   gap (probe 0.958 AUROC vs text micro-F1 0.645; text sensitivity 0.48 vs 0.70 calibrated). Evidence:
   +13.3 CE-F1 points (RaDialog), recall 0.37 to 0.51 (PromptMRG). Cost: 1-2 GPU-days to screen, 4-12
   for a full run. Needs Robert's ruling on whether an internal detector head is acceptable.
2. **Number-aware loss plus expected-value readout for LVEF and intervals (method 2).** Digit
   tokenisation verified locally. Evidence: RMSE 0.70 to 0.47 (RAFT), 2.01 to 1.81 (NTL), 3-24% from
   decoding alone. Cost: 0.1 GPU-day for the readout screen, 1-2 GPU-days for the loss.
3. **Prior ECGs with day stamps, prior-dropout, and a comparison-language audit (method 3).** For the
   new longitudinal benchmark. Evidence: +3.7 macro-F1 points and fewer invented comparisons
   (MAIRA-2). Cost: 2-4 GPU-days; the multi-ECG path already exists.

Next in line: method 4 as an arm of the planned q64 rerun (no extra compute).

## Not worth a run

- **Feeding the LLM true discrete code ids / expanding its vocabulary (Step D option).** Speech, EEG
  and time-series comparisons all favour continuous inputs for understanding (section above).
- **More codebooks or higher bitrate.** DASB: more codebooks lowers downstream scores; agrees with
  the local rejection.
- **Flamingo-style gated cross-attention instead of soft-prompt tokens.** Idefics2: cross-attention
  wins only with frozen backbones (66.7 vs 60.3); with LoRA the token path wins (69.5 vs 67.3).
  OpenTSLM's Flamingo variant wins on memory for long series, irrelevant at 32-64 tokens, and the
  paper has no ablations.
- **Swapping the Q-Former for an MLP.** Honeybee's LoRA runs collapsed and Idefics2's resampler gave
  +8.5; one 2026 speech result (linear better than window Q-Former by 0.5 WER) is not enough to reopen
  the rejection.
- **Value-preserved normalisation / scale statistics as text (ChatTS, OpenTSLM).** Needed only when
  each series is normalised by its own statistics; ours uses dataset-level per-lead statistics.
- **A second frozen SSL encoder (SALMONN-style).** Local linear probes: WCRv2 0.820 vs tokenizer 0.865
  macro AUROC; WavLLM and Cambrian report small or zero gains from an added encoder.
- **Serialising the ECG as text digits or as a plot image.** OpenTSLM zero-shot baselines: 0-18 F1 on
  ECG-QA CoT for text (fine-tuning ran out of memory), 2-25 for plots.
- **LLM-written chain-of-thought rationales as training targets.** OpenTSLM generated them with
  GPT-4o from plots and lists this as a limitation; here it would also need an external model to see
  hospital data, and it would add unverifiable text on top of 23% label noise.
- **More than 64 ECG tokens without a locality change.** Idefics2 saw no gain above 64 resampled
  tokens; the local Stage-1 query sweep peaked at q64 (on a retrieval metric, so hazard R2 applies).
- **Explicit learned time-gap embeddings for priors (HERGen, TiBiX).** No isolated ablation shows they
  beat writing the gap as text; start with text day stamps.
- **Lowering LoRA scale at inference (SALMONN).** It restores untrained abilities of the base LLM; our
  target tasks are all trained.

## Source list

Speech/audio: 2310.13289 (SALMONN), 2404.00656 (WavLLM), 2406.11768 (GAMA), 2503.03983 (Audio
Flamingo 2), 2502.15178 (PaM), 2309.13963 (Yu et al.), 2307.11795 (Fathullah et al.; WER 9.7 at 80 ms
stride to 11.1 at 960 ms), 2508.17863 and 2411.08742 (discrete vs continuous), 2406.14294 (DASB),
2606.02739 (EntangleCodec, abstract), 2606.12199 (frame rate, abstract), 2601.01461, 2508.15418 (LLaSO).
Time series/sensors/EEG: 2510.02410 (OpenTSLM), 2412.03104 (ChatTS), 2506.09108 (SensorLM), 2406.06474
(PH-LLM, abstract), 2409.00101 (NeuroLM), 2411.02083 (NTL), 2403.04182 (RAIL, abstract), RAFT (ICLR
2025 proceedings PDF).
Radiology: 2406.04449 (MAIRA-2), 2311.13668 (MAIRA-1), 2403.08002 (LLaVA-Rad), 2411.19378 (Libra),
2407.15158 (HERGen), 2510.12444 (survey), 2311.18681 (RaDialog), 2308.12604 (PromptMRG).
Document/vision: 2403.11703 (LLaVA-UHD), 2405.02246 (Idefics2), 2312.06742 (Honeybee), 2406.16860
(Cambrian-1), 2405.13800 (Dense Connector), 2407.07726 (PaliGemma), 2311.12793 (ShareGPT4V),
llava-vl.github.io/blog/2024-05-25-llava-next-ablations.

Not read in this sweep, so not cited as evidence: Qwen-Audio / Qwen2-Audio / Qwen-Omni, LTU / LTU-AS,
Audio Flamingo 3, Moshi, SpeechGPT, Time-LLM, LLaSA, CheXagent, RAD-DINO paper, PathChat, TiBiX, MM1.
