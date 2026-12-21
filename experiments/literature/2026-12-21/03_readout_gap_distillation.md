# 03 - Closing the readout gap: distillation, classifier-in-prompt, numbers, multi-label sets

Literature sweep 2026-12-21, agent 3 of 5. Field: why a multimodal LLM says less than its input
features contain, and what closes that gap. Scope 2023 to late 2026, any modality.

Evidence tags used throughout:

- **VERIFIED** = number or statement read in the primary source during this sweep (arXiv HTML, proceedings
  PDF). "VERIFIED (abstract)" = only the abstract page was read.
- **INFERRED** = my reasoning or my estimate for DeepECG-Tok; not in any source.
- **LOCAL** = read in this repo (file named); nothing was executed, no model was run.
- Venues marked "(venue from memory)" were not shown on the page I read.

No experiments were run for this note. No local file content or patient data was sent to any service.

---

## 0. Three local facts that change the ranking (read before the methods)

**0.1 For the binary endpoints, the "generated text AUROC" is a balanced accuracy at one operating point.**
LOCAL: `scripts/score_deterministic.py` (header and lines 174-199) parses Yes/No and reports
`0.5 * (sens + spec)` as the AUROC of a binary rule. The CONTEXT numbers agree: acute coronary occlusion
sens 0.44, spec 0.98 gives 0.71. A hard Yes/No can never exceed the best balanced accuracy on the model's
own P(Yes) ROC curve, whatever is trained. INFERRED consequences:
- Moving the operating point (the locked margin threshold in `utils/endpoint_readout.py`, sens 0.70 /
  spec 0.84) lifts the text figure from 0.71 to about 0.77, not to 0.86.
- At the test prevalence (357 of 1,021), raw accuracy is the same at both operating points
  (0.35 x 0.44 + 0.65 x 0.98 = 0.79; 0.35 x 0.70 + 0.65 x 0.84 = 0.79), so an accuracy-like judge score
  will not move from a threshold shift alone.
- Only graded text (a stated probability or risk level that a scorer can read) lets the text reach the
  P(Yes) AUROC.

**0.2 For the four outcome endpoints the information already reaches the LLM answer logit.**
LOCAL: `docs/tokenizer_aux_loss/probe_X1_SPLIT_PT.json` (frozen linear probe on the pooled x1_split
tokenizer, about 10k MHI ECGs) against the CONTEXT table. Samples differ, so read this as approximate.

| endpoint | tokenizer linear probe | LLM P(Yes) | generated text |
|---|---|---|---|
| LVEF <= 40% | 0.847 | margin 0.75 (NEXT_STEPS step A) | 0.854 (parsed EF) |
| structural heart disease | 0.694 | 0.721 | 0.653 |
| AFib within 5 years | 0.777 | 0.79 (corrected readout, newer checkpoint) | 0.597 |
| acute coronary occlusion | 0.829 | 0.858 | 0.712 |

INFERRED: P(Yes) is at or above the tokenizer probe everywhere, and parsed-EF text equals the probe for
LVEF. So on these endpoints there is no information to distil into the LLM that the frozen tokenizer
holds and the LLM lacks; the gap to the DeepECG-SSL heads on LVEF (0.91-0.94) is a tokenizer ceiling
(hazard R4), not a readout problem. The true readout gap is (a) the hard decision for binary endpoints
and (b) many-label outputs: 77-diagnosis non-linear probe 0.958 versus JSON label micro-F1 0.645.

**0.3 Hooks that already exist in the repo (so nothing below starts from zero).** LOCAL:
- `bridge.pattern_classifier`: multi-label BCE head on the Q-Former pooled vector
  (`models/decoder/medgemma_decoder.py`, `_initialize_pattern_head`); `pattern_loss_weight: 0` in the
  time-axis champion config `config/llm_finetuning/medgemma/e4d_x1split_cb8_timeaxis_retrain.yaml`.
- Scalar LVEF / SHD / AFib heads on the same pooled vector (`*_head_loss_weight`, default 0).
- `_compute_lvef_soft_loss`: Huber loss on a soft-decoded EF (expected tens digit x 10 + expected units
  digit), `lvef_loss_weight: 0.2` in `lvef_prompt_variations.yaml` only.
- `scripts/echonext_lvef_decoding_comparison.py`: compares greedy, sampling and median-of-samples; it has
  no expected-value readout over digit probabilities.
- LoRA is applied to the top 12 layers only (`lora_top_k_layers: 12`).
- JSON answers list the positive labels per group, for example
  `{"RHYTHM":["Sinusal","Regular"],"heart_rate_bpm":75}` (`services/verifiable_reward.py`).

---

## 1. Classifier-in-the-prompt from a head on the frozen tokenizer (expert findings as context)

**What it is.** Train a non-linear multi-label head on the frozen tokenizer latents (the 0.958 probe),
then render its calibrated output as a short hint in the prompt (top findings with graded confidence, as
text or as a few learned tokens) and fine-tune the LLM to write the JSON / interpretation with that hint
present. Hints are dropped at random during training so the ECG tokens stay in use.

**Sources and effect sizes.**
- RaDialog, Pellegrini et al., MIDL 2025, arXiv 2311.18681. VERIFIED: a separately trained classifier's
  positive findings are added to the prompt as text; Vicuna-7B with LoRA. Removing the findings drops
  clinical efficacy F1 from 39.4 to 26.1 (-13.3 points); BLEU-4 9.5 to 9.0, BERTScore 0.40 to 0.39.
- PromptMRG, Jin et al., arXiv 2308.12604 (AAAI 2024, venue from memory). VERIFIED: a classification
  branch on the shared image encoder (average-pooled features, 14 heads, 4 states) is converted to prompt
  tokens for the decoder. MIMIC-CXR clinical F1: 0.370 baseline, 0.444 with diagnosis-driven prompts,
  0.476 with all modules; the logit-adjusted loss step adds 0.451 to 0.468. Language metrics fall about
  0.8% on average with the prompts.
- VILA-M3, Nath et al., arXiv 2411.12915 (CVPR 2025, venue from memory). VERIFIED: expert classifier
  output is fed back as yes/no text. Classification F1 with versus without expert information: CheXpert
  57.4 to 60.7 (3B), 61.4 to 60.5 (8B), 55.8 to 61.5 (13B); ChestX-ray14 +1.3 to +5.0. Report generation
  did not move (GREEN 39.4 to 39.1, 39.8 to 39.7).
- An ECG example exists (arXiv 2607.20814, July 2026: CNN probabilities as a "fact pack" for an API LLM)
  but VERIFIED it reports no with/without ablation, so it is not evidence.

**One deployable model?** INFERRED: yes if the head reads the same frozen tokenizer output the bridge
reads: signal in, one tokenizer pass, head and bridge in parallel, one LLM pass. PromptMRG is the
shared-encoder precedent (VERIFIED); RaDialog and VILA-M3 use separate expert models (VERIFIED). This
still needs Robert's ruling, because part of the benchmark score would then come from a discriminative
head, and it must be stated in the paper.

**Cost here.** Head: under 0.5 GPU-day on cached latents (reuse `scripts/probe_tokenizer.py`; fit
per-label temperature and thresholds on train-side validation). LLM: continue from `72g2pvq9` with hint
text and 30-50% hint dropout, about 1.5 GPU-days for a 20-30k step screen, 6-12 GPU-days for a full
Stage 3. Code: prompt assembly in the dataset / `medgemma_decoder.py`, plus threading the head through
every eval loader (hazard R6).

**Expected gain (INFERRED).** JSON label micro-F1 +0.05 to +0.10 and free-text labeler macro-F1 up, if
the head's own micro-F1 at tuned thresholds is clearly above 0.645; judge JSON +0.03 to +0.06. No gain
on LVEF / SHD / AFib / ACS (section 0.2).

**Why it might not transfer.** The LLM may copy the hint and ignore the ECG tokens (then the model is
the head plus a formatter, and head errors propagate). VILA-M3 saw no report-generation gain and one
backbone got worse. Our judge may not reward label correctness the way CheXbert F1 does. Head
probabilities on the training ECGs are optimistic unless cross-fitted, so the LLM learns to over-trust
the hint; use out-of-fold head predictions when building training prompts.

---

## 2. Make the text carry the score: soft-label answer tokens, a threshold-aligned Yes/No, and a stated risk level

**What it is.** Replace the one-hot Yes/No target with a soft target at the answer token (KL to a
calibrated probability), set the decision threshold by a prior shift fitted on train-side validation,
and append a verbalised risk level ("probability about 30%, intermediate") distilled from the model's own
calibrated P(Yes) or from a cross-fitted head. The sentence then contains a graded score, not only a
hard decision.

**Sources and effect sizes.**
- Uncertainty Distillation, Hager et al., arXiv 2503.14749. VERIFIED: confidence estimates are
  calibrated by isotonic regression on held-out data, binned into 5 verbal levels, written into SFT
  targets (LoRA). AUROC of the verbalised confidence: 0.693 / 0.743 / 0.671 / 0.784 versus 0.627 / 0.644
  / 0.600 / 0.531 for the lexical baseline and 0.54-0.59 for zero-shot prompting; one generation at
  inference. Answer accuracy after tuning is mixed (0.601 vs 0.637, 0.532 vs 0.613 against prompting).
- ConfTuner, arXiv 2508.18847. VERIFIED: LoRA r=8 with a tokenised Brier score over confidence tokens,
  2,000 training samples, about 4 minutes of training. Verbalised-confidence AUROC 0.592 to 0.674
  (LLaMA), 0.616 to 0.686 (Qwen), 0.522 to 0.681 (Ministral); ECE 0.277 to 0.108, 0.378 to 0.287, 0.439
  to 0.188. Answer accuracy usually slightly lower (StrategyQA 0.711 to 0.668).
- DeQA-Score, You et al., arXiv 2501.11561 (CVPR 2025, venue from memory). VERIFIED: soft labels over
  level tokens with a KL term instead of one-hot levels: KonIQ PLCC 0.945 to 0.954, KADID 0.935 to
  0.951, cross-set PIPAL 0.409 to 0.472; distribution error (JS divergence) on KonIQ 0.415 to 0.014.
- Q-Align, Wu et al., arXiv 2312.17090 (ICML 2024, venue from memory). VERIFIED: train on discrete
  text levels, read the score as the probability-weighted mean of the level tokens; cross-set
  (SRCC+PLCC)/2 0.679 vs 0.524 and 0.741 vs 0.485 against training the LMM to emit the numeric score.
- LLaVADI, arXiv 2407.19409. VERIFIED: logit KD into a generative student is only mildly positive
  (VQA-T 47.5 to 48.2-48.7, POPE 85.2 to 86.0, SQA-I and MME mixed); MSE on logits is harmful (35.9).
  So expect calibration gains from soft targets, not large accuracy gains.
- PromptMRG (above). VERIFIED: a logit-adjusted loss for class imbalance added +0.017 clinical F1.

**Cost here.** Threshold part: zero training, already measured as NEXT_STEPS step A (locked margins from
`scripts/calibrate_endpoints_on_train.py`); the only new work is making the generated sentence follow
the calibrated decision (first-answer-token logit offset, or the prior shift in training). Training
part: soft-target loss at the Yes/No position plus the risk-level suffix on the outcome QA rows only,
continued from `72g2pvq9`, about 1-2 GPU-days. Scoring must also parse the stated level, which is a
benchmark-protocol decision for Robert.

**Expected gain (INFERRED).** Hard-decision balanced accuracy: ACS 0.71 to about 0.77, SHD 0.65 to about
0.68. With a parsed risk level, text AUROC approaches P(Yes): SHD about 0.72, ACS about 0.85, AFib about
0.75-0.79. Judge scores for these categories may not move (section 0.1).

**Why it might not transfer.** Verbal-confidence papers calibrate correctness of the model's own
answer; ours is a clinical probability, closer to the IQA soft-label setting. Five to ten verbal bins
cap the AUROC slightly below the continuous margin. Both confidence papers show a small loss of answer
accuracy. ACS calibration is poor today (ECE 0.170, NEXT_STEPS), so stated percentages need their own
calibration check before anyone reads them as probabilities.

---

## 3. Regression-aware readout and loss for LVEF (RAIL / RAFT, number token loss)

**What it is.** Read the EF as the expected value (or median) of the model's distribution over the
numeric grid instead of the greedy digit string (RAIL), and train with a loss on that expectation (RAFT)
or with a token-level numeric loss on the digit distribution (NTL).

**Sources and effect sizes.**
- RAFT, Lukasik et al., ICLR 2025 (proceedings PDF). VERIFIED: loss = (y - E_{y~p}[float(y)])^2 over a
  grid of numeric strings. RMSE, Gemma-2 2B, standard fine-tune greedy / standard fine-tune + RAIL /
  predictive head / RAFT: Amazon Wireless 0.70 / 0.67 / 0.51 / 0.47; Personal care 0.77 / 0.74 / 0.52 /
  0.49; Music 1.16 / 0.88 / 0.52 / 0.50; STS-B 0.59 / 0.57 / 0.54 / 0.54. Gemma-2 9B Wireless: 0.78 /
  0.86 / 0.46 / 0.45 (RAIL alone made it worse). RAFT beats every separate-head variant tested
  (special-token logit 0.51, pooled mean 0.50, RAFT 0.47); the authors attribute this to staying on the
  next-token objective.
- Number Token Loss, Zausinger et al., ICML 2025, arXiv 2411.02083. VERIFIED: L = CE + 0.3 x NTL;
  NTL-WAS = sum_j p_j |y - v_j| over number tokens. rJokes regression, T5: CE RMSE 2.01 / Pearson 0.41,
  NTL-WAS 1.81 / 0.44, regression head 1.82 / 0.45. Math QA accuracy 0.64 to 0.75. Loss overhead about 1%.
- Shkolnikov, arXiv 2603.06459 (March 2026). VERIFIED (abstract): a linear probe on frozen VLM features
  gives 6.1 degrees MAE for joint angles, the text output 20.0; LoRA r=16 on 2,000 images brings the
  text to 6.5. The author calls it a "pathway-training deficit".
- RvTC, arXiv 2507.14997. VERIFIED: 51 bins beat 5 Q-Align-style levels (AVA SRCC 0.823 to 0.833), so
  coarse level tokens are the wrong choice for a quantity we already write as an integer.
- HAD-VLM, arXiv 2610.32948 (Oct 2026). VERIFIED (abstract): a diffusion head for echo measurements cuts
  error 21-38% against the autoregressive baseline. It is a separate output pathway, listed for
  completeness only.

**What is already here.** LOCAL: `_compute_lvef_soft_loss` is RAFT-like but (i) takes the units-digit
distribution under the ground-truth tens digit, so the trained quantity is not the model's own
predictive mean, (ii) uses Huber, (iii) has no matching expected-value readout at inference. RAFT's
tables show the gain comes from the loss and the readout together.

**Cost here.** Step 1, no training: expected-value and median readout over digit probabilities on an
existing checkpoint, on train-side validation ECGs (under 0.2 GPU-day; the tens digit needs one step,
the units digit one cached continuation per plausible tens digit). Step 2: NTL-WAS on the two digit
positions or a grid-marginalised RAFT loss, LVEF rows only, about 1 GPU-day from `72g2pvq9`. Printing
the readout value in the sentence means forcing two digit tokens; same ruling as step A.

**Expected gain (INFERRED).** MAE 8.0 to roughly 7.2-7.7 and a few points of category accuracy, mainly
by removing digit-mode and round-number effects. LVEF <= 40 AUROC will stay near 0.85 (section 0.2).

**Why it might not transfer.** The tokenizer caps LVEF. RAFT's large gains are on 5-level star ratings;
on STS-B the gain was 0.59 to 0.54 and a head matched it. The reference EF is itself noisy and heaped.
The expected value shrinks predictions toward the mean, which can lower category accuracy at the
extremes even when MAE improves; check both.

---

## 4. Move the LoRA from the top layers to the middle layers

**What it is.** Train (or add LoRA to) the intermediate LLM layers instead of only the last ones. The
claim is that the features are linearly decodable mid-stack and that the response gap closes when those
layers, not the final ones, are adapted.

**Source and effect size.** Kawasaki, Tanaka, Nishida, "Responses Fall Short of Understanding", arXiv
2604.04411, CVPR 2026 workshop. VERIFIED: Qwen2.5-VL-32B, response versus best linear probe: 67.96 vs
92.78, 54.43 vs 79.84, 66.50 vs 92.89, 63.34 vs 70.48. Fine-tuning single layer groups (lower 0-12,
middle 13-43, upper 44-63), response accuracy on the four tasks: upper-only 68.60 / 54.42 / 67.70 /
63.30 (no better than base); middle-only 93.17 / 70.00 / 82.87 / 66.36; all layers 92.29 / 68.06 / 83.42
/ 66.54. Supporting: VIRAL (method 6) found the alignment signal useful at layer 16 of 32 and harmful
or neutral at layers 20-32 (VERIFIED).

**Relevance.** LOCAL: we train LoRA on the top 12 layers only. INFERRED: this is the configuration that
did nothing in the paper. Full fine-tuning without LoRA was already tried here (CONTEXT), which is a
different regime; LoRA on middle or all layers is not listed as tried in NEXT_STEPS sections 1, 3, 5, 6.

**Cost here.** A full Stage 3 with `lora_top_k_layers` replaced by a middle band or all layers:
6-12 GPU-days, memory higher (backprop through more layers). A 20-30k step paired screen from the same
Stage-1 checkpoint: about 2-3 GPU-days for both arms. Code: a layer-range option next to
`lora_top_k_layers`.

**Expected gain (INFERRED).** Uncertain; if it transfers, the benefit should show on fine-grained label
text (JSON, ST / Q-wave), not on the capped endpoints.

**Why it might not transfer.** Their projector was frozen and the LLM fully fine-tuned at a tiny
learning rate on single classification tasks; our Q-Former is trained and can adapt its output to
whatever the lower layers expect. One model family, one workshop paper. Our full fine-tune did not win.

---

## 5. One-pass per-label Yes/No chain for the JSON, with a loss only on the Yes/No positions

**What it is.** Emit the many-label answer as a fixed schema in which every candidate label gets a
Yes/No token in one sequence, train with binary cross-entropy restricted to the Yes/No positions with
shuffled label order, then fix one order. Each label then has a per-label probability that can be
thresholded on validation, instead of a list in which each step picks one label.

**Sources and effect sizes.**
- Ma, Chochlakis et al., "Large Language Models Do Multi-Label Classification Differently", arXiv
  2505.17510 (EMNLP 2025 per search listing). VERIFIED: when generating a label list the model's
  distribution is spiky at each step (sequential single-label behaviour); the second-ranked label is not
  the next one generated 48-69% of the time; fine-tuned models are spikier. Taking each label's maximum
  probability over generation steps: example-F1 0.59 to 0.63 on one dataset, no change on another
  (0.39), NLL 19.7 to 2.3. A supervised encoder still wins (0.82 vs 0.73).
- Nguyen et al., "Leveraging Text-to-Text Transformers as Classifier Chain", EMNLP 2025 (PDF read).
  VERIFIED: permutation-marginal training with BCE on Yes/No positions, one sequence at inference.
  Few-shot micro / macro F1: Eurlex 73.3 / 56.4 vs best baseline 70.8 / 45.8; AAPD 60.3 / 42.6 vs 58.9 /
  30.9. T5-base only.
- Madaan et al., EMNLP 2022, arXiv 2205.12485 (outside the date range, kept as the baseline idea).
  VERIFIED (abstract): order augmentation plus a cardinality prefix, about 20% average relative gain.
- LOCAL: our own binary Yes/No QA augmentation moved macro AUROC 0.61 to 0.71 (CONTEXT), the same
  direction.

**Cost here.** New JSON target format for the `json_interpretation` rows (77 labels x about 6-8 tokens
is long; group by section and keep it under about 400 tokens), a masked BCE at the Yes/No positions,
per-label thresholds fitted on validation and applied as answer-token offsets. About 2 GPU-days for a
continuation screen; 6-12 for a full run. The benchmark expects the current JSON schema, so the chain
output must be converted back deterministically.

**Expected gain (INFERRED).** JSON micro-F1 +0.03 to +0.06, mostly recall on rare labels.

**Why it might not transfer.** Evidence is on text classification with small models. A 77-label chain
changes the answer format the judge and the reference use; a wrong conversion would look like a
regression (hazard R1b). It competes with method 1 for the same headroom; do not run both first.

---

## 6. Mid-layer representation alignment (VIRAL / ROSS style) as the replacement for LLM-side heads

**What it is.** Add a loss that makes the LLM hidden states at the ECG-token positions, at one middle
layer, predict frozen encoder features through a small MLP (cosine), or reconstruct the input latents
from the LLM outputs with a small denoiser. The aim is to stop text-only supervision from discarding
fine detail, without attaching a classifier to the language pathway.

**Sources and effect sizes.**
- VIRAL, Yoon et al., arXiv 2509.07979. VERIFIED: cosine alignment of layer-16 visual-token states to
  DINOv2 features, weight 0.5. LLaVA-1.5-7B: CV-Bench2D 56.82 to 59.67, MMVP 28.20 to 33.33, What's Up
  40.13 to 48.55, POPE 85.70 to 88.32, MMStar unchanged. Layer ablation: layers 20-32 give MMVP
  26.5-27.5 (below baseline); aligning layers 14-18 together falls below baseline (CV-Bench2D 49.62).
  Aligning at the projector output gives little (57.23 / 28.53).
- ROSS, Wang et al., arXiv 2410.09575. VERIFIED: denoising reconstruction of image latents from the
  LLM's visual outputs. Same encoder and LLM: MMVP 28.0 to 36.0, HallusionBench 52.5 to 55.8, ChartQA
  32.9 to 39.8, MMBench 67.0 to 67.6.
- Counter-evidence. "Cosine Misleads", arXiv 2606.05753 (June 2026). VERIFIED: across five
  latent-alignment variants, higher cosine alignment went with lower accuracy (r = -0.94; cosine 0.555
  to 0.777 while V*Bench fell 70.2 to 57.1); the auxiliary loss reshapes the LLM through shared
  parameters. LLaVADI VERIFIED: aligning the last two layers' hidden states is harmful (VQA-T 47.5 to
  36.2).

**Why auxiliary heads on the LLM hurt generation, as far as the literature says (topic 5).** INFERRED
from the verified results above: (i) losses placed on late layers act on states that must stay
next-token predictive (VIRAL layers 20-32, LLaVADI last-two-layer alignment); (ii) the auxiliary
gradient changes shared LLM parameters rather than the representation it names (Cosine Misleads);
(iii) a separate head leaves the next-token objective, and a loss expressed on the output tokens does
at least as well (RAFT vs heads). Designs that avoid it: put the loss in token space (methods 2, 3, 5),
or on a single middle layer with stop-gradient targets, or on the bridge only (already available here).

**Cost here.** One extra MLP and a cosine loss at one layer; targets = the frozen tokenizer latents
pooled to the 32 query positions (the queries are not time-aligned, which is the main design problem).
About 2-3 GPU-days for a screen.

**Why it might not transfer.** Section 0.2: for the endpoints nothing is being lost on the way to the
answer logit. The vision results are on spatial tasks with patch-aligned tokens; our 32 queries have no
fixed correspondence to the 82 time slices. Counter-evidence above. Lowest-confidence item that still
has positive primary evidence.

---

## 7. Multi-layer features from the frozen tokenizer encoder as extra keys for the Q-Former

**What it is.** Give the bridge intermediate encoder layers as well as the final latent (channel-wise
concatenation, no extra tokens), so fine morphology that is only non-linearly present in the last layer
is available in a more direct form.

**Source and effect size.** Dense Connector, Yao et al., arXiv 2405.13800 (NeurIPS 2024, venue from
memory). VERIFIED: LLaVA-1.5 Vicuna-7B, dense channel integration: GQA 62.0 to 63.8, VQAv2 78.5 to
79.5, SQA-I 66.8 to 69.5, TextVQA 58.2 to 59.2, MMBench 64.3 to 66.8, MM-Vet 31.1 to 32.7. The 7B runs
appear to fully fine-tune the LLM.

**Cost here.** Screen with cached features: linear and non-linear probes on each encoder stage versus
the final latent for the weak labels (T-wave inversion 0.72-0.77, ST depression about 0.79 in the linear
probe file), under 0.5 GPU-day. Only if an intermediate stage adds signal: Stage 1 + Stage 3 rebuild,
8-15 GPU-days.

**Why it might not transfer.** Gains of 1-3 points come from the fully fine-tuned MLP regime that
NEXT_STEPS section 5 already found does not carry over to frozen + LoRA. The lab's own result is that
endpoints do not move between bridges, and probe gains have twice failed to predict generation (R2).

---

## 8. Classification-format data and class frequency (what the "VLMs are bad classifiers" paper found)

**What it is.** The gap between a VLM's generated class and what a probe reads from the same model is a
training-data effect: accuracy per class tracks how often the class appears in the tuning data, and
adding classification-formatted data closes the gap.

**Source and effect size.** Zhang et al., NeurIPS 2024, arXiv 2405.18415. VERIFIED: LLaVA-1.5-7B
generates ImageNet at 22.8% while a linear probe on its own last layer reaches 76.9-77.1%. Prompt
wording moves it by under 3 points; probability-based inference reaches 34.8-47.6%. Fine-tuning the
projector only on classification data gives 85.7% (CLIP-L fine-tuned 85.2%); projector + LoRA diverged
on ImageNet. Mixed classification + instruction data lifts ImageWikiQA 38.0 to 49.8; classification-only
data lowers it to 30.6.

**Relevance (INFERRED).** We are already in the "after" regime (7-10M QA pairs, Yes/No augmentation
done), so the remaining lever is frequency: rare labels and rare endpoints (hazard R10) see too few
positive rows. `use_weighted_sampling` exists. Worth doing as a data change inside whichever run is
launched next, not as its own run.

---

## 9. Teacher-regenerated or teacher-filtered training answers

**What it is.** Use the strong discriminative teacher to rewrite or filter the template answers (drop
or down-weight rows where a 0.98-AUROC teacher strongly disagrees with the label) instead of adding a
distillation loss.

**Source and effect size.** LLaVADI, arXiv 2407.19409. VERIFIED: among feature, logit, affinity and
data-driven distillation into a generative student, regenerating answers with the teacher was the most
consistent (VQA-T 47.5 to 49.2, SQA-I 59.7 to 60.7; at 2M pairs 57.4 to 58.2 and 66.9 to 68.4);
attention and similarity matching were below baseline (VQA-T 46.2 and 44.7).

**Cost here.** Teacher inference on the training ECGs (under 1 GPU-day) plus a rebuilt parquet
registered through the dataset-update procedure; then it rides on the next Stage 3 run.

**Why it might not transfer.** Their teacher is a larger LLM, not a classifier. The 23% contradiction
rate in CONTEXT concerns generated reference answers versus the report; a teacher trained on the same
report labels inherits part of that noise. Changing the training labels confounds architecture
comparisons (same warning as step E).

---

## Top 3 picks for DeepECG-Tok

| pick | expected gain (INFERRED) | cost | screen on cached frozen features in under 1 GPU-day? |
|---|---|---|---|
| 1. Classifier-in-the-prompt from a head on the frozen tokenizer (method 1) | JSON micro-F1 +0.05 to +0.10, judge JSON +0.03 to +0.06, free-text label F1 up; nothing on the four outcome endpoints | head under 0.5 GPU-day; LLM screen about 1.5 GPU-days; full run 6-12 GPU-days | Yes for the go / no-go: fit the head on cached latents with out-of-fold predictions and compare its per-label-threshold micro-F1 with the LLM's text micro-F1 on the same train-side validation ECGs. Stop if the head is not at least 0.05 above. The LLM part cannot be screened on cached features. |
| 2. Text that carries the score: soft-label answer token, threshold-aligned Yes/No, stated risk level (method 2) | hard-decision balanced accuracy ACS 0.71 to about 0.77, SHD 0.65 to about 0.68; with a parsed risk level, text AUROC near P(Yes) (SHD about 0.72, ACS about 0.85, AFib 0.75-0.79); judge may not move | threshold part 0 GPU-days (step A numbers exist); training part 1-2 GPU-days | Partly: the operating-point gain can be computed today from the cached train-side margins (`train_calib_margins.npz`), no GPU. The verbalised-level fine-tune needs the LLM, but fits in about 1 GPU-day on outcome rows only. |
| 3. Regression-aware LVEF: expected-value / median readout, then NTL-WAS or a corrected RAFT loss (method 3) | MAE 8.0 to about 7.2-7.7, category accuracy +2 to +4 points; LVEF <= 40 AUROC unchanged (tokenizer ceiling) | readout under 0.2 GPU-day, no training; loss variant about 1 GPU-day | Readout: yes, under 0.2 GPU-day, but it needs LLM logits on validation ECGs (frozen checkpoint, no training), not only cached tokenizer features. A cached-feature EF regression probe (minutes) gives the MAE ceiling first; if that ceiling is about 8, skip the loss variant. |

Order of work: the two zero-training checks first (pick 2 operating points from cached margins, pick 3
expected-value readout), then the head for pick 1, then one LLM continuation that carries pick 1 and
the pick 2 soft targets in separate arms. Method 4 (middle-layer LoRA) is the next run after these;
its only cheap screen is a layer-wise probe of LLM hidden states at the frozen/LoRA boundary.

Decisions that are Robert's, not technical: whether a discriminative head feeding the prompt counts as
the same model in the paper (pick 1); whether the benchmark scorer may read a stated risk level and
whether a calibrated answer-token offset is an allowed readout (pick 2, same question as step A);
whether printing a readout EF value is allowed (pick 3).

## Not worth a run

- **xVal-style continuous number embeddings** (arXiv 2310.02989): in the NTL paper's math table xVal
  scores 0.10 accuracy against 0.64 for plain cross-entropy (VERIFIED); it also changes the input and
  output interface.
- **Separate regression or diffusion head for EF** (HAD-VLM and predictive heads): leaves the text
  pathway; RAFT matched or beat every head variant (VERIFIED); heads on the bridge already exist here.
- **Five-level rating tokens for EF** (Q-Align style): 51 bins beat 5 (VERIFIED); integers are finer.
- **Attention / similarity (affinity) distillation and multi-layer hidden-state matching**: below
  baseline in LLaVADI and in VIRAL's multi-layer ablation (VERIFIED).
- **Auxiliary losses on the last LLM layers**: harmful in VIRAL (layers 20-32) and LLaVADI (VERIFIED),
  and matches what was observed here.
- **Inference-only prompt wording or chain-of-thought for classification**: under 3 points in Zhang et
  al. (VERIFIED); prompt ensembling was already mixed here (NEXT_STEPS step A).
- **Zero-shot verbalised probabilities without training**: AUROC 0.54-0.59 in Uncertainty Distillation
  (VERIFIED).
- **Logit distillation from a larger LLM**: mixed gains in LLaVADI (VERIFIED) and MedGemma-27B tied 4B.
- **Distilling DeepECG-SSL features into the bridge or LLM to pass the tokenizer ceiling**: the frozen
  tokenizer does not hold the missing LVEF signal (section 0.2); a loss cannot add it (INFERRED).
- **A second encoder (DeepECG-SSL) as the expert in the prompt**: the only design here that could lift
  LVEF toward 0.91, but it is a two-encoder model and changes the paper's claim; raise with Robert
  before any run rather than screening it.
- **Set-size prefix / order augmentation alone** (2022): superseded by the fixed-schema chain; our JSON
  already has a schema.

## Sources read

| id | title | where read |
|---|---|---|
| arXiv 2405.18415 | Why are Visually-Grounded Language Models Bad at Image Classification? (NeurIPS 2024) | HTML v2, first 100k characters |
| arXiv 2604.04411 | Responses Fall Short of Understanding (CVPR 2026 workshop) | abstract + HTML |
| arXiv 2603.06459 | Do Foundation Models Know Geometry? | abstract only |
| arXiv 2506.08008 | Hidden in plain sight: VLMs overlook their visual representations | abstract only; no numbers used |
| arXiv 2311.18681 | RaDialog (MIDL 2025) | HTML |
| arXiv 2308.12604 | PromptMRG | HTML v2 |
| arXiv 2411.12915 | VILA-M3 | HTML v3 |
| arXiv 2607.20814 | Guide-Grounded Multimodal LLMs for cardiac diagnosis | HTML; no ablation |
| ICLR 2025 proceedings | Better autoregressive regression with LLMs via regression-aware fine-tuning (RAFT) | PDF, tables 3 and 4 |
| arXiv 2411.02083 | Regress, Don't Guess: number token loss (ICML 2025) | HTML v3 |
| arXiv 2312.17090 | Q-Align | HTML |
| arXiv 2501.11561 | DeQA-Score | HTML v3, first 100k characters |
| arXiv 2507.14997 | Language Integration in Fine-Tuning MLLMs for Image-Based Regression (RvTC) | HTML v1 |
| arXiv 2610.32948 | Beyond Discrete Tokens (HAD-VLM) | abstract only |
| arXiv 2604.01206 | RELISH: LLM regression with a latent iterative state head (COLM 2026) | abstract only; not used as evidence |
| arXiv 2503.14749 | Uncertainty Distillation | HTML v3, first 100k characters |
| arXiv 2508.18847 | ConfTuner | HTML v1 |
| arXiv 2407.14614 | Evaluating language models as risk scores (NeurIPS 2024) | abstract only; no numbers used |
| arXiv 2505.17510 | Large Language Models Do Multi-Label Classification Differently | HTML v2 |
| EMNLP 2025 main 1368 | Leveraging Text-to-Text Transformers as Classifier Chain | PDF |
| arXiv 2205.12485 | Conditional set generation using Seq2seq models (EMNLP 2022) | abstract only |
| arXiv 2509.07979 | VIRAL: Visual Representation Alignment for MLLMs | HTML v2 |
| arXiv 2410.09575 | ROSS: Reconstructive Visual Instruction Tuning | HTML v2, first 100k characters |
| arXiv 2606.05753 | Cosine Misleads: Auxiliary Losses Reshape VLMs, Not Their Latents | HTML v1 |
| arXiv 2407.19409 | LLaVADI: What Matters for MLLM Distillation | HTML v1 |
| arXiv 2405.13800 | Dense Connector for MLLMs | HTML v2 |
| arXiv 2408.11813 | SEA: Supervised Embedding Alignment | abstract only; 7.61% average gain for Gemma-2B claimed, method details not confirmed, not used |

Caveats on this note: effect sizes were extracted by a reading tool from the cited pages and I did not
re-open every table by hand; the RAFT and classifier-chain tables were checked directly in the PDF text.
Two sources are internally inconsistent in places (ROSS tables, VIRAL abstract versus tables), flagged
by the reader. All 2026 preprints are unreviewed (hazard R7): re-read before manuscript use.
