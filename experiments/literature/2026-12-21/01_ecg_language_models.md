# 01 - ECG-language / ECG-QA / ECG report-generation models (2024 to Dec 2026)

Literature sweep for DeepECG-Tok, written 2026-12-21 16:45 ET. Agent 1 of 5 (field: state of the art for the exact task).

## How to read this note

- **VERIFIED** = the number or statement was extracted from the primary source page (arXiv HTML, PMLR/MICCAI
  page, GitHub README, Hugging Face card) during this sweep. Extraction went through an automated page reader,
  so re-read the PDF table before any manuscript use (same rule as hazard R7).
- **INFERRED** = my reasoning, an estimate, or something the source implies but does not state.
- Executed: web searches and page reads only. Nothing was trained or run. No local data left the server.
- Not read: the last ~18k characters of the ECG-R1 HTML, the Methods/supplement of ECG-LLM (2607.16323), the
  CAMEL compute appendix, the JMIR "ECG-R1" GRPO paper (page returned empty). Most 2026 items are unreviewed
  preprints.
- Costs are in GPU-days on 48 GB cards, assuming a Stage-3 run of 2-3 GPUs x 2-3 days (6-9 GPU-days) and a
  "screen" that resumes from the current checkpoint (72g2pvq9) for about 1 GPU-day. All selection on train-side
  validation, never on DeepECG-Bench.

## Short version

1. Public ECG-LLMs get their diagnosis accuracy from **instruction-data design and scale**, not from the
   connector or from reasoning. The cleanest ablation is PULSE: adding morphology tasks to feature + rhythm
   tasks moves PTB-XL superclass F1 from 26.9 to 70.4, and adding report tasks to 74.8 (VERIFIED).
2. **Putting evidence in the prompt** (classifier labels, retrieved reports) gives the largest single-step gains
   reported for multi-label report accuracy (ECG-Chat: disease F1 1.76 -> 22.33; ECG-LENS: BLEU-1 0.572 -> 0.651),
   but from weak baselines. Nobody published a clean ablation of computed measurements (HR, PR, QRS, QTc, axis)
   injected as prompt text at inference: GEM, ECG-R1 and MEETI use measurements to write training targets, not as
   model input (VERIFIED).
3. The literature does **not** show that a strong pre-trained continuous encoder beats discrete tokens once an
   LLM is on top; controlled comparisons go slightly the other way or are within about 3 points. This agrees with
   the lab's own finding that the frozen tokenizer already carries the information (0.958 probe).
4. Reasoning / chain-of-thought / RL add little accuracy (ECG-R1: SFT 79.33 -> RL 80.29) and the reasoning is not
   signal-grounded when tested independently (ECG-Reasoning-Benchmark: completion at most about 6% for every model).

## Recipe comparison (what each system is made of)

| model (year, venue) | ECG encoder | connector | encoder / LLM trainable | instruction data | compute | weights / data licence |
|---|---|---|---|---|---|---|
| PULSE-7B (2024, arXiv 2410.19008) | image only, LLaVA-1.6 vision tower | MLP | frozen / full FT (Vicuna-7B) | ECGInstruct 1,156,110 (PTB-XL, MIMIC-IV-ECG, CODE-15%, ECG-QA), 3 epochs | not stated | model Apache-2.0, ECGInstruct Apache-2.0 (HF) |
| GEM-7B (NeurIPS 2025, 2503.06073) | ECG-CoCa time series + CLIP image | MLP + shared MLP | frozen / full FT | ECGInstruct + ECG-Grounding 30k (FeatureDB + GPT-4o), 1 epoch | 8x A100, time not stated | model Apache-2.0, ECG-Grounding Apache-2.0 (HF) |
| ECG-R1-8B (ICML 2026, 2602.04279) | ECG-CoCa + Qwen3-VL vision tower | two MLPs, interleaved modality dropout | frozen / full FT (Qwen3-VL-8B), then RL on LLM only | 30k protocol-guided CoT + ECGInstruct; RL set 3,948 | SFT on 8x A100; RL hardware not read | model and dataset Apache-2.0 (HF) |
| ECG-Chat (2024, 2408.08849) | ECG-CoCa (12-layer 1D ViT, 805K pairs) | 2-layer MLP | frozen / LoRA (Vicuna-13B) | 619K alignment + 45K instruct | 8x V100 | code on GitHub, licence not stated |
| anyECG-chat (AAAI 2026, 2506.00942) | ViT-base, contrastive on MIMIC | 2-layer MLP | trained in stages 1-2, frozen in 3 / LoRA r=8 (Llama-3-8B) | 773K report + 150K localisation + 168K multi-ECG | not reported | code/data on GitHub, licence not stated |
| Q-Heart (2025, 2505.06296) | C-MELT encoder | transformer mapper (12 lead tokens) | trained / LoRA r=8 (Llama-3.2-1B) | ECG-QA + retrieved reports | 1x H100 | not stated |
| OpenTSLM (ICML 2026, 2510.02410) | patch encoder from scratch | soft prompt or Flamingo cross-attention | trained / LoRA or frozen | ECG-QA-CoT 159K (GPT-4o rationales) | up to 87 GB (soft prompt) | code MIT; weights on HF |
| CAMEL (2026, 2602.15677) | 3-layer CNN per 1-s lead segment | linear | trained / LoRA r=128 (**MedGemma-4B**) | 5 stages: 1B segments, 20M MCQ, ~30M statistics QA, 420K dialogues | 32x B200 | HF org, licence not stated |
| ECG-LLM (preprint Jul 2026, 2607.16323) | own ViT-MAE, 300 tokens | token-wise MLP, all tokens kept | frozen / LoRA r=128 (Llama-3.1-8B) | 5,778,426 QA (UKB, MIMIC, PTB-XL, EchoNext) | 4x A100-80GB, 1 epoch | not yet released |
| LEAP-LLM (preprint Nov 2026, 2611.18809) | PatchTST-style, per lead, MAE on 806K | dual-axis cross-attention, 111 tokens | frozen / full FT (Vicuna-7B or Qwen3-VL-8B) | ECGInstruct + ECG-Grounding | 4x L40S | not released |
| HeartLLM (AAAI 2026, 2508.15338) | lead-wise encoder + FSQ, 1,296-token vocabulary | discrete tokens in LLM vocabulary | - / LoRA r=64 (Llama-3.2-3B) | 1.5M slices pre-training | 1x A100 | code on GitHub |
| ECG-Byte (MLHC 2025, 2412.14373) | none (BPE over quantised signal) | tokens in vocabulary | - / LoRA r=16 (Llama-3.2-1B) | 400K instances | 4x A6000 | code on GitHub |

All rows VERIFIED from the sources listed in each method below, with three exceptions: "licence not stated"
only means the page I read did not state one; the PULSE connector is the LLaVA default (INFERRED); the HeartLLM
year is inferred from its AAAI proceedings link.

## Methods, best first for DeepECG-Tok

### 1. Evidence in the prompt: the model's own label predictions (and measurements) as input text, with hint dropout

**What it is.** A classifier on the ECG features produces thresholded labels that are written into the prompt
before generation ("Sinus rhythm is present; Left bundle branch block is present"); the LLM then phrases and
completes rather than re-deriving every label from soft tokens. For DeepECG-Tok this would be the existing
non-linear probe on the frozen tokenizer (macro AUROC 0.958), run inside the same forward pass, so the model
stays signal in, text out.

**Sources.**
- ECG-Chat, "A Large ECG-Language Model for Cardiac Disease Diagnosis", 2024, arXiv 2408.08849 (diagnosis-driven
  prompt, DDP).
- ECG-LENS, "Lead-Aware Clinical Context Enriched ECG Report Generation and Evaluation", 2026, arXiv 2608.05893.
- ECG-R1 (arXiv 2602.04279, ICML 2026) for the dropout mechanism (interleaved modality dropout, IMD).
- "Retrieval-Augmented Generation for Electrocardiogram-Language Models", 2025, arXiv 2510.00261, and Q-Heart,
  arXiv 2505.06296 (same idea with retrieved reports instead of classifier labels).

**Effect sizes.**
- ECG-Chat, PTB-XL report generation, without vs with DDP: disease F1 1.76 -> 22.33, form F1 0.98 -> 17.35, rhythm
  F1 13.04 -> 43.39, BLEU-4 2.32 -> 11.19 (VERIFIED). The baseline is very weak.
- ECG-LENS, PTB-XL: adding a prompt built from a frozen MERL classifier's high-confidence labels (thresholds tuned
  on validation) moves BLEU-1 0.572 -> 0.651, ROUGE-L 0.652 -> 0.686, METEOR 0.650 -> 0.714 (VERIFIED). No
  label-F1 ablation is reported.
- Retrieved neighbour reports in the prompt (ECG-Byte + Llama-3.2-1B): accuracy 9.65 -> 18.27 on ECG-Chat
  Instruct; 37.03 -> 38.30 on ECG-QA PTB-XL; 27.21 -> 57.77 on ECG-QA MIMIC (VERIFIED). Retrieval must be on in
  training and inference: training only 7.17, inference only 14.96 (VERIFIED). The MIMIC jump is large enough
  that same-patient neighbours are a likely contributor (INFERRED).
- Q-Heart, ECG-QA exact match: 0.605 without retrieved report vs 0.628 with (VERIFIED).
- Why dropout is needed: ECG-R1 without IMD scores 81.99 with both inputs but 36.77 with the time-series input
  alone; with IMD (drop probability 0.5) it scores 80.29 and 77.91 (VERIFIED). An LLM given an easy input stops
  using the hard one.

**Cost here.** Zero-GPU pre-check first: threshold the existing probe on train-side validation and compare its
label micro-F1 with the LLM's text micro-F1 on the same ECGs; this is the ceiling. Then out-of-fold probe
predictions for the training ECGs (hours, 1 GPU), prompt builder change, hint dropout p about 0.5, threading the
knob through all eval loaders (hazard R6). Screen 1 GPU-day; full run 6-9 GPU-days. A second arm adds computed
HR / PR / QRS / QTc / axis as a prompt line (CPU feature extraction, no extra GPU).

**Why it might not transfer.** (a) Both ablations start from weak generators; DeepECG-Tok is already at label
micro-F1 0.645, so the gain will be smaller. (b) Probe false positives become text false positives, and 23% of
reference answers contradict the cardiologist report, which caps what any hint can buy. (c) The lab already saw
"auxiliary heads on the LLM: discrimination up, generation down"; this differs (the head output is an input, not
a loss on LLM states) but the same trade-off could reappear. (d) Whether an internal probe counts as "one
deployable model" is a lab decision, like the per-endpoint readout policy (STEP A). (e) Hints trained on
ground-truth labels instead of out-of-fold predictions will overstate the gain and fail at test time.

### 2. Feature-level and morphology instruction data built from deterministic measurements

**What it is.** Add question types whose answers are waveform features rather than report labels: per-lead ST
level, Q waves, T-wave polarity, PR / QRS / QTc categories, axis, rhythm regularity, computed by a
non-trainable extractor on the raw signal. PULSE calls these "basic feature recognition" and "morphology"
tasks; GEM, ECG-R1 and MEETI compute 14 per-beat features per lead with FeatureDB; CAMEL trains on about 30M
"statistics" questions computed with ECGDeli.

**Sources.** PULSE, "Teach Multimodal LLMs to Comprehend Electrocardiographic Images", 2024, arXiv 2410.19008;
GEM, NeurIPS 2025, arXiv 2503.06073; ECG-R1, ICML 2026, arXiv 2602.04279; CAMEL, 2026, arXiv 2602.15677; MEETI,
2025, arXiv 2507.15255.

**Effect sizes.**
- PULSE task ablation (F = features, R = rhythm, M = morphology, C = report), PTB-XL superclass F1 / CPSC F1 /
  ECG-QA accuracy: F 12.3 / 2.5 / 54.8; F+R 26.9 / 31.0 / 61.4; F+R+M 70.4 / 43.8 / 68.6; F+R+M+C 74.8 / 57.6 /
  73.8 (VERIFIED). The rows are cumulative, so task type and data volume are confounded.
- PULSE source ablation: PTB-XL only -> + MIMIC-IV-ECG moves out-of-domain CPSC from 23.4 to 52.4 and CSN from
  82.8 to 88.7 (VERIFIED).
- ECG-R1, same ECGs, only the target text changed (GEM's ECG-Grounding targets vs protocol-guided targets):
  diagnosis accuracy 74.32 -> 79.33, ECG feature grounding 66.21 -> 79.92 (VERIFIED). Judge-scored.
- GEM vs PULSE (GEM adds a signal encoder and 30k grounding samples together, no separate ablation): CSN 85.2 ->
  92.6, PTB-XL report score 61.3 -> 67.1, ECG-QA 73.8 -> 73.6 (VERIFIED). Note ECG-R1's table lists GEM at 86.2 on
  CSN, so the released GEM-7B and the paper's best variant differ (VERIFIED discrepancy).
- CAMEL: full curriculum vs ECGInstruct-only, linear probe on CPSC2018 with 1% labels, 86.04 vs 78.54 AUC
  (VERIFIED). CAMEL uses MedGemma-4B, the same base LLM as DeepECG-Tok.

**Cost here.** Feature extraction on about 1-2M ECGs is CPU work (order of CPU-days, INFERRED); templates, not an
LLM, write the answers (no patient data leaves the server). Pre-screen for under 0.1 GPU-day: probe the frozen
tokenizer latents for QRS duration, PR and per-lead ST level; if the 82 time slices do not carry them, stop.
Screen 1 GPU-day; full run 6-9 GPU-days. Public ECGInstruct (Apache-2.0 on HF) can be co-trained on its signal
sources (MIMIC-IV-ECG is open access under ODbL v1.0, VERIFIED on PhysioNet) if the lab's MIMIC policy allows.

**Why it might not transfer.** The training set already has MUSE measurement questions, so part of this is
done; the new part is lead-level morphology. Hazard R4 applies: if the tokenizer does not encode a feature, no
amount of QA teaches it. DeepECG-Bench is MHI data; MIMIC-derived instruction text may not match MHI report style.
The benchmark categories where public models lead (infarct / ischemia 0.645 vs 0.60, conduction 0.744 vs 0.60)
are the ones this targets, but that link is INFERRED.

### 3. Reinforcement fine-tuning with a label-set reward plus an evidence reward

**What it is.** After SFT, a short RL stage on the LLM only. ECG-R1 uses DAPO with reward = format + Jaccard
overlap between predicted and reference label sets + step-wise evidence match (EDER). The Jaccard term is a
direct optimiser of multi-label set accuracy, which is where DeepECG-Tok's JSON interpretation is weakest.

**Source.** ECG-R1, ICML 2026, arXiv 2602.04279 (code Apache-2.0, github.com/PKUDigitalHealth/ECG-R1).

**Effect sizes.** SFT -> RL: diagnosis accuracy 79.33 -> 80.29, feature grounding 79.92 -> 80.57, lead evidence
validity 5.53 -> 5.81. RL without vs with the evidence reward: accuracy 79.96 -> 80.29, lead evidence validity
4.72 -> 5.81 (all VERIFIED). RL set 3,948 samples, one epoch, LR 1e-6, encoders and projectors frozen (VERIFIED).
On classification benchmarks ECG-R1 is not better than GEM (PTB-XL AUC 81.7 vs 83.4, CPSC F1 51.2 vs 61.1) but
is better on CSN 90.4 and G12EC 84.5 (VERIFIED).

**Cost here.** The repo already has GRPO / RFT scripts. 1-2 GPU-days for a 4k-sample stage with the Jaccard
reward on JSON label sets; no evidence reward needed for a first test.

**Why it might not transfer.** The reported accuracy gain is about 1 point and without confidence intervals.
The reward is computed against reference labels that are 23% noisy here. RL on a small set can shift style and
hurt other categories (report rhythm / AFib as hazard R3 requires).

### 4. Staged curriculum with experience replay and a short projector-only warm-up

**What it is.** Train easy, high-volume tasks first (report generation), then add harder ones (localisation,
multi-ECG) while replaying earlier data; ECG-LLM additionally trains only the projector for the first 1,500
steps before LoRA joins.

**Sources.** anyECG-chat, AAAI 2026, arXiv 2506.00942; ECG-LLM, arXiv 2607.16323; CAMEL, arXiv 2602.15677.

**Effect sizes.** anyECG-chat ablation (classification / localisation / multi-ECG): default 71.09 / 56.10 / 3.02;
single-stage training 61.21 / 50.62 / 2.95; no experience replay 66.32 / 53.88 / 3.04; no contrastive
pre-training of the encoder 68.24 / 53.69 / 2.82; full fine-tuning instead of LoRA 71.02 / 56.15 / 3.04
(VERIFIED). So LoRA vs full FT is a tie (matches the lab's result) and the curriculum is worth about 10 points
of classification in their setting.

**Cost here.** DeepECG-Tok already has Stage 1 -> Stage 3. The untested part is ordering inside Stage 3
(labels and measurements first, outcomes and free text later, with replay). One full run, 6-9 GPU-days; no new
code beyond a sampler schedule.

**Why it might not transfer.** Their single-stage baseline also trains the encoder from the start; with a
frozen tokenizer and an already pre-trained bridge, most of the benefit may already be captured.

### 5. Dual-axis (lead and time) question-conditioned connector

**What it is.** LEAP-LLM keeps a lead x time feature grid from a frozen per-lead encoder and reads it with two
question-conditioned cross-attention branches: 12 lead tokens and 99 time tokens, 111 tokens in total, with
lead-identity, lead-category and temporal position embeddings.

**Source.** "LEAP-LLM: Preserving lead-time structure for question-conditioned ECG interpretation", preprint,
Nov 2026, arXiv 2611.18809. No code or weights released (VERIFIED).

**Effect sizes.** Component ablation, CSN / G12EC accuracy: pooled baseline 78.2 / 71.2; + lead-time structure
82.3 / 74.2; + question conditioning 85.4 / 78.0; + positional embeddings 90.6 / 85.2. Branch ablation, PTB-XL F1:
lead only 51.7, time only 42.4, both 76.2; CODE-15% F1: 65.1, 77.6, 87.2 (VERIFIED). Against ECG-R1 on the same
data: G12EC 85.2-87.9 vs 84.5, PTB-XL F1 76.2 vs 73.7 (VERIFIED). Trained on 4x L40S.

**Cost here.** DeepECG-Tok's bridge axes are codebook-channel or time (82 slices); there is no lead axis because
the tokenizer latent is not lead-resolved (INFERRED from `models/bridge/bridge.py`). A lead branch therefore
needs a tokenizer or encoder that keeps leads separate, i.e. it belongs with STEP D (next tokenizer), not with a
bridge-only run. Stage 1 + Stage 3 after that: 8-12 GPU-days.

**Why it might not transfer.** LEAP fully fine-tunes the LLM; the lab's regime is frozen + LoRA. DeepECG-Tok
already has question conditioning and a time axis, which are two of LEAP's three gains. Unreviewed preprint.

### 6. Protocol-guided chain-of-thought targets (and CoT in general)

**What it is.** Train the model to write a fixed reading protocol before the answer (rate and rhythm; conduction,
axis and intervals; hypertrophy; ischemia and infarction; electrolytes and QT), with targets generated by an LLM
from measured features and the report.

**Sources.** ECG-R1 (arXiv 2602.04279); OpenTSLM, ICML 2026, arXiv 2510.02410; "ECG-Reasoning-Benchmark", 2026,
arXiv 2603.14326; "Encoder-Free ECG-Language Models" (ELF), 2026, arXiv 2601.18798.

**Effect sizes.** For: protocol-guided vs GEM-style targets +5.0 points of judged diagnosis accuracy (see
method 2). Against: OpenTSLM has no CoT-vs-direct ablation (VERIFIED). ELF reaches 58.55% on ECG-QA-CoT with no
encoder and still scores 39.94% with the ECG removed, i.e. about 68% of the accuracy is language prior
(VERIFIED). On the independent reasoning benchmark, ECG-R1 gets initial diagnosis accuracy 85.41% (PTB-XL) but
completes the full grounded reasoning chain in 5.90% of cases, and its accuracy falls to 22.70% when given the
correct reasoning history; PULSE 80.93 -> 35.18; GEM 84.37 -> 65.66; MedGemma-4B base 52.59 (VERIFIED).

**Cost here.** 30k CoT samples exist publicly (Apache-2.0, MIMIC-IV-ECG based). Longer outputs raise Stage-3
cost by roughly the output-length ratio; 8-12 GPU-days (INFERRED).

**Why it might not transfer.** The evidence says CoT improves how the answer reads to a judge, not whether the
finding is right, and the longer outputs cost latency at deployment.

### 7. Scale and coverage of QA on a frozen SSL encoder with all tokens kept (ECG-LLM)

**What it is.** A frozen MAE encoder whose 300 tokens all go through a token-wise MLP into a frozen Llama-3.1-8B
with LoRA r=128 on every attention projection, trained one epoch on 5.78M QA pairs including abnormal-enriched
sampling and numeric measurements converted to categorical descriptors.

**Source.** "ECG-LLM: Foundation Model for ECG-Based Cardiac Reasoning", preprint, Jul 2026, arXiv 2607.16323.

**Effect sizes.** EchoNext structural phenotypes from generated text: best F1 on 10 of 11 phenotypes among the
compared methods; the exception is reduced LVEF, where a linear probe on the same frozen encoder gets 0.60 vs
0.55 for the LLM (VERIFIED). ECG-QA PTB-XL exact match: verify 76.71, choose 68.32, query 38.26; numeric
single-query only 25.03 (VERIFIED). No ablations in the part I could read.

**Cost here.** The transferable pieces are data-side (abnormal-enriched sampling, binned numeric answers): no
extra GPU beyond a Stage-3 run. The token-preserving MLP is on the rejected list and this paper has no ablation
against a resampler, so it is not new evidence in the sense section 5 of NEXT_STEPS asks for.

**Why it might not transfer.** Same pattern as DeepECG-Tok: text matches a probe on most phenotypes but loses on
LVEF and on numbers. It confirms the problem rather than solving it.

### 8. Replace or complement the tokenizer with a pre-trained continuous encoder (MERL, MELP, ECG-CoCa, ESI)

**What it is.** Feed patch features of a contrastive or self-supervised ECG encoder to the LLM instead of, or
next to, tokenizer latents.

**Sources.** "Signal, Image, or Symbolic", 2025, arXiv 2505.18847; ELF, arXiv 2601.18798; HeartLLM, AAAI 2026,
arXiv 2508.15338; anyECG-chat; ECG-Byte, MLHC 2025, arXiv 2412.14373; MELP, ICML 2025, arXiv 2506.21803; MERL,
ICML 2024, arXiv 2403.06659; ESI, arXiv 2405.19366; arXiv 2608.12695.

**Effect sizes.** See question 1 below. In short: symbolic tokens won 9 significant comparisons vs 4 for MERL
features (VERIFIED); HeartLLM without discretisation drops from 40.71 to 35.77 average exact match (VERIFIED); a
MERL encoder beats a 2-layer conv stem by 2.6 accuracy points on ECG-Instruct 45K (VERIFIED). Encoder quality
does differ without an LLM: MELP zero-shot AUC 79.0 vs MERL 75.3; ESI linear probe 0.931 vs MERL 0.887
(VERIFIED).

**Cost here.** Stage 1 + Stage 3 with a new encoder: 8-12 GPU-days. Usable weights: MELP encoder (Apache-2.0,
HF), MERL (MIT, Google Drive), ECG-CoCa checkpoint (Google Drive, licence not stated).

**Why it might not transfer.** The lab's probe says the information is already in the tokenizer and the
continuous bridge is already in use; public encoders are trained on MIMIC only and at 500 Hz / 100 Hz, not
250 Hz MHI data.

### 9. Retrieval of similar ECGs' reports at inference

See method 1 for numbers (accuracy 9.65 -> 18.27; Q-Heart 0.605 -> 0.628). Listed separately because it needs a
report database at inference, which breaks the "signal in, text out" deployment rule and puts patient reports
inside the deployed system. Not recommended.

### 10. Question-conditioned option scoring with symbol decoupling (ECGJev)

**What it is.** Score True / False from the logit margin in one forward pass and randomise the option letters
during training so the model cannot learn letter or position priors.

**Source.** "ECGJev", preprint, Nov 2026, arXiv 2611.02041.

**Effect sizes.** CPSC2018 macro-F1 80.46 vs 76.06 for Q-Heart and 70.02 for anyECG-chat; swapping letters at
test time changes AP by at most 0.30 points; removing the ECGFounder waveform branch costs 15.9 F1; removing
question conditioning costs 0.71 (VERIFIED). No generation-vs-scoring ablation.

**Cost here.** The lab already has the P(Yes) readout; only the letter / wording randomisation is new. Under
1 GPU-day as an add-on to any Stage-3 run.

**Why it might not transfer.** Small public datasets, discriminative only; it does not address free text.

## Answers to the three questions

**Q1. Do continuous features from a strong pre-trained encoder beat discrete tokens for diagnosis-heavy QA?**
Not shown. The controlled comparisons with an LLM on top:
- Han et al. (2505.18847), same LLM and data, four input types: symbolic ECG-Byte tokens had 9 statistically
  significant wins, MERL features 4, image encoders 1 each; zero-shot accuracy 17.08 (symbolic) vs 16.08 (best
  signal encoder) (VERIFIED). No per-dataset ECG-QA table.
- HeartLLM: replacing discrete tokens by continuous embeddings lowers zero-shot PTB-XL QA from 40.71 to 35.77
  average exact match (VERIFIED).
- ELF: a pre-trained MERL encoder vs a small conv stem, 26.53 vs 23.96 accuracy on ECG-Instruct 45K; training
  the LLM alone matches training LLM + projection (59.15 vs 58.55) (VERIFIED). The LLM side dominates.
- anyECG-chat: contrastive pre-training of the encoder is worth 2.85 points of classification (71.09 vs 68.24);
  Q-Heart: fine-tuning rather than freezing the encoder is worth 4.1 points of exact match (0.628 vs 0.587)
  (VERIFIED).
- Without an LLM, continuous does beat VQ: frozen CNN embeddings vs K-means VQ tokens, AF detection AUPRC 0.877
  vs 0.610, single-lead Holter data (2608.12695, VERIFIED). This is a k-means codebook of 256, far weaker than an
  8 x 512 RVQ, so it says little about DeepECG-Tok (INFERRED).
Effect size to expect from an encoder swap: 0 to about 3 points, sign uncertain (INFERRED). The better-supported
lever is preserving structure in the connector (method 5), not the encoder's training objective.

**Q2. Does injecting computed measurements or detected features as prompt text help?**
- Detected labels as prompt text: yes, large where measured (ECG-Chat disease F1 1.76 -> 22.33, rhythm 13.04 ->
  43.39; ECG-LENS METEOR 0.650 -> 0.714), both from weak baselines (VERIFIED).
- Computed measurements as prompt text at inference: no controlled ablation found. GEM, ECG-R1, MEETI and EmERGE
  (MICCAI 2026, papers.miccai.org/miccai-2026/0342-Paper4833.html) feed FeatureDB measurements to GPT-4o /
  DeepSeek to write the training targets; the model input stays signal and image (VERIFIED). EmERGE, which makes
  the model write six evidence items before the diagnosis, reports judged diagnosis accuracy 79.96 vs 74.23 for
  GEM with 18k training samples, without an ablation of the evidence step (VERIFIED from the review page). GEM reports no with / without-grounding ablation (VERIFIED). HeartLLM's "without tabular
  features" ablation reports only "slight drops", no numbers (VERIFIED). ECG-Agent (ICASSP 2026, arXiv
  2601.20323) answers from a NeuroKit2 measurement tool and scores 3.44-3.54 vs 2.48 (GEM) and 2.27 (PULSE) on a
  1-5 judged accuracy scale, but that is an agent vs end-to-end comparison, not an ablation (VERIFIED).
- Measurements as training targets: the grounding style of target is worth about +5 points of judged diagnosis
  accuracy when the style is changed on the same ECGs (ECG-R1, VERIFIED); GEM over PULSE is +6 to +14 points of
  judged diagnosis accuracy with encoder and data changed together (VERIFIED).
So the effect of measurement injection is unquantified in the literature; a two-arm screen here (labels only,
labels + measurements) would be new information.

**Q3. Which training-data designs improved multi-label report accuracy most?**
1. Task coverage: adding morphology and then report tasks (PULSE: PTB-XL superclass F1 26.9 -> 70.4 -> 74.8; CPSC
   F1 31.0 -> 43.8 -> 57.6) (VERIFIED, confounded with volume).
2. Source diversity: adding MIMIC-IV-ECG to PTB-XL (CPSC 23.4 -> 52.4) (VERIFIED).
3. Labels in the prompt (ECG-Chat DDP, ECG-LENS), see Q2.
4. Curriculum with replay (anyECG-chat: 61.21 -> 71.09 classification; without replay 66.32) (VERIFIED).
5. Cleaning the target reports before training (ECG-LENS: BLEU-1 0.475 -> 0.558 from report preprocessing;
   relevant because 23% of DeepECG-Tok reference answers contradict the report) (VERIFIED for the number,
   INFERRED for relevance).
6. Lead-aware attention masking over per-lead tokens (CAMEL: PTB-XL superclass F1 69.15 -> 75.91, rhythm 21.08 ->
   34.27) (VERIFIED; only applies to per-lead token streams).
7. Reasoning supervision and RL: about +1 point (ECG-R1) (VERIFIED).

## Weights and datasets that could legally be used for pre-training

| asset | where | licence as listed | note |
|---|---|---|---|
| ECGInstruct (1.16M) and ECGBench | HF PULSE-ECG | Apache-2.0 (VERIFIED) | image-based; signals come from PTB-XL, MIMIC-IV-ECG, CODE-15%, ECG-QA |
| ECG-Grounding 30k (+ test sets) | HF LANSG/ECG-Grounding | Apache-2.0 (VERIFIED) | GPT-4o text from MIMIC-IV-ECG reports and FeatureDB features |
| ECG-Protocol-Guided-Grounding-CoT (30k + 3.95k RL + ECGInstruct copy) | HF PKUDigitalHealth | Apache-2.0 (VERIFIED) | DeepSeek text; whether raw feature values are in the text was not confirmed |
| PULSE-7B, GEM-7B, ECG-R1-8B-RL | HF | Apache-2.0 (VERIFIED) | already used as DeepECG-Bench baselines |
| MELP encoder | HF fuyingw/MELP_Encoder | Apache-2.0 (VERIFIED) | card has no training-data section |
| MERL encoders | GitHub + Google Drive | MIT (VERIFIED from README) | MIMIC-IV-ECG pre-training |
| ECG-CoCa checkpoint | Google Drive via GEM / ECG-R1 READMEs | not stated | ask authors before use |
| OpenTSLM | GitHub, HF | code MIT (VERIFIED); weights licence not stated | |
| MIMIC-IV-ECG v1.0 | PhysioNet | open access, ODbL v1.0 (VERIFIED) | follow the lab's MIMIC policy |
| CAMEL | HF CAMEL-ECG | not stated | MedGemma terms apply to the base (INFERRED) |
| ECG-LLM, LEAP-LLM | - | not released | |

## Top 3 picks for DeepECG-Tok

1. **Self-hint prompt with hint dropout (method 1).** Expected (INFERRED): JSON label micro-F1 0.645 -> 0.70-0.78
   if the probe ceiling check supports it; JSON judge +0.05 to +0.10; overall judge +0.01 to +0.03. Cost: ceiling
   check 0 GPU-days, screen 1 GPU-day, full run 6-9 GPU-days. Needs a lab decision on whether an internal probe
   is within the one-model rule.
2. **Deterministic feature-level / morphology QA, optionally with ECGInstruct co-training (method 2).** Expected
   (INFERRED): conduction 0.60 -> 0.65-0.70, infarct / ischemia 0.60 -> 0.63-0.66, overall +0.01 to +0.02. Cost:
   latent probe pre-screen under 0.1 GPU-day, CPU feature extraction, screen 1 GPU-day, full run 6-9 GPU-days.
3. **Short RL stage with a label-set (Jaccard) reward (method 3).** Expected (INFERRED): JSON label F1 +0.01 to
   +0.03, overall judge +0.005 to +0.02. Cost: 1-2 GPU-days with the existing GRPO scripts.

## Not worth a run

- **Swapping in a public pre-trained encoder (MERL, MELP, ECG-CoCa, ESI):** controlled LLM comparisons show 0 to
  3 points either way; the lab's probe says the tokenizer is not the bottleneck.
- **Encoder-free / BPE tokens (ECG-Byte, ELF):** gains are on NLG metrics and language-prior-heavy benchmarks; 68%
  of ECG-QA-CoT accuracy survives removing the ECG.
- **Token-preserving MLP projector (ECG-LLM style):** on the rejected list; the new paper has no ablation.
- **LLM-written chain-of-thought targets (ECG-R1, OpenTSLM style) as the main lever:** improves judged
  explanation, about +1 point accuracy, and is not grounded when tested (completion at most about 6%).
- **Retrieval of neighbours' reports:** breaks signal-in / text-out deployment and needs a patient-report store.
- **Adding an ECG-image branch (PULSE, GEM, ECG-R1):** GEM time series only vs time series + image is mixed
  (PTB-XL AUC 81.2 vs 82.7, CPSC AUC 76.3 vs 74.4); adds 600-2,900 tokens per ECG.
- **Lead-aware attention masking (CAMEL):** needs per-lead tokens inside the LLM; not applicable to 32 Q-Former
  queries.
- **Tool-calling agent (ECG-Agent):** multi-pass, not one forward pass per question.
- **Bigger or different base LLM:** the lab's own 27B test tied. Public evidence is mixed and limited to models
  of 3B or less (OpenTSLM Flamingo Llama-3.2 1B -> 3B: 38.14 -> 46.25 accuracy; ELF backbones 54.63 to 58.55),
  so nothing here overturns the lab result (numbers VERIFIED, conclusion INFERRED).
- **ECG-Expert-QA, ECG-QA-CoT as extra training data:** text-knowledge or template QA on PTB-XL; no evidence of
  transfer to report accuracy, and ECG-QA is already inside ECGInstruct.
