# Literature sweep 2026-12-21: shared context for all research agents

## The model we want to improve

DeepECG-Tok: a 12-lead ECG question-answering model (HeartWise AI lab, Montreal Heart Institute).

- Pipeline: ECG signal (12 leads, 10 s, 250 Hz) -> frozen VQ-VAE tokenizer (`x1_split`, ~6M params, 8 RVQ
  codebooks x 512 codes) -> instruction-aware Q-Former bridge (6 layers, 32 queries; best version attends over
  82 time slices of the continuous latent) -> MedGemma-4B-it with LoRA r=32 on the top 12 layers.
- Training: Stage 1 bridge pre-training (ECG-text), then Stage 3 LLM fine-tuning on ~7-10M template QA pairs
  generated from report labels (77 diagnosis classes), MUSE measurements and outcome labels (echo LVEF,
  structural heart disease, angiography-confirmed acute coronary occlusion, 2/5-year incident atrial fibrillation).
  MHI (Montreal) + MIMIC-IV-ECG data. One epoch ~150k-300k steps, 2-3 GPUs, 2-4 days.
- The repo already has scripts for GRPO, DPO, SFT and RFT datasets (`scripts/`), auxiliary heads, and a
  P(Yes) log-prob readout. Program state and the list of rejected ideas: `docs/tokenizer_aux_loss/NEXT_STEPS.md`
  (read sections 1, 3, 5, 6 before proposing anything).

## Where it stands (DeepECG-Bench, 25,000 MHI test ECGs from 14,815 patients (v1.0.0 had 4,998), published reference model = run e4dw86nh)

LLM-judge score, 1,000-ECG generative subset (0-1, higher is better), DeepECG-Tok vs best other model:

| question type | DeepECG-Tok | best other |
|---|---|---|
| overall | 0.685 | 0.534 (ECG-R1-8B); Gemini 4 Neon 0.527, GPT-6.2 Astra 0.510, Claude Opus 5.5 0.478 |
| culprit artery (n=14) | 0.43 | 0.64 |
| LVEF | 0.46 (MAE 8.0 EF points, category correct 51%) | 0.36 |
| JSON interpretation | 0.54 (label micro-F1 0.645) | 0.34 |
| infarct / ischemia | 0.60 | 0.645 (PULSE-7B, GEM-7B) |
| conduction | 0.60 | 0.744 (Gemini 4 Neon), 0.725 (GPT-6.2 Astra) |
| AFib risk | 0.61 | 0.35 |
| structural heart disease | 0.63 | 0.61 |
| free-text interpretation | 0.66 (labeler macro-F1 0.338) | 0.585 |
| chamber enlargement | 0.74 | 0.76 |
| classification / rhythm / other | 0.855 / 0.89 / 0.84 | 0.82 / 0.79 / 0.66 |

The readout gap (same test ECGs): the generated text is far below what discriminative models extract.

| endpoint (AUROC) | generated text | P(Yes) log-prob of same LLM | dedicated classifier (DeepECG-SSL heads) |
|---|---|---|---|
| structural heart disease | 0.653 | 0.721 | 0.735 |
| LVEF <= 40% | 0.854 | - | 0.912-0.938 |
| acute coronary occlusion | 0.712 (sens 0.44) | 0.858 | 0.857 |
| AFib within 5 years | 0.597 | 0.58 (0.79 with a corrected readout on a newer checkpoint) | 0.759 |
| 77 diagnoses, macro AUROC | (label micro-F1 0.65-0.75 in text) | - | 0.979 (DeepECG-SL); 0.958 non-linear probe on OUR frozen tokenizer; 0.774 linear probe |

So the frozen tokenizer carries most of the information (non-linear probe 0.958), but the bridge + LLM do not
turn it into correct text, especially for many-label outputs, numbers (LVEF), and rare or fine-grained findings.

A newer internal checkpoint (72g2pvq9, time-axis bridge, Aug 2026) is +0.04 judge over the published one on an
internal sample; endpoints did not move between bridges ("tokenizer-capped").

## Constraints that decide what is usable

- Compute: 4 to 8 GPUs. This server has 4x 48 GB (RTX PRO 5000 Blackwell); a second node has H200s (141 GB).
  A full run should fit in <= 1 week on <= 8 GPUs; cheap screens (<= 1 GPU-day) are preferred.
- One deployable model: signal in, text out, one forward pass per question. No ensembles, no best-of-N with a
  judge, no test-time access to labels. A calibrated log-prob readout of the same model is allowed.
- DeepECG-Bench is the locked test set: nothing may be trained, tuned or selected on it. All selection happens
  on train-side validation data.
- Data are hospital data under a DUA: no patient data to online services. Open-weights models only for training.
- Labels are noisy: about 23% of generated reference answers contradict the cardiologist report.

## Already tried or rejected (do not propose again without new evidence)

See `docs/tokenizer_aux_loss/NEXT_STEPS.md` section 5: MLP projector instead of Q-Former (frozen+LoRA regime),
query-orthogonality regulariser, more codebooks / 16-codebook tokenizer, fully unfreezing the tokenizer,
best-of-N with judge selection, softmax codebook fusion. Also tried: MedGemma-27B (tie with 4B), full
fine-tuning of MedGemma without LoRA, auxiliary classification heads on the LLM (discrimination up, generation
down), binary Yes/No QA augmentation (macro AUROC 0.61 -> 0.71), Qwen vs MedGemma base, continuous bridge.

## What each note must contain

At most 10 methods, best first. For each: what it is (two sentences); source (title, year, venue, link or
arXiv id); the effect size reported and on what data; what it would cost to try here (GPU-days on 48 GB cards,
code changes); why it might not transfer. Mark what you VERIFIED in the source versus what you INFER.
End with your top 3 picks for this model and a "not worth a run" list with one-line reasons.
Write the note as Markdown to the path given in your task. No patient data in the note.
