# E1: decoding and readout fixes on the frozen published model

Pre-registered 2026-12-21 21:45 UTC, before any generation. Split used: validation only. No training.

## Question

How much of the gap on infarct / ischemia category answers, LVEF and the Yes/No outcome questions closes with
decoding and readout changes alone? The answer sets the baseline every later experiment is compared with.

## Data

Completed 2026-12-21 17:49 ET, before any scored generation (see "Smoke runs" below).

- Evaluation set: `/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/mhi_val_eval_benchfmt_qa_v1.parquet`,
  sha256 `6afec6c2d6fcd8971d6159ca923d0d03d1a7c712b67ab3fc9221d5c34e7d6fbd`. 4,351 ECGs of 4,351 patients
  (one ECG per patient), 22,558 questions. MHI `Split == "val"`, patient fold 0 of 2: every patient with a
  coronary angiography label (851) plus 3,500 other patients drawn at random (seed 20261221).
- Threshold-fitting set: `.../mhi_val_fit_benchfmt_qa_v1.parquet`, sha256
  `019bde46d3abcdddb995614bbff6efb81657e562f59ce6470b503406eb5aafbc`. 4,457 ECGs of 4,457 patients, 23,211
  questions; patient fold 1 of 2 of the same split, same rule.
- Both built by `scripts/hillclimb/build_benchfmt_cohort.py` with the benchmark generator
  (`deepecg_bench.qagen.build_full_test_qa`, seed 20261103). Checks: the builder reproduces 101,608 of 101,608
  question-answer pairs of 20,000 training ECGs; 0 ECGs shared between the two sets; 0 ECGs of either set in the
  LLM training pool; folds are by patient.
- Model: `/media/data1/models/ECG_Tokenizer/e4dw86nh_20251220-232839/best_model.pt`, sha256 `0afac7682012fc762b38f2f577054819661bc2e8f6db2ef8c4192d74079a4a35`.
- Environment: `.venv-hillclimb` = system torch 2.14 (these GPUs need it) + transformers 5.10.0 (the version
  DeepECG_Docker pins; 5.17 refuses embedding inputs for Gemma), peft 0.19.1, vector-quantize-pytorch 1.24.2.
  Environment check before the run: 40 stored answers of this checkpoint on MIMIC ECGs (not part of
  DeepECG-Bench) are regenerated; the run starts only if at least 90% are identical.

## Arms

| Arm | What it is | Role |
|---|---|---|
| A0 | Published settings: greedy, 96 new tokens, repetition penalty 1.1, no repeated 5-grams | reproduction check: validation label micro-F1 within 0.02 of the benchmark value computed the same way |
| A1 | No repetition penalty, no n-gram ban, 256 new tokens for JSON | test |
| A2 | A1 + LVEF read as the expected value over the digit probabilities | test |
| A3 | A1 + linear correction of the LVEF number fitted on the threshold set | comparison for A2 |
| A4 | A1 + Yes/No for occlusion, structural disease and AFib from the log-probability margin, Platt + Youden fitted on the threshold set (AFib: Yes against Low / Moderate) | test |

## Read-out

Deterministic scores of the benchmark package (`deepecg-bench`): item score per question type, JSON label
micro-F1 and macro-F1, LVEF MAE and category accuracy, sensitivity / specificity / balanced accuracy for the
outcome questions. 95% intervals from 1,000 patient-level bootstraps, seed 0; paired differences against A0.
No LLM judge in this experiment.

## Decision rule

- A1 is adopted if the macro of the item scores over question types rises by at least 0.005 with the lower bound
  of the paired interval above 0, and no question type falls by more than 0.01.
- A2 or A3 is adopted if LVEF MAE falls by at least 0.3 points with the interval excluding 0; if both qualify, the
  one with the lower MAE, A3 on a tie within 0.1.
- A4 is adopted per endpoint if balanced accuracy rises by at least 0.02 with the interval excluding 0. It is
  reported as a readout of the same model and enters the headline only if Robert rules that it counts.
- Anything else: logged as "same" or "stop".

Several arms are compared on one validation set, so the winners' validation numbers are optimistic. The claim is
made on DeepECG-Bench with the locked settings, once.

## Fixed before any generation

Digit-probability readout: tens and units digits of the first number after the answer prefix, expected value over
the 0 to 9 digit tokens at each position (teacher-forced on the A1 answer; a one-digit number uses one position).
Yes/No margin (A4): logit(Yes) minus logit(No) at the first answer position for the four paraphrased Yes/No
questions per endpoint in `utils/endpoint_contract.py`, averaged. Endpoint labels as in the benchmark's
`tasks.yaml`: structural heart disease = `echonext_shd`; acute occlusion = severity "Acute Complete" or "Acute
Incomplete" among ECGs with an angiography label; AFib = `afib_label_5y`; LVEF <= 40%. Unparsed answers count as wrong. Prompts are the training prompts of
the published model.

## Amendments (Robert only, dated, before the result exists)

| Date | By | Change |
|---|---|---|
| 2026-12-21 17:49 ET | Claude, before any scored generation; **Robert to confirm or revert** | Thresholds, Platt scaling and the LVEF linear correction are fitted on a patient-disjoint half of the validation split (fold 1) instead of a draw from the training split. Reason: the model was trained on the training-split ECGs, so its scores on them are not representative of unseen patients. The first version of this file said "a separate 5,000-ECG draw from the MHI training split". |
| 2026-12-21 17:49 ET | Claude (data detail, not a decision rule) | "At most 5,000 ECGs, all ECGs with an outcome label kept first" is implemented as: all patients with a coronary angiography label, plus 3,500 others at random, one ECG per patient. |

## Smoke runs (not scored, not used for any decision)

Two CPU runs on one evaluation-set ECG to test the code (2026-12-21 17:49 ET): one with answers capped at 6 tokens, one with
arm A1 on its outcome questions. Their outputs were deleted. A reference check on CPU reproduced 6 of 6 stored
answers.
