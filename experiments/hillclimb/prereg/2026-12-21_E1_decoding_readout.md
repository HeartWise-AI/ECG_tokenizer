# E1: decoding and readout fixes on the frozen published model

Pre-registered 2026-12-21 21:45 UTC, before any generation. Split used: validation only. No training.

## Question

How much of the gap on infarct / ischemia category answers, LVEF and the Yes/No outcome questions closes with
decoding and readout changes alone? The answer sets the baseline every later experiment is compared with.

## Data

- Validation: MHI `Split == "val"` ECGs (not in the LLM training pool), question-answer pairs built with
  `deepecg_bench.qagen` (seed 20261103), at most 5,000 ECGs, all ECGs with an outcome label kept first.
  File and hash recorded here before the first generation: (to fill).
- Threshold fitting set: a separate 5,000-ECG draw from the MHI training split, patient-disjoint.
- Model: `/media/data1/models/ECG_Tokenizer/e4dw86nh_20251220-232839/best_model.pt` (sha256 recorded before use).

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
the 0 to 9 digit tokens at each position. Unparsed answers count as wrong. Prompts are the training prompts of
the published model.

## Amendments (Robert only, dated, before the result exists)

| Date | By | Change |
|---|---|---|
