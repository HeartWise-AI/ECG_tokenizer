# E5: Yes/No probability readout of the outcome questions, on the E4 candidate

Pre-registered 2026-12-29 (ET) by Claude for Robert, before the candidate was decoded on the threshold-fitting
half. No training.

## Why

E4 kept the 6,000-step checkpoint (macro item score 0.802 on the selection set, published model 0.720), but its
written outcome answers moved toward the majority answer: mean balanced accuracy over structural heart disease,
occlusion and AFib 0.685 (published 0.690), AFib 0.588 (0.629), LVEF 40% or less 0.737 (0.782). The model's
Yes/No probability did not move (AUROC on the selection set, no threshold: 0.737, 0.900, 0.583, 0.754). E1
tested a readout that takes the outcome answer from that probability with a threshold fitted on validation; on
the published model it was adopted as a readout for occlusion only. E5 repeats it on the candidate, because a
drifting decision point is what such a readout corrects.

## What is run

- Checkpoint: E4 cycle 3, `fepo1gfw_20261226-201755/checkpoint_epoch_1.pt`, sha256
  `c72bc8f375d9fc934204c6626a5712d638adf6c738d19841a4ccc539d65701b3`.
- One inference pass on the threshold-fitting half of the MHI validation split
  (`mhi_val_fit_benchfmt_qa_v1.parquet`, 4,457 ECGs, outcome questions only), E1 decoding, with the Yes/No
  margins: `bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e2_readout.sh <checkpoint> <out> --qa <fitting file> --only-outcomes`.
  Output: `/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E5_candidate_cycle3/fit/`.
- The selection-set outputs of the candidate already exist (`runs/E4_chain/cycle3/`): written answers and
  margins. Nothing from DeepECG-Bench is used.

## Readout and score

As E1 arm A4, unchanged: mean of the Yes/No margins of the outcome question, logistic fit and Youden threshold
on the fitting half, applied unchanged to the selection set. Scored with `scripts/hillclimb/e5_score.py`
(reproduces the E1 rows of the published model: 0.661, 0.851, 0.558, 0.714): sensitivity, specificity, balanced
accuracy, AUROC; 1,000 paired patient-level bootstraps, seed 0.

## Decision rule (per outcome: structural heart disease, occlusion, AFib within 5 years)

Against the candidate's own written answer:
- **go as a readout**: balanced accuracy higher by at least 0.02 with the paired interval above 0;
- **stop**: lower, with the interval excluding 0;
- **same**: anything else.

LVEF 40% or less is descriptive (the benchmark reads it from the written number). Also descriptive: the
candidate's probability readout against the published model's written answer and against the published model's
probability readout; the mean over the three outcomes.

A "go" makes the readout available; whether an answer read from the probability may count in the paper's
headline is Robert's ruling (open since 2026-12-21). It does not change the item scores: the written text stays
what the model writes.

Expected (estimates): occlusion +0.03 to +0.06; structural heart disease +0.01 to +0.04; AFib unclear (its
probability AUROC, 0.58, is at the level of the written answer's balanced accuracy).

## Cost

About 3 hours on one card (E1: 5,383 generations on the fitting half).

## Amendments (Robert only, dated, before the result exists)

None.
