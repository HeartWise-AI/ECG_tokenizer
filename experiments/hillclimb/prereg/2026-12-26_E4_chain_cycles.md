# E4: two more cycles of 2,000 steps in the benchmark format (6,000 and 8,000 steps)

Pre-registered 2026-12-26 (ET) by Claude for Robert, before either cycle was trained. No smoke run was needed: the
training path is the one of the E3 "more steps" arm (warm start from a checkpoint written by this trainer), with
another training file.

## Why

E3 (2026-12-26) adopted two things: every culprit-artery question in the training file (macro item score 0.790
after 2,000 steps from the published model), and a longer benchmark-format run (0.788 after 4,000 steps). E4
carries both: it continues the 4,000-step checkpoint for two more cycles, each with all culprit-artery questions.
A single long run is not used because the trainer's restart is weights-only; a cycle is a job of about 18 hours
that the shared server can absorb, and E3 showed that a cycle with a restarted schedule adds to the previous one.

## Data

Folder `/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/screens/E4/`, built by
`scripts/hillclimb/build_e4_chain_sets.py` (seed 20261226), 512,000 benchmark-format rows per cycle:

- cycle 3: `e4_chain_cycle3_n512000_v3.parquet`, sha256
  `60e6844b05ff879eb0218bed0c054b01d38840f07c63221a4dc2ecb969ddc99a`
- cycle 4: `e4_chain_cycle4_n512000_v3.parquet`, sha256
  `95e624d0dd6a930c7a1c04cc1296db1880b970d6b385a52ffa1248251713eaa3`

Composition: the rows per question type of the E2 benchmark-format file, except culprit artery (all 1,216
questions of the training set in each file instead of 74; the 1,142 extra rows replace interpretation, JSON
interpretation and classification rows, 1.2% of each). Rows are drawn by sampling weight from rows the chain has
not used (E2 file, E3 "more steps" file, earlier cycle). Rows already seen by the chain: 757 in cycle 3, 7,936 in
cycle 4 (5,863 of them infarct and ischemia category questions, which run out; the rest culprit artery and
occlusion severity).

**Departure from the E3 decision, by Claude, before any E4 result; Robert to confirm or revert.** E3's "go"
said that every later training file holds all culprit-artery *and* occlusion-severity questions. The intervals
added after that decision show that the arm trained on all occlusion-severity questions lost balanced accuracy
on the written occlusion answer: −0.031 (−0.065 to −0.002) against E2, one interval excluding 0 among eight
comparisons, with a mechanism: the share of "Yes" answers in training falls from 13% (E2 file) to 6% (all
questions), and sensitivity from 0.60 to 0.53. E4 therefore keeps 2,346 occlusion-severity questions per file,
drawn by sampling weight from all of them (11% "Yes" in both files), and takes whole only the culprit-artery
questions. Files v1 (all occlusion-severity questions) and v2 (weighted draw from unused rows only, 8% "Yes")
were built, not used, and deleted.

Selection set and validation-loss set: as in E2 and E3. Nothing from DeepECG-Bench is used.

## Runs

| Cycle | Starts from | Training file | Steps in the benchmark format at the end | Compared with |
|---|---|---|---|---|
| 3 | E3 "more steps" checkpoint (sha256 `307c5262…eff8`) | cycle 3 | 6,000 | E3 "more steps" |
| 4 | end of cycle 3 | cycle 4 | 8,000 | cycle 3 |

Recipe: the E3 "more steps" config (template `config/llm_finetuning/medgemma/hillclimb_e4_chain_cycle3.yaml`;
`scripts/hillclimb/e4_chain.sh` rewrites only the warm start and the training file for each cycle). 2,000
optimizer steps of 256 samples per cycle, schedule restarted in each cycle (100 warm-up steps, cosine decay), seed
42, one GPU, never GPU 0. Cycle 4 trains as soon as cycle 3's training ends, whatever cycle 3's score: decoding
runs on another free card and takes about 8 hours.

## Checkpoint rule and read-out

The end-of-pass checkpoint of each cycle (`checkpoint_epoch_1.pt`); a partial cycle is rerun from its start.
Each is decoded once on the full selection set with the E1 decoding and scored with
`scripts/hillclimb/e2_score.py` (item scores per question type, macro over types with at least 30 questions,
balanced accuracy of the written outcome answers; 1,000 paired patient-level bootstraps, seed 0).

## Decision rule

A cycle is **kept** if, against the checkpoint it started from:
- the macro item score is higher by at least 0.005 with the paired interval above 0;
- no question type with at least 30 questions is lower by more than 0.02;
- the mean balanced accuracy of the written answers for structural heart disease, occlusion and AFib within 5
  years is not lower by more than 0.010 (point difference).

Otherwise the cycle is **not kept** (reported as "same", or "stop" if the macro item score is lower by at least
0.005 with the interval excluding 0).

The model carried forward is the last kept cycle in order: cycle 4 only if cycles 3 and 4 are both kept. If cycle
3 is not kept, cycle 4 is scored against E3 "more steps" with the same rule. If neither is kept, the E3
checkpoints stay the best and more steps in this recipe are stopped.

The carried-forward checkpoint is a candidate to lock. It is tested on DeepECG-Bench only when Robert says so,
once, next to the published model.

Descriptive only: each cycle against published and against E3 "rare outcomes"; JSON label F1; LVEF error; each
outcome answer with its interval; culprit-artery answers.

Expected (estimates): cycle 3 +0.010 to +0.020 macro (about +0.011 from culprit artery alone if it reaches the
0.71 of "rare outcomes"); cycle 4 0.000 to +0.010. The selection set has been read by four trained checkpoints
and will be read by two more: the numbers are optimistic.

## Cost

About 36 hours of training on one card, and 8 hours of decoding per cycle on any free card.

## Amendments (Robert only, dated, before the result exists)

None.

## Result and decision (2026-12-29, written after the run)

Run: the chain was queued 2026-12-26 01:19 ET. A first start at 15:08 ET ran out of memory within 2 minutes
(another job took the same card at the same moment; nothing trained). Restarted 15:17 ET on GPU 1: cycle 3
(W&B `fepo1gfw`) trained until 2026-12-27 10:55 ET, cycle 4 (W&B `dnm58gsl`) until 2026-12-28 07:24 ET. No other
card was free, so decoding ran on GPU 1 after the chain: cycle 3 until 2026-12-28 19:22 ET, cycle 4 from
2026-12-29 00:05 to 08:59 ET. Scored 2026-12-29 09:05 ET. Tables:
`experiments/hillclimb/results/E4/cycle<K>/e2_results.md` and `.json`.

Scored checkpoints (end of each pass), under
`/media/data1/models/ECG_Tokenizer/hillclimb/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma/`:
- cycle 3 (6,000 steps): `fepo1gfw_20261226-201755/checkpoint_epoch_1.pt`, sha256
  `c72bc8f375d9fc934204c6626a5712d638adf6c738d19841a4ccc539d65701b3`
- cycle 4 (8,000 steps): `dnm58gsl_20261227-155551/checkpoint_epoch_1.pt`, sha256
  `232d6004b47c6bac456509e933bc3fc8cb219cba9932bcef552be7789e89bc2a`

Selection set: 4,351 ECGs, 22,558 questions, all decoded for both cycles. 95% intervals: 1,000 paired
patient-level bootstraps.

| Measure | published | more_steps (4,000) | cycle 3 (6,000) | cycle 3 minus more_steps | cycle 4 (8,000) | cycle 4 minus cycle 3 |
|---|---|---|---|---|---|---|
| Macro item score | 0.720 | 0.788 | 0.802 | +0.014 (0.004 to 0.024) | 0.798 | −0.004 (−0.011 to 0.003) |
| Culprit artery (n = 68) | 0.588 | 0.559 | 0.721 | +0.162 (0.059 to 0.279) | 0.691 | −0.029 (−0.103 to 0.044) |
| LVEF | 0.656 | 0.705 | 0.714 | +0.010 (−0.011 to 0.031) | 0.703 | −0.011 (−0.031 to 0.008) |
| Classification | 0.729 | 0.769 | 0.764 | −0.005 (−0.013 to 0.002) | 0.758 | −0.005 (−0.012 to 0.002) |
| JSON label micro-F1 / macro-F1 | 0.676 / 0.291 | 0.784 / 0.468 | 0.786 / 0.467 | | 0.784 / 0.463 | |
| LVEF mean absolute error, points | 6.85 | 6.16 | 6.19 | | 6.52 | |
| Written outcome answers, mean balanced accuracy (structural heart disease, occlusion, AFib) | 0.690 | 0.695 | 0.685 | −0.0097 (−0.020 to 0.001) | 0.668 | −0.016 (−0.031 to −0.002) |
| Occlusion, balanced accuracy | 0.805 | 0.811 | 0.809 | −0.002 (−0.021 to 0.017) | 0.770 | −0.040 (−0.076 to −0.009) |
| AFib within 5 years, balanced accuracy | 0.629 | 0.607 | 0.588 | −0.018 (−0.032 to −0.005) | 0.578 | −0.010 (−0.025 to 0.004) |
| LVEF 40% or less, balanced accuracy | 0.782 | 0.765 | 0.737 | −0.028 (−0.065 to 0.010) | 0.694 | −0.043 (−0.079 to −0.009) |

**Cycle 3: kept.** Macro +0.014 with the interval above 0 (rule: at least +0.005); the largest loss on a question
type with at least 30 questions is 0.005 (classification); the mean outcome balanced accuracy is lower by 0.0097
(rule: not by more than 0.010). The third clause passes by 0.0003. Most of the macro gain is culprit artery
(0.162 / 13 = 0.012).

**Cycle 4: not kept ("same").** Macro −0.004 with the interval including 0; the mean outcome balanced accuracy
falls by 0.016 with the interval excluding 0.

**Model carried forward: cycle 3** (6,000 steps in the benchmark format; macro item score 0.802 against 0.720 for
the published model, +0.082, 0.071 to 0.093). It is the candidate to lock. More steps in this recipe are
stopped. Not tested on DeepECG-Bench: that is Robert's call.

What the rule does not cover, reported as found:
- **Each further cycle moves the written outcome answers toward the majority answer.** Share of "low" AFib-risk
  answers: published 0.69, 2,000 steps 0.70, 4,000 steps 0.81, 6,000 steps 0.84, 8,000 steps 0.85 (reference
  0.78). Sensitivity for LVEF 40% or less: 0.69, 0.63, 0.61, 0.54, 0.44. Against the published model, cycle 3
  loses on AFib (−0.040, −0.060 to −0.022) and LVEF 40% or less (−0.045, −0.087 to −0.008) and is level on
  structural heart disease (+0.020, −0.001 to 0.041) and occlusion (+0.005, −0.026 to 0.036).
- **The model's Yes/No probability does not change across the chain** (AUROC of the probability readout on the
  selection set, no threshold fitted, descriptive; published, 2,000, 4,000, 6,000, 8,000 steps): structural
  heart disease 0.730, 0.737, 0.731, 0.737, 0.735; occlusion 0.923, 0.911, 0.883, 0.900, 0.903; AFib 0.577,
  0.610, 0.610, 0.583, 0.593; LVEF 40% or less 0.803, 0.784, 0.773, 0.754, 0.793. Training on the benchmark
  format improved how the answers are written, not what the model knows about the outcomes; the written
  outcome answer drifts because the decision point moves, not the ranking.
- The item score and the balanced accuracy of the outcome answers now pull in opposite directions (AFib risk
  item score 0.683 to 0.745 while its balanced accuracy falls from 0.629 to 0.588). Which one the next model
  favours is Robert's decision.
- The selection set has been read by six trained checkpoints.

Deviation: decoding ran after the chain on the same card instead of in parallel (no other free card); no effect
on the result.
