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
