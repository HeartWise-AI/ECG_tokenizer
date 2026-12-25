# E3 screen: rare outcome questions at full size, and 2,000 more steps

Pre-registered 2026-12-24 (ET) by Claude for Robert, before either arm was trained. A two-step smoke run of the
warm start from the E2 checkpoint is described at the end; it was not scored.

## Why these two arms

E2 (2026-12-24) adopted the benchmark's answer format: macro item score 0.763 against 0.704 for the same training
on the published format and 0.720 for the published model. Two things it left open:

1. **Culprit artery fell** from 0.588 (published) to 0.397 (E2 benchmark-format arm) and 0.324 (control), on 68
   questions. Audit after the result (2026-12-24, executed, label counts only): the E2 training files held 74
   culprit-artery rows of 512,000, and the sampling weights of the published training file skewed them: 30% name
   the proximal circumflex, against 8% in the full training set and 3% in the selection set. Both trained arms
   then answer "proximal circumflex" in 32 and 42 of 68 questions (published: 17). The full training set has
   1,216 culprit-artery questions, one per ECG.
2. **Whether more training in the benchmark format keeps paying.** E2 trained 2,000 steps (512,000 of 5.06 million
   benchmark-format questions). A full pass costs about 180 GPU-hours, so the dose is tested first.

## Data

Folder `/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/screens/E3/`, built by
`scripts/hillclimb/build_e3_screen_sets.py` (seed 20261224) from the benchmark-format training file
(`train_m5000k_h5000k_benchfmt_qa_v1.parquet`); 512,000 rows each.

- rare_outcomes: `e3_screen_rare_outcomes_n512000_v1.parquet`, sha256
  `afc9e7b229cdea11fff48888e613f38ab1831d12e046da164743a77c65b3fa41`. The E2 benchmark-format file with its
  culprit-artery and occlusion-severity rows replaced by every such row of the training set (culprit artery 74 to
  1,216, occlusion severity 2,346 to 20,602; labels in their natural proportions). The 19,398 extra rows take the
  place of randomly chosen interpretation, JSON interpretation and classification rows (each of these three loses
  6.7%). 95.7% of rows are identical to the E2 file at the same position.
- more_steps: `e3_screen_more_steps_n512000_v1.parquet`, sha256
  `0b8d60a145f5a13ad498a0299658e716d2b3a9eb5f659d2178fbe0f8e632a385`. A new draw with the same number of rows per
  question type as the E2 benchmark-format file, from rows E2 did not use (0 rows in common), with probability
  proportional to the sampling weight. Its 74 culprit-artery rows have close to natural proportions (proximal
  circumflex 8%).
- Selection set and validation-loss set: as in E2 (`mhi_val_eval_benchfmt_qa_v1.parquet`, 4,351 ECGs, 22,558
  questions; `mhi_val_fit_benchfmt_qa_v1.parquet` for the loss, monitoring only).
- Nothing from DeepECG-Bench is used.

## Arms

| Arm | Starts from | Training file | Compared with | Question |
|---|---|---|---|---|
| published | | none (E1 output, corrected decoding) | | reference |
| e2_benchfmt | published | E2 benchmark-format file (E2 output, not rerun) | | base for both arms |
| rare_outcomes | published | rare_outcomes | e2_benchfmt | does full coverage of the two rare outcome questions restore culprit artery without cost elsewhere? |
| more_steps | E2 benchmark-format checkpoint (sha256 `2e78cbc6…a0c8`) | more_steps | e2_benchfmt | do 2,000 more steps on new rows add to the first 2,000? |

rare_outcomes and e2_benchfmt differ only in 4.3% of the training rows (same recipe, seed and row order), so the
E2 arm is its matched control. more_steps has no retraining control: it is compared with the checkpoint it starts
from, and its schedule restarts (warm-up of 100 steps, then cosine decay), which is part of what is tested.

## Recipe

Configs `config/llm_finetuning/medgemma/hillclimb_e3_screen_rare_outcomes.yaml` and `..._more_steps.yaml`: the E2
benchmark-format config with only the training file changed, and for more_steps the warm start. 2,000 optimizer
steps of 256 samples (batch 4, 64 accumulation steps), one GPU per arm, seed 42, never GPU 0. Launch:
`bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e3_arm.sh <arm>`.

## Checkpoint rule and read-out

As in E2: the end-of-pass checkpoint (`checkpoint_epoch_1.pt`), no choice among checkpoints; a partial run is not
scored and is rerun from the start. Decoded once on the full selection set with the E1 decoding
(`scripts/hillclimb/e2_readout.sh`), scored with `scripts/hillclimb/e2_score.py` (item scores per question type,
macro over types with at least 30 questions, 1,000 paired patient-level bootstraps, seed 0). No LLM judge.

## Decision rules

**rare_outcomes against e2_benchfmt**
- **go** (every later training file holds all culprit-artery and occlusion-severity questions): culprit-artery
  item score higher by at least 0.10 with the paired interval above 0, macro item score not lower (point
  difference at least 0), and no other question type lower by more than 0.02.
- **stop**: macro item score lower by at least 0.010 with the interval excluding 0.
- **same**: anything else. The culprit-artery difference is still reported with its interval (68 questions: a
  difference below about 0.12 cannot be distinguished from 0).

**more_steps against e2_benchfmt**
- **go** (a longer benchmark-format training run is the next model): macro item score higher by at least 0.010
  with the paired interval above 0, and no question type lower by more than 0.02.
- **stop**: macro item score lower by at least 0.010 with the interval excluding 0.
- **same**: anything else; then more data in the same recipe is not the next step.
- If the first condition of "go" holds but a question type falls by more than 0.02, the result is "go with a
  named loss".

Descriptive only: both arms against published; JSON label F1; LVEF error; written outcome answers; distribution
of the culprit-artery answers; validation loss.

Expected (estimates): rare_outcomes restores culprit artery to 0.5 to 0.6 (macro +0.01); more_steps adds +0.005
to +0.02 macro. Two arms on one validation set that has now been read by three trained checkpoints: the numbers
are optimistic, and the claim is made later on DeepECG-Bench with a locked model, once.

## Cost

About 18 hours of training and 8 hours of decoding per arm on one card (measured in E2).

## Smoke run (2026-12-24 20:16 ET, GPU 1, not scored)

Two optimizer steps of the more_steps config: the E2 checkpoint loads in the trainer (434 of 434 adapter tensors
matched), mean training loss 0.12 (0.67 for the published model on this format), 1.98 batches per second. The
smoke checkpoint was deleted.

## Amendments (Robert only, dated, before the result exists)

None.
