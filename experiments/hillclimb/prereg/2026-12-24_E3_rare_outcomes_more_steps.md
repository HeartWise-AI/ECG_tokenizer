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

## Result and decision (2026-12-26, written after the run)

Runs: rare_outcomes on GPU 1 (W&B `tdzbmnq5`), training 2026-12-24 20:23 ET to 2026-12-25 14:33 ET, decoding
until 2026-12-26 00:44 ET; more_steps on GPU 3 (W&B `a3ly9lb4`), training 2026-12-24 20:26 ET to 2026-12-25
14:36 ET, decoding until 23:35 ET. Scored 2026-12-26 00:48 ET. Tables:
`experiments/hillclimb/results/E3/<arm>/e2_results.md` and `.json`.

Scored checkpoints (end of the single pass), under
`/media/data1/models/ECG_Tokenizer/hillclimb/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma/`:
- rare_outcomes: `tdzbmnq5_20261225-012355/checkpoint_epoch_1.pt`, sha256
  `5b857ecc5550197b23a6c8a8c5c2054fabdfdf92be0928823ae2537415bcfa2f`
- more_steps: `a3ly9lb4_20261225-012635/checkpoint_epoch_1.pt`, sha256
  `307c52625622cc59e0502dff8cffdfedc734fade717612878d3c9624137eeff8`

Selection set: 4,351 ECGs, 22,558 questions, all decoded in both arms. Differences are against the E2
benchmark-format checkpoint (e2_benchfmt), with 95% intervals from 1,000 paired patient-level bootstraps.

| Measure | published | e2_benchfmt | rare_outcomes | rare_outcomes minus e2_benchfmt | more_steps | more_steps minus e2_benchfmt |
|---|---|---|---|---|---|---|
| Macro item score | 0.720 | 0.763 | 0.790 | +0.027 (0.017 to 0.039) | 0.788 | +0.025 (0.016 to 0.036) |
| Culprit artery (n = 68) | 0.588 | 0.397 | 0.706 | +0.309 (0.176 to 0.441) | 0.559 | +0.162 (0.044 to 0.294) |
| AFib risk | 0.683 | 0.683 | 0.694 | +0.011 (−0.000 to 0.022) | 0.741 | +0.058 (0.045 to 0.071) |
| Classification | 0.729 | 0.741 | 0.736 | −0.005 (−0.011 to 0.002) | 0.769 | +0.028 (0.019 to 0.036) |
| LVEF | 0.656 | 0.678 | 0.677 | −0.001 (−0.025 to 0.021) | 0.705 | +0.026 (0.000 to 0.053) |
| JSON interpretation | 0.710 | 0.806 | 0.807 | +0.001 (−0.002 to 0.004) | 0.811 | +0.005 (0.002 to 0.009) |
| Infarct and ischemia category | 0.476 | 0.785 | 0.804 | +0.019 (−0.007 to 0.046) | 0.799 | +0.014 (−0.014 to 0.044) |
| Structural heart disease | 0.679 | 0.685 | 0.694 | +0.009 (−0.008 to 0.026) | 0.698 | +0.013 (−0.006 to 0.031) |
| Occlusion severity | 0.952 | 0.951 | 0.954 | +0.004 (−0.005 to 0.013) | 0.952 | +0.001 (−0.007 to 0.009) |
| Pericarditis category (n = 5, not in the macro) | 1.000 | 1.000 | 1.000 | 0.000 | 0.933 | −0.067 (−0.200 to 0.000) |
| JSON label micro-F1 / macro-F1 | 0.676 / 0.291 | 0.780 / 0.454 | 0.781 / 0.460 | | 0.784 / 0.468 | |
| LVEF mean absolute error, points; within 5 points | 6.85; 0.581 | 6.49; 0.603 | 6.55; 0.591 | | 6.16; 0.653 | |

Against the published model: rare_outcomes +0.070 (0.059 to 0.082), more_steps +0.068 (0.056 to 0.080).

**rare_outcomes: go.** Culprit artery +0.309 with the interval above 0 (rule: at least +0.10), macro not lower
(+0.027), and the largest loss on another question type is 0.005 (classification). Every later training file
holds all culprit-artery and occlusion-severity questions. The macro gain is almost entirely culprit artery
(0.309 / 13 question types = 0.024).

**more_steps: go with a named loss, as the rule is written.** Macro +0.025 with the interval above 0 (rule: at
least +0.010). The only question type lower by more than 0.02 is the pericarditis category: 5 questions, one
answer changed, interval reaching 0. The rule as written did not repeat the "at least 30 questions" clause of
E2, so the loss is named here and not waved away; **Robert may rule that it does not count**. Among the question
types with at least 30 questions the largest loss is 0.003. A longer benchmark-format run is the next model.

What the rules do not cover, reported as found:
- **Culprit artery.** The two arms answer "proximal circumflex" in 3 and 4 of 68 questions (E2 benchmark-format
  arm 32, published 17, reference 2), and name the reference segment in 21 and 20 (E2 12, published 15). The new
  draw of more_steps, with near-natural label proportions, restores most of it without the extra rows.
- **The AFib item-score gain of more_steps is a shift toward the majority answer, not better discrimination.**
  It answers "low" in 81% of questions (E2 arm 70%, reference 78%); written-answer sensitivity falls from 0.473
  to 0.355 and balanced accuracy from 0.613 to 0.607.
- **Written outcome answers did not improve, and occlusion fell in rare_outcomes** (balanced accuracy; no
  interval computed): occlusion 0.791 to 0.760 (sensitivity 0.600 to 0.529) in rare_outcomes despite nine times
  more occlusion-severity questions, 0.811 in more_steps; structural heart disease 0.656 to 0.671 and 0.666;
  LVEF 40% or less 0.772 to 0.754 and 0.765, with the AUROC of the written number falling from 0.872 to 0.856
  and 0.846 while the LVEF error improves in more_steps.
- Dose: 2,000 steps gave +0.043 over the published model, 4,000 steps +0.068. The second 2,000 steps add about
  0.6 of the first.
- The selection set has now been read by four trained checkpoints. Nothing was run on DeepECG-Bench.

Deviation: none in the runs. The no-harm clause of the more_steps rule lacked the minimum number of questions
(see above).

### Added 2026-12-26 about 01:10 ET, after the decisions: intervals on the written outcome answers (descriptive)

The scorer now bootstraps the balanced accuracy of the written outcome answers (same 1,000 paired patient-level
replicates). Both tables in `experiments/hillclimb/results/E3/` were regenerated with this section added; item
scores and their intervals are identical to the first scoring. Differences against the E2 benchmark-format
checkpoint:

| Written answer | rare_outcomes | more_steps |
|---|---|---|
| Structural heart disease | +0.015 (−0.003 to 0.033) | +0.011 (−0.010 to 0.031) |
| Acute coronary occlusion | −0.031 (−0.065 to −0.002) | +0.020 (−0.001 to 0.046) |
| AFib within 5 years | +0.013 (−0.003 to 0.028) | −0.006 (−0.024 to 0.011) |
| LVEF 40% or less | −0.019 (−0.050 to 0.012) | −0.008 (−0.037 to 0.022) |
| Mean of the first three | −0.001 (−0.014 to 0.012) | +0.008 (−0.003 to 0.022) |

Eight comparisons, one interval excluding 0: occlusion in rare_outcomes. It has a mechanism (label counts,
executed): with all occlusion-severity questions the share of "Yes" answers in training falls from about 13%
in the E2 file (10% in the more_steps file) to 6% (all questions, natural share), and sensitivity falls from 0.60 to 0.53. The "go" decision
for rare_outcomes stands as pre-registered. Its consequence is carried into E4 for the culprit-artery questions
only; the occlusion-severity questions stay on a weighted draw of 2,346 per file. This is Claude's choice, made before any E4
result and stated in the E4 pre-registration; **Robert to confirm or revert**.
