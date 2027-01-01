# E2 screen: training on the benchmark's answer format

Pre-registered 2026-12-23 (ET) by Claude for Robert, before either arm was trained. Smoke runs of the trainer
(2 and 6 optimizer steps, no evaluation) are described at the end; they were not scored.

## Question

The published model (`e4dw86nh`) was trained on question wordings and answer formats that differ from
DeepECG-Bench (identical answers in 1.9% of JSON interpretation questions and 0% of structural heart disease
questions on sampled training ECGs). Does a short warm-start fine-tune on the same training ECGs, with the
questions and answers written by the benchmark's generator, raise the benchmark-format scores, beyond what the
same amount of extra training on the published format does?

## Data

- Training files (folder `/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/screens/E2/`, built by
  `scripts/hillclimb/build_e2_screen_sets.py --rows 512000`, seed 20261223):
  - control: `e2_screen_control_oldfmt_n512000_v1.parquet`, sha256
    `a60b9673c7c2b9bc900ac8ff4c5ca38b4d22c54cbd03b76f08d3035a85b7ebe2`. 512,000 rows of the published model's
    training file, drawn without replacement with probability proportional to its sampling weight.
  - benchfmt: `e2_screen_benchfmt_n512000_v1.parquet`, sha256
    `6a2bdcc8048baeed56c39e97c9d14b96ec69f2bba7d2ae38c462b08ba5c83904`. The same rows in the same order, each
    replaced by the benchmark-format row of the same ECG and question type; when the ECG has none (18.3% of rows,
    mostly category questions, whose eligibility rule differs), by a benchmark-format row of the same type from
    another training ECG. 343 rows of the training-only question types are identical in both files.
  - Same number of rows per question type in both files; same ECG at the same position in 81.7% of rows.
- Selection set: `mhi_val_eval_benchfmt_qa_v1.parquet` (4,351 ECGs, one per patient, 22,558 questions; sha256
  in the E1 pre-registration). MHI validation split; no patient in the training or test split.
- Validation loss during training: the threshold-fitting half (`mhi_val_fit_benchfmt_qa_v1.parquet`, 2,000
  sampled rows). Monitoring only; it selects nothing.
- Nothing from DeepECG-Bench is used.

## Arms

| Arm | Training file | Role |
|---|---|---|
| published | none: `e4dw86nh`, corrected decoding (the E1 output) | reference |
| control | published format | what 2,000 more optimizer steps do alone |
| benchfmt | benchmark format | test |

## Recipe (identical in the two trained arms)

Configs: `config/llm_finetuning/medgemma/hillclimb_e2_screen_control.yaml` and `..._benchfmt.yaml`. They differ
only in the training file. The published configuration is kept (LoRA r 32 on q, k, v, o; Q-Former bridge; frozen
tokenizer; LoRA rate 5e-5, bridge rate 5e-4, AdamW, cosine schedule, seed 42) except:

- warm start from `/media/data1/models/ECG_Tokenizer/e4dw86nh_20251220-232839/best_model.pt` (weights only; the
  optimizer and schedule start fresh);
- one pass over the 512,000 rows in shuffled order, no sampling weights: 2,000 optimizer steps of 256 samples on
  one GPU; warm-up 5% (100 steps) instead of 25.6%;
- batch 4 with 64 accumulation steps instead of 16 with 16 (batches of 16 and 8 do not fit on a 48 GB card; the
  effective batch is unchanged);
- the frozen encoder and quantizer are kept in evaluation mode (fix `52a44c3`, see "Found while preparing");
- validation by loss only every 500 steps; no generated text or ECG plot is sent to W&B.

Launch: `bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e2_train.sh <config>`; one GPU
per arm; never GPU 0. Environment: `.venv-hillclimb` (transformers 5.10.0).

## Checkpoint rule

The checkpoint written at the end of the single pass (`checkpoint_epoch_1.pt`) of each arm. No choice among
checkpoints; `best_model.pt` (lowest validation loss) is not used. If an arm stops early, it is rerun from the
start with the same config; a partial run is not scored.

## Read-out

Each checkpoint is decoded once on the full selection set with the decoding adopted in E1 (no repetition
penalty, no n-gram ban, 256 new tokens for JSON; `scripts/hillclimb/e2_readout.sh`) and scored with
`scripts/hillclimb/e2_score.py`: deterministic item scores of the benchmark package per question type and their
macro over types with at least 30 questions; JSON label micro-F1 and macro-F1; LVEF error; sensitivity,
specificity and balanced accuracy of the written outcome answers. 95% intervals from 1,000 patient-level
bootstraps, seed 0, paired. No LLM judge.

Primary measure: macro item score. Primary comparison: benchfmt minus control.

## Decision rule

- **go** (the benchmark format is used for every later training run): benchfmt minus control is at least +0.010
  on the macro item score with the lower bound of the paired interval above 0, benchfmt is not below published
  (point difference at least 0), and no question type with at least 30 questions is lower in benchfmt than in
  control by more than 0.02.
- **same**: the difference is between −0.010 and +0.010, or its interval includes 0.
- **stop**: benchfmt is lower than control by at least 0.010 with the interval excluding 0.
- If the first two conditions of "go" hold but a question type falls by more than 0.02, the result is reported
  as "go with a named loss" and the next run keeps the published format for that question type.
- Descriptive only: control minus published; JSON label F1; LVEF error; outcome answers; validation loss curves.

Expected (estimate): JSON interpretation item score and structural heart disease up; macro item score +0.02 to
+0.05 over control. Two arms on one validation set: the winner's number is optimistic, and the claim is made
later on DeepECG-Bench with a locked model, once.

## Cost

Measured in the smoke run: 1.95 batches of 4 per second, so about 18 hours per arm on one card for training, plus
an estimated 7 to 14 hours per arm for decoding the selection set (2.35 s per generation on a shared card in E1).

## Found while preparing (2026-12-23)

- The trainer could not start in this checkout: two modules import `dataset_generation.siglip_shared`, which no
  longer exists on this server. The file was restored unchanged from git history as a fallback (`57620be`).
- **Warm-start bug.** When training resumes from a checkpoint, the frozen ECG encoder was left in training
  mode: its BatchNorm layers used batch statistics and their running statistics drifted. In a 6-step smoke run
  from `e4dw86nh`, 18 BatchNorm buffers changed (a running variance by 89%). The published model itself is not
  affected (its tokenizer tensors are identical to the tokenizer checkpoint it started from: 0 of 206 changed),
  but the earlier warm-start model `2wjwbk0b` is (18 BatchNorm buffers differ from `e4dw86nh`, largest relative
  change 223). Fixed in `52a44c3`; after the fix, 0 of 364 tokenizer tensors change during training. Both arms
  of this screen run with the fix.
- Warm start checked: after 6 steps the bridge and LoRA tensors differ from the published checkpoint by a
  relative 2e-4 and 4e-4; the first training losses are 0.20 on the published format and 0.67 on the benchmark
  format. The 162 adapter tensors reported as unmatched at load are adapters of the unused image encoder, renamed
  between library versions.

## Amendments (Robert only, dated, before the result exists)

None.

## Result and decision (2026-12-24, written after the run)

Runs: control on GPU 1 (W&B `5pbrzsx0`), training 2026-12-23 17:06 ET to 2026-12-24 11:17 ET, decoding until
19:23 ET; benchfmt on GPU 3 (W&B `7eqeqd7h`), training 2026-12-23 17:30 ET to 2026-12-24 11:48 ET, decoding until
20:00 ET. Scored 20:05 ET. Tables: `experiments/hillclimb/results/E2/e2_results.md` and `.json`.

Scored checkpoints (end of the single pass, as pre-registered), under
`/media/data1/models/ECG_Tokenizer/hillclimb/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma/`:
- control: `5pbrzsx0_20261223-220652/checkpoint_epoch_1.pt`, sha256
  `d801b913a8a096330df03473ef7545d18d08ba3878fcebc9bb7a779f8bd8be57`
- benchfmt: `7eqeqd7h_20261223-223054/checkpoint_epoch_1.pt`, sha256
  `2e78cbc6384707fe7cc7096fd7b2cb7dcead4d231220af044250d352bad7a0c8`

Selection set: 4,351 ECGs, 22,558 questions, all decoded in both arms. Intervals: 1,000 patient-level bootstraps,
paired.

| Measure | published | control | benchfmt | benchfmt minus control | benchfmt minus published | control minus published |
|---|---|---|---|---|---|---|
| Macro item score | 0.720 | 0.704 | 0.763 | +0.059 (0.048 to 0.071) | +0.043 (0.032 to 0.054) | −0.016 (−0.027 to −0.006) |
| JSON interpretation | 0.710 | 0.763 | 0.806 | +0.043 (0.038 to 0.047) | +0.096 (0.090 to 0.102) | +0.053 (0.049 to 0.059) |
| Infarct and ischemia category | 0.476 | 0.462 | 0.785 | +0.323 (0.262 to 0.387) | +0.309 (0.247 to 0.371) | −0.014 (−0.031 to 0.002) |
| Conduction category | 0.530 | 0.525 | 0.812 | +0.288 (0.242 to 0.335) | +0.282 (0.237 to 0.328) | −0.005 (−0.024 to 0.013) |
| Rhythm category | 0.905 | 0.902 | 0.922 | +0.019 (0.011 to 0.028) | +0.017 (0.009 to 0.025) | −0.003 (−0.008 to 0.003) |
| Culprit artery (n = 68) | 0.588 | 0.324 | 0.397 | +0.074 (−0.044 to 0.191) | −0.191 (−0.309 to −0.074) | −0.265 (−0.397 to −0.132) |
| JSON label micro-F1 / macro-F1 | 0.676 / 0.291 | 0.726 / 0.333 | 0.780 / 0.454 | | | |
| LVEF mean absolute error, points | 6.85 | 6.50 | 6.49 | | | |

Smallest benchfmt minus control difference over the question types with at least 30 questions: −0.002.
Validation loss on the benchmark-format half at the end of the pass: control 0.638, benchfmt 0.135.
The frozen tokenizer is identical to the published one in both checkpoints (0 of 364 tensors changed).

**Decision: go.** benchfmt minus control is +0.059 with the interval above 0 (rule: at least +0.010), benchfmt is
above published (+0.043), and no question type is lower than in control by more than 0.02. The benchmark format
is used for every later training run.

What the rule does not cover, reported as found:
- **Culprit artery fell in both trained arms** against the published model (−0.265 in control, −0.191 in
  benchfmt, intervals excluding 0; 68 questions). Continued training itself costs this question type; the
  training file held 74 culprit-artery rows of 512,000. It is the reason the control's macro is below the
  published model's.
- The outcome questions did not move: structural heart disease, AFib risk, occlusion severity and LVEF item
  scores are within ±0.01 of the control, and the written-answer balanced accuracies are within 0.01 to 0.02 of
  the published model's in either direction (no interval computed for those).
- These are validation numbers of two arms on one set; the claim is to be made on DeepECG-Bench with a locked
  model, once. Nothing was run on DeepECG-Bench.

Deviation: none from the pre-registration. The benchfmt arm started 24 minutes after the control because another
user's job held GPU 3 until 17:30 ET.
