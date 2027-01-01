# Handoff: DeepECG-Tok hill climb on DeepECG-Bench

Last updated 2026-12-31 21:26 ET by Codex. Work continues on HeartWise-AI/ECG_tokenizer,
branch `feat/ra-hillclimb-lit-sweep`, [draft PR 141](https://github.com/HeartWise-AI/ECG_tokenizer/pull/141).
See [Notion handoff](https://app.notion.com/p/43d0855e87b6813d8ab1fa69eadeba52),
[experiment ledger](experiments/hillclimb/ledger.md) and [decision tree](experiments/hillclimb/ledger.png).
The tree shows validation macro item scores. Its reference is the published checkpoint with corrected decoding.
The August brief is in `docs/tokenizer_aux_loss/NEXT_STEPS.md`.

## 1. Goal and constraints

Raise the DeepECG-Bench scores of DeepECG-Tok (signal in, text out) with 4 to 8 GPUs. Reference scores for the campaign (test = DeepECG-Bench, 25,000 MHI ECGs, read once per locked model):

| Target | Metric | Published model (e4dw86nh) | Best other model | Reference on the same ECGs |
|---|---|---|---|---|
| Overall | judge score, 1,000-ECG subset | 0.685 | 0.534 (ECG-R1-8B) | |
| JSON interpretation | label micro-F1 / macro-F1 (53 labels) | 0.645 / 0.214 | | classifier on the same tokenizer 0.84 / 0.54 |
| Conduction, infarct / ischemia categories | judge | 0.60, 0.60 | 0.744 (Gemini 4 Neon), 0.645 (PULSE-7B, GEM-7B) | |
| LVEF | MAE, category correct | 8.0 points, 51% | | LVEF 40% or less AUROC 0.94 (DeepECG-SSL) |
| Structural disease, occlusion, AFib 5 years | text balanced accuracy | 0.65, 0.71, 0.60 | | 0.735, 0.857, 0.759 (dedicated models) |

What counts: one model, one forward pass per question, no ensembles, no best-of-N with a judge, open weights
only, no hospital data to outside services. Nothing is trained, tuned or selected on DeepECG-Bench; the internal
sample `eval_subset_s3000` overlaps it and is retired for selection.

## 2. Where things stand

- Sweep done 2026-12-21: diagnosis + five literature notes + ranked plan in `experiments/literature/2026-12-21/`
  (`SYNTHESIS.md` is the entry point). Notion mirror: see section 9.
- Experiment 1 (decoding and readout fixes on the frozen published model) is pre-registered, coded, smoke-tested
  on CPU and **finished 2026-12-23 16:08 ET** (GPU 2). Result in section 4: the corrected decoding is adopted
  (macro item score +0.006), the occlusion Yes/No margin is adopted as a readout, the AFib margin is stopped.
- Validation data exists: two patient-disjoint halves of the MHI validation split in the benchmark's answer
  format (section 9). The cohort builder reproduces 101,608 of 101,608 pairs of 20,000 training ECGs.
- **Experiment 2 screen finished 2026-12-24 20:05 ET: the benchmark's answer format is adopted.** Macro item score
  on the selection set 0.763, against 0.704 for the same 2,000 steps on the published format and 0.720 for the
  published model (section 4). Culprit artery fell in both trained arms.
- **Experiment 3 screen finished 2026-12-26 00:48 ET: both arms adopted.** With every culprit-artery and
  occlusion-severity question in the training file: macro 0.790 (culprit artery 0.397 to 0.706). With 2,000 more
  steps (4,000 in all): macro 0.788. Against 0.763 for experiment 2 and 0.720 for the published model (section 4).
  The written outcome answers (structural heart disease, occlusion, AFib, LVEF 40% or less) did not improve.
- **Experiment 4 finished 2026-12-29 09:05 ET: the 6,000-step checkpoint is kept and is locked for local scoring**
  (`fepo1gfw_20261226-201755/checkpoint_epoch_1.pt`, sha256 `c72bc8f3…01b3`): macro item score 0.802 on the
  selection set, against 0.720 for the published model (+0.082, 0.071 to 0.093). The 8,000-step checkpoint is not
  kept; more steps in this recipe are stopped. The written outcome answers got slightly worse with every cycle;
  the model's Yes/No probability did not change (section 4). Not tested on DeepECG-Bench.
- Earlier checkpoints of the campaign: `tdzbmnq5_20261225-012355` (0.790), `a3ly9lb4_20261225-012635` (0.788),
  `7eqeqd7h_20261223-223054` (0.763); README and SHA256SUMS in `/media/data1/models/ECG_Tokenizer/hillclimb/`.
- **Bug found and fixed (2026-12-23):** on the warm-start path the frozen ECG encoder ran in training mode, so its
  BatchNorm statistics drifted. The published model is not affected; the earlier warm-start model `2wjwbk0b` is
  (section 6). Every continuation run made before commit `52a44c3` should be read with that in mind.
- The benchmark-format training pool contains 5,063,243 pairs for 1,087,901 ECGs (MHI 664,697,
  MIMIC 423,204). The label file has no patient overlap between training, validation and test.
- 2026-12-31: continuation approved. The test is independent of validation work. The controlled
  training screen targets outcome balanced accuracy subject to a macro guardrail. See sections 3 and 8.

## 3. Running now

Host `62875bac5686`, checkout `/volume/ECG_tokenizer`. All times Eastern. All files below are relative to
`/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/` (private). Check tmux and log endings before
restarting. The two GPU waiters use the same per-card lock and require three consecutive idle checks a minute apart.
No GPU was free at queue time. Estimates start at allocation, with no deadline for GPU availability.

| Task | State and tmux session | PID | Output, duration and success signal |
|---|---|---|---|
| E6 positive outcome sampling | Queued 21:16, `tok_e6`, GPUs 1,2,3 | 2429754 | `E6_outcomes/queue.log`, `train.log`, `decode.log`, `checkpoint.sha256`, `results/decision.txt`. About 18 h training + 8 h decoding, then CPU scoring. Require `E6_DONE` and exit 0 |
| E4 locked test | Queued 21:16, `tok_e4test`, GPUs 3,2,1 | 2429762 | `E4_locked/queue.log`, `results/summary.csv`. Roughly 40–50 h for 125,100 answers, extrapolated from validation, then CPU scoring. Require `E4_LOCKED_DONE` and exit 0 |
| E7 AFib word probabilities | CPU since 21:21, `tok_e7` | 2437565 shell, 2437798 Python | `E7_afib/run.log`, `results.json`. Several hours depending on CPU load. Require `E7_DONE` and exit 0 |
| E8 two classifier heads | CPU since 21:23, `tok_e8` | 2440864 shell, 2441217 Python | `E8_findings/run.log`, `results.json`. Allow several hours depending on CPU and NAS load. Require `E8_DONE` and exit 0 |

Commands from the repo root (already submitted, do not duplicate):

```bash
bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e6_run.sh
bash scripts/hillclimb/run_when_gpu_free.sh 3,2,1 bash scripts/hillclimb/e4_test.sh
bash scripts/hillclimb/e7_cpu.sh
bash scripts/hillclimb/e8_cpu.sh
```

- E6 reuses the exact E4 cycle 4 recipe, changing only the training path. The new file
  `screens/E6/e6_outcomes_n512000_v1.parquet` (SHA256 `3a89d5cf14312d4cde17410dffb40e0bfa6ee5229ad1e050bcb82c784afdf7d5`)
  has 512,000 rows. The builder `/volume/DeepECG-Bench/.venv/bin/python -m scripts.hillclimb.e6 prepare`
  already ran. Config at `E6_outcomes/train_config.yaml`. Offline W&B only. Preserve the start marker and any
  failed attempt. Verify checkpoint, 22,558 generations and both paired comparisons before publishing aggregates.
- The locked test script can resume unfinished chunks. Once `E4_locked/.scoring` exists, inspect only aggregate
  status and results. Never clear it or start a second evaluation. No online judge or external data transfer.
- On completion, verify sample counts and apply each dated rule in `experiments/hillclimb/prereg/`. Copy only
  reviewed aggregates to `experiments/hillclimb/results/`. Update the ledger, tree, PR and Notion. Keep the
  benchmark out of subsequent selection decisions. No automatic deployment.

**GPU 0 is off limits** (Robert, relayed by the session 32_DEEPECHO on 2026-12-22: kept for the queued EchoJEPA
RADAR rerun, until Robert says otherwise; this covers queued jobs, waiters and restarts). Every launcher of this
campaign (`e1_launch.sh`, `e2_train.sh`, `e2_readout.sh`) refuses to start when `CUDA_VISIBLE_DEVICES` is unset
or names card 0.

Outputs (owner-only) under `/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/`: `E1_e4dw86nh/`,
`E2_screen/{control,benchfmt}/`, `E3_screen/{rare_outcomes,more_steps}/`, `E4_chain/{cycle3,cycle4}/`,
`E5_candidate_cycle3/`.

## 4. Results

Validation results only. Baselines and the diagnosis numbers: `experiments/literature/2026-12-21/00_diagnosis.md`.

### Experiment 1 (2026-12-23): decoding and readout on the frozen published model

Selection set (MHI validation, 4,351 ECGs, one per patient, 22,558 questions). Intervals: 1,000 patient-level
bootstraps, paired against the published decoding. Validation numbers of several arms on one set: optimistic.
Nothing was run on DeepECG-Bench. Tables: `experiments/hillclimb/results/E1/e1_results.md`; decisions and
deviations: end of the pre-registration.

| Measure | Published decoding | No repetition penalty or ban, 256 tokens for JSON | Difference |
|---|---|---|---|
| Macro item score over question types | 0.714 | 0.720 | +0.006 (0.004 to 0.008) |
| JSON interpretation item score | 0.688 | 0.710 | +0.022 (0.020 to 0.025) |
| JSON label micro-F1 / macro-F1 (42 labels) | 0.655 / 0.251 | 0.676 / 0.291 | |
| LVEF item score | 0.616 | 0.656 | +0.040 (0.021 to 0.061) |
| LVEF mean absolute error, points | 7.34 | 6.85 | −0.49 (−0.67 to −0.34) |
| Infarct and ischemia category | 0.468 | 0.476 | +0.008 (−0.003 to 0.019) |
| Outcome questions (text) | | identical answers in 99.5 to 100% | 0 |

LVEF readouts on top of the corrected decoding: expected value over digits MAE 6.90 (within 5 points 0.467,
AUROC for LVEF <= 40% 0.892); linear correction fitted on the threshold set MAE 6.54 (within 5 points 0.533,
AUROC 0.868); corrected decoding alone: MAE 6.85, within 5 points 0.581, AUROC 0.868.

Yes/No from the calibrated margin against the written answer (balanced accuracy; AUROC of the score):
occlusion 0.805 to 0.851, +0.046 (0.006 to 0.089), AUROC 0.805 to 0.923; structural heart disease 0.638 to
0.661, +0.023 (−0.000 to 0.050), AUROC 0.638 to 0.730; AFib within 5 years 0.629 to 0.558, −0.071 (−0.099 to
−0.042), AUROC 0.629 to 0.577; LVEF <= 40% (descriptive) 0.782 to 0.714.

Decisions by the pre-registered rules: corrected decoding **go**; LVEF linear correction **go by the rule as
written**, flagged (it lowers the share of answers within 5 points, which the benchmark's item score rewards);
LVEF expected value **same**; occlusion margin **go** as a readout (secondary analysis);
structural heart disease margin **same**; AFib margin **stop**.

### Experiment 2 screen (2026-12-24): 2,000 training steps, published answer format against benchmark format

Selection set (4,351 ECGs, 22,558 questions), corrected decoding, end-of-pass checkpoints, 1,000 paired
patient-level bootstraps. Nothing on DeepECG-Bench. Full tables: `experiments/hillclimb/results/E2/e2_results.md`.

| Measure | Published | Control (published format) | Benchmark format | Benchmark format minus control | Benchmark format minus published |
|---|---|---|---|---|---|
| Macro item score | 0.720 | 0.704 | 0.763 | +0.059 (0.048 to 0.071) | +0.043 (0.032 to 0.054) |
| JSON interpretation | 0.710 | 0.763 | 0.806 | +0.043 (0.038 to 0.047) | +0.096 (0.090 to 0.102) |
| Infarct and ischemia category | 0.476 | 0.462 | 0.785 | +0.323 (0.262 to 0.387) | +0.309 (0.247 to 0.371) |
| Conduction category | 0.530 | 0.525 | 0.812 | +0.288 (0.242 to 0.335) | +0.282 (0.237 to 0.328) |
| Rhythm category | 0.905 | 0.902 | 0.922 | +0.019 (0.011 to 0.028) | +0.017 (0.009 to 0.025) |
| Culprit artery (68 questions) | 0.588 | 0.324 | 0.397 | +0.074 (−0.044 to 0.191) | −0.191 (−0.309 to −0.074) |
| JSON label micro-F1 / macro-F1 | 0.676 / 0.291 | 0.726 / 0.333 | 0.780 / 0.454 | | |
| LVEF mean absolute error, points | 6.85 | 6.50 | 6.49 | | |

- Decision by the pre-registered rule: **go**. Smallest difference against control over question types: −0.002.
- Outcome questions did not move (structural heart disease, AFib risk, occlusion severity, LVEF item scores
  within 0.01 of control; written-answer balanced accuracy: structural heart disease 0.638 to 0.656, occlusion
  0.805 to 0.791, AFib 0.629 to 0.613, LVEF <= 40% 0.782 to 0.772, no interval computed).
- The control's macro is below the published model's (−0.016, −0.027 to −0.006) only because of culprit artery.
- Scored checkpoints: control `5pbrzsx0_20261223-220652/checkpoint_epoch_1.pt` (sha256 `d801b913…be57`), benchmark
  format `7eqeqd7h_20261223-223054/checkpoint_epoch_1.pt` (sha256 `2e78cbc6…a0c8`); README and SHA256SUMS in
  `/media/data1/models/ECG_Tokenizer/hillclimb/`.

### Experiment 3 screen (2026-12-26): rare outcome questions at full size; 2,000 more steps

Same selection set, decoding and bootstraps as experiment 2. Differences are against the experiment 2
benchmark-format checkpoint (macro 0.763). Full tables: `experiments/hillclimb/results/E3/<arm>/e2_results.md`.

| Measure | Published | E2 benchmark format | Rare outcomes (2,000 steps from published) | Difference | More steps (4,000 steps) | Difference |
|---|---|---|---|---|---|---|
| Macro item score | 0.720 | 0.763 | 0.790 | +0.027 (0.017 to 0.039) | 0.788 | +0.025 (0.016 to 0.036) |
| Culprit artery (68 questions) | 0.588 | 0.397 | 0.706 | +0.309 (0.176 to 0.441) | 0.559 | +0.162 (0.044 to 0.294) |
| AFib risk | 0.683 | 0.683 | 0.694 | +0.011 (−0.000 to 0.022) | 0.741 | +0.058 (0.045 to 0.071) |
| Classification | 0.729 | 0.741 | 0.736 | −0.005 (−0.011 to 0.002) | 0.769 | +0.028 (0.019 to 0.036) |
| LVEF | 0.656 | 0.678 | 0.677 | −0.001 (−0.025 to 0.021) | 0.705 | +0.026 (0.000 to 0.053) |
| JSON label micro-F1 / macro-F1 | 0.676 / 0.291 | 0.780 / 0.454 | 0.781 / 0.460 | | 0.784 / 0.468 | |
| LVEF mean absolute error, points | 6.85 | 6.49 | 6.55 | | 6.16 | |

Written outcome answers, balanced accuracy (sensitivity), no interval computed:

| Outcome | Published | E2 benchmark format | Rare outcomes | More steps |
|---|---|---|---|---|
| Structural heart disease | 0.638 (0.50) | 0.656 (0.56) | 0.671 (0.59) | 0.666 (0.56) |
| Acute coronary occlusion | 0.805 (0.63) | 0.791 (0.60) | 0.760 (0.53) | 0.811 (0.64) |
| AFib within 5 years | 0.629 (0.52) | 0.613 (0.47) | 0.626 (0.49) | 0.607 (0.36) |
| LVEF 40% or less | 0.782 (0.69) | 0.772 (0.63) | 0.754 (0.61) | 0.765 (0.61) |

- Decisions by the pre-registered rules: rare outcomes **go**; more steps **go with a named loss as written**
  (pericarditis category, 5 questions, one answer changed; the rule omitted the "at least 30 questions" clause;
  retained in the historical record).
- The AFib item-score gain of "more steps" is a shift toward the majority answer ("low" in 81% of answers against
  70%), not better discrimination: sensitivity falls from 0.47 to 0.36.
- Occlusion sensitivity fell in "rare outcomes" (0.60 to 0.53) although it trained on nine times more
  occlusion-severity questions.
- Dose: 2,000 steps +0.043 over the published model, 4,000 steps +0.068.
- Intervals on the written outcome answers, added after the decisions (differences against E2): occlusion
  −0.031 (−0.065 to −0.002) in "rare outcomes" and +0.020 (−0.001 to 0.046) in "more steps"; every other
  outcome interval includes 0; mean of structural heart disease, occlusion and AFib: −0.001 (−0.014 to 0.012)
  and +0.008 (−0.003 to 0.022). The share of "Yes" occlusion answers in training was 13% in the E2 file, 10% in
  the "more steps" file and 6% with all questions.
- Scored checkpoints: `tdzbmnq5_20261225-012355/checkpoint_epoch_1.pt` (sha256 `5b857ecc…fa2f`),
  `a3ly9lb4_20261225-012635/checkpoint_epoch_1.pt` (sha256 `307c5262…eff8`).

### Experiment 4 (2026-12-29): two more cycles of 2,000 steps (6,000 and 8,000 steps)

Same selection set, decoding and bootstraps. Full tables: `experiments/hillclimb/results/E4/cycle<K>/e2_results.md`.

| Measure | Published | 4,000 steps (E3) | 6,000 steps (cycle 3) | Cycle 3 minus 4,000 steps | 8,000 steps (cycle 4) | Cycle 4 minus cycle 3 |
|---|---|---|---|---|---|---|
| Macro item score | 0.720 | 0.788 | 0.802 | +0.014 (0.004 to 0.024) | 0.798 | −0.004 (−0.011 to 0.003) |
| Culprit artery (68 questions) | 0.588 | 0.559 | 0.721 | +0.162 (0.059 to 0.279) | 0.691 | −0.029 (−0.103 to 0.044) |
| JSON label micro-F1 / macro-F1 | 0.676 / 0.291 | 0.784 / 0.468 | 0.786 / 0.467 | | 0.784 / 0.463 | |
| LVEF mean absolute error, points | 6.85 | 6.16 | 6.19 | | 6.52 | |
| Written outcome answers, mean balanced accuracy (structural heart disease, occlusion, AFib) | 0.690 | 0.695 | 0.685 | −0.0097 (−0.020 to 0.001) | 0.668 | −0.016 (−0.031 to −0.002) |
| AFib within 5 years, balanced accuracy | 0.629 | 0.607 | 0.588 | −0.018 (−0.032 to −0.005) | 0.578 | −0.010 (−0.025 to 0.004) |
| LVEF 40% or less, balanced accuracy | 0.782 | 0.765 | 0.737 | −0.028 (−0.065 to 0.010) | 0.694 | −0.043 (−0.079 to −0.009) |
| Occlusion, balanced accuracy | 0.805 | 0.811 | 0.809 | −0.002 (−0.021 to 0.017) | 0.770 | −0.040 (−0.076 to −0.009) |

- Decisions by the pre-registered rule: cycle 3 **kept** (the outcome clause passes by 0.0003); cycle 4 **not
  kept**. Cycle 3 is carried forward; the chain stops.
- Against the published model, cycle 3 is +0.082 (0.071 to 0.093) on the macro item score, −0.040 (−0.060 to
  −0.022) on AFib balanced accuracy and −0.045 (−0.087 to −0.008) on LVEF 40% or less.
- The written outcome answers move toward the majority answer with every cycle (share of "low" AFib answers
  0.69, 0.70, 0.81, 0.84, 0.85 for published, 2,000, 4,000, 6,000, 8,000 steps; reference 0.78), while the AUROC of
  the model's Yes/No probability stays flat (structural heart disease 0.730, 0.737, 0.731, 0.737, 0.735; occlusion
  0.923, 0.911, 0.883, 0.900, 0.903; AFib 0.577, 0.610, 0.610, 0.583, 0.593; LVEF 40% or less 0.803, 0.784, 0.773,
  0.754, 0.793; descriptive, no threshold fitted).

### Experiment 5 (2026-12-29): Yes/No probability readout of the outcome questions on the candidate

Inference only. Thresholds fitted on the threshold-fitting half, applied to the selection set. Balanced accuracy;
full table: `experiments/hillclimb/results/E5/e5_results.md`.

| Outcome | Candidate, written | Candidate, probability | Probability minus written | Published, written | Published, probability |
|---|---|---|---|---|---|
| Structural heart disease | 0.657 | 0.686 | +0.028 (0.004 to 0.053) | 0.638 | 0.661 |
| Acute coronary occlusion | 0.809 | 0.811 | +0.002 (−0.024 to 0.033) | 0.805 | 0.851 |
| AFib within 5 years | 0.588 | 0.545 | −0.043 (−0.071 to −0.016) | 0.629 | 0.558 |
| LVEF 40% or less (descriptive) | 0.737 | 0.688 | −0.049 (−0.101 to 0.007) | 0.782 | 0.714 |
| Mean of the first three | 0.685 | 0.681 | −0.004 (−0.020 to 0.012) | 0.690 | 0.690 |

- Decisions by the pre-registered rule: structural heart disease **go as a readout**, occlusion **same**, AFib
  **stop**.
- The probability readout does not recover the outcome questions: over the three outcomes it is level with the
  written answers of the candidate and of the published model. The outcome questions are limited by the ranking
  the model can produce, not by the answer format or the decision point.

## 5. Decisions and why

| Date | Decision | Evidence |
|---|---|---|
| 2026-12-21 | Work on the readout path (prompt, answer format, decoding), not the tokenizer or the LLM size | Classifier on the same tokenizer: label macro-F1 0.54 vs 0.28 for the text; tokenizer and 27B runs tied in 2026 |
| 2026-12-21 | Select on a training-side validation set in benchmark format, not on the internal test parquet | The MHI half of that parquet overlaps the benchmark; MHI validation split (149,177 ECGs) is not in the LLM training pool |
| 2026-12-21 | Fit thresholds and calibrations on a patient-disjoint half of the validation split, not on training ECGs (Claude; retained on 2026-12-31, recorded in the pre-registration) | The model was trained on the training-split ECGs, so its scores on them do not represent unseen patients |
| 2026-12-23 | Decode without repetition penalty and n-gram ban, 256 new tokens for JSON, in every later run | Experiment 1: macro item score +0.006 (0.004 to 0.008), no question type lower |
| 2026-12-24 | Train every later run on the benchmark's answer format | E2 screen: macro item score +0.059 (0.048 to 0.071) against the matched control, +0.043 against the published model, no question type lower by more than 0.002 |
| 2026-12-26 | Every later training file holds all culprit-artery and occlusion-severity questions; a longer benchmark-format run is the next model | E3 screen: culprit artery +0.309 (0.176 to 0.441) with no other question type lower by more than 0.005; 2,000 more steps +0.025 macro (0.016 to 0.036) |
| 2026-12-29 | Stop adding steps in this recipe; the 6,000-step checkpoint is locked for local scoring | E4: cycle 3 +0.014 macro (0.004 to 0.024), cycle 4 −0.004 (−0.011 to 0.003) with the outcome answers falling |
| 2026-12-29 | Benchmark-format training does not improve the outcome questions; the next gain there has to come from the readout or from new information | The AUROC of the Yes/No probability is flat from the published model to 8,000 steps for all four outcomes |
| 2026-12-29 | The outcome questions need new information, not another readout: the next experiment for them is #3 (classifier findings in the prompt) or a change of training target (#4), see section 8 for the follow-up | E5: probability readout −0.004 (−0.020 to 0.012) on the mean outcome balanced accuracy of the candidate; probability AUROC flat across all checkpoints |
| 2026-12-26 | E4 takes whole only the culprit-artery questions; occlusion-severity questions stay at 2,346 per file, drawn by weight from all of them (Claude; retained on 2026-12-31, recorded in the E4 pre-registration) | The arm with all occlusion-severity questions lost 0.031 (0.002 to 0.065) of occlusion balanced accuracy; "Yes" share 13% to 6% |
| 2026-12-26 | Continue the 4,000-step checkpoint in cycles of 2,000 steps with a restarted schedule, not one long run | The trainer's restart is weights-only, so a long run cannot resume; E3 showed that a restarted cycle adds to the previous one; a cycle is an 18-hour job |
| 2026-12-24 | Before a full benchmark-format run, screen the culprit-artery fix and the value of more steps (E3) | A full pass over 5.06 million questions costs about 180 GPU-hours; E2's training file held 74 skewed culprit-artery rows |
| 2026-12-23 | Train at batch 4 with 64 accumulation steps on the 48 GB cards | Batches of 16 and 8 run out of memory: the model upcasts the full-vocabulary logits (262,145 tokens) to float32 in the loss; effective batch unchanged at 256 |
| 2026-12-23 | Screen with two fixed 512,000-row files read once, no sampling weights, 5% warm-up | The scheduler is sized from the full dataloader, so a step cap would end the run inside warm-up; matched files make the two arms differ only in question wording and answer format |
| 2026-12-21 | Run the published model with transformers 5.10.0 (the DeepECG_Docker pin) on the system torch | transformers 5.17 refuses embedding inputs for Gemma; with 5.10.0, 6 of 6 stored answers of the checkpoint were reproduced exactly on CPU |

## 6. Audits

**Warm-start runs trained with a drifting tokenizer (found 2026-12-23).** When `resume_checkpoint_path` is set,
`projects/llm_finetuning_project.py` froze the encoder and quantizer but never set the wrapper flag that keeps
them in evaluation mode, so BatchNorm used batch statistics and its running statistics were overwritten.
Evidence (executed): a 6-step smoke run from `e4dw86nh` changed 18 BatchNorm buffers (a running variance by
89%); `e4dw86nh` itself has tokenizer tensors identical to the tokenizer checkpoint it started from (0 of 206
changed); `2wjwbk0b_20260413-224103_ENHANCED` differs from `e4dw86nh` in 18 BatchNorm buffers, largest relative
change 223. Fixed in `52a44c3` (0 of 364 tokenizer tensors change after the fix). Not checked: the other
continuation checkpoints, and how much this cost them in score.

The trainer could not be imported in this checkout (`dataset_generation.siglip_shared` exists nowhere on the
server); the file is restored from git history as a fallback in `57620be`.

See `00_diagnosis.md`: readout gap per label, label-spelling mismatch (JSON micro-F1 0.645 as scored, 0.686
with spelling ignored), answer-format mismatch between training data and benchmark (JSON identical in 1.9%,
structural heart disease in 0% of sampled training ECGs), LVEF (12 distinct values, bias −3.4), AFib (never
"moderate"), decoding ban.

**Why culprit artery fell in E2 (2026-12-24, executed, label counts only).** The E2 training files held 74
culprit-artery rows of 512,000, and the sampling weights of the published training file skewed them: 30% name
the proximal circumflex, against 8% in the full training set (1,216 questions) and 3% in the selection set. Both
trained arms answer "proximal circumflex" in 32 (benchmark format) and 42 (control) of 68 questions; the published
model in 17. E3's "rare outcomes" arm trains on all 1,216 questions in their natural proportions.

## 7. Next experiments, ranked

Full table with evidence and the "not worth a run" list: `experiments/literature/2026-12-21/SYNTHESIS.md`.

| # | Experiment | Cost (GPU-days) | Status |
|---|---|---|---|
| 1 | Decoding and readout fixes on the frozen model | 0.7 | pre-registered (`experiments/hillclimb/prereg/2026-12-21_E1_decoding_readout.md`); **done 2026-12-23** (section 4): corrected decoding adopted, occlusion margin adopted as a readout, AFib margin stopped |
| 2 | Train on the benchmark's answer format | screen: 2 arms x (18 h training + 8 h decoding) | **screen done 2026-12-24: go** (section 4). E3 and E4 superseded the full pass |
| 2b | E3 screen: all culprit-artery and occlusion-severity questions; 2,000 more steps | 2 arms x 26 h | **done 2026-12-26: both go** (section 4) |
| 2c | E4: two more 2,000-step cycles (6,000 and 8,000 steps) with all culprit-artery questions | 36 h training + 2 x 8 h decoding | **done 2026-12-29**: 6,000 steps kept (macro 0.802), 8,000 not kept (section 4) |
| 2d | E5: Yes/No probability readout of the outcome questions on the candidate (inference only) | 1.3 h | **done 2026-12-29**: structural heart disease go, occlusion same, AFib stop; mean unchanged (section 4) |
| 3 | Classifier findings written into the prompt, with hint dropout | hints 1, screen 1.5, full 6 to 12 | E8 tests small classifier heads first. Prompt training would require out-of-fold hints |
| 4 | Graded outcome answers | 1 to 2 | E6 positive sampling queued and E7 vocabulary screen running. No new answer templates yet |
| 5 | Number-aware loss for LVEF | 1 | not started; low priority (2026-12-29): its expected gain (error of 6.5 to 7.5 points) is already passed by the candidate (6.19) |
| 6 | Report-verified answers | 1 to 2 per million reports + 6 to 12 | not started |
| 7 | Reinforcement stage with the label-set F1 reward | under 1 to screen | not started; `scripts/grpo_openrlhf_v1.py` is written for the old answer format and reward, so it needs porting to the benchmark format before a screen (inspected 2026-12-29, not run) |

## 8. Decisions on 2026-12-31 and remaining questions

The instruction to proceed covered the open items. Where a yes did not pick between alternatives,
Codex chose the following defaults and recorded them before the new results.

- Lock E4 cycle 3, SHA256 `c72bc8f375d9fc934204c6626a5712d638adf6c738d19841a4ccc539d65701b3`.
  Use the unmodified written A1 answers that earned 0.802. Keep the linear LVEF correction and
  calibrated probabilities available as secondary analyses. Neither changes the locked text pass.
  The release doctor passed on the complete release. A CPU dry run generated 14 readable answers
  across all 14 synthetic question types and passed submission validation. No test score yet.
- E6 prioritizes outcome balanced accuracy with a maximum 0.010 drop in macro item score. Compare
  against both the 6,000-step candidate and the matched 8,000-step control. Positive training slots
  rise from 15,590 to 21,431 for AFib and 254 to 587 for occlusion. Source and question type are
  unchanged at every position. The 6,174 substituted rows repeat training examples intentionally.
- Retain the named E3 pericarditis loss (five questions), E4 weighted occlusion draw and patient-disjoint
  threshold half. Do not retrospectively change decisions. GPU 0 remains reserved.
- E7 revisits the E5 conclusion on AFib. The actual training vocabulary differs from the Yes/No prompt.
  The [September script](https://github.com/HeartWise-AI/ECG_tokenizer/blob/a6e0a42bb1d36183235284f765714871e1013921/scripts/afib_geval_readout.py)
  was recovered by fetching commit `a6e0a42bb1d36183235284f765714871e1013921`. Its test-file default
  was never used. E7 uses one supplied validation question and treats Moderate and Yes as positive
  for five-year risk. The old `72g2pvq9`, `6aeuhpxo` and `x1_split` weights remain unlocated.
- E8 screens the frozen tokenizer as a source of prompt hints. A head would have to share the
  encoder and fit the single-pass constraint. No claim of improvement from prompts follows from
  a head alone. Rohan was notified about exact JSON label matching after case and whitespace
  normalization. The scorer is unchanged.
- During the queue test a Bash mock recursively ran via the host startup file. The mock was
  removed, its processes stopped, and clean process counts verified. Isolate simulated queue
  checks with `BASH_ENV=/dev/null` and a shell function. No executable replacement on PATH.
  Two simultaneous isolated waiters correctly selected different simulated cards.

## 9. Paths and identifiers

- Published reference checkpoint: `/media/data1/models/ECG_Tokenizer/e4dw86nh_20251220-232839/best_model.pt`;
  enhanced run `/media/data1/models/ECG_Tokenizer/2wjwbk0b_20260413-224103_ENHANCED/best_model.pt`.
- Benchmark: `/media/data1/datasets/DeepECG-Bench/physionet_1.0.0` (data), `.../inference` (every model's
  outputs and scores; aggregates only may be read). Code: `/volume/DeepECG-Bench` (HeartWise-AI/DeepECG-Bench).
- Training data: `/media/data1/datasets/ECG_Tokenizer/combined_train_qa_m5000k_h5000k_weighted.parquet`
  (7,274,356 pairs, old label spelling); pools under `/media/data1/datasets/ECG_Tokenizer/parquets/`.
- Hill-climb sets in the benchmark's answer format: `/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/`
  (README there; owner-only). `mhi_val_eval_benchfmt_qa_v1.parquet` (4,351 ECGs, 22,558 questions, sha256
  `6afec6c2d6fc…`) for selection; `mhi_val_fit_benchfmt_qa_v1.parquet` (4,457 ECGs, 23,211 questions, sha256
  `019bde46d3ab…`) for thresholds; full hashes in the README and the pre-registration; runs under `runs/`.
  `train_m5000k_h5000k_benchfmt_qa_v1.parquet` (5,063,243 pairs, sha256 `952364fbbde0…`) for experiment 2.
  Notion dataset record: https://app.notion.com/p/43d0855e87b68170a349f1608f2f5420 .
- Code of the campaign: `scripts/hillclimb/` (`build_benchfmt_cohort.py`, `e1_decoding_readout.py`,
  `e1_score.py`, `run_when_gpu_free.sh`, `e1_launch.sh`). Environment: `/volume/ECG_tokenizer/.venv-hillclimb`
  (system torch 2.14 + transformers 5.10.0, peft 0.19.1, vector-quantize-pytorch 1.24.2; not in git).
- MedGemma-4B base weights: `/root/.cache/huggingface/transformers` (set `HF_HUB_CACHE` to it); tokenizer files:
  `/workspace/.cache/huggingface/hub/models--google--medgemma-4b-it/snapshots/290cda5e…` (set `BASE_TOKENIZER_DIR`).
- MHI labels and splits: `/media/data1/muse_ge/ECG_ad20241231_gt_labels_v1.6.parquet` (train 1,017,719, validation
  149,177, test 287,039).
- Paper: Dropbox `/Research Projects/ROHAN_DEEPECG_BENCH/` (review of 2026-12-21) and
  `/Research Projects/DeepECG/DeepECG_tok-validation/DeepECG-Tok-dataset.docx` (2026-12-14).
- Notion: project hub https://app.notion.com/p/3410855e87b68141a394f58a87544f0b; this sweep: https://app.notion.com/p/43d0855e87b6813d8ab1fa69eadeba52 .

## 10. Gotchas

- The repository pins torch 2.6 + cu124, which does not run on these cards (RTX PRO 5000 Blackwell), and the
  system Python has transformers 5.17, where `generate` refuses embedding inputs for Gemma. Use
  `.venv-hillclimb` (section 9). With the system vector-quantize-pytorch 1.31 the quantizer's "initialised"
  flags are skipped at load; the pinned 1.24.2 loads them.
- The label file spells one class with a non-breaking space (`GT_RV1 + SV6\u00a0> 11 mm`); the cohort builder
  handles it.
- The benchmark scores AFib text as a three-level score and counts unreadable answers as wrong; `e1_score.py`
  does the same.
- The benchmark repo forbids reading per-item outputs into an agent's context: aggregates only.
- Hazards R1 to R15 of the NEXT STEPS page still apply (judge and answer-key versions, absolute paths for the
  judge wrapper, patient-ID formats, encoder BatchNorm in eval mode during reinforcement runs).
- `rank_dpo_generations.py` and `services/openrlhf_judge_reward.py` send answers to a hosted judge; use the
  local verifier (`services/verifiable_reward.py`) for training.
