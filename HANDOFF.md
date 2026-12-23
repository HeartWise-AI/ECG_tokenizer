# Handoff: DeepECG-Tok hill climb on DeepECG-Bench

Last updated 2026-12-23 17:08 ET. Read this first. Branch `feat/ra-hillclimb-lit-sweep` of HeartWise-AI/ECG_tokenizer
(local commit, not pushed). Older program brief: `docs/tokenizer_aux_loss/NEXT_STEPS.md` (August) and the Notion
page "NEXT STEPS — ECG Tokenizer / Bridge / LLM" (status of 2026-09-23).

## 1. Goal and constraints

Raise the DeepECG-Bench scores of DeepECG-Tok (signal in, text out) with 4 to 8 GPUs. Proposed targets, to be
confirmed by Robert (test = DeepECG-Bench, 25,000 MHI ECGs, read once per locked model):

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
- Experiment 2 screen is **running** since 2026-12-23 17:06 ET (section 3): two matched arms of 2,000 optimizer
  steps from the published checkpoint, published answer format against benchmark format.
- **Bug found and fixed (2026-12-23):** on the warm-start path the frozen ECG encoder ran in training mode, so its
  BatchNorm statistics drifted. The published model is not affected; the earlier warm-start model `2wjwbk0b` is
  (section 6). Every continuation run made before commit `52a44c3` should be read with that in mind.
- Experiment 2 data is built: the ECGs of the current training file with answers regenerated in the benchmark's
  format (1,087,901 ECGs: MHI 664,697, MIMIC 423,204; 5,063,243 pairs; 0 generator errors). Its pre-registration
  and training config are not written yet (they inherit the decoding settings experiment 1 selects).
- Splits checked: validation, training and test splits of the label file share no patient.
- Nothing trained yet. No model output has been scored yet.

## 3. Running now

Experiment 2 screen (pre-registered in `experiments/hillclimb/prereg/2026-12-23_E2_benchfmt_screen.md`, commit
`6e13beb`, before any training). Each arm trains for 2,000 optimizer steps from the published checkpoint, then
decodes the selection set on the same card.

| What | Where | How to look | Ends with |
|---|---|---|---|
| Control arm (published answer format): training since 2026-12-23 17:06 ET on GPU 1, W&B run `5pbrzsx0` | tmux `e2_control` | `tail -c 2000 /media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E2_screen/control.log` | `E2_ARM_DONE control` |
| Benchmark-format arm: queued 17:07 ET, waits for a free card among 1, 2, 3 (GPU 3 was taken by another user's job at 17:03 ET) | tmux `e2_benchfmt` | `.../runs/E2_screen/benchfmt.log` | `E2_ARM_DONE benchfmt` |
| Scoring waiter (CPU): scores when both arms have finished | tmux `e2_score` | `.../runs/E2_screen/e2_score.log`; tables in `experiments/hillclimb/results/E2/` | `E2_SCORE_DONE` |

- Time per arm, measured: training 1.95 batches of 4 per second, about 18 hours; decoding 1.5 s per generation on
  a free card, about 10 hours. Control arm expected to end around 2026-12-24 21:00 ET (estimate). The second arm
  starts when a card frees, at the latest when the control arm ends.
- Checkpoints: `/media/data1/models/ECG_Tokenizer/hillclimb/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma/<W&B id>_<time>/`
  (`checkpoint_epoch_1.pt` is the one scored; its path is written to `.../runs/E2_screen/<arm>/checkpoint_path.txt`).
- Relaunch an arm from the start: `bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e2_arm.sh control|benchfmt`
  (in tmux, with `| tee -a .../runs/E2_screen/<arm>.log`). A partial run is not scored (pre-registration).
- After `E2_SCORE_DONE`: apply the decision rule of the pre-registration as written, log here, on Notion and in
  the tracker (`track result deepecg-tok ...`).

**GPU 0 is off limits** (Robert, relayed by the session 32_DEEPECHO on 2026-12-22: kept for the queued EchoJEPA
RADAR rerun, until Robert says otherwise; this covers queued jobs, waiters and restarts). Every launcher of this
campaign (`e1_launch.sh`, `e2_train.sh`, `e2_readout.sh`) refuses to start when `CUDA_VISIBLE_DEVICES` is unset
or names card 0.

Experiment 1 outputs (owner-only): `/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E1_e4dw86nh/`.

## 4. Results

No new model. Baselines and the diagnosis numbers: `experiments/literature/2026-12-21/00_diagnosis.md`.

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
LVEF expected value **same**; occlusion margin **go** as a readout (headline only if Robert rules it counts);
structural heart disease margin **same**; AFib margin **stop**.

## 5. Decisions and why

| Date | Decision | Evidence |
|---|---|---|
| 2026-12-21 | Work on the readout path (prompt, answer format, decoding), not the tokenizer or the LLM size | Classifier on the same tokenizer: label macro-F1 0.54 vs 0.28 for the text; tokenizer and 27B runs tied in 2026 |
| 2026-12-21 | Select on a training-side validation set in benchmark format, not on the internal test parquet | The MHI half of that parquet overlaps the benchmark; MHI validation split (149,177 ECGs) is not in the LLM training pool |
| 2026-12-21 | Fit thresholds and calibrations on a patient-disjoint half of the validation split, not on training ECGs (Claude; **Robert to confirm or revert**, recorded in the pre-registration) | The model was trained on the training-split ECGs, so its scores on them do not represent unseen patients |
| 2026-12-23 | Decode without repetition penalty and n-gram ban, 256 new tokens for JSON, in every later run | Experiment 1: macro item score +0.006 (0.004 to 0.008), no question type lower |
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

## 7. Next experiments, ranked

Full table with evidence and the "not worth a run" list: `experiments/literature/2026-12-21/SYNTHESIS.md`.

| # | Experiment | Cost (GPU-days) | Status |
|---|---|---|---|
| 1 | Decoding and readout fixes on the frozen model | 0.7 | pre-registered (`experiments/hillclimb/prereg/2026-12-21_E1_decoding_readout.md`); **done 2026-12-23** (section 4): corrected decoding adopted, occlusion margin adopted as a readout, AFib margin stopped |
| 2 | Train on the benchmark's answer format | screen: 2 arms x (18 h training + 10 h decoding) | **screen running** since 2026-12-23 17:06 ET (section 3) |
| 3 | Classifier findings written into the prompt, with hint dropout | hints 1, screen 1.5, full 6 to 12 | not started; needs Robert's ruling |
| 4 | Graded outcome answers | 1 to 2 | not started |
| 5 | Number-aware loss for LVEF | 1 | not started |
| 6 | Report-verified answers | 1 to 2 per million reports + 6 to 12 | not started |
| 7 | Reinforcement stage with the label-set F1 reward | under 1 to screen | not started |

## 8. Open questions for Robert

| Question | Why it is his | Asked on |
|---|---|---|
| Which GPUs, from when (or the H200 node), for the training runs? | Experiment 1 took a free card by itself; GPU 0 is kept free at his request | 2026-12-21 |
| LVEF linear correction: keep it (lower error, the rule says go) or drop it (fewer answers within 5 points, which the benchmark's item score rewards)? | A pre-registered rule gives an outcome he may want to amend before the benchmark test | 2026-12-23 |
| Is a classifier head on the frozen tokenizer writing into the prompt still one model? | Changes the paper's claim | 2026-12-21 |
| May Yes/No outcome answers come from the calibrated log-probability? | Open since NEXT STEPS step A | 2026-12-21 |
| Where are `72g2pvq9`, `6aeuhpxo`, the `x1_split` tokenizer and the September scripts (commit `a6e0a42`)? | Not on this server or the NAS; otherwise the campaign starts from `e4dw86nh` | 2026-12-21 |
| Tell Rohan that the JSON scorer matches label names exactly? | Affects the paper's JSON track for every model | 2026-12-21 |
| Confirm or revert: thresholds fitted on the second half of the validation split instead of training ECGs (experiment 1) | Changes a pre-registered data choice | 2026-12-21 |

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
