# Handoff: DeepECG-Tok hill climb on DeepECG-Bench

Last updated 2026-12-22 18:09 ET. Read this first. Branch `feat/ra-hillclimb-lit-sweep` of HeartWise-AI/ECG_tokenizer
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
  on CPU and **running on GPU 2 since 2026-12-22 06:10 ET** (section 3). No output has been scored yet.
- Validation data exists: two patient-disjoint halves of the MHI validation split in the benchmark's answer
  format (section 9). The cohort builder reproduces 101,608 of 101,608 pairs of 20,000 training ECGs.
- Experiment 2 data is built: the ECGs of the current training file with answers regenerated in the benchmark's
  format (1,087,901 ECGs: MHI 664,697, MIMIC 423,204; 5,063,243 pairs; 0 generator errors). Its pre-registration
  and training config are not written yet (they inherit the decoding settings experiment 1 selects).
- Splits checked: validation, training and test splits of the label file share no patient.
- Nothing trained yet. No model output has been scored yet.

## 3. Running now

| What | Where | How to look | Ends with |
|---|---|---|---|
| Experiment 1 queue: waits for a free GPU among 1, 2, 3 (never 0), then smoke + reference check, evaluation set (arms A0, A1, readouts), fitting set | tmux `e1_queue` on this server | `tail -f /media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E1_e4dw86nh/e1_queue.log` | `E1_ALL_DONE`, then `GPU_JOB_DONE rc=0` |

Queue started 2026-12-21 17:50 ET; GPU 2 became free and the run started 2026-12-22 06:10 ET
(`CUDA_VISIBLE_DEVICES=2`, model process PID 2338959, about 10 GB). A card counts as free below 1,500 MiB and
10% utilisation on three looks one minute apart.

Progress at 2026-12-22 18:07 ET:
- Stage 1 passed (`E1_SMOKE_OK`): 37 of 40 stored answers of the checkpoint reproduced exactly on the GPU
  (0.93; the pre-registered minimum is 0.90). The 3 that differ are 2 of 4 interpretation answers and 1 of 2
  QRS-axis answers; why they differ was not investigated. The published code path and the runner's own
  published-settings call gave the same answer in 13 of 13 smoke questions.
- Stage 2 (selection set, published and corrected decoding, readouts): 1,350 of 4,351 ECGs after 538 minutes,
  2.35 s per generation, no error in the log. The card is shared with a DeepCORO job that started after this one.
- Estimates: stage 2 ends about 2026-12-23 14:00 ET; stage 3 (threshold-fitting set, outcome questions only)
  a few hours later; `E1_ALL_DONE` during the evening of 2026-12-23 ET. The first estimate of 4 to 14 hours
  was too low. The run resumes where it stopped if it is relaunched with the same command:
`bash scripts/hillclimb/run_when_gpu_free.sh 1,2,3 bash scripts/hillclimb/e1_launch.sh`.

Scoring is chained: tmux `e1_score` (`scripts/hillclimb/e1_score_when_done.sh`, CPU only, started 2026-12-22
18:10 ET) waits for `E1_ALL_DONE`, runs the scorer and ends with `E1_SCORE_DONE` (log
`/media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E1_e4dw86nh/e1_score.log`; tables in
`experiments/hillclimb/results/E1/`). The scorer has only been tested on synthetic answers.

By hand, after `E1_ALL_DONE`: score with
`source /volume/DeepECG-Bench/.venv/bin/activate && python scripts/hillclimb/e1_score.py --run-dir /media/data1/datasets/ECG_Tokenizer/hillclimb_benchfmt/runs/E1_e4dw86nh --out experiments/hillclimb/results/E1`,
apply the decision rules of the pre-registration as written, log the result here and on Notion.

Server state at 2026-12-22 18:07 ET: GPU 0 3.6 GB, 1% (kept free at Robert's request, see below), GPU 1 43 GB,
GPU 2 35 GB (this run 10 GB + DeepCORO integrated v23, PID 2439621, 25 GB), GPU 3 40 GB.

**GPU 0 is off limits** (Robert, relayed by the session 32_DEEPECHO on 2026-12-22: kept for the queued EchoJEPA
RADAR rerun, until Robert says otherwise; this covers queued jobs, waiters and restarts). Nothing of this
campaign is on GPU 0. Always launch through `run_when_gpu_free.sh 1,2,3 ...`: `e1_launch.sh` passes
`--device 0`, which means "the first visible card", so running it without `CUDA_VISIBLE_DEVICES` would land on
GPU 0. To do after the run ends (the script is being read by bash now, do not edit it while it runs): make
`e1_launch.sh` refuse to start when `CUDA_VISIBLE_DEVICES` is unset or contains 0.

## 4. Results

No new model. Baselines and the diagnosis numbers: `experiments/literature/2026-12-21/00_diagnosis.md`.

## 5. Decisions and why

| Date | Decision | Evidence |
|---|---|---|
| 2026-12-21 | Work on the readout path (prompt, answer format, decoding), not the tokenizer or the LLM size | Classifier on the same tokenizer: label macro-F1 0.54 vs 0.28 for the text; tokenizer and 27B runs tied in 2026 |
| 2026-12-21 | Select on a training-side validation set in benchmark format, not on the internal test parquet | The MHI half of that parquet overlaps the benchmark; MHI validation split (149,177 ECGs) is not in the LLM training pool |
| 2026-12-21 | Fit thresholds and calibrations on a patient-disjoint half of the validation split, not on training ECGs (Claude; **Robert to confirm or revert**, recorded in the pre-registration) | The model was trained on the training-split ECGs, so its scores on them do not represent unseen patients |
| 2026-12-21 | Run the published model with transformers 5.10.0 (the DeepECG_Docker pin) on the system torch | transformers 5.17 refuses embedding inputs for Gemma; with 5.10.0, 6 of 6 stored answers of the checkpoint were reproduced exactly on CPU |

## 6. Audits

See `00_diagnosis.md`: readout gap per label, label-spelling mismatch (JSON micro-F1 0.645 as scored, 0.686
with spelling ignored), answer-format mismatch between training data and benchmark (JSON identical in 1.9%,
structural heart disease in 0% of sampled training ECGs), LVEF (12 distinct values, bias −3.4), AFib (never
"moderate"), decoding ban.

## 7. Next experiments, ranked

Full table with evidence and the "not worth a run" list: `experiments/literature/2026-12-21/SYNTHESIS.md`.

| # | Experiment | Cost (GPU-days) | Status |
|---|---|---|---|
| 1 | Decoding and readout fixes on the frozen model | 0.7 | pre-registered (`experiments/hillclimb/prereg/2026-12-21_E1_decoding_readout.md`); **running** on GPU 2 since 2026-12-22 06:10 ET; reference check 37/40; about a third of the selection set done at 18:07 ET |
| 2 | Train on the benchmark's answer format | screen 1.5 | training data built; pre-registration and config to write once experiment 1 fixes the decoding settings; the trainer has not been run in `.venv-hillclimb` yet |
| 3 | Classifier findings written into the prompt, with hint dropout | hints 1, screen 1.5, full 6 to 12 | not started; needs Robert's ruling |
| 4 | Graded outcome answers | 1 to 2 | not started |
| 5 | Number-aware loss for LVEF | 1 | not started |
| 6 | Report-verified answers | 1 to 2 per million reports + 6 to 12 | not started |
| 7 | Reinforcement stage with the label-set F1 reward | under 1 to screen | not started |

## 8. Open questions for Robert

| Question | Why it is his | Asked on |
|---|---|---|
| Which GPUs, from when (or the H200 node)? | All four cards here are busy; GPU 0 is reserved at his request | 2026-12-21 |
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
