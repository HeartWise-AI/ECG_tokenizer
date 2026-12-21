# Handoff: DeepECG-Tok hill climb on DeepECG-Bench

Last updated 2026-12-21 16:45 ET. Read this first. Branch `feat/ra-hillclimb-lit-sweep` of HeartWise-AI/ECG_tokenizer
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
- Nothing trained, no GPU job started by this session.
- Next step: experiment 1 of the plan (decoding and readout fixes on the frozen published model), then the
  screens of experiments 2 and 3. All three wait for a GPU and for a validation set.

## 3. Running now

Nothing from this campaign. Server state at 2026-12-21 16:25 ET: GPU 0 reserved for DeepCORO (10 GB used),
GPU 2 runs DeepCORO integrated v23 (PID 1301515), GPUs 1 and 3 at 100% (other users).

## 4. Results

No new model. Baselines and the diagnosis numbers: `experiments/literature/2026-12-21/00_diagnosis.md`.

## 5. Decisions and why

| Date | Decision | Evidence |
|---|---|---|
| 2026-12-21 | Work on the readout path (prompt, answer format, decoding), not the tokenizer or the LLM size | Classifier on the same tokenizer: label macro-F1 0.54 vs 0.28 for the text; tokenizer and 27B runs tied in 2026 |
| 2026-12-21 | Select on a training-side validation set in benchmark format, not on the internal test parquet | The MHI half of that parquet overlaps the benchmark; MHI validation split (149,177 ECGs) is not in the LLM training pool |

## 6. Audits

See `00_diagnosis.md`: readout gap per label, label-spelling mismatch (JSON micro-F1 0.645 as scored, 0.686
with spelling ignored), answer-format mismatch between training data and benchmark (JSON identical in 1.9%,
structural heart disease in 0% of sampled training ECGs), LVEF (12 distinct values, bias −3.4), AFib (never
"moderate"), decoding ban.

## 7. Next experiments, ranked

Full table with evidence and the "not worth a run" list: `experiments/literature/2026-12-21/SYNTHESIS.md`.

| # | Experiment | Cost (GPU-days) | Status |
|---|---|---|---|
| 1 | Decoding and readout fixes on the frozen model | 0.7 | pre-registered (`experiments/hillclimb/prereg/2026-12-21_E1_decoding_readout.md`); waits for a GPU and the validation set |
| 2 | Train on the benchmark's answer format | data on CPU, screen 1.5 | not started |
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
| Who builds the validation set in benchmark format (needs the outcome-label derivation used for the test set)? | Dataset creation, Rohan's pipeline | 2026-12-21 |

## 9. Paths and identifiers

- Published reference checkpoint: `/media/data1/models/ECG_Tokenizer/e4dw86nh_20251220-232839/best_model.pt`;
  enhanced run `/media/data1/models/ECG_Tokenizer/2wjwbk0b_20260413-224103_ENHANCED/best_model.pt`.
- Benchmark: `/media/data1/datasets/DeepECG-Bench/physionet_1.0.0` (data), `.../inference` (every model's
  outputs and scores; aggregates only may be read). Code: `/volume/DeepECG-Bench` (HeartWise-AI/DeepECG-Bench).
- Training data: `/media/data1/datasets/ECG_Tokenizer/combined_train_qa_m5000k_h5000k_weighted.parquet`
  (7,274,356 pairs, old label spelling); pools under `/media/data1/datasets/ECG_Tokenizer/parquets/`.
- MHI labels and splits: `/media/data1/muse_ge/ECG_ad20241231_gt_labels_v1.6.parquet` (train 1,017,719, validation
  149,177, test 287,039).
- Paper: Dropbox `/Research Projects/ROHAN_DEEPECG_BENCH/` (review of 2026-12-21) and
  `/Research Projects/DeepECG/DeepECG_tok-validation/DeepECG-Tok-dataset.docx` (2026-12-14).
- Notion: project hub https://app.notion.com/p/3410855e87b68141a394f58a87544f0b; this sweep: https://app.notion.com/p/43d0855e87b6813d8ab1fa69eadeba52 .

## 10. Gotchas

- The repository pins torch 2.6 + cu124, which does not run on these cards (RTX PRO 5000 Blackwell). Use the
  system Python (`/usr/bin/python`: torch 2.14, transformers 5.17, peft 0.21) or override torch.
- The benchmark repo forbids reading per-item outputs into an agent's context: aggregates only.
- Hazards R1 to R15 of the NEXT STEPS page still apply (judge and answer-key versions, absolute paths for the
  judge wrapper, patient-ID formats, encoder BatchNorm in eval mode during reinforcement runs).
- `rank_dpo_generations.py` and `services/openrlhf_judge_reward.py` send answers to a hosted judge; use the
  local verifier (`services/verifiable_reward.py`) for training.
