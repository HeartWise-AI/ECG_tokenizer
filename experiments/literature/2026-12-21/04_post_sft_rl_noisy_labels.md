# 04 - After SFT: reward-based fine-tuning, preference optimisation, and training on noisy labels

Literature sweep 2026-12-21, agent 4 of 5. Scope: what to do after supervised fine-tuning (SFT) of
DeepECG-Tok, and how to train on the ~23% of reference answers that contradict the cardiologist report.

**How to read the evidence marks**

- VERIFIED = I read the number in the primary source in this session (arXiv abstract page or HTML full text).
  "VERIFIED (abstract)" means only the abstract was read.
- SNIPPET = seen only in a search-result extract; the source page was not opened or did not load.
- INFERRED = my reasoning, arithmetic on our own numbers, or recall that I did not re-check.
- Every expected gain and every GPU-day figure for our model is INFERRED. Compute is derived from the project
  figures in CONTEXT.md (one Stage-3 epoch = 150k-300k steps on 2-3 GPUs in 2-4 days, i.e. about 25k-40k
  optimizer steps per GPU-day) and from the May 2026 GRPO log in git history (2,000 steps x 2 prompts x 8
  samples in 10-14 h on one GPU, i.e. about 7k-10k prompts per GPU-day).
- Nothing was trained or evaluated for this note. I read code and git history only; I ran no tests.

---

## 0. State of the existing GRPO / DPO / RFT / SFT scripts (inspected, not executed)

**What exists and looks usable**

| piece | file | state |
|---|---|---|
| Deterministic reward | `services/verifiable_reward.py` (1,550 lines) | Per-category verifier: Yes/No, risk level, LVEF +/-5, interval tolerance, axis, culprit artery, JSON key=value F1, label-set / ontology F1, optional BERT report labeler. Commit 41088a3 reports correlation with the LLM judge of about 0.78 after five bug fixes. Runs locally. |
| GRPO trainer | `scripts/grpo_openrlhf_v1.py` | Self-contained loop (sample N, score, group-normalise, policy gradient with ratio clip, KL to a frozen reference, rollback on regression). Already has options for GT-anchored NLL (`--sft_gt_weight`), self-imitation of the best sample (`--sft_best_weight`), drift penalty against the start checkpoint (`--sft_ref_weight`) and an online DPO term preferring the reference answer over the model's sampled answer (`--dpo_gt_weight`). Single GPU. |
| GRPO data builders | `build_openrlhf_dataset.py`, `build_grpo_focused_dataset.py`, `build_grpo_failed_dataset.py`, `build_grpo_hard_mined_dataset.py`, `build_offline_grpo_groups.py` | Category-balanced JSONL; weak-category subset; rows the current model fails; on-policy hard/medium/easy mining (70/20/10) by reward spread; offline groups from already-judged generations. |
| DPO pipeline | `sample_and_generate_dpo.py`, `generate_dpo_candidates.py`, `rank_dpo_generations.py`, `filter_dpo_pairs_by_baseline.py`, `train_dpo_policy.py`, `dpo_pref_eval.py`, `data/dpo_pair_dataset.py`, `runners/dpo_finetuning_runner.py`, `config/dpo_finetuning_*.yaml` | Complete chain: stratified sampling, temperature candidates, ranking, margin filter with per-category weights, DPO training (beta, optional SFT term, LoRA / bridge / projection / all), preference-accuracy eval. The ranker falls back to the reference answer as "chosen" when every candidate scores zero. |
| RFT | `build_rft_dataset.py`, `build_rft_targets_from_bestof.py`, `train_rft_policy.py`, `build_bestof_dpo_pairs.py` | Work, but their inputs are best-of-N generations selected by the judge, which NEXT_STEPS section 5 bans. |
| Registry path | `runners/grpo_finetuning_runner.py`, `config/grpo_finetuning/*.yaml`, `run_rlvr_*_phase{1,2,3}.sh` | Binary, label-set and judge-reward phases, all pointing at the older checkpoint 2wjwbk0b. |
| Weighted SFT data | `create_weighted_dataset.py` | Adds a `sample_weight` column for a weighted sampler (LVEF classes and other minority answers). |
| Tests | `tests/test_verifiable_reward.py`, `test_train_dpo_policy.py`, `test_train_rft_policy.py`, `test_filter_dpo_pairs_by_baseline.py`, `test_sample_and_generate_dpo.py`, `test_rlvr_*` | Present; not run by me. |

**What is missing or broken**

- Native OpenRLHF path (`run_openrlhf_grpo.sh`) cannot run: `models/openrlhf_ecg_wrapper.py` is a stub,
  `services/openrlhf_agent.py` does not exist, `services/ecg_preencode.py:batch_encode` raises
  `NotImplementedError`, and `/volume/OpenRLHF` is not on this machine. The self-contained trainer makes this
  path unnecessary.
- No artifacts in this checkout: `data/*.jsonl`, `output/*.parquet`, `checkpoints/grpo_*`, `analysis/rlvr_eval/`
  are absent (the analysis folder was removed in the publication cleanup, commit 275d54b; its content is still
  in git history, e.g. `git show 24bc290:analysis/rlvr_eval/GRPO_EXPERIMENTS_LOG.md`).
- Nothing has been run on the published model (e4dw86nh) or the time-axis checkpoint (72g2pvq9).
- `rank_dpo_generations.py` and `services/openrlhf_judge_reward.py` send reference answers and generations to a
  hosted judge. For training-time use under the DUA, the local verifier should be the reward and the ranker.

**What the earlier runs showed (git history, May 2026, checkpoint 2wjwbk0b, 170-row eval, hosted judge)**

- 13 GRPO runs, all 50 to 400 steps. Best greedy gain +1.92 judge points (v9, LoRA, verifiable reward);
  full fine-tuning +1.66. On a 170-row eval one flipped answer is 0.6 points, so these are within noise.
- The decisive bug: `model.train()` let the encoder BatchNorm statistics drift on tiny batches; keeping
  `model.eval()` during sampling and backprop fixed it (commit a77227d).
- Temperature-1.0 rollouts contain prefix junk in about 3% of samples; an early verifier rewarded it and the
  model learned to emit it at greedy decoding (commit 41088a3).
- Learning rate 1e-6 regressed, 3e-7 was stable; Yes/No balancing of the RL set regressed (75 steps);
  batch 4 regressed (25 steps). None of these was run long enough to be conclusive.
- RFT on 425 judge-selected best-of-5 answers: -22.87 points (forgetting of categories with no RFT rows,
  sampling artifacts copied into targets).
- I found no recorded DPO training result. A 53,146-sample, 5-candidate DPO set was generated in Feb 2026
  (about 72 h; `git show 1d44b3f:docs/DPO_GENERATION_2026-02-10.md`).

---

## One observation that changes the ranking: the text-versus-log-prob gap is mostly an operating-point effect

INFERRED from CONTEXT.md and NEXT_STEPS.md numbers. A Yes/No answer is a single operating point, so its
"AUROC" equals (sensitivity + specificity) / 2. Acute coronary occlusion: text AUROC 0.712 with sensitivity
0.44 implies specificity about 0.98. The same model's log-prob margin, thresholded on train-side data, gives
sensitivity 0.70 / specificity 0.84 (NEXT_STEPS Step A), i.e. a balanced accuracy of 0.77. So about 0.06 of
the 0.15 gap (0.712 vs 0.858) is closable by moving the text threshold; the rest is the price of binarising
a continuous score and cannot be closed by any self-training, because the student is the teacher. It can
only be closed by letting the text carry more than one bit (graded answers, method 3). On the benchmark's
occlusion subset (357 positives of 1,021, NEXT_STEPS R5) accuracy is about 0.79 at both operating points, so
the judge score should not drop.

---

## Methods, best first

### 1. Clean the reference answers with a local open-weights LLM, then fine-tune with the verified subset up-weighted

**What.** For every training ECG, a local LLM (open weights, on our GPUs) reads the cardiologist report and
checks each generated answer / label set against it; rows are tagged agree, contradict, or not-in-report.
Contradicting rows are regenerated or dropped, and a short Stage-3 phase is run with verified rows up-weighted.

**Sources.**
- RobustFT: Robust Supervised Fine-tuning for LLMs under Noisy Response, Luo et al., 2024, arXiv 2412.14922.
- AlpaGasus: Training a Better Alpaca with Fewer Data, Chen et al., 2023, arXiv 2307.08701.
- Dorfner et al., Is Open-Source There Yet? (LLMs labelling chest X-ray reports), 2024, arXiv 2402.12298.
- Ramesh, Chi, Rajpurkar, Removing Hallucinated References to Non-existent Priors, 2022, arXiv 2210.06340.
- TRACE: Expert-Aligned ECG Representation Learning, Panchumarthi et al., 2026, arXiv 2609.34088.

**Effect in the source.**
- RobustFT, PubMedQA, Llama3.1-8B: no fine-tuning 72.0; SFT with 30 / 50 / 70% wrong answers 66.4 / 36.7 /
  32.8; with detect-relabel-select 75.8 / 75.6 / 75.0. MMLU: 65.3 without fine-tuning, 59.5 with SFT at 30%
  noise. VERIFIED (HTML). At 30% noise, plain SFT was worse than not fine-tuning in 3 of the 4 rows I read (the exception: Llama3.2-3B on PubMedQA, 63.2 versus 57.8).
- AlpaGasus: 9k LLM-filtered samples out of 52k beat the full set; training 5.7x faster. VERIFIED (abstract).
- Dorfner: local models reach micro-F1 about 0.95-0.97 for report labelling (Llama2-70B, Qwen1.5-72B) versus
  0.975-0.984 for GPT-4. SNIPPET.
- Ramesh: retraining a report generator on LLM-cleaned reports, BERTScore +2.57% absolute. VERIFIED (abstract).
- TRACE uses an LLM pipeline to extract findings from MIMIC-IV-ECG cardiologist reports before training; the
  abstract gives no ablation of the cleaning step. VERIFIED (abstract); the model name (Qwen3-32B) is SNIPPET.

**Cost here.** Labelling is per unique ECG report, not per QA pair. With a 14B-32B model served locally,
about 1-2 GPU-days per million reports (INFERRED from typical batched throughput, not measured). Screen:
30k-50k steps on verified rows mixed 50/50 with the rest, 1-2 GPU-days. Full epoch on the cleaned set: 6-12
GPU-days. Code: one labelling script, one column in the parquet, weighted sampler (exists).
Before anything else, check whether the Stage-3 training parquet was built with the same generator as the
pre-REGEN test answers (NEXT_STEPS R1b: 23.6% of test rows changed when regenerated); if so, running the
REGEN generator on the training set is the cheapest version of this method. I did not check this.

**Expected gain (INFERRED).** +0.02 to +0.05 judge overall, concentrated in JSON interpretation, free-text
interpretation, conduction and infarct questions; label micro-F1 +0.03 to +0.08. It also raises the ceiling of
methods 2 and 4, whose rewards and "chosen" answers are computed from the same reference answers.

**Why it might not transfer.** RobustFT's noise is synthetic and uniform on closed-set QA; ours is systematic
(template and label-extraction errors), which an LLM labeler may partly reproduce. Outcome labels (LVEF,
occlusion, incident AF) do not come from the report and are not touched. Risk to other question types: low,
provided the phase keeps the full category mix.

### 2. GRPO with the label-set F1 reward, started from the SFT checkpoint, with the reference answer inside the group

**What.** Sample several answers per question, score each with the deterministic verifier (label-set F1 for
interpretations and JSON, exact rules for the rest), and push probability toward above-average samples.
The variant that works in radiology adds corrected or reference answers to each group and keeps an SFT
anchor, so the model does not have to discover the right answer by sampling.

**Sources.**
- EditGRPO, Zhang et al., AACL 2025, arXiv 2509.22812.
- Scaling medical imaging report generation with multimodal RL (UniRG-CXR), Liu et al., 2026, arXiv 2601.17151.
- MedTVT-R1 (ECG + CXR + labs), Zhang et al., 2025, arXiv 2506.18512.
- ECG-R1, Jin et al., ICML 2026, arXiv 2602.04279.
- MRG-R1, Wang et al., 2025, arXiv 2512.16145.
- Variance-aware rubric rewards with GRPO (heart-focused QA), Ahmadi et al., 2026, arXiv 2606.05174.
- On the Noisy Rewards in Learning to Reason, Lv et al., 2025, arXiv 2505.22653.
- Delbrouck et al., Semantic Rewards for report generation, Findings of EMNLP 2022, arXiv 2210.12186.

**Effect in the source.**
- EditGRPO, Qwen2.5-VL-3B, MIMIC-CXR, CheXbert micro-F1 (14 labels) / average of 7 clinical metrics:
  SFT 3 epochs 0.5144 / 0.4401; SFT 2 epochs + plain GRPO 0.4781 / 0.4228 (worse than one more SFT epoch);
  + Dr. GRPO 0.5470 / 0.4528; + EditGRPO 0.5594 / 0.4716. GRPO without SFT: 0.1381 / 0.1735. RadGraph F1 fell
  slightly (0.2937 to 0.2841). 1,000 steps (about a quarter of the data) took about 5 days on four A100-80GB;
  learning rate 1e-6, 5 sampled + 5 edited answers per prompt. VERIFIED (HTML).
- UniRG-CXR, Qwen3-VL-8B, MIMIC: SFT to SFT + RL RadGraph-F1 0.236 to 0.267, BERTScore 0.421 to 0.449; RL
  alone 0.198. VERIFIED (HTML).
- MedTVT-R1, LLaMA-3.2-1B, LoRA r=8, 500 GRPO iterations, group 8, Jaccard reward on the disease set:
  diagnosis F1 0.4992 to 0.5190, AUC 0.6242 to 0.6554, BERTScore 0.8660 to 0.8652. VERIFIED (HTML).
- ECG-R1 (the 8B model in our benchmark table), DAPO-style RL on 3,948 samples, reward = format + Jaccard on
  diagnosis labels + evidence coverage: diagnosis accuracy 79.33 to 80.29 from SFT to RL. VERIFIED (first
  100k characters of the HTML; the RL ablation appendix was not read).
- MRG-R1, 7B, LoRA, group 4, 2 A100: CheXbert F1 on MIMIC 19.45 zero-shot to 40.39; the paper's own SFT
  baseline is 14.64, so the comparison is against a weak SFT. VERIFIED (HTML).
- Heart QA, Qwen3-14B, 4-bit, LoRA r=16: accuracy 0.362 to 0.502 with continuous partial-credit rewards versus
  0.396 / 0.412 with coarser rewards; 1,000 rounds in about 26 h on one RTX 6000 PRO. VERIFIED (HTML).
- Reward noise: flipping 40% of reward outputs still reached 72% versus 75% with clean rewards (Qwen-2.5-7B,
  math). VERIFIED (abstract). Random flips only.
- Delbrouck: RadGraph reward improves factual metrics by "up to 14.2% and 25.3%". VERIFIED (abstract).
- An ECG GRPO paper in JMIR Med Inform 2026 (Qwen2-VL-2B, T-wave inversion, 12,917 cases, accuracy 74.07%)
  exists; the page did not load. SNIPPET.

**Cost here.** The trainer and reward exist. One run of 3,000-5,000 steps at 2-4 prompts x 8 samples
(about 10k-20k prompts): 2.5-4 GPU-days on one 48 GB card; a 500-step screen is under 1 GPU-day. Code changes
(about 1-2 days): port to the current checkpoint, add the reference answer (and a one-label-edited copy of
each sample) as extra group members, replace the 170-row eval with a train-side validation set of at least
3,000 rows scored by the deterministic verifier, keep `model.eval()`.

**Expected gain (INFERRED).** +0.01 to +0.03 judge overall; +0.02 to +0.05 label micro-F1 on JSON and
free-text interpretation. The post-SFT gains in the literature are 1 to 4.5 points of label F1, and our own
short runs gave +1.3 to +1.9.

**Why it might not transfer.** Verifier and judge agree only at r of about 0.78; the model can learn the
verifier. Radiology reports are long, so there is more to rearrange; most of our answers are short. Plain
GRPO after SFT lost to more SFT in EditGRPO. Reward is computed against answers that are wrong 23% of the
time, systematically, so do method 1 first or restrict RL to verified rows. Risk to other question types:
real (RFT lost 22.9 points through forgetting); needs the full category mix or the drift penalty, and a
per-category check before acceptance.

### 3. Move the text operating point of binary endpoints, and let the answer carry a graded likelihood

**What.** (a) Re-weight positives for each endpoint question so that greedy "Yes" fires at the threshold the
train-side calibration already selected (weight = odds of that threshold), in a short fine-tune. (b) Replace
Yes/No targets by three to five graded phrases ("high / intermediate / low likelihood of ...") whose bins come
from a calibrated teacher score on training ECGs, so one generated answer carries an ordinal score.

**Sources.**
- Long-tail learning via logit adjustment, Menon et al., ICLR 2021, arXiv 2007.07314.
- Decoupling Representation and Classifier for Long-Tailed Recognition, Kang et al., ICLR 2020, arXiv 1910.09217.
- Large Language Models Must Be Taught to Know What They Don't Know, Kapoor et al., NeurIPS 2024, arXiv 2406.08391.
- Cross-Prompt Inference Mitigates Rare-Class Suppression in Imbalanced VLM Finetuning, Ben Baruch et al.,
  2026, arXiv 2610.21470.

**Effect in the source.**
- Menon: shifting logits by the label prior, post hoc or in the loss, targets balanced error. VERIFIED
  (abstract, idea only; no numbers read).
- Kang: representations from natural sampling are good; rebalancing only the last stage is enough for
  long-tail accuracy. VERIFIED (abstract, no numbers read).
- Kapoor: fine-tuning with LoRA on about 1,000 graded examples gives usable uncertainty; prompting alone does
  not. VERIFIED (abstract).
- Ben Baruch: after fine-tuning a VLM on imbalanced data, rare-class recall "can fall well below the model's
  own zero-shot performance". VERIFIED (abstract, no numbers).

**Cost here.** (a) 10k-20k steps on endpoint questions mixed with the general set: 0.5-1 GPU-day; the
weighted-sampler script and `scripts/calibrate_endpoints_on_train.py` exist. (b) Scoring training ECGs with the
teacher, regenerating endpoint answers, 20k-30k steps: 1-2 GPU-days.

**Expected gain (INFERRED).** (a) Occlusion text sensitivity 0.44 to about 0.65-0.70 and text AUROC 0.71 to
about 0.77; structural heart disease 0.65 to about 0.68; judge about neutral. (b) Text AUROC approaches the
log-prob readout (0.86 for occlusion) if the benchmark's text parser maps graded phrases to an ordinal score;
I did not check that parser.

**Why it might not transfer.** Where benchmark prevalence is low, more "Yes" answers lower accuracy and the
judge score; decide per endpoint on train-side validation. NEXT_STEPS Step A reports that the threshold for
structural heart disease is sample-sensitive. Yes/No balancing regressed in one 75-step GRPO run. Graded
answers change the answer format, which the judge may score differently. Risk to other question types: low
for (a) with a mixed batch; (b) touches only endpoint questions.

### 4. Signal-conditional DPO with the model's own wrong answers as rejected

**What.** Build pairs (reference answer preferred over the model's own greedy wrong answer) on training ECGs,
and add a second pair type in which the same answer is preferred with the true ECG over a swapped ECG from a
patient with a different label. The second pair type is what stops the model from learning text-only
preferences.

**Sources.**
- mDPO, Wang et al., EMNLP 2024, arXiv 2406.11839.
- OPA-DPO: On-Policy Data Hold the Key, Yang et al., CVPR 2025, arXiv 2501.09695.
- Benchmarking DPO for Medical Large Vision-Language Models, Kim et al., 2026, arXiv 2601.17918.
- DPO for Suppressing Hallucinated Prior Exams, Banerjee et al., 2024, arXiv 2406.06496.
- MMedPO, Zhu et al., ICML 2025, arXiv 2412.06141; HA-DPO, Zhao et al., 2023, arXiv 2311.16839;
  CHiP, Fu et al., ICLR 2025, arXiv 2501.16629; SimPO, Meng et al., NeurIPS 2024, arXiv 2405.14734.

**Effect in the source.**
- mDPO, Bunny-3B (closest to our size), base / DPO / mDPO: Object HalBench CHAIRs 43.0 / 44.3 / 27.0; AMBER
  hallucination rate 64.9 / 58.9 / 37.7; AMBER coverage 75.6 / 74.1 / 67.4 (fewer findings mentioned).
  LLaVA-7B CHAIRs 54.7 / 49.0 / 35.7. 10k pairs, 3 epochs, LoRA r=64, lr 1e-5, beta 0.1. VERIFIED (HTML).
  Text-only DPO did almost nothing on the 3B model.
- OPA-DPO: 4.8k on-policy pairs; hallucination rate reduced a further 13.26% (AMBER) and 5.39% (Object-Hal)
  against the previous best on LLaVA-1.5-7B. VERIFIED (abstract).
- Kim et al., two 7B medical models, 10k instructions, nine DPO variants: pooled VQA accuracy SFT 41.0 versus
  best DPO 42.0, and 51.9 versus 53.2; report-generation completeness -4.81 for one variant; pairs targeted at
  specific error types with hard-negative images reached 45.5 versus 38.7 base. The authors attribute most of
  the DPO gain to extra training. VERIFIED (HTML).
- Banerjee: 3.2-4.8x fewer report lines hallucinating prior exams, clinical accuracy maintained. VERIFIED
  (abstract).
- MMedPO: +14.2% (Med-VQA) and +51.7% (report generation) over earlier preference methods. HA-DPO: POPE
  accuracy 51.13% to 86.13% on MiniGPT-4. CHiP: 52.7% and 55.5% relative improvement over DPO on Object
  HalBench. SimPO: up to +6.4 points over DPO on AlpacaEval 2 (general chat). All VERIFIED (abstract).
- POVID, IPO, ORPO: not read in this session.

**Cost here.** Greedy answers on 50k-100k training rows: about 1 GPU-day (the Feb 2026 set took about 72 h for
53k rows x 5 samples). DPO on 30k-50k pairs: 1-2 GPU-days. Total 2-3 GPU-days. Code: swapped-ECG pair type in
`data/dpo_pair_dataset.py` and the loss; replace the hosted ranker by the local verifier.

**Expected gain (INFERRED).** Fewer false-positive findings in free-text and JSON answers (label precision
+0.03 to +0.06), +0.01 to +0.02 judge overall.

**Why it might not transfer.** With 23% wrong references, about a quarter of the "wrong" model answers may be
right; DPO then trains against correct answers. Use verified rows only (method 1), and drop pairs where the
baseline strongly prefers its own answer. mDPO lowered coverage; for us that means recall of findings can
fall. Hallucination benchmarks measure object mentions in long captions, not short ECG answers. Risk to other
question types: moderate; DPO can lower the likelihood of the chosen answer too, so keep the SFT term
(`--sft_weight`).

### 5. Loss truncation during SFT (drop the highest-loss fraction of each batch)

**What.** After a warm start, exclude the examples with the largest loss from each update, on the assumption
that a trained model disagrees most with the wrong references. Error-norm truncation does the same using the
distance between the predicted distribution and the one-hot target instead of the loss of the target token.

**Sources.** Improved Natural Language Generation via Loss Truncation, Kang and Hashimoto, ACL 2020,
arXiv 2004.14589. Error Norm Truncation, Li et al., ICLR 2024, arXiv 2310.00840.

**Effect in the source.** Kang: truncation improves distinguishability on summarisation and factual accuracy
ratings match human references; no numbers in the abstract. VERIFIED (abstract). ENT: more than 2 BLEU over
maximum likelihood when up to 50% noise is added (machine translation). VERIFIED (abstract).

**Cost here.** No labelling. Per-sample loss is already available in the Stage-3 runner; about 30 lines plus a
per-category quantile. Screen of 30k steps from the current checkpoint with a 10-20% drop rate: about 1
GPU-day. Useful as the control arm for method 1.

**Expected gain (INFERRED).** +0.01 to +0.02 judge if the dropped rows are mostly wrong references.

**Why it might not transfer.** High loss also marks rare findings and hard questions (culprit artery, LVEF
numbers). Truncating by a global quantile would remove exactly the tail we want; the quantile must be
computed within category and the dropped rows inspected against the report before a long run. Risk to other
question types: high for rare findings if done globally.

### 6. Rarity-aware scaling and hard-example mining inside the RL stage

**What.** Normalise GRPO advantages within each question category and difficulty cluster and scale them by the
inverse of how common and how easy that group is, so rare findings are not drowned out. Combine with on-policy
mining that keeps questions whose samples disagree in reward.

**Sources.** QoQ-Med: Domain-Aware GRPO Training, Dai et al., NeurIPS 2025 (oral), arXiv 2506.00711.

**Effect in the source.** Reward = F1 between predicted and reference label sets. Overall F1 across eight
imaging domains: SFT 0.139, PPO 0.234, GRPO 0.193, domain scaling only 0.237, full method 0.295. VERIFIED
(HTML, Table 2 and section 4.1; the abstract's "43%" could not be reproduced from the table). ECG is in the
training mix but no ECG number was in the part I read.

**Cost here.** An add-on to method 2: about 50 lines in the advantage computation; no extra compute beyond
the run of method 2. The hard-mining builder exists (`build_grpo_hard_mined_dataset.py`); mining costs about
0.5 GPU-day per 10k prompts.

**Expected gain (INFERRED).** Larger share of the RL gain on conduction, infarct and culprit-artery questions;
overall effect within the range of method 2.

**Why it might not transfer.** Their baseline F1 values are very low (0.14-0.30), so relative gains look
large. Up-weighting rare categories also up-weights their label noise. Risk to other question types: frequent
categories (rhythm, classification) can lose; report them, as NEXT_STEPS hazard R3 requires.

### 7. Short class-balanced last phase of SFT (rebalance by finding, not by question type)

**What.** Keep the natural-frequency epoch, then run a short final phase in which sampling is balanced over
the 77 findings and the answer classes, with redundant head examples thinned.

**Sources.** Kang et al., ICLR 2020, arXiv 1910.09217. From Head to Tail: Adaptive Data Calibration (ADR),
Song et al., CVPR 2025, arXiv 2503.12821.

**Effect in the source.** Kang: see method 3. ADR: LLaVA-1.5 average performance +4.36% relative across eleven
benchmarks with no increase in data volume. SNIPPET.

**Cost here.** 20k-40k steps: 1-1.5 GPU-days. The weighted-sampler script exists but weights by answer class
for a few categories; it needs a per-finding weight from the 77-label vector.

**Expected gain (INFERRED).** Labeler macro-F1 on free-text interpretation (0.338) is the metric most
sensitive to rare findings: +0.02 to +0.04; judge overall +0.00 to +0.01.

**Why it might not transfer.** A balanced phase raises false positives for rare findings on normal ECGs.
The time-axis bridge may already carry what the tokenizer offers for rare morphology (NEXT_STEPS R4). Risk to
other question types: moderate; frequent categories must be re-measured.

### 8. Soft targets on the answer token from the dedicated classifiers

**What.** For Yes/No and category questions, replace the hard target on the answer token by the calibrated
probability of the existing discriminative models (DeepECG-SL for the 77 diagnoses, the SSL heads for
endpoints), mixed with the hard label. The teacher is stronger than the model's own log-prob, and no new head
is added to the LLM.

**Sources.** FIRST: Efficient Trustworthy Distillation, Shum et al., EMNLP 2024, arXiv 2408.12168.
Task-Specific Knowledge Distillation via Intermediate Probes, Brown and Russell, 2026, arXiv 2603.12270.
MBR and QE Finetuning, Finkelstein et al., 2023, arXiv 2309.10966.

**Effect in the source.** FIRST: +2.3% accuracy and 10% less miscalibration on average. VERIFIED (abstract).
Probe-KD: a small MLP probe on the teacher's hidden states beats the teacher's own output (AQuA-RAT 44.7 to
50.3) and, as a soft-label teacher, gives +2.2% over logit distillation; the student is a DeBERTa classifier,
not a generative model. VERIFIED (HTML). MBR finetuning: distilling an expensive decoding method into the
model improves the cheap decoder even with self-training, and an external teacher beats human references
(machine translation). VERIFIED (abstract).

**Cost here.** Teacher inference over training ECGs is cheap (small classifiers). Loss change: KL on the
answer-token distribution restricted to the candidate tokens, about 60 lines. 30k-step screen: about 1
GPU-day.

**Expected gain (INFERRED).** Better-calibrated P(Yes) and smaller text-versus-readout disagreement; +0.01 to
+0.03 AUROC on endpoint questions through label denoising. Not expected to move free-text scores.

**Why it might not transfer.** CONTEXT.md records that auxiliary classification heads improved discrimination
and hurt generation; soft targets on the answer token are a different mechanism but the same trade-off could
appear. The classifier labels come from the same reports. Risk to other question types: low to moderate.

### 9. Hard absent-finding negatives chosen by confusability, at a balanced ratio

**What.** Extend the existing Yes/No questions with questions about findings that are absent but confusable
with what is present (for example left versus right bundle branch block, pericarditis versus ST-elevation
infarct), chosen from the model's own false positives, and hold the positive-to-negative ratio near 1:1.

**Sources.** Mitigating Hallucination via Robust Instruction Tuning (LRV-Instruction), Liu et al., ICLR 2024,
arXiv 2306.14565.

**Effect in the source.** 400k instructions with three levels of negative instruction; "a balanced ratio of
positive and negative instances in the training data leads to a more robust model". VERIFIED (abstract).

**Cost here.** Data generation only, then 20k-30k steps: about 1 GPU-day.

**Expected gain (INFERRED).** Small beyond what binary QA augmentation already gave (macro AUROC 0.61 to
0.71, CONTEXT.md); possibly +0.01 to +0.02 on conduction and infarct questions.

**Why it might not transfer.** Largely already done. Listed because the new element (confusable negatives
mined from errors) is cheap. Risk to other question types: low.

---

## Top 3 picks for DeepECG-Tok

| rank | pick | expected gain (INFERRED) | cost (INFERRED) |
|---|---|---|---|
| 1 | Method 1: verify answers against the report with a local LLM, fine-tune with verified rows up-weighted; method 5 (per-category loss truncation) as the zero-labelling control arm | +0.02 to +0.05 judge overall; label micro-F1 +0.03 to +0.08 on JSON and free-text interpretation | 1-2 GPU-days per million reports for labelling + 1-2 GPU-days screen; 6-12 GPU-days for a full cleaned epoch |
| 2 | Method 3: operating-point alignment of the binary endpoints, then graded answers | occlusion text sensitivity 0.44 to 0.65-0.70, text AUROC 0.71 to about 0.77 (up to about 0.85 with graded answers if the parser accepts them); judge about neutral | 0.5-1 GPU-day for (a); 1-2 GPU-days for (b) |
| 3 | Method 2 with method 6: label-set-F1 GRPO from the SFT checkpoint, reference answer in the group, rarity scaling, on verified rows | +0.01 to +0.03 judge overall; +0.02 to +0.05 label micro-F1 | under 1 GPU-day for a 500-step screen; 2.5-4 GPU-days for a 3,000-5,000-step run; 1-2 days of code |

Order matters: methods 2 and 4 compute their reward and their preferred answer from the reference answers,
so they inherit the 23% error until method 1 is done.

All selection must use a train-side validation set (not DeepECG-Bench) of at least 3,000 rows, scored by the
deterministic verifier and the four endpoint metrics, with the baseline re-scored on the same rows.

## Not worth a run

- Self-training on the model's own log-prob pseudo-labels: the student is the teacher; it adds no
  information, and the closable part of the gap is an operating point (method 3).
- RFT or any distillation of judge-selected best-of-N samples: -22.87 points here in May 2026, and best-of-N
  with the judge is banned.
- Judge-as-reward GRPO: hosted service (DUA), judge drift between runs, circular with the evaluation metric.
- RL without an SFT anchor, or a longer plain GRPO run with no reference in the group: 0.17 versus 0.44
  average clinical score in EditGRPO; RL alone below SFT in UniRG; plain GRPO after SFT below one more SFT
  epoch in EditGRPO.
- Text-only DPO with reference versus sampled or random negatives: about equal to continued SFT in the 2026
  medical benchmark (41.0 versus 42.0) and 43.0 versus 44.3 CHAIRs on a 3B model in mDPO.
- Swapping DPO for IPO, SimPO or ORPO: the reported differences are on chat benchmarks; pair construction
  matters more in every multimodal paper read. SimPO also removes the reference model, which is our guard
  against forgetting (INFERRED).
- Self-critical sequence training, minimum-risk training, reward-weighted regression as separate runs: same
  reward and same policy-gradient signal as GRPO with a weaker baseline; the GRPO trainer already covers
  reward-weighted NLL through `--sft_best_weight` (INFERRED; no 2023-2026 head-to-head read).
- Co-teaching: two 4B models trained together, double the compute; evidence is from image classification
  (INFERRED, not re-read).
- Label smoothing on answer tokens: no evidence for wrong-answer noise in generation, and it flattens the
  P(Yes) readout the deployment relies on (INFERRED).
- Full fine-tuning of the LLM during RL: +1.66 versus +1.92 for LoRA in our own runs, and full fine-tuning is
  already on the tried list.
- Finishing the native OpenRLHF / vLLM wrapper: 2-3 days of engineering for throughput only; the
  self-contained trainer is enough for 10k-20k prompts.
- Globally truncating high-loss examples: removes rare findings (see method 5).

## Sources

- https://arxiv.org/abs/2412.14922 (RobustFT) - https://arxiv.org/abs/2307.08701 (AlpaGasus)
- https://arxiv.org/abs/2402.12298 (Dorfner et al.) - https://arxiv.org/abs/2210.06340 (Ramesh et al.)
- https://arxiv.org/abs/2609.34088 (TRACE)
- https://arxiv.org/abs/2509.22812 (EditGRPO) - https://arxiv.org/abs/2601.17151 (UniRG-CXR)
- https://arxiv.org/abs/2506.18512 (MedTVT-R1) - https://arxiv.org/abs/2602.04279 (ECG-R1, ICML 2026)
- https://arxiv.org/abs/2512.16145 (MRG-R1) - https://arxiv.org/abs/2606.05174 (rubric rewards, heart QA)
- https://arxiv.org/abs/2505.22653 (noisy rewards) - https://arxiv.org/abs/2210.12186 (semantic rewards)
- https://arxiv.org/abs/2506.00711 (QoQ-Med) - https://medinform.jmir.org/2026/1/e87227 (ECG GRPO, not loaded)
- https://arxiv.org/abs/2502.19634 (MedVLM-R1: 600 samples, 55.11% to 78.22%, from an untuned 2B base;
  VERIFIED abstract) - https://arxiv.org/abs/2503.13939 (Med-R1: +29.94% over Qwen2-VL-2B; VERIFIED abstract).
  Both start from a base model without SFT on multiple-choice VQA, so they do not inform the post-SFT gain.
- https://arxiv.org/abs/2503.14476 (DAPO; only the abstract was read)
- https://arxiv.org/abs/2606.00440 (set-distance rewards: +4.45% relative CheXbert F1; VERIFIED abstract)
- https://arxiv.org/abs/2509.18600 (OraPO, CVPR 2026: failed GRPO explorations turned into preference
  supervision; VERIFIED abstract)
- https://arxiv.org/abs/2406.11839 (mDPO) - https://arxiv.org/abs/2501.09695 (OPA-DPO)
- https://arxiv.org/abs/2601.17918 (DPO benchmark for medical LVLMs) - https://arxiv.org/abs/2406.06496
- https://arxiv.org/abs/2412.06141 (MMedPO) - https://arxiv.org/abs/2311.16839 (HA-DPO)
- https://arxiv.org/abs/2501.16629 (CHiP) - https://arxiv.org/abs/2405.14734 (SimPO)
- https://arxiv.org/abs/2606.12590 (FiRe-MPO: pairs by minimal edits of the model's own outputs; abstract has
  no numbers) - https://aclanthology.org/2025.acl-long.679 (HSCR; SNIPPET)
- https://arxiv.org/abs/2004.14589 (loss truncation) - https://arxiv.org/abs/2310.00840 (error norm truncation)
- https://arxiv.org/abs/2007.07314 (logit adjustment) - https://arxiv.org/abs/1910.09217 (decoupling)
- https://arxiv.org/abs/2406.08391 (taught uncertainty) - https://arxiv.org/abs/2610.21470 (rare-class suppression)
- https://arxiv.org/abs/2503.12821 (ADR; SNIPPET) - https://arxiv.org/abs/2306.14565 (LRV-Instruction)
- https://arxiv.org/abs/2408.12168 (FIRST) - https://arxiv.org/abs/2603.12270 (Probe-KD)
- https://arxiv.org/abs/2309.10966 (MBR finetuning)
