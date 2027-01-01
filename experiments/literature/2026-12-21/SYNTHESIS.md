# Hill-climb plan for DeepECG-Tok on DeepECG-Bench: synthesis of the 2026-12-21 sweep

Written 2026-12-21 (ET). Inputs: the local diagnosis (`00_diagnosis.md`, executed here, aggregates only), five
literature notes (`01` to `05`, web reading by sub-agents; effect sizes marked VERIFIED or INFERRED inside each
note), the program log on Notion (NEXT STEPS page, status of 2026-09-23) and the DeepECG-Bench manuscript
(Dropbox, version of 2026-12-14). Expected gains are estimates. Nothing was trained.

Checked against the source by me: RaDialog Table 2 (clinical efficacy 39.4 with classifier findings in the
prompt, 26.1 without, 37.3 with findings and no image) and PromptMRG Table 2 (clinical F1 0.370 to 0.444 with
diagnosis-driven prompts). The decoding claim of note 02 was re-measured on real answers (`00_diagnosis.md` §7).

## What the evidence says

1. The limit is the readout, not the tokenizer or the size of the LLM. On the same 25,000 ECGs a classifier on
   the same frozen tokenizer reaches label macro-F1 0.54 / micro-F1 0.84; the LLM's text reaches 0.28 / 0.69, and
   is better on none of 53 labels. Earlier work agrees (62% of the judge score survives removing the ECG;
   three tokenizer variants and MedGemma-27B all tied).
2. Part of the published score gap is format, not knowledge: the model was trained on an older answer key
   (label spelling, shorter JSON), and is decoded with a repetition ban and a 96-token cap.
3. For the four outcome questions the text is one hard operating point. The same model's log-probability already
   ranks as well as the dedicated classifiers for occlusion (0.86) and structural disease (0.72); LVEF text is a
   coarse number (12 distinct values, bias −3.4 points); AFib risk never says "moderate".
4. The literature points the same way: public ECG-language models gain from instruction-data design and from
   evidence written into the prompt, not from connectors, encoders, bigger LLMs or reasoning text.

## Ranked experiments

Costs in GPU-days on 48 GB cards. "Screen" = short fine-tune from the published checkpoint on 10 to 20% of the
data, judged on a training-side validation set (never on DeepECG-Bench).

| # | Experiment | Target | Evidence | Expected gain (estimate) | Cost | Screen first? |
|---|---|---|---|---|---|---|
| 1 | **Decoding and readout fixes on the frozen model**: no repetition ban for list and JSON answers, 256-token JSON cap; LVEF from the expected value over digit probabilities; Yes/No for occlusion, structural disease and AFib from the calibrated log-probability (`utils/endpoint_readout.py`), thresholds fitted on training-side data | infarct / ischemia category, LVEF, the four outcome questions | Local: ban blocks 27% of infarct-category references; occlusion sensitivity 0.48 to 0.70 and AFib AUROC 0.62 to 0.79 on the August model (Sept 2026); LVEF in-sample recalibration MAE 7.95 to 7.16 (descriptive). RAFT / RAIL: RMSE 0.70 to 0.47 | Balanced accuracy occlusion 0.71 to about 0.77, AFib text toward 0.75; LVEF MAE 8.0 to 7.2-7.7; infarct category +0.02 to +0.05 judge | 0.7, no training | It is the screen; it also resets the baseline for everything below |
| 2 | **Train on the benchmark's answer format**: regenerate the training question-answer pairs with `deepecg_bench.qagen` on the training split (same templates and label names as the test set), short fine-tune | JSON interpretation, structural heart disease, classification | Local: on the same training ECGs the benchmark generator's JSON answer is identical to the training answer in 1.9% of cases and the structural-disease answer in 0% (`00_diagnosis.md` §8); spelling alone costs 0.04 label micro-F1 and the whole infarct group (F1 0.016 vs 0.255); 49 label strings the model writes do not exist in the key | JSON label micro-F1 0.645 to 0.69-0.72; JSON judge +0.03 to +0.06 | CPU hours for data; screen 1.5; becomes the matched control for #3 | Yes |
| 3 | **Findings in the prompt**: the 77-label classifier on the same frozen tokenizer writes its positive findings into the prompt (out-of-fold on training data), hint dropout about 0.5 so the model still reads the signal | JSON, interpretation, classification, category questions, rare findings | Local ceiling: classifier 0.54 / 0.84 vs text 0.28 / 0.69 label macro / micro-F1. RaDialog 26.1 to 39.4, PromptMRG 0.370 to 0.444 (both checked), ECG-Chat disease F1 1.8 to 22.3 | JSON label micro-F1 to 0.75-0.82; judge overall +0.02 to +0.05; nothing on LVEF or AFib | hints for the training pool about 1; screen 1.5; full run 6 to 12 | Yes, against #2 as control |
| 4 | **Outcome answers that carry the score**: re-weight positives, then graded answers (low / intermediate / high with the threshold fitted on training data) for occlusion, structural disease, AFib | the outcome questions as text | Uncertainty Distillation / ConfTuner: verbalised-confidence AUROC +0.07 to +0.16 with small LoRA runs; local: text is one operating point | occlusion text sensitivity 0.44 to 0.65-0.70; text AUROC near the log-probability values | 1 to 2 | Yes |
| 5 | **Number-aware loss for LVEF and intervals** (number-token loss or corrected RAFT loss; the repo's `_compute_lvef_soft_loss` conditions on the true tens digit and has no matching readout) | LVEF | RAFT RMSE 0.70 to 0.47; number-token loss 2.01 to 1.81 | MAE to 6.5-7.5, category accuracy +2 to +6 points; AUROC unchanged (tokenizer ceiling 0.85) | about 1 | After #1 shows what the readout alone gives |
| 6 | **Report-verified answers**: a local open-weights LLM checks each training answer against the cardiologist report; verified rows up-weighted; per-category loss truncation as the no-labelling control | interpretation, JSON | 23% of answers contradict the report; RobustFT: 66.4 with 30% wrong answers vs 75.8 after relabelling | +0.02 to +0.05 judge; label micro-F1 +0.03 to +0.08 | 1 to 2 per million reports, then 6 to 12 for a clean epoch | Yes, on a 200k sample |
| 7 | **Short reinforcement stage with the label-set F1 reward** (`scripts/grpo_openrlhf_v1.py`, reference answer inside each group, rarity-aware scaling), after #2 or #6 so the reward is computed on a sound key | rare findings in JSON and interpretation | ECG-R1 79.3 to 80.3; MedTVT-R1 0.499 to 0.519; EditGRPO 0.514 to 0.559; here +1.9 judge points in May 2026 on a 170-row sample (noise) | +0.01 to +0.03 judge | under 1 to screen, 2.5 to 4 full | Yes |
| 8 | **LoRA placement and learning rate**: all or evenly spaced layers instead of the top 12, attention + MLP, LLM rate 1e-4 to 2e-4 | all text | Top-layer-only placement is the worst tested (92.1% of all-layer LoRA); one 2026 workshop paper: middle layers close the probe-to-response gap | +0.01 to +0.03, possibly zero | 6 to 7 for the screen | Combine with the full run of #3 only if a slot is free |
| 9 | **Feature-level questions** (per-lead ST, Q waves, interval categories, axis from a deterministic extractor) | conduction, infarct / ischemia | PULSE: PTB-XL superclass F1 26.9 to 70.4 to 74.8 as morphology then report tasks are added (confounded with volume) | conduction 0.60 to 0.65-0.70 | CPU extraction + 6 to 9 | After #3 |
| 10 | **Prior ECGs with day stamps** in training (prior block dropped when absent, audit of comparison language in single-ECG targets) | the longitudinal module | MAIRA-2: macro-F1 43.7 with priors vs 40.0 | about +9% relative finding F1 on longitudinal items | 2 to 4 | When the longitudinal results are in the paper |

Suggested order on 4 to 8 GPUs: #1 at once (one card, hours); #2 and #3 as two screens side by side with the
classifier hints computed on a third card (about 4 GPU-days, 2 calendar days); then one full run carrying the
winners (3 cards, 2 to 4 days) while #4, #5 and #7 are screened on the remaining cards; lock by hash, test once on
DeepECG-Bench next to every baseline.

## Not worth a run

| Idea | Why not | Shown by |
|---|---|---|
| Another tokenizer objective, more codebooks, discrete code ids in the LLM vocabulary | Three judged tokenizers tied; speech and EEG comparisons favour continuous inputs; more codebooks lowered scores | Sept 2026 ledger; DASB; note 05 |
| Bigger or different LLM (27B, Qwen, MedGemma 2 E4B as a project) | 27B tied here; medical and general bases mostly tie after tuning; an ECG study found 9B above 27B | Local run; note 02. MedGemma 2 E4B deserves at most one cheap screen |
| Public pre-trained ECG encoder in place of the tokenizer, or a second encoder | 0 to 3 points either way in controlled comparisons; the lab's SSL encoder is linearly worse than the tokenizer (0.820 vs 0.865); a second encoder is a different model | Notes 01, 05 |
| MLP projector instead of the Q-Former; Flamingo cross-attention | Already rejected; nothing new overturns it | NEXT_STEPS §5; note 05 |
| LoRA variants (DoRA, PiSSA, rsLoRA), higher rank, 4-bit training | Within 1 to 2% of plain LoRA once the rate is tuned; rank already swept | Note 02 |
| Chain-of-thought or LLM-written rationales as targets | About +1 point accuracy and not grounded (full chain completed in at most 6% of cases); would need an outside model to see hospital data | Notes 01, 05 |
| ECG image branch, retrieval of neighbours' reports, tool-calling agent | Mixed gains, hundreds of extra tokens, or more than one pass per question | Note 01 |
| Auxiliary losses on LLM layers, feature or attention distillation | Harmful in VIRAL and LLaVADI, and observed here (discrimination up, generation down) | Note 03; July 2026 run |
| Distilling DeepECG-SSL into the bridge to pass the LVEF ceiling | The frozen tokenizer does not hold the missing signal (probe 0.85 vs 0.91-0.94) | Note 03; probe files |
| Self-training on the model's own log-probability; best-of-N with the judge; judge as reward; text-only DPO | No new information; banned and −22.9 points in May 2026; circular and leaves the server; equal to one more SFT epoch | Note 04 |
| xVal number embeddings, separate regression head for EF | 0.10 vs 0.64 accuracy in the number-token-loss paper; leaves the text path | Note 03 |

## Decisions that belong to Robert

1. GPUs. All four cards on this server are busy and GPU 0 is reserved for DeepCORO. Which cards, or the H200
   node, and from when?
2. Is a classifier head on the frozen tokenizer that writes into the prompt still "one model" for the paper (#3)?
3. May the answer to a Yes/No outcome question come from the calibrated log-probability of the same model (#1)?
   This is the open question of NEXT STEPS step A.
4. Starting checkpoint. Only the published `e4dw86nh` and `2wjwbk0b` are on this server and the NAS. The August
   model `72g2pvq9`, its bridge `6aeuhpxo`, the `x1_split` tokenizer and the September scripts (commit `a6e0a42`)
   are on neither; they need to be copied here or the campaign starts from `e4dw86nh`.
5. The benchmark scorer matches label names exactly. Tell Rohan before submission: every model that spells a
   label differently loses the label, which also affects the other baselines in the JSON track.
6. A training-side validation set in the benchmark format (MHI validation split, 149,177 ECGs, none in the LLM
   training pool) needs the outcome-label derivation Rohan used for the test set.
