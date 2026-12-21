# 02 - Medical LLM / VLM fine-tuning recipes: what could raise DeepECG-Tok scores

Literature sweep agent 2 of 5. Written 2026-12-21, about 16:50 ET. Field: medical LLMs and medical
vision-language models, and how they are fine-tuned on a small GPU budget.

**How to read the marks.** VERIFIED = I read it in the source during this session (page, table or notebook
cell). VERIFIED (abstract) = only the abstract page was read. INFERRED = my reasoning or arithmetic, not stated
by a source. LOCAL = inspected in this repository (code or config read, nothing trained). All "expected gain
here" figures are my estimates (INFERRED), not results.

**What was executed.** Web searches and page reads; `grep`/`sed` over this repo; one tokenizer-only check
(no model, no GPU, synthetic label strings, no patient data). No training, no generation, no judge runs.
Nothing from the repo or the data was sent to an external service. I relied on `CONTEXT.md` and
`docs/tokenizer_aux_loss/NEXT_STEPS.md` for project state and did not query Notion or W&B.

## Local facts that shaped the ranking (LOCAL)

From `config/llm_finetuning/medgemma/e4d_x1split_cb8_timeaxis_retrain.yaml`,
`models/decoder/medgemma_decoder.py`, `inference/generate_all_qa_pairs.py`, `models/ecg_tokenizer_wrapper.py`:

- LoRA: r=32, alpha=64, dropout 0.05, **top 12 of 34 layers, attention projections only** (q/k/v/o). By my
  arithmetic from Gemma-3-4B dimensions this is about 6M trainable LoRA parameters (INFERRED).
- Optimiser: `llm_lr` 5e-5, bridge 5e-4, batch 16 x accumulation 16 per GPU, warm-up 25.6% of the schedule.
- Decoding defaults everywhere: greedy, `max_new_tokens` 96 (64 in the decoder class default),
  **`repetition_penalty` 1.1 and `no_repeat_ngram_size` 5**, generation micro-batch of 1.
- `force_json` and `min_tokens_guard` are in the config but I found no code that reads them (grep over
  models, inference, utils, runners, scripts). No constrained decoding exists in the repo.
- Every question, whatever its type, gets the same suffix: "Respond concisely with the key finding or answer."
- Across the MedGemma configs, LoRA depth was only varied over the top 8/12/16 layers (one 100-step LVEF
  screen used top 24, r=96). I found no full run with LoRA on the lower layers or on MLP modules. Confirm in
  W&B before spending compute.
- The training and validation parquet files are not on this machine, so I could not measure answer lengths
  or the real JSON answer format.

---

## Methods, best first

### 1. Decoding audit for multi-label and JSON answers (no weight change)

**What.** Turn off `no_repeat_ngram_size` and `repetition_penalty` for structured and list answers, set
`max_new_tokens` per question type, then add schema-constrained JSON decoding (keys forced, the model only
chooses values). Select the settings on train-side validation, lock them, and re-score the baseline.

**Why it is first.** Tokenizer check run here (VERIFIED by execution, MedGemma tokenizer, synthetic answers
built from the repo's own label names): a 3-label comma list contains 1 repeated 5-gram
(`), T wave inversion (`), a 5-label JSON list contains 11, a 7-label JSON object with boolean values
contains 37. With `no_repeat_ngram_size=5` the last token of each repeated 5-gram is banned, so the model
**cannot emit those correct answers verbatim**. Labels that share a prefix ("T wave inversion (", "ST
elevation (", "ST depression (", "Q wave (") are exactly the fine-grained ones where the benchmark is weak.
What I did not measure: how often this bites on real answers, and what the model writes instead.

**Sources.**
- Hollows, "Gauge dependence and structured-output corruption in sign-branched repetition penalties", 2026,
  arXiv 2607.09791 (single-author preprint). VERIFIED (abstract): on 200 real-world JSON schemas a penalty of
  1.3 drops valid, schema-conformant output from 97% to 23%; reproduced in vLLM and llama.cpp; five models up
  to 7B plus two code models. The effect at 1.1 is not given on the abstract page.
- "JSONSchemaBench" (constrained-decoding benchmark), 2025, arXiv 2501.10868. VERIFIED (Table 8, Llama-3.1-8B): constrained
  decoding matched or beat unconstrained on every task: GSM8K 80.1 -> 83.8, Last Letters 50.7 -> 54.0,
  Shuffle Objects 52.6 -> 55.9 (Guidance). Generation was also faster (1.08 s -> 0.50 s) because forced
  tokens are skipped.
- Tam et al., "Let Me Speak Freely?", 2024, arXiv 2408.02442. VERIFIED (abstract): format restrictions
  reduce reasoning performance. This is the reason to constrain only the answer shape, not free-text answers.

**Cost here.** No training. About 0.3-0.5 GPU-day to regenerate a 2-3k train-side validation subset under 4-6
decoding settings (generation runs at micro-batch 1). Code: per-category generation kwargs; for the
constrained step, a `prefix_allowed_tokens_fn` or a small grammar over the 77 label names.

**Expected gain here (INFERRED).** JSON label micro-F1 0.645 -> 0.66-0.70 and JSON judge +0.01 to +0.05 if
the ban is active on real answers; near zero if answers rarely repeat a 5-gram. Free-text interpretation may
move either way without the penalty (more repetition), so set it per category.

**Why it might not transfer.** The model was trained without these penalties but every published number was
generated with them; removing them can expose loops the penalty was hiding. Constrained decoding forces a
valid shape but cannot fix a wrong label.

### 2. Per-label score readout inside the single JSON generation, with train-side thresholds

**What.** While the JSON answer is generated once, record for each label the probability the model gives it
(at its value slot under constrained decoding, or the maximum over generation steps), then apply per-label
thresholds fitted on train-side ECGs. This extends the existing P(Yes) endpoint readout (NEXT_STEPS Step A)
to the 77-label output, still one pass and one model.

**Sources.**
- Ma et al., "Large Language Models Do Multi-Label Classification Differently", EMNLP 2025, arXiv 2505.17510.
  VERIFIED: fine-tuned and larger models become "spiky" (top-label probability near 100%); when the
  second-ranked label is not emitted next it is almost never emitted later (at least 78.4% of cases on
  SemEval, 91.3% GoEmotions, 89.9% MFRC); "max over generation steps" needs no extra generation and raised
  zero-shot example-F1 on MFRC from 0.59 to 0.63 (no gain on GoEmotions, 0.39 vs 0.39); for LoRA-fine-tuned
  Llama-3 it improved NLL from 10.45 to 4.87 (MFRC) and 14.76 to 4.15 (GoEmotions). Supervised BERT still
  beat every LLM readout (0.82 / 0.64), i.e. the generative readout loses information.
- LOCAL (CONTEXT.md): the same pattern is already measured here: acute coronary occlusion AUROC 0.712 from
  text vs 0.858 from the log-prob of the same model.

**Cost here.** No training. About 0.5-1 GPU-day (scores on roughly 20-50k train-side ECGs for threshold
fitting, plus validation). Code: return per-step scores from `generate`, map label names to token spans,
stratify the calibration sample per label (hazard R10).

**Expected gain here (INFERRED).** Label micro-F1 +0.02 to +0.06, mostly recall on rare labels the greedy
path never emits. Judge gain smaller, because the judge scores text.

**Why it might not transfer.** The cited gains are on 6-27 emotion labels with 200 test items per dataset and
mostly zero-shot models. If the training JSON lists only positive findings, absent labels have no value slot
and the max-over-steps variant is the only option. Thresholded output and generated sentence can disagree;
that is the same open product decision as Step A.

### 3. Move LoRA off "top 12, attention only": all layers (or evenly spaced layers) plus MLP modules

**What.** Put adapters on all 34 layers, or on every second or third layer at the same parameter budget, and
include the MLP projections. The lower and middle layers are where the literature finds the modality
interface; the top layers are the worst single place to adapt.

**Sources.**
- Wang et al., "Activating Distributed Visual Region within LLMs", 2024-25, arXiv 2412.12785. VERIFIED
  (Table 1, Bunny-Llama-3-8B-V, LoRA, 8 of 32 layers, average of 10 benchmarks): all layers 62.18; evenly
  spaced 61.82 (99.4%); lower 0-7 60.24 (96.9%); **top 24-31 57.26 (92.1%), the worst strategy tested**.
  Evenly spaced 25% of layers also keeps 97.9-99.0% on LLaVA-1.5-7B/13B and Bunny-Phi3. Training time
  -12 to -23%.
- Palacios et al., "Visual Instruction Tuning Aligns Modalities through Abstraction", NeurIPS 2026, arXiv
  2606.03871. VERIFIED: tuning only an intermediate window keeps 98.9% (LLaVA-7B, layers 6-16) and 100.4%
  (OneVision-4B, layers 8-25) of full fine-tuning; the complement (early plus late layers) keeps 93.7% and
  98.0%. Window position, not size, drives the result.
- Dettmers et al., QLoRA, 2023, arXiv 2305.14314. VERIFIED: "LoRA on all linear transformer block layers are
  required to match full finetuning performance"; rank is unrelated to final performance once all layers are
  adapted.
- Biderman et al., "LoRA Learns Less and Forgets Less", 2024, arXiv 2405.09673. VERIFIED: attention-only
  underperforms MLP-only or all modules; most of the gain of "all" comes from the MLP modules.
- Zhou et al., PEFT for multimodal LLMs, 2024, arXiv 2406.05130. VERIFIED (LLaVA-1.5-7B): LoRA on attention
  + MLP 75.5 vs attention only 75.1 vs MLP only 75.2; rank barely matters (OKVQA 56.1 -> 56.6). So the module
  effect alone is small in a multimodal model; the layer-position effect above is the larger one.
- Google, MedGemma 2 supervised fine-tuning notebook (google-health/medgemma, Dec 2026). VERIFIED (notebook
  cells): r=16, alpha=16, dropout 0.05, **all linear layers of the language model and vision encoder**, lr
  2e-4, linear schedule, max grad norm 0.3, batch 4 x accumulation 4, 4-bit base, `lm_head` and
  `embed_tokens` saved.
- Laurencon et al., Idefics2, 2024, arXiv 2405.02246. VERIFIED (Table 3): autoregressive model with frozen
  LLM 60.3 -> with LoRA 69.5; fully unfreezing diverged and could not be stabilised, LoRA was stable. So the
  failed full fine-tune here does not rule out a wider LoRA.

**Cost here.** Screen on 10-20% of the data: about 1-1.5 GPU-days per arm; three arms (current / all layers
attention+MLP r=16 / evenly spaced 12 layers attention+MLP r=32) about 4 GPU-days. Winner at full scale: 6-9
GPU-days. Compute per step should barely change, because gradients already flow through all 34 layers to the
trainable bridge (INFERRED from the config). Code: `layers_to_transform` in the PEFT config instead of
"create everywhere, freeze the lower ones"; thread the new knob through every eval loader (hazard R6).

**Expected gain here (INFERRED).** +0.01 to +0.03 judge overall, most likely on JSON and fine-grained
interpretation; possibly zero.

**Why it might not transfer.** The cited models use an MLP projector and hundreds of image tokens; here an
instruction-aware Q-Former, trained jointly, may already do the alignment the lower layers do elsewhere. All
cited benchmarks are natural-image VQA. More adapted layers also means more capacity to memorise the ~23%
wrong reference answers. Endpoints are tokenizer-capped (hazard R4), so expect text gains only.

### 4. Re-tune learning rate, update count and warm-up before judging any LoRA variant

**What.** Sweep the LoRA learning rate upward (5e-5 -> 1e-4 -> 2e-4), cut gradient accumulation from 16 to
2-4 so the model gets 4-8x more updates, and shorten warm-up from 25.6% to 3-5%. Optionally give LoRA B
matrices a higher rate than A (LoRA+), which costs nothing.

**Sources.**
- Lee et al., "Learning Rate Matters: Vanilla LoRA May Suffice", 2026, arXiv 2602.04998. VERIFIED: nine LoRA
  variants vs plain LoRA on Qwen3-0.6B, Gemma-3-1B, Llama-2-7B/13B; after tuning the rate all methods are
  within 1-2% (Gemma-3-1B math: LoRA 20.46, DoRA 20.96, PiSSA 20.68); learning rate matters more than batch
  size; the best rate scales with batch size; very large batches lower the best achievable score.
- He et al., "A Unified Study of LoRA Variants", 2026, arXiv 2601.22708. VERIFIED (abstract): LoRA is most
  sensitive to learning rate; well-configured plain LoRA matches or beats most variants.
- Biderman et al. (above). VERIFIED: best LoRA rates 2e-4 to 5e-4, about 10x the full fine-tuning rate; sweep
  1e-5 to 5e-4 and take the highest stable value; alpha = 2r.
- Hayou et al., LoRA+, 2024, arXiv 2402.12354. VERIFIED (abstract): 1-2% improvement and up to 2x faster
  fine-tuning at equal cost. The ratio value itself was not read this session.
- MedGemma 2 notebook (above): lr 2e-4 at an effective batch of 16.

**Cost here.** Run it as a second factor inside the method-3 screen: +2 to +3 GPU-days. Code: config only
(LoRA+ needs two optimiser groups).

**Expected gain here (INFERRED).** +0.00 to +0.02 judge; its main value is that method 3 is not rejected
because of a rate tuned for the old adapter.

**Why it might not transfer.** The current rate was chosen by a Bayesian sweep (2e-5 to 8e-5) on a
counterfactual metric, so it may already be near the optimum for this adapter; with noisy labels a higher
rate can fit the noise faster.

### 5. Task-balanced sampling by question category (square-root rule with caps)

**What.** Sample question categories in proportion to the square root of their size, with manual caps, so
the huge template categories do not swamp JSON, culprit artery or conduction questions. The repo already has
weighted sampling for minority classes; this applies it at the category level.

**Sources.**
- Dai et al., InstructBLIP, 2023, arXiv 2305.06500. VERIFIED: sampling probability proportional to the
  square root of dataset size; removing it costs 1.5 (FlanT5-XL, 94.1 -> 92.6) to 2.0 (Vicuna-7B, 100.8 ->
  98.8) held-in average points and 4.4 on ScienceQA-image. Same paper: the instruction-aware Q-Former is
  worth +1.9 to +4.3 held-in average, consistent with keeping the Q-Former here.
- Lingshu (Alibaba DAMO), 2025, arXiv 2506.07044. VERIFIED: yes/no questions were down-sampled to about 5% of
  the RL data.
- MedGemma technical report (Google), 2025, arXiv 2507.05201. VERIFIED: medical data mixed at 10%
  weight into decoder pre-training (2% for the image encoder) to keep general ability.

**Cost here.** Folded into the next full run at no extra compute; as a stand-alone screen about 1-1.5
GPU-days. Code: a `sample_weight` recomputation only.

**Expected gain here (INFERRED).** +0.00 to +0.02 judge macro, concentrated in small categories; watch
rhythm and AFib for regressions (hazard R3).

**Why it might not transfer.** InstructBLIP balanced 13 different datasets, not categories of one template
generator; over-sampling a small noisy category amplifies its label noise.

### 6. Answer-format instruction per question type

**What.** Replace the single suffix "Respond concisely with the key finding or answer." by a format line per
type ("Answer Yes or No, then one sentence", "Give LVEF as a number in %", "Return JSON with these keys").
This is how LLaVA-1.5 stopped short-answer data from collapsing long answers.

**Sources.**
- Liu et al., LLaVA-1.5, 2023, arXiv 2310.03744. VERIFIED (Table 2): adding "Answer the question using a
  single word or phrase." raised MME 1197.0 -> 1323.8 with GQA flat (47.0 -> 46.8) and MM-Vet slightly down
  (27.7 -> 26.3).
- InstructBLIP (above). VERIFIED: "short"/"briefly" cues are added only to short-answer datasets to avoid
  over-fitting to short outputs.
- MedGemma model card. Search-summary only, not opened: MedGemma is described as more prompt-sensitive than
  Gemma 3.

**Cost here.** Needs retraining with the new prompts, so fold it into the next full run (zero extra), or
continue training on about 10% of the data (about 1.5 GPU-days). Code: prompt builder in
`data/ecg_clinical_report_dataset.py` and every eval script that hard-codes the suffix (at least eight
files).

**Expected gain here (INFERRED).** +0.00 to +0.02; the template questions already signal the answer type, so
the ambiguity LLaVA fixed is smaller here.

**Why it might not transfer.** It changes the benchmark prompt, so all baselines must be re-generated; a
prompt-sensitive base model can regress on categories that were fine.

### 7. Keep a small slice of text-only medical and ECG-knowledge QA in the Stage-3 mix

**What.** Mix 2-5% open text-only medical QA (and ECG-criteria explanations) into Stage 3 so 7-10M template
pairs do not erase the base model's knowledge and wording. It targets the explanation-heavy categories where
general models still win (conduction 0.60 vs 0.744).

**Sources.**
- Lingshu (above). VERIFIED (Table 10, 7B): removing 173k medical text samples out of about 7.1M drops
  MMMU-Med 54.0 -> 50.9 and MedXpertQA 26.7 -> 24.0; removing 1.2M general multimodal samples drops MMMU-Med
  to 51.4; removing 1M general text drops VQA-RAD 67.9 -> 65.2. The authors call medical text the most
  critical component.
- Biderman et al. (above). VERIFIED: LoRA forgets less than full fine-tuning, and forgetting grows with rank.
- Karamcheti et al., Prismatic VLMs, 2024, arXiv 2402.07865. VERIFIED: removing language-only co-training
  data changed benchmark scores only slightly (p=0.137), i.e. the benefit is not on the multimodal scores.

**Cost here.** Folded into a full run; data preparation from open sets only. No extra GPU time.

**Expected gain here (INFERRED).** +0.00 to +0.01 on DeepECG-Bench. Low, because the bench scores ECG
questions only and LoRA on 12 layers already forgets little.

**Why it might not transfer.** The Lingshu effect is measured on knowledge benchmarks that DeepECG-Bench
does not contain.

### 8. Screening protocol and throughput (more experiments per GPU-week; no score gain by itself)

**What.** Screen every idea on a fixed 20-30% subsample with a fixed validation subset, and remove the
obvious throughput losses: length-bucketed batches, batched generation at evaluation, no 4-bit, no gradient
checkpointing when memory allows.

**Sources.**
- LLaVA-1.5 (above). VERIFIED: with 50% of the training mix the model keeps more than 98% of full
  performance; stable down to 30%.
- Wang et al., "Packing Analysis", 2024, arXiv 2410.08081. VERIFIED (Tables 3 and 5, 8B and 70B, 69k-1.2M
  chat samples): packing cut total training time 2.5x to 6.7x versus padding with equal or better benchmark
  averages (+0.75 to +4.4 for greedy packing); single-turn data needed a little multi-turn data mixed in.
- Raschka, "Practical tips for finetuning LLMs using LoRA", 2023 (blog, Llama-2-7B). VERIFIED: 4-bit QLoRA
  14.18 GB and 2.79 h vs bf16 LoRA 21.33 GB and 1.85 h, i.e. -33% memory for +39% time.
- QLoRA (above). VERIFIED: 4-bit matches 16-bit in accuracy (5-shot MMLU 53.1 vs 53.0).
- Layer-subset results in method 3. VERIFIED: 12-24% shorter training when only a band of layers is tuned.

**Cost here.** About 1-2 days of engineering, no GPU cost. The ECG prefix is only 32 tokens, so packing
several questions per ECG saves less than in image models, and the instruction-aware bridge needs the
question, which rules out naive multi-turn packing (INFERRED). Length bucketing and batched generation
(currently micro-batch 1, LOCAL) are the practical parts.

**Why it might not transfer.** A 20% proxy may not rank methods the same way as a full run when labels are
noisy; validate the proxy once by re-ranking two known runs (e4d vs time-axis).

### 9. Backbone swap to MedGemma 2 E4B (Gemma 4, released 2026-12-03)

**What.** Replace MedGemma-4B (Gemma 3) by `google/medgemma-2-E4B-it` (42 layers, 4.5B effective parameters,
about 8B with per-layer embeddings). Its training data lists MIMIC-IV-ECG, PTB-XL and CODE-15%.

**Sources.**
- Google, MedGemma 2 model card, Dec 2026. VERIFIED: MedQA 82.3 vs 69.1 (MedGemma 1.5 4B) vs 74.0 (Gemma 4
  E4B); PubMedQA 78.6 vs 67.6; EHRQA 95.6 vs 58.0; but MIMIC-CXR macro-F1 86.3 vs 89.5 and PathMCQA 63.3 vs
  70.0, i.e. imaging is not uniformly better. ECGs are in the training data, the intended-use text says "ECG
  images", and **no ECG evaluation is reported**. Licence: HAI-DEF terms. 16-bit inference about 18 GB
  (Google Research blog, VERIFIED).
- Jeong et al., "The Limited Impact of Medical Adaptation of Large Language and Vision-Language Models",
  2024-25, arXiv 2411.08870. VERIFIED: after supervised LoRA fine-tuning, medical VLMs vs their general base
  win/tie/lose 16.7/66.7/16.7% on visual medical QA; medical LLMs 6.7/90.7/2.7% on clinical-note QA and
  53.8/46.2/0% on knowledge QA with a mean gain of only 1.6 points.
- Kumar, "Scaling ECG-Language Models", ICML 2026 workshop poster. VERIFIED (abstract page): Qwen3.5-9B beat
  the 27B model by 9.7 points exact match on PTB-XL; scaling is non-monotonic; for the large quantised models
  projection-only training beat joint LoRA.
- "Signal, Image, or Symbolic" (ECG-language input representations), 2025, arXiv 2505.18847. VERIFIED
  (Table 4, 5 seeds, same pipeline): Llama-3.2-1B BLEU-4 21.6-23.7 and accuracy 7.8-11.1 vs Gemma-2B 15.5-20.6 and 6.1-10.6 vs Qwen-2.5
  1.5B 13.7-19.0 and 5.0-9.5. So at 1-2B the backbone does matter.
- Idefics2 (above). VERIFIED: Llama-1-7B -> Mistral-7B +5.1 average. Prismatic (above). VERIFIED: Mistral vs
  Llama-2 not significant. Lingshu (above). VERIFIED: 7B 61.8 vs 32B 66.6 after identical training.
- LOCAL (CONTEXT.md): MedGemma-27B ties 4B; Qwen vs MedGemma already tried; endpoints tokenizer-capped.

**Cost here.** Stage 1 again against the new model's embedding space (about 1-2 GPU-days) plus a 10-20% Stage-3 screen
(about 1.5 GPU-days); full run 6-9 GPU-days. Code: Gemma 4 loader (transformers >= 5.10, 5.15 recommended),
chat template, bridge output size, LoRA target names; Gemma 4 E4B reportedly shares key/value caches across
layers (secondary source, not verified), which may change which modules can carry adapters.

**Expected gain here (INFERRED).** 0 on endpoints; -0.01 to +0.02 on judged text. Only worth the screen
because it is the first small medical model that has seen ECGs and gained 13 MedQA points.

**Why it might not transfer.** The local 27B tie and the Jeong result both say the language model is not the
bottleneck after fine-tuning; "ECG images" in pre-training do not help a signal-token interface.

### 10. Reinforcement fine-tuning with verifiable rewards, only for deterministic question types

**What.** Short GRPO phase after supervised training, with rewards from exact checks (Yes/No, LVEF within a
tolerance, label-set F1). The repo already has `services/verifiable_reward.py` and GRPO runners, so this
entry is evidence for how to scope it, not a new idea.

**Sources.**
- MedGemma technical report (above). VERIFIED: EHR question answering 86.3 -> 93.6 with RL on the 27B text
  model; all multimodal post-training of MedGemma was RL because it "enables better generalization" than
  supervised tuning; supervised full fine-tuning gave RadGraph F1 29.5 -> 30.3 on MIMIC-CXR reports.
- Lingshu (above). VERIFIED: Lingshu-RL-7B 61.5 vs 61.8 average without RL (gains on 3 sets, losses on 3);
  the authors blame rule-based rewards on open-ended answers. GRPO settings: lr 1e-6, 16 samples per prompt,
  about 100k items.
- Google, MedGemma 2 RL notebook, Dec 2026. VERIFIED (cells): GRPO with LoRA, lr 5e-6, 4 generations per
  prompt, batch 3 x accumulation 4, 1,700 steps, exact-match reward on MedQA.
- Vitabile et al., MedPsy, NeurIPS 2026, arXiv 2611.02011. VERIFIED (abstract): two supervised stages then
  two RL stages with hard-sample mining; the 4B text model beats MedGemma-1.5-4B by 19.34 points on seven
  closed-ended medical benchmarks and matches MedGemma-27B.

**Cost here.** 2-4 GPU-days for a 100k-item phase (several samples per prompt at micro-batch 1 is the slow
part). Code exists.

**Expected gain here (INFERRED).** +0.00 to +0.02 on binary and numeric categories, none on free text.

**Why it might not transfer.** The reward is computed against references that are wrong about 23% of the
time, so RL optimises toward the noise; Lingshu's null result is the closest analogue. Another sweep agent
may cover RL in depth.

---

## Top 3 picks for DeepECG-Tok

1. **Decoding audit + constrained JSON (method 1).** About 0.5 GPU-day, no training. The 5-gram ban provably
   blocks some correct multi-label answers; this is the cheapest test in the whole sweep and it targets the
   weakest structured category. Expected JSON label micro-F1 +0.015 to +0.055, JSON judge +0.01 to +0.05.
2. **Per-label score readout with train-side thresholds (method 2).** About 0.5-1 GPU-day, no training.
   Extends the already-measured P(Yes) gain to the 77-label output. Expected label micro-F1 +0.02 to +0.06.
3. **LoRA placement and learning-rate screen (methods 3 + 4 as one 2-factor screen).** About 6-7 GPU-days
   for the screen on 10-20% of the data, then 6-9 GPU-days for the winner. Expected +0.01 to +0.03 judge
   overall, possibly zero. It is the one recipe choice here that the literature marks as the worst option
   (top layers only) and that the configs show was never varied.

Picks 1 and 2 share one generation harness; do them together and before any retraining, because they change
the baseline every later run must beat.

## Not worth a run

- **DoRA, PiSSA, rsLoRA, MiLoRA, LoRA-GA and other LoRA variants.** Within 1-2% of plain LoRA once the rate
  is tuned (arXiv 2602.04998, 2601.22708, VERIFIED); DoRA's multimodal gain is +0.7 on LLaVA-1.5 (arXiv
  2402.09353, VERIFIED).
- **Higher LoRA rank on the same top-12 attention modules.** Rank has little effect once placement is right
  (QLoRA; Zhou et al. OKVQA 56.1 -> 56.6, VERIFIED); r 16/32/48 was already swept here (LOCAL).
- **MokA and other modality-specific LoRA designs.** Abstract gives no numbers (arXiv 2506.05191, VERIFIED
  abstract); built for many raw modality tokens, not 32 query tokens.
- **Larger backbone (27B, Lingshu-32B, MedGemma 2 26B MoE).** 27B already ties 4B here (LOCAL); an ECG
  scaling study found 9B above 27B (ICML 2026 workshop, VERIFIED abstract).
- **Swapping to another general 4-9B model (Qwen3.x, Llama, Phi) without a new argument.** Already tried
  with Qwen; medical vs general bases mostly tie after supervised tuning (arXiv 2411.08870, VERIFIED).
- **4-bit (QLoRA) training.** +39% time for memory that a 4B model on 48 GB does not need (Raschka,
  VERIFIED).
- **Dropping the Stage-1 alignment stage.** Prismatic found it unnecessary for MLP projectors with a fully
  tuned LLM (VERIFIED), but that is the regime NEXT_STEPS section 5 already separates from ours.
- **Adapters, prefix tuning or IA3 instead of LoRA.** Adapter 74.6 vs LoRA 74.9 at full data on LLaVA-1.5;
  prefix tuning unstable (arXiv 2406.05130, VERIFIED).
- **Thinking mode / chain-of-thought output.** Breaks the short-answer format and the cost budget; format
  restrictions and reasoning interact badly (arXiv 2408.02442, VERIFIED abstract). No ECG evidence found.
- **Expected-value LVEF decoding as a new project.** Regression-aware inference lowers error (STSB RMSE
  0.685 -> 0.649, arXiv 2403.04182, VERIFIED) but needs several samples, gains shrink with model size, and
  the repo already has an LVEF decoding comparison and a soft-decoding loss screen (LOCAL). Check those
  results first.
- **Caching frozen tokenizer outputs.** The tokenizer is about 6M parameters next to a 4B LLM; it would only
  help if profiling shows the data loader is the bottleneck (INFERRED).

## Short answers to the five questions

1. **Backbone.** By published text scores the strongest small open medical models in December 2026 are
   MedGemma 2 E4B (MedQA 82.3 at 4.5B effective, VERIFIED) and MedPsy-4B (text-only, Qwen3-based, +19.3 over
   MedGemma-1.5-4B on seven closed-ended sets, VERIFIED abstract); I found no table comparing the two, and no
   ECG evaluation of either. Evidence that a swap changes fine-tuned multimodal results is mixed: yes at
   1-2B and across model generations (Idefics2 +5.1; arXiv 2505.18847), no for medical vs general bases
   after supervised tuning (Jeong et al.), non-monotonic with size on ECG (ICML 2026 workshop), and a tie
   here for 27B vs 4B. Expect no material change; MedGemma 2 E4B is the only swap worth a cheap screen.
2. **LoRA design.** Placement matters most: top-layers-only is the worst tested option (92.1% of all-layer
   LoRA vs 99.4% for evenly spaced layers); intermediate layers carry the modality interface. Modules: all
   linear layers are needed to match full tuning in text models, but the multimodal gain from adding MLP is
   small (+0.4). Rank: little effect once placement is right. DoRA +0.7 on LLaVA-1.5; rsLoRA, PiSSA and the
   rest within 1-2% after rate tuning; LoRA+ 1-2% and up to 2x faster. Learning rate is the most sensitive
   setting (best 1e-4 to 5e-4 in the sources; 5e-5 here).
3. **Curricula and mixing.** Alignment then instruction tuning is standard (LLaVA-Med 7 h + 8 h on 8 A100;
   Lingshu four stages); alignment alone is useless (LLaVA-Med 13.3 vs 39-41). Square-root task sampling is
   worth 1.5-2 points (InstructBLIP). Keeping text and general data protects knowledge benchmarks (Lingshu:
   -3.1 MMMU-Med without 173k medical text samples); MedGemma mixes medical data in at only 10% weight. Short vs long
   answers are balanced with explicit format prompts (LLaVA-1.5: MME +127). For this model the already
   existing two stages are enough; the transferable parts are category balancing and format prompts.
4. **Decoding.** Repetition penalties and n-gram bans damage structured output (valid JSON 97% -> 23% at a
   penalty of 1.3; here the 5-gram ban blocks correct multi-label answers, verified with the tokenizer).
   Constrained JSON decoding does not hurt and can help by up to 4 points while being faster. Per-label
   probabilities taken from the same generation beat the greedy label set. Truncation at 96 tokens is a known
   local risk for JSON.
5. **Efficiency.** Screen on 20-30% of the data (>98% of full performance at 50%). Length bucketing or
   packing gives 2.5-6.7x on chat data, less here because the ECG prefix is 32 tokens. Stay in bf16: 4-bit
   costs +39% time. Tuning a band of layers saves 12-24% time. Batched generation at evaluation is the
   largest local saving (currently micro-batch 1). FlashAttention matters little at 768 tokens (INFERRED).
   Gradient checkpointing cost: I could not open a primary source for the usual "about 20% slower" figure.

## Not covered or not readable this session

- CheXagent (arXiv 2401.12208): abstract only, no recipe details read. MAIRA-2 (arXiv 2406.04449): Vicuna-7B,
  frozen Rad-DINO, 4-layer MLP adapter, LLM trained, 510,848 examples of which 14% grounded (VERIFIED);
  learning rates, decoding and backbone ablations were not on the page read.
- HuatuoGPT-Vision (arXiv 2406.19280): abstract only (PubMedVision 1.3M samples, 34B model).
- RadFM, BiomedGPT, MedDr, Med-PaLM M, Med-Gemini and Qwen-VL medical fine-tunes: not opened.
- The ICML 2026 workshop paper's full text (OpenReview blocked automated access): LoRA ranks and compute are
  unknown. arXiv 2611.00460 (small vs large models on MedQA etc.): abstract only, no per-model numbers.
- No MedGemma 2 technical report exists yet; all MedGemma 2 numbers are from Google's own model card.

## Sources

- MedGemma 2 model card: https://developers.google.com/health-ai-developer-foundations/medgemma/model-card
- MedGemma 2 blog: https://research.google/blog/introducing-medgemma-2-our-most-capable-open-model-for-health-ai-developers/
- MedGemma notebooks: https://github.com/google-health/medgemma/tree/main/notebooks
- MedGemma technical report: https://arxiv.org/abs/2507.05201
- Lingshu: https://arxiv.org/abs/2506.07044
- LLaVA-Med: https://arxiv.org/abs/2306.00890
- LLaVA-1.5: https://arxiv.org/abs/2310.03744
- InstructBLIP: https://arxiv.org/abs/2305.06500
- Idefics2: https://arxiv.org/abs/2405.02246
- Prismatic VLMs: https://arxiv.org/abs/2402.07865
- Limited impact of medical adaptation: https://arxiv.org/abs/2411.08870
- Scaling ECG-language models (ICML 2026 workshop): https://icml.cc/virtual/2026/71700
- Signal, image or symbolic (ECG): https://arxiv.org/abs/2505.18847
- MedPsy: https://arxiv.org/abs/2611.02011
- Small to large medical reasoning: https://arxiv.org/abs/2611.00460
- Distributed visual region (layer selection): https://arxiv.org/abs/2412.12785
- Visual instruction tuning through abstraction: https://arxiv.org/abs/2606.03871
- QLoRA: https://arxiv.org/abs/2305.14314
- LoRA learns less and forgets less: https://arxiv.org/abs/2405.09673
- PEFT for multimodal LLMs: https://arxiv.org/abs/2406.05130
- Learning rate matters: https://arxiv.org/abs/2602.04998
- Unified study of LoRA variants: https://arxiv.org/abs/2601.22708
- DoRA: https://arxiv.org/abs/2402.09353
- LoRA+: https://arxiv.org/abs/2402.12354
- rsLoRA: https://arxiv.org/abs/2312.03732
- MokA: https://arxiv.org/abs/2506.05191
- Repetition-penalty corruption of structured output: https://arxiv.org/abs/2607.09791
- JSONSchemaBench: https://arxiv.org/abs/2501.10868
- Let Me Speak Freely: https://arxiv.org/abs/2408.02442
- LLMs do multi-label classification differently: https://arxiv.org/abs/2505.17510
- Regression-aware inference: https://arxiv.org/abs/2403.04182
- Packing analysis: https://arxiv.org/abs/2410.08081
- Raschka LoRA tips: https://magazine.sebastianraschka.com/p/practical-tips-for-finetuning-llms
- MAIRA-2: https://arxiv.org/abs/2406.04449
- CheXagent: https://arxiv.org/abs/2401.12208
- HuatuoGPT-Vision: https://arxiv.org/abs/2406.19280
