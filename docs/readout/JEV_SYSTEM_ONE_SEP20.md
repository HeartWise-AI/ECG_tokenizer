# Jev (TypeSafe AI "System One" model) — what it is, how it is trained, and how to build the same "decision mode" on our ECG→MedGemma model (Sep 20 2026)

Two Fable 5.1 agents + direct fetches. Primary vs secondary marked; unverified flagged.

## 1. What Jev is (primary: typesafe.ai launch blog Sep 15; docs.typesafe.ai; TechCrunch CEO interview; HN CEO comments)
- Non-autoregressive, transformer-based, **not an LLM** ("doesn't generate language"); model id `jev-1.13.0`; text only (no image/audio/signal input "yet"); 64k context.
- Input `state` (string/JSON) + typed `questions`, each evaluated **in parallel and in isolation** against the state:
  **Noul** → probability a yes/no statement is true; **Choice** (≤255 options) → distribution + confidence; **Score** (2–10 ordered levels) →
  probability-weighted mean level + distribution + confidence. Confidence = post-hoc peakedness statistic (docs demo: (K·max_p−1)/(K−1)).
- ~0.4 s, ~$0.0004/call. Trained "exclusively on synthetic data" (CEO); same weights for all accounts; no per-task tuning.
- **No paper, no weights, no model card, no data, no parameter count.** CEO: "architecture is close to the chest… we have talked about writing a paper."

## 2. Training method — what is actually stated
- **RLCD = Reinforcement Learning for Calibrated Decisions**, applied to a pretrained base model (CEO confirmed), positioned as the third
  post-training regime after RLHF and RLVR: "trains [the model] to return decisions and calibrated probabilities instead of generated text…
  higher probability should correspond to a greater chance that the answer is correct."
- Undisclosed: reward/loss (third-party blogs say "proper scoring rules such as Brier" — **unverified**), whether it is RL in the narrow sense,
  per-type training, any post-hoc calibration, calibration curves. Secondary API-probing teardown (archerhume.com) infers a causal decoder with
  a shared-state KV cache, per-question branches and direct probability heads — speculative.

## 3. Independent evidence (secondary)
- In-distribution QA: accurate and calibrated (OpenBookQA 94.2 %, ECE 0.024; CommonsenseQA 88.1 %, ECE 0.032; MMLU sample ECE 0.031).
- Out-of-distribution synthetic tickets (scienthoon/jev-ood-calibration): ECE 0.107 = 4.4× noise floor; Choice overconfident (T 3.29),
  Boolean underconfident (T 0.66), Score 44.7 % acc / ECE 0.325; probabilities quantised to 0.01, sometimes exactly 0 on the right answer.
- Prompt/decomposition sensitivity: phishing 62.6 % (single question) → 89.4 % (best signal) → 95.0 % (five decomposed questions) vs Haiku 81.3 %
  single (xenospectrum); Banking77 83.2 % vs BGE+LR 93.3 %; spam 98.3 % = TF-IDF LR 98.4 % (jev-spam-eval).
- Arize: can replace LLM judges for cheap full-coverage scoring, loses explanations; "can't hallucinate" is an over-reach; hybrid recommended.
- Vendor evals: 711 cases, reference = frontier-model consensus (no human GT); Jev 67.8 % vs Opus 5 73.1 %.
- Stated jaggedness: no counting/arithmetic, Noul vs Choice on the same statement not structurally consistent (0.72 vs 0.47), option-order
  sensitivity, weak numeric calibration for Score, adversarial content not treated as hostile.

## 4. Relevance to us — a "decision mode" on the ECG model is exactly the published head-on-backbone family
Jev is functionally: encoder-style read of the context + typed heads (binary prob / softmax over options / ordinal score) trained for
calibration. On a multimodal backbone this is well-covered literature:
- Decoder→classifier: LS-LLaMA 2310.01208 (last-layer rep → label head, LoRA, beats generation on classification); LLM2Vec 2404.05961.
- Probes beat generative Yes/No on medical VLMs: MedProb 2609.04336 (linear probes > prompting on 14 VLMs, removes answer-position bias);
  PING (medRxiv 2025.09.17.25336018: probes on frozen LLMs ≥ generative accuracy, ECE −96 %); 2609.04582 (behavioural 50 % vs hidden-state
  AUROC 0.96 — the loss is a saturated decision threshold); 2604.02543 (Platt fixes ECE, not AUROC).
- Our own evidence: the **aux BCE heads on the pooled Q-Former** (Jul, wandb fr7rsv6p) and the Tier-1 finding that the bridge's pooled output
  already carries LVEF 0.79 / AFib 0.73 (codes 0.85 / 0.78) — the head sits exactly where Jev's decision readout would.
- Calibration: temperature/Platt on a **patient-disjoint** split (1706.04599; we already do Platt+Youden train-side), Dirichlet/vector scaling
  for Choice (1910.12656), CORAL/CORN ordinal heads for Score (1901.07884 / 2111.08851), conformal sets for Choice (2305.18404).
- Pitfalls: probe drift with prompt register (2609.01361, ≈0.10 AUROC), prevalence shift breaks post-hoc calibration (1906.02530), patient
  leakage (2004.13701), RLHF'd backbones' token probs are overconfident (2305.14975) — argues for a head over P(Yes).
- No ECG-LLM paper compares a hidden-state decision head to generative Yes/No; that comparison would be novel.

## 5. Concrete recipe (evidence-graded)
1. Freeze backbone; pooled hidden state at the final prompt token (sweep layers) → linear head per endpoint, BCE/Brier, paraphrase-augmented
   prompts. [supported: LS-LLaMA, MedProb, PING]. Compare AUROC/ECE to P(Yes)/margin and text readouts on the same patient-disjoint split.
2. If it wins: multi-task the head with the LM loss (keeps generation) [indirect: 2405.18415, 2411.00304; local test = fr7rsv6p].
3. Post-hoc temperature/Platt on a patient-disjoint calibration split; report ECE with a noise floor; re-estimate priors under prevalence shift.
4. Choice/Score types: vector scaling + conformal sets; CORN for ordinal (AFib Low/Moderate/Yes, severity).
Related: docs/readout/GEVAL_PYES_LITERATURE_SEP20.md (P(Yes)/G-Eval readouts; AFib "No"-token mismatch).
