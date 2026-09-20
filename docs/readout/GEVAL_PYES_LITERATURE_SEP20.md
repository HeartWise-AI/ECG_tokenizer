# Yes/No-probability scoring for generative models (NB: "JEV" was Jev, TypeSafe — see JEV_SYSTEM_ONE_SEP20.md; G-Eval was a wrong first guess) — literature + repo audit, Sep 20 2026

Three Fable 5.1 agents (arXiv method hunt; medical/ECG applications; repo audit). Only verified items kept.

## 1. The method
- **G-Eval** — Liu et al. 2023, arXiv 2303.16634. Form-filling prompt (task intro + criteria + auto CoT steps +
  score form 1–5); score = Σ_i p(s_i)·s_i over the score tokens' output probabilities (n=20 samples at T=1
  when logprobs are hidden). Fixes ties / low variance of integer outputs. Known bias toward LLM-written text.
- **P(True)** — Kadavath et al. 2022, 2207.05221. "Is the proposed answer (A) True (B) False" → option-token
  probability. Zero-shot poorly calibrated; few-shot fixes most of it.
- **P(Yes) readout** (what this repo does): P(Yes)/(P(Yes)+P(No)) or logit margin on the next token; AUROC as a
  rank metric; Platt/temperature for the operating point.
- Others: GPTScore 2302.04166 (sequence log-lik), Just Ask for Calibration 2305.14975 (verbalized > token prob
  after RLHF), 2306.13063 (token-likelihood ≠ semantic probability), first-token≠text 2402.14499 (>60 % mismatch
  in chat models), POPE 2305.10355 (yes-bias), surface-form competition 2104.08315.

## 2. Medical / ECG use
- CXR VLMs use P(Yes) AUROC explicitly: 2606.20852 (MedGemma-4B-IT, margin, ROC-AUC), 2608.07550 (MedGemma
  AUROC 0.80), 2606.17710 (renormalised affirmative/negative token sets), QRAD (softmax over {Yes,No} + temperature
  scaling), 2604.02543 (Platt beats prompt engineering: ECE 0.243→0.038).
- ECG-LLMs: **our own DeepECG-Tok preprint** (medRxiv 10.64898/2026.07.22.26358591) is the only ECG-signal paper
  stating renormalised first-token P(Yes); ECG-R1 (ECG *images*, JMIR 2026) reads the yes/no token softmax →
  AUROC 0.84. ECG-Chat / PULSE-ECGBench / GEM / MEIT / ECG-Byte / HeartLang all parse text or use NLG metrics.
- Verdict: accepted and increasingly common, not yet the dominant ECG protocol. Reviewer caveats: surface-form
  variants, prompt sensitivity / yes-bias, first-token vs text divergence, calibration, multi-token answers.

## 3. Repo audit (verified file:line by the agent)
- P(Yes) 2-way softmax on bare "Yes"(10784)/"No"(3771): scripts/binary_auroc_eval.py:200-260,
  scripts/evaluate_endpoint_pyes.py:62-84. Margin + 4-prompt ensemble + Platt(LBFGS)+Youden:
  scripts/evaluate_endpoint_pyes_calibrated.py:118-189; locked train-side fit scripts/calibrate_endpoints_on_train.py:139-146.
  Deployed policy utils/endpoint_readout.py:62-97 (ACS margin, LVEF numeric, AFib/SHD text). Judge uses no logits.
- **GAP (material): AFib training answers never contain "No"** — train REGEN answers start "Low" 342,718 /
  "Yes" 141,089 / "Moderate" 15,967 / "No" 0. Every readout scores Yes-vs-"No", a token the model never emits for
  AFib negatives → mean P(Yes)=0.84, margin AUROC 0.57–0.61 vs text 0.73. Fix = score Yes vs {Low, Moderate}.
- Other gaps: no case/space surface-form aggregation ("Yes"," Yes","yes","YES" are distinct ids); no G-Eval-style
  graded expectation (AFib Low/Moderate/Yes = 0/0.5/1; LVEF E[EF] via teacher-forced candidates); no verbalized
  confidence; judge's binary categories could be logit-scored without an LLM.

## 4. Minimal proposal
1. `get_margins` returns the full last-position log-softmax.
2. Per-endpoint label sets: AFib {Low:0, Moderate:0.5, Yes:1}(+No:0); SHD/ACS {No:0, Yes:1}; LVEF E[EF] over
   "…is N%" candidates. p_k = logsumexp over surface variants, renormalised; score = Σ p_k·v_k.
3. Log score / entropy / raw 2-way P(Yes) side by side; bootstrap ΔAUROC vs current margin and text readouts;
   refit Platt on train; accept only on disjoint CIs (ENDPOINT_POLICY.measured).
