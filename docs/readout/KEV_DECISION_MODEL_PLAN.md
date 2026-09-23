# A Kev-style decision mode for the ECG model — review + implementation plan (Sep 23 2026)

## 1. What Kev is (read from source, `jaredpalmer/kev` @ 557598f, Sep 22 2026; Apache-2.0)

Kev is an open reimplementation of TypeSafe's Jev "System One" decision model (see `JEV_SYSTEM_ONE_SEP20.md`), following
Archer Hume's blog post *Jev's Architecture Unmasked*. **There is no Kev paper**; the research record is `PLAN.md` in the
repo (pre-registered rounds, locked test reads). The closest arXiv item, 2609.24965 (*Jev for Scientific Decisions*),
evaluates Jev itself and is not about Kev's method.

| piece | what Kev does | file |
|---|---|---|
| backbone | Qwen3.5 0.8B/4B/9B **base** LM, body only (no vocab head, never generates), rank-16 LoRA on all projections | `kev/model.py:195` |
| input | `<state> …` then per question `<q> instructions <opt> o1 </opt> <opt> o2 </opt> … <decide>`; delimiters reuse rarely-used special tokens (no new embedding rows) | `encode()` :73 |
| isolation | questions read the state + themselves, never each other: a block-causal mask (attention-only bases) or one causal row per question = state + branch (hybrid bases). The two forms agree to fp32 noise | `branch_mask_batch` :127, `rows_of` :156 |
| readout | **pointer head**: `z_k = <W_q h(<decide>), W_k h(</opt>_k)> / sqrt(256)`, softmax over the K options. Noul = the 2 options ["no", "yes"]; Choice = K options; Score = ordered levels (mean index returned) | `PointerHead` :173, `kev/api.py:96` |
| loss | cross-entropy on the correct option (soft targets supported); options: RPS for Score (`--ord_w`), permutation-KL for option order (`--perm_kl`), Brier / smoothing / focal. **Released models use plain CE** | `kev/train.py:37` |
| calibration | one temperature per checkpoint, fitted on in-distribution dev rows, applied at load (argmax unchanged); group-disjoint out-of-fold ECE reported | `kev/calibrate.py`, `kev/metrics.py:242` |
| serving | state prefix KV-cached once, each question a branch → tens of ms per request on an H100 | `kev/serve.py` |

**Measured results that matter for us.** Kev-9B: 0.852 accuracy on new sources vs Jev 0.857 (dev). Temperature takes
new-source ECE from 0.106 to 0.042, and confident errors (wrong at p ≥ 0.9) from 8.7% to 4.0%. Round 3 found that label
smoothing, focal loss and a confidence penalty did not beat one fitted temperature. What did help: **soft targets on
genuinely ambiguous items** and training ambiguous or "unknowable" records toward a uniform answer. Fine-tuning from a
released Kev with a few hundred domain labels works, whereas starting from the base model loses the general skill. Known
weaknesses: option-order sensitivity, knowledge set by the base model, and hard-label CE that is over-confident on noisy
labels.

**What is not new.** Functionally, Kev is *a transformer read of the context plus a readout from the final token,
trained with CE and then temperature-scaled*. For a **fixed** set of endpoints, per-endpoint linear heads on the same
hidden state (LS-LLaMA, MedProb, PING; our own July aux heads) would give the same probabilities. Kev adds three things
on top:
1. **Open vocabulary:** the question and options are text, so new diagnoses or criteria need no new head.
2. **A uniform typed API** (Noul / Choice / Score) with isolated questions and one shared state pass, so about 100
   questions per ECG cost one prefix plus 100 short branches.
3. **An engineering recipe** that has been debugged: isolation parity tests, a calibration protocol, locked test reads.

## 2. How easy is it on our stack? — moderate; about 3 engineering days, then hours to about 1 GPU-day per run

What carries over directly: the pointer head (15 lines), the loss (40 lines), the question/option encoding and the
row-form isolation, plus the metrics and temperature code (ECE, Brier, coverage at an error budget, out-of-fold
temperature). About 300 lines ported, with no dependency on `kev` (it needs transformers ≥ 5.17 and Qwen3.5; we are on
MedGemma/Gemma-3 with transformers 5.3).

What is new work:
- **The state is an ECG, not text.** We already build `inputs_embeds` = system prompt + 32 bridge query tokens + text
  (`MedGemma_Decoder._prepare_inputs_for_generation`). A decision row is exactly that with the question branch as the
  "prompt" and `<decide>` last. Use the **row form**: Gemma-3 is attention-only, but row form avoids custom 4D masks
  interacting with sliding-window layers. The state is only about 100 tokens, so recomputing it per row is cheap; add
  prefix-KV reuse at inference only.
- **Delimiters:** reuse Gemma's reserved `<unused0..4>` tokens, as Kev reuses FIM tokens. Kev reports that making them
  trainable caused memory problems, so leave the embeddings frozen and let LoRA adapt them.
- **The question bank** (below). This is the real work, and where the clinical value comes from.
- **Evaluation** against our existing readouts, paired, on the same test ECGs.

## 3. Data (checked Sep 23 on `combined_train_qa_m5000k_h5000k_weighted.REGEN.parquet`)

1,087,901 unique ECGs from 222,684 patients (`new_PatientID`). Label coverage per ECG:

| target | column(s) | coverage | question type |
|---|---|---|---|
| 77 diagnostic patterns | `pattern_label_columns` (Sinusal … Brugada) | 100% | 77 × **Noul** ("Does this ECG show left bundle branch block?") |
| AFib-5y incident | `afib_label_5y` (+ `afib_label_2y`) | 33% (≈ 360k) | **Noul**; and **Score** {none by 5 y, AF in 2–5 y, AF within 2 y} |
| LVEF | `deepecho_Visually_Estimated_EF` | 12.8% (≈ 139k) | **Noul** LVEF ≤ 40 and < 50; **Score** 5 bins (≤30, 30–40, 40–50, 50–60, > 60), RPS loss |
| SHD | `echonext_shd_binary` (+ EchoNext 7-label via v1.6 join) | 17.5% (≈ 190k) | **Noul** any SHD + 7 × Noul per condition |
| ACS | `acs_condition_is_acute`, `acs_condition_severity`, `acs_pci_regions` | 1.9% (≈ 21k) | **Noul** acute occlusion; **Score** severity (7 levels, order to be verified); **Choice** culprit {LAD, LCx, RCA, other, none} |
| rhythm / class | pattern columns, classification GT | 100% | **Choice** dominant rhythm; **Choice** normal / borderline / abnormal |

A missing label means the question is simply not asked for that ECG, which is cleaner than loss masking. Keep the
split patient-disjoint: train on the train parquet minus a 5% patient-grouped calibration slice (with IDs normalised,
hazard R9). The test set is the existing `combined_test_qa_m25k_h25k.REGEN.parquet`; check that its ECGs are not in
the training data (hazard R12).

## 4. Model

```
state   = [system prompt] + 32 ECG query tokens (champion bridge 72g2pvq9)          # ~100 tokens, shared
branch  = <q> instruction (paraphrased) <opt> option text </opt> … <decide>          # ~20-60 tokens each
row_k   = state + branch_k          → MedGemma-4B (champion LoRA + new "decision" LoRA r=16) → h
p_k     = softmax_k( <W_q h(<decide>), W_k h(</opt>_k)> / sqrt(256) / T_endpoint )
```
- **One checkpoint, two modes.** Use a separate PEFT adapter ("decision") on top of the champion's generation LoRA and
  switch adapters at inference, so generation is untouched and judge scores cannot regress. Merging is a later option
  (Phase 3).
- **Temperature** fitted per endpoint family on the patient-disjoint calibration slice. It is per family rather than
  global because prevalence differs sharply: ACS 1.9% vs patterns.

## 5. Training recipe

- Per step: sample ECGs, then for each ECG up to 12 of its available questions. Sample so that positive-rare labels are
  reached (at least one positive pattern when present, and all endpoint questions it has), and shuffle option order and
  instruction paraphrase every time (Kev's `_instr` paraphrasing; `--perm_kl 0.1` on Choice as an ablation).
- Loss: CE on Noul and Choice, CE + 0.5 × RPS on Score. No class weighting, because it distorts calibration; handle
  rarity by question sampling, then correct with temperature on the calibration slice.
- **Soft targets where the GT is known to be noisy.** This mirrors Kev's only calibration win. From
  `gt_label_error_diagnosis`: sinus-tach vs atrial-tach (68% mislabel) and templated phantom V7–V9 findings. Train those
  toward label/teacher mixtures, or drop them, rather than hard 0/1.
- LR 5e-5 LoRA, 1e-3 head; bf16; 1 pass over ECGs × about 8 questions ≈ 8.7M rows × about 150 tokens ≈ 1.3B tokens.
  There is no 262k-vocab softmax, so estimate **about 8–12 h on GPUs 0–2**.

## 6. Phases and gates (pre-register before any test read)

| phase | what | cost | gate to continue |
|---|---|---|---|
| **P0** | Frozen champion; train **only the pointer head** (+ delimiters via row form) on the full question bank | ~0.5 d eng on top of P1 code, a few GPU-hours | Does `h(<decide>)` carry the information? Patterns macro AUROC vs generation (0.50–0.72) and vs the probe (0.90); endpoints vs current readouts |
| **P1** | + decision LoRA r=16 (bridge frozen) | ~1 GPU-day | Per endpoint: AUROC ≥ best existing readout (paired ΔAUROC CI) **and** ECE ≤ 0.05 after T. Patterns macro AUROC ≥ 0.90 |
| **P2** | + bridge unfrozen (LR 1e-5) — attacks the measured codes→bridge loss (0.85/0.78 → 0.79/0.73) | ~1 GPU-day | Endpoint AUROC moves toward the code ceiling; compare head-to-head with aux-heads run `9a3b3liy` |
| **P3** | Joint with LM loss (single model); or merge adapters | ~2 GPU-days | s3000 judge (json @ 256 + example-weighted) not below `72g2pvq9` |
| **P4** | System One–compatible endpoint (`/v1/systemone`, state = ECG path/array) reusing Kev's API schema; prefix-KV cache | ~1 d eng | latency < 100 ms for ~100 questions/ECG on one H200 |

Baselines, all on the same test ECGs with paired bootstrap:
- text readout
- calibrated margin readout (incl. the Sep 23 AFib fix: AUROC 0.79, 95% CI 0.77–0.80)
- aux heads (`9a3b3liy`)
- frozen-code probe (LVEF ≤ 40 0.85, AFib 0.78)
- supervised single-task baselines where they exist

Report AUROC, AUPRC, Brier, ECE (with noise floor), sensitivity/specificity at a Youden threshold locked on the
calibration slice, and the Kev metrics (confident-error rate, coverage at a 5% error budget).

## 7. What to expect (honest)

- **Diagnoses: the big win.** Generation and P(Yes) readouts sit at 0.50–0.72 macro, while probes on the same model
  reach 0.90 and supervised models 0.95+. The gap is a readout problem, which is exactly what this fixes, and it gives
  calibrated probabilities for all 77 labels in one pass.
- **Endpoints: modest, because they are information-capped.** Expect LVEF ≤ 40 ≈ 0.84–0.86, AFib-5y ≈ 0.79–0.80,
  SHD ≈ 0.70–0.73, ACS ≈ 0.85 (bridge-frozen). The ceiling sits in the tokenizer and bridge (R4, Tier-1 finding). Only
  P2, unfreezing the bridge, can move it, and only up to the code ceiling (0.85 / 0.78). None of this reaches 0.90.
- **Where it adds value beyond heads:** calibrated, typed, open-vocabulary answers (new criteria without retraining),
  graded answers (LVEF bins, AFib horizon, ACS severity) and a product API.

## 8. Risks

1. **The instruction wording changes the probabilities** (Kev's Noul-vs-Choice inconsistency, 0.72 vs 0.47; probe
   drift of about 0.10 AUROC in 2609.01361). Mitigate with paraphrase training, and evaluate on held-out paraphrases.
2. **Option-order sensitivity:** randomise the order and try `perm_kl`; report order-permutation flips (Kev's `/permute`).
3. **Prevalence and site shift break a single temperature:** fit per endpoint family and per source (MHI vs MIMIC),
   and check out-of-fold.
4. **Label noise:** rule-based dictionary labels. Use soft targets and never report on the noisy labels alone.
5. **Leakage:** keep patient-disjoint calibration and test sets; hash-check the test ECGs.
6. **Scope creep:** P0/P1 answer the question. Do not build P4 before a P1 gate passes.

## 9. Files to add

- `data/decision_dataset.py`: question bank, record builder, paraphrase/option shuffling, question sampling
- `models/decision_head.py`: `PointerHead`, row builder on top of `_prepare_inputs_for_generation`, decision adapter wiring
- `scripts/train_decision.py` (or a `DecisionRunner` in `RunnerRegistry`) and `config/decision/kev_ecg_p0.yaml`, `…_p1.yaml`
- `scripts/eval_decision.py`: AUROC/AUPRC with 95% CI, ECE, Brier, paired ΔAUROC vs the readouts, temperature fit
- `tests/test_decision.py`: isolation parity (questions asked together vs separately give identical p), missing-label
  handling, option-permutation invariance of the encoding, temperature leaves argmax unchanged
