# Kev decision mode: a 7-day sprint to test it properly and maximise AUROC (from Sep 24 2026)

**Starting point: P0** (Sep 23, commit `1fc88c8`). Frozen `72g2pvq9` + a pointer head trained offline. Test AUROC:
LVEF ≤ 40 0.87 (95% CI 0.85–0.89) · LVEF < 50 0.83 · SHD 0.72 (95% CI 0.71–0.74) · AFib-5y 0.78 (95% CI 0.77–0.80) ·
ACS 0.85 (95% CI 0.82–0.88) · patterns macro 0.87 (58 labels), against 0.91 for per-label linear probes on the same
features. ECE is 0.02–0.05, except ACS (0.11, prevalence shift) and patterns (0.11, positive-enriched sampling).

**Resources:** GPUs 0–2 (one H200 each); P0 extraction runs at about 110 rows/s per GPU.

## Ground rules (from Kev's own discipline, and our hazards R1–R15)
1. **Select on a dev split; read the test set once.** P0 already read the test set; from now on, model selection uses a
   **patient-disjoint dev split** carved from the train pool (fixed wording, canonical option order), and the test set
   is read **once per final candidate** on Day 7. Every hyper-parameter choice below is made on dev.
2. **Report AUROC with 95% CI and paired ΔAUROC against P0** on the same ECGs. At these n, differences under about 0.02
   are not resolvable unpaired.
3. **Every run reports per source (MHI / MIMIC)** and the Kev robustness metrics:
   - paraphrase spread (4 wordings);
   - option-order flip rate;
   - confident-error rate (wrong at p ≥ 0.9);
   - coverage at a 5% error budget.
4. **One variable per comparison.** Anything stacked is labelled as stacked.
5. **Before any multi-GPU launch:** a 2-GPU, 50-step smoke test. Rule R15 was re-learned on Sep 23, when the aux-heads
   run desynchronised on step 5.

## What limits AUROC today, and the lever for each
| limit | evidence | lever | day |
|---|---|---|---|
| shared head is too small / too generic | patterns 0.87 pointer vs 0.91 per-label probe on the *same* features | head capacity, per-question bias, family weighting, pointer+probe ensemble | 1 |
| wrong layer | only the final layer was read; mid-layer probes often beat the last layer | layer sweep + pooled ECG-token features | 1–2 |
| too few labelled rows | 6 pattern questions per ECG; endpoints subsampled (LVEF 17k of 139k available, SHD 20k/190k, AFib 22k/360k, ACS 8.6k/21k) | all 77 patterns on more ECGs; **every** endpoint-labelled train ECG | 2 |
| backbone never saw the decision task | frozen model | P1: decision LoRA (r=16) | 3–4 |
| bridge discards endpoint information | codes → pooled bridge −0.05 to −0.06 AUROC (Tier-1, Sep 18) | P2: unfreeze the bridge (lr 1e-5) + LoRA | 5 |
| single-view variance | one wording, one order, one seed | test-time ensemble (paraphrases × orders × seeds/checkpoints) | 6 |
| calibration under shift | ACS 6% → 35% acute; enriched pattern sampling | prior correction + per-family, per-source temperature | 6 |

Not a lever: **age**. It is recorded for 53% of test ECGs and almost never on the endpoint rows (108 of 3,121 AFib
ECGs). **Sex** (100% coverage) goes in only as a Day-3 ablation in the state text.

## Day by day

**Day 0 (today, ~0.5 d, 1 GPU):** evaluation harness.
- Build `dev`: 10% of train-pool patients, disjoint from train, calibration and test. Use fixed wording, all endpoint
  questions, and all 77 patterns on 2,000 ECGs. About 60k rows ≈ 10 min of extraction.
- Build `dev_robust`: the dev endpoint rows under 4 paraphrases × 2 option orders.
- Extend `kev_p0_head.py` into `scripts/kev_eval.py`: dev/test switch, paired ΔAUROC vs P0, per-source breakdown,
  Kev robustness metrics, one results JSON per run.
- **Gate 0:** P0 re-scored on dev lands within CI of its test numbers (a sanity check on the dev split).

**Day 1 (~1 d, GPU for minutes; offline on existing features + 1 extraction):**
- Head sweep on the frozen features: pointer dim {256, 1024}; MLP pointer (2 layers); a learned per-question bias
  (qid embedding, keeping the head open-vocabulary via a text-hash fallback); family-balanced loss weights;
  {4, 12} epochs; lr {3e-4, 1e-3}. About 16 configs × minutes each.
- Pointer + per-label probe ensemble (average of logits) as a ceiling check.
- Re-extract dev + a 10k-ECG train subset at layers {12, 18, 24, 30, final}, plus the mean of the 32 ECG-token hidden
  states at each of those layers. About 2 h on 1 GPU.
- **Gate A (end of Day 1):** best frozen configuration on dev. Target: patterns macro ≥ 0.91; endpoints ≥ P0 (paired).

**Day 2 (~1 d, 3 GPUs in parallel, extraction only):**
- Extract **every endpoint-labelled train ECG** at the best layer: about 139k LVEF + 190k SHD + 360k AFib + 21k ACS
  ECGs, deduplicated, about 1.2M rows. That's about 3.5 h per GPU across 3 GPUs (the extractor is chunked, so run
  three shards).
- Extract all 77 patterns on 20k train ECGs (1.5M rows, same budget).
- Retrain the best Day-1 head on the enlarged set.
- **Gate B:** dev AUROC vs Gate A (paired). This isolates the value of labelled data from model changes.

**Days 3–4 (P1, ~1.5 d, 3 GPUs):** decision LoRA.
- New code: `scripts/train_decision.py`. Row form with gradients through MedGemma; the champion generation LoRA stays
  frozen; a new "decision" adapter at r=16 is trained with the pointer head, warm-started from Gate B. DDP must issue
  the same collectives on every rank (no conditional all-reduce, which is the Sep-23 lesson). Run the 2-GPU smoke
  test first.
- Data: Day-2 rows, 1 epoch, questions sampled per ECG, paraphrase + option shuffle, CE + 0.5 × RPS. Estimated
  about 35 rows/s per GPU in training, so about 12 h on 3 GPUs.
- Ablation in the same run budget: state text + "Sex: M/F" (one variable).
- **Gate C:** P1 vs Gate B on dev, per endpoint (paired), plus robustness metrics (paraphrase spread must not grow).

**Day 5 (P2, ~1 d, 3 GPUs):** P1 + unfrozen bridge (lr 1e-5; tokenizer stays frozen).
- This is the only lever aimed at the measured 0.05 loss between the codes and the bridge output.
- Watch: the generation adapter must still load cleanly. The bridge is shared, so P2 **does** change generation;
  treat P2 as decision-only unless a judge check (s3000, json at 256 tokens) passes.
- **Gate D:** endpoints move toward the code ceiling (LVEF 0.85 / AFib 0.78 on the code probe), paired vs P1 on dev.

**Day 6 (~0.5 d):** squeeze and calibrate, on dev only.
- Test-time ensemble: 4 paraphrases × 2 option orders; P1 + P2 checkpoint average; fuse LVEF Noul + bins
  (P(EF ≤ 40) from both).
- Calibration: per family × per source temperature, and a prior correction for ACS and patterns (Saerens–Latinne
  EM or a known prevalence).
- Pick at most 2 final candidates by pre-registered rule: highest mean dev AUROC over the 5 endpoints + patterns
  macro, with ECE ≤ 0.05 per endpoint.

**Day 7 (~0.5 d):** single test read and write-up.
- Test once for each candidate. Paired ΔAUROC vs P0 and vs the best existing readouts (numeric EF, AFib label-set,
  ACS margin).
- Per-source and per-sex subgroups; reliability curves; confident-error rate; coverage at a 5% error budget.
- Notion + repo write-up. Deployment decision: does the decision adapter ship alongside generation?

## Realistic targets (test AUROC)
| target | P0 | end of Day 2 (frozen) | end of Day 6 | what caps it |
|---|---|---|---|---|
| patterns macro (58 labels) | 0.87 | 0.90–0.91 | 0.92–0.94 | label noise; supervised CNNs reach 0.95+ |
| LVEF ≤ 40 | 0.87 | 0.87–0.88 | 0.88–0.90 | tokenizer information (R4) |
| AFib-5y | 0.78 | 0.78–0.79 | 0.79–0.81 | same; no age |
| SHD | 0.72 | 0.73 | 0.74–0.77 | same |
| ACS acute | 0.85 | 0.85–0.86 | 0.86–0.88 | n = 1,021 → CI ±0.03 |

The endpoints move by about 0.01–0.03 each. That is real but small, and near the resolution of the test set, so the
paired comparisons carry the conclusions. Patterns are where the big gain is.

## Risks
- **Dev-set overfitting over about 30 configs:** report the Gate A/B/C/D winners' dev scores next to their eventual
  test scores.
- **P2 changes generation:** decision-only unless the judge passes.
- **Multi-GPU bugs** (Sep 23): smoke on 2 GPUs.
- **Extraction storage:** about 30–40 GB of fp16 features at full scale; write to `/volume`, delete after P1.
- **Prevalence-shift calibration:** report AUROC (threshold-free) as primary, ECE secondary with its prior noted.
