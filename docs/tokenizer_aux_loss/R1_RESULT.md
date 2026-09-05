# R1 — axis vs content: the result

**Completed Aug 30 2026.** All four cells of the 2×2, ten epochs each, matched effective batch
(240) and matched curriculum. Design and rationale: `R1_AXIS_DISENTANGLEMENT.md`.

## The question

The Step-3.2 champion was recorded as "the time axis is worth +0.025". It changed **two** things
at once relative to the baseline: kv positions became 82 time slices instead of 128 channels
(**axis**), and kv content became the exact post-quant tensor `z` instead of learned embeddings
of the code ids (**content**). The measured gain belonged to the pair. R1 added a `kv_source`
knob to make content independent of axis and ran the two missing cells.

## Result

ETG next-token accuracy, paired on the same 181 validation ECGs at every epoch.

| cell | e1 | e5 | e10 | best |
|---|---|---|---|---|
| channel + discrete (baseline) | 0.8355 | 0.8716 | 0.8856 | 0.8856 |
| time + continuous (**champion**) | 0.8484 | 0.8812 | 0.9007 | 0.9018 |
| time + discrete (**arm A**) | 0.8413 | 0.8926 | 0.9017 | **0.9021** |
| channel + continuous (**arm B**) | 0.8545 | 0.8777 | 0.8878 | 0.8878 |

Each main effect is measurable twice — once at each level of the other factor.

| effect | measured at | mean | 95% CI | p |
|---|---|---|---|---|
| **axis** | discrete content (A − baseline) | **+0.0133** | (+0.0060, +0.0206) | **0.0025** |
| **axis** | continuous content (champion − B) | **+0.0084** | (+0.0038, +0.0130) | **0.0024** |
| content | channel axis (B − baseline) | +0.0064 | (+0.0025, +0.0102) | 0.0046 |
| content | time axis (champion − A) | +0.0015 | (−0.0048, +0.0077) | 0.61 |

**The axis replicates under both measurements; content does not.** Content is significant only
at the channel axis and null at the time axis — consistent with continuous `z` compensating for a
weak axis rather than contributing anything of its own.

**Additivity check.** champion − baseline measures **+0.0148 (95% CI +0.0119, +0.0177)**, and
axis + content sums to **+0.0148**. The decomposition is exactly additive with no interaction,
which is the strongest available evidence that the 2×2 measured what it was designed to.

## Corrections to the record

1. **The champion's headline was wrong.** It was recorded as "+0.025 from the time axis". The
   true pair effect on this metric is **+0.0148**, of which the axis is ~+0.011 and continuous
   `z` ~+0.004. The axis alone was never worth +0.025.
2. **`bridge_mix_strategy` is inert on the time axis.** `72g2pvq9` records `concat_linear` but
   its state dict holds **no `mix_proj.*` keys**. The fusion fix and the axis change never
   composed.
3. **Two of my own mid-experiment readings were wrong**, both from truncating the epoch range.
   At four matched epochs the axis measured +0.000 to +0.004 and I called it "essentially zero",
   concluding a tokenizer rebuild would buy ~0.005. Arm A converges *slower but higher* — it was
   behind through epoch 3 and ahead from epoch 5 — so any early truncation understates the axis.
   Read the full series or nothing.

## Consequences

- **Discrete codes are sufficient.** Arm A matched the champion (−0.0015, p = 0.61) using no
  continuous `z` at all. Corroborated independently by the depth sweep
  (`analysis/x1split_judge/DIAGNOSTICS_R0a_R0c.md`): reconstructing from codes retains ~98% of
  the probe information at depth 1 and ~100% at depth 8.
- **A time-major tokenizer is now justified** — on the axis result, *not* on the depth argument.
  Codebook-0 dominance is a universal RVQ property (BioCodec, MMM, SpeechTokenizer,
  Language-Codec, AudioGen — all time-major), so R0c is not evidence for a rebuild. The case is
  the axis effect plus ST-MEM (ICLR 2024), whose lead×time grid with lead-identity embeddings
  beats both pure axes.
- **The bridge already accepts a time-major tokenizer by config** (`codebook_dim`, `num_steps`).
  ⚠️ But `token_axis`'s values **invert** meaning under one — rename before anyone runs it.
- **Scale every delta against the 0.484 language-prior floor**, not the 0.66 headline: R0a
  showed 62% of the judged score survives with the ECG zeroed, so these effects compete for the
  0.201 signal-attributable span.

## Provenance

| cell | wandb | GPUs | notes |
|---|---|---|---|
| baseline | `ryyizvke` (concatmix) | 2 | pre-existing |
| champion | `6aeuhpxo` | 2 | pre-existing |
| arm A | `9qqgva6k` | 1 + grad_accum 2 | relaunched; first launch void (batch/curriculum mismatch) |
| arm B | `d7axxnll` | 2 | purpose-written 2-GPU config |

Arm A's first launch is archived under `UNMATCHED_batch120_u12zld0r_…` and must not be used: it
ran at effective batch 120 with schedules firing at half the sample counts, which moved its
epoch-1 score by 0.0067 — about the size of the effect being measured.
