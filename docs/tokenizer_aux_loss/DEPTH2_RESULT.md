# Depth-2 bridge — training on 2 of 8 codebooks beats training on 8

> ## ⛔ VERDICT (Sep 7, Stage-3 + judge): REJECTED — the Stage-1 result did NOT transfer
>
> Full chain run per GOAL.md: Stage-3 retrain (`u9ihbna3`, 39.5 h, clean) → s3000 generation →
> GT hash-check vs champion-era CSV (**match: 2e1659ac549c**, hazard R1b satisfied) → 8-shard
> judge. Against the champion (72g2pvq9) on identical rows:
>
> | | macro | example-weighted | json_interpretation |
> |---|---|---|---|
> | champion (8 cb) | 0.6857 | 0.6598 | 0.560 |
> | **depth-2 Stage-3** | 0.6795 | 0.6511 | **0.533** |
> | delta | −0.0062 | −0.0087 | **−0.027** |
>
> **Pre-registered rule: `json_interpretation` = 0.533 ≤ 0.560 ⇒ mechanism REJECTED**, and the
> overall is down on BOTH weightings — paired per-example delta −0.0087 (95% CI −0.0172,
> −0.0001), which excludes zero. json_interp paired delta −0.0266 (95% CI −0.0545, +0.0014).
>
> **Two conclusions:**
> 1. **The "consumption" mechanism is dead in its strong form.** Deep codebooks are not harmful
>    noise once the LLM is trained WITH them. R0c's −0.033 at inference-time masking most likely
>    reflected distribution shift (a bridge trained on 8 handed 2), not intrinsic harm — the
>    caveat R0c itself carried ("a lower bound / different question") turned out to be the story.
> 2. **Stage-1 ETG next-token accuracy is no longer a reliable judge predictor.** Depth-2 won
>    Stage-1 at 10/10 epochs (+0.0073, p = 0.0043) and lost the judge (−0.0087, CI excludes 0).
>    This is the FIRST counterexample to the 19-checkpoint concordance the decision rule in
>    NEXT_STEPS §2 leans on. Every Stage-1-only comparison — including R1's — now carries this
>    caveat until re-validated at Stage-3.
>
> **Bake-off impact:** the Mimi-style split-RVQ arm loses its primary internal motivation (route
> fewer levels to the LLM). It retains only literature support. The time-major and FSQ arms are
> unaffected. Do NOT deploy `num_codebooks_kept: 2`.
>
> Everything below this box is the (valid) Stage-1 record, kept for provenance.


**Completed Sep 3 2026.** wandb `e2dotb7t`. Config
`config/ecg_text_stage1/depth2_timeaxis_bridge_1gpu.yaml` — the champion recipe with one line
changed, `num_codebooks_kept: 8 → 2`.

## The question

R0c (`analysis/x1split_judge/DIAGNOSTICS_R0a_R0c.md`) found that codebook 0 delivers 89% of the
signal-attributable judge score and the other seven add +0.028 — but that `json_interpretation`,
the one category still behind production e4d, gets **worse** with depth: **−0.033 (95% CI −0.063,
−0.005)**.

That sweep masked depth **at inference** under a bridge **trained** on all 8. Two independent
literature reviews flagged that trained-shallow can differ: MMM (Interspeech 2024) finds 8 RVQ
streams *worse* than 1 for downstream ASR at 8× the bitrate, and Mimi/Moshi and AnyGPT
deliberately route only the semantic level to the LM. This run trains at depth 2.

## Result

ETG next-token accuracy, paired on the same 181 validation ECGs at every epoch.

| | e1 | e2 | e3 | e4 | e5 | e6 | e7 | e8 | e9 | e10 | peak |
|---|---|---|---|---|---|---|---|---|---|---|---|
| champion (8 cb) | 0.8484 | 0.8749 | 0.8835 | 0.8888 | 0.8812 | 0.8937 | 0.8923 | 0.8951 | 0.9018 | 0.9007 | 0.9018 @e9 |
| arm A (8 cb, discrete) | 0.8413 | 0.8545 | 0.8772 | 0.8883 | 0.8926 | 0.8960 | 0.8939 | 0.9021 | 0.8983 | 0.9017 | 0.9021 @e8 |
| **depth-2 (2 cb)** | 0.8676 | 0.8792 | 0.8899 | 0.8934 | 0.8984 | 0.8983 | 0.9006 | 0.8995 | 0.9024 | **0.9041** | **0.9041 @e10** |

| delta vs champion | e1 | e2 | e3 | e4 | e5 | e6 | e7 | e8 | e9 | e10 |
|---|---|---|---|---|---|---|---|---|---|---|
| | +0.0192 | +0.0043 | +0.0064 | +0.0046 | +0.0172 | +0.0046 | +0.0084 | +0.0044 | +0.0006 | +0.0034 |

**Across all 10 epochs: +0.0073, 95% CI (+0.0029, +0.0117), p = 0.0043. Positive at 10 of 10.**

It crosses 0.9000 at **epoch 7**; the champion needs epoch 9 and arm A epoch 8. It also finishes
on its highest value rather than turning over, so 10 epochs may not be its ceiling.

**Weight the evidence correctly.** The peak gap (0.9041 vs 0.9018) is ~0.002 — inside the
epoch-to-epoch SD of ~0.0065 and *not* on its own a win. The load-bearing evidence is the 10-of-10
consistency and the significant across-epoch mean. Best-of-N across epochs flatters whichever run
got lucky; that is why it is quoted second here, not first.

## Why this matters

Three independent lines now converge on the same mechanism:

1. **R0c** — depth adds +0.028 downstream but *hurts* structured output (−0.033).
2. **The MIL axis probe at depth** (`analysis/tokenizer_axis_probe/`) — reconstructing from **one**
   codebook retains **98%** of the probe information; from eight, **100%**. Nothing is hiding in
   the deep levels.
3. **This run** — training on two beats training on eight.

The deep codes are not information-poor; the bridge and LLM simply do **worse when handed them**.
The harm is in **consumption**, not in content. That is exactly the failure Mimi's split-RVQ and
AnyGPT's semantic-codebook-only routing are designed around.

Note what this does *not* say: R0c's depth result is a **general RVQ property**, not a symptom of
our channel-major layout (see `TOKENIZER_TIME_AXIS.md` §2, corrected). Codebook-0 dominance is
documented in BioCodec, MMM, SpeechTokenizer, Language-Codec and AudioGen — all time-major.

## What is NOT yet established

**This is a Stage-1 metric only.** The whole argument for depth-2 rests on `json_interpretation`,
and ETG next-token accuracy cannot measure it. The claim needs:

1. Stage-3 retrain from `stage1_last_epoch_010.pt` (or `best`), and
2. a judge run on the s3000 subset vs the champion's 0.6598,

with **per-category** results, since the predicted effect is concentrated in
`json_interpretation` (champion 0.560 vs production e4d 0.608). A flat overall score with
`json_interpretation` up would still be the win; a higher overall with `json_interpretation` flat
would not be the claimed mechanism.

Scale every delta against the language-prior floor, not the headline — and quote the two weightings as MATCHED pairs (corrected Sep 5): macro floor 0.484 / headline 0.686 / prior 71% / span **0.202**; example-weighted floor 0.410 / headline 0.660 / prior 62% / span **0.250**. Mixing them (e.g. the 0.484 macro floor with the 62% example-weighted share) is the confusion behind hazard R1c.

## Cost note

Depth-2 is also **cheaper**: a smaller bridge (2 embedding tables instead of 8), fewer kv
features to fuse, and it reaches 0.9000 two epochs sooner. If Stage-3 confirms, this is a
strictly-dominant config change with no tokenizer retrain.

## Provenance

Run on 1 GPU with `gradient_accumulation_steps: 2` and every step-based schedule doubled, so the
optimizer trajectory and curriculum match the 2-GPU champion. See the config header for why both
corrections are required — the first R1 arm-A launch was voided for exactly this mismatch.

⚠️ A bug had to be fixed before this could run at all: `kv_source: continuous` could not rebuild
`z` when `num_codebooks_kept < num_quantizers`, because the ids tensor arrived already truncated
and tripped the library's `quantize dropout must be greater than 0` assert. Fixed in
`models/bridge/bridge.py::_rebuild_z` (pad short ids with −1, flip the guard when any −1 is
present); regression tests in `tests/models/test_qformer_kv_source.py`. **Every depth-restricted
continuous-kv experiment was silently blocked before this fix.**
