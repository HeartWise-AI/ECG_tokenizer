# R1 — disentangling the time-axis result

**Started Aug 26 2026.** Highest-priority experiment from
`analysis/research_2026_08/SYNTHESIS.md` §1 and §4 (Tier 1).

## The problem

Our best model (`winner_cb8_fullETG_timeaxis`, Stage-3 `72g2pvq9`) is recorded as
"time axis is worth +0.025". It is not. The time-axis bridge changed **two** things
relative to the `concat_linear` baseline it was compared against:

| | baseline (`concatmix`) | champion (`timeaxis`) |
|---|---|---|
| kv **positions** | 128 channels | 82 time slices |
| kv **content** | learned embeddings of the code ids, fused across 8 codebooks | the exact post-quant tensor `z`, rebuilt through the frozen quantizer |

So the measured delta is *time-axis-with-continuous-kv* vs *channel-axis-with-discrete-kv*.
The isolated axis effect has never been measured, and neither has the isolated
discrete→continuous effect.

A second, smaller confound falls out of the same reading: `_embed_and_fuse` returns from
the time branch **before** the `mix_strategy` code runs, so `bridge_mix_strategy:
concat_linear` is **inert** in the champion. Confirmed directly against the checkpoint —
`72g2pvq9` records `bridge_mix_strategy: concat_linear` in its config but its state dict
contains **no `mix_proj.*` keys at all**. The fusion fix and the axis change never composed.

## The design

`kv_source` (new) makes content independent of axis. `token_axis` says what a kv position
*is*; `kv_source` says what fills it. The 2×2:

| | discrete content | continuous content (`z`) |
|---|---|---|
| **channel axis** | `winner_cb8_fullETG_concatmix` — the accepted baseline (`mix_proj`) | **R1 arm B** — `r1b_chanaxis_continuous` (`chan_proj`) |
| **time axis** | **R1 arm A** — `r1a_timeaxis_discrete` (`time_embed_tables` + `time_proj`) | `winner_cb8_fullETG_timeaxis` — the champion (`time_proj`) |

Reading the square: each effect can be read off twice (once down each column, once across
each row), and the two readings cross-check each other. If they disagree, the two changes
interact and neither can be reported on its own.

**Arm A mechanism.** Transposing to a time axis only works if the per-channel vector has one
entry per time slice, so arm A embeds each code id into `codebook_dim` (82) rather than
`d_mid` (768) and sums over the 8 levels — RVQ is additive, so summing mirrors how `z` is
built. Then it takes the same transpose and the same identity-init `Linear(128→768)` the
champion uses. Same geometry, learned content instead of the quantizer's own vectors.

**Arm B mechanism.** `z` is already channel-major, so arm B is a plain per-channel
`Linear(82→768)`, identity-initialised on the first 82 rows so that at step 0 the kv *is* `z`
(+PE) — matching the convention the time branch already uses.

`mix_strategy` is inert in **both** new arms as well: arm A returns from the time branch
before fusion, and arm B has nothing to fuse (z is already one vector per channel). The
setting is kept in the YAMLs only so the Stage-3 structural guard matches.

## Backwards compatibility

`kv_source` defaults to `None`, which resolves to the historical pairing
(`time`→`continuous`, `channel`→`discrete`). Every existing checkpoint and config therefore
behaves exactly as before — verified by the pre-existing `test_qformer_token_axis.py` (6) and
`test_qformer_mix_strategy.py` (8) still passing unchanged, and by rebuilding both existing
configs and confirming their module sets are identical to what the champion checkpoint holds.

## Status

| arm | config | GPU | wandb | state |
|---|---|---|---|---|
| A — time + discrete | `config/ecg_text_stage1/r1a_timeaxis_discrete.yaml` | 2 | `ecg_text_stage1_x1split_cb8_fulletg_r1a_time_discrete` / `u12zld0r` | launched Aug 26 |
| B — channel + continuous | `config/ecg_text_stage1/r1b_chanaxis_continuous.yaml` | queued behind q64 (GPUs 0,1) | — | not started |

## How to read the result

Compare at **matched epochs**, on ETG next-token accuracy and the judge — **not** SigLIP
retrieval. Retrieval was the wrong predictor twice (it favoured the losing model both times);
generation metrics predicted the judge correctly at all 19 checkpoints we have.

The claim we can publish depends on which cell wins:

- **Arm A ≈ champion** → the gain is the *axis*, and the clean axis ablation is a real
  contribution (no such experiment exists in the EEG/ECG/PPG/IMU literature).
- **Arm A ≪ champion, arm B ≈ champion** → the gain is *continuous kv*, i.e. the discrete
  bottleneck, not the axis. That is a different (and arguably more interesting) paper, and it
  would also make the "tokenizer is the ceiling" claim concrete.
- **Neither alone reproduces it** → the two interact; report the pair, never the axis alone.

Until one of these lands, the Step-3.2 result must not be written up as an axis finding.
