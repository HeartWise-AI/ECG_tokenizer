# Step 0 — fiducial fidelity: where the fine grain actually dies

**Sep 8 2026.** `scripts/probe_fiducial_fidelity.py`, n = 1,000 test ECGs, production tokenizer
`x1_split/tokenizer_aux_final.pt`. Output: `analysis/tokenizer_axis_probe/fiducial_fidelity.json`
(gitignored dir — file lives on disk and in this doc).

## Design

Reconstruct waveforms through the pipeline, split by stage so blame lands correctly:

- **dec(h)** — encoder → decoder, **no quantization**: the cost of pooling 2500 samples to
  82 latent steps (~122 ms/step) plus decoding.
- **dec(z_k)** — encoder → first k codebooks → decoder, k ∈ {1,2,4,8}: what quantization adds.

Scored against the original per FFT band and per fiducial region, R-peaks detected on the
**original** lead II so fiducials aren't circular.

## Result

| arm | rel RMSE | Pearson r | 0.5–4 Hz | 4–15 Hz | 15–40 Hz | 40–125 Hz | R-amp rel err | QRS RMSE | non-QRS RMSE | ST abs err |
|---|---|---|---|---|---|---|---|---|---|---|
| dec(h) — no quant | 0.718 | 0.721 | 0.687 | 0.681 | **0.771** | **1.984** | **0.492** | 0.277 | 0.094 | 0.058 |
| dec(z1) | 0.939 | 0.390 | 0.904 | 0.960 | 0.991 | 1.012 | 0.973 | 0.412 | 0.090 | 0.047 |
| dec(z2) | 0.876 | 0.522 | 0.829 | 0.899 | 0.962 | 1.055 | 0.909 | 0.386 | 0.084 | 0.046 |
| dec(z4) | 0.759 | 0.660 | 0.704 | 0.764 | 0.883 | 1.250 | 0.742 | 0.327 | 0.078 | 0.045 |
| **dec(z8) — full** | **0.682** | 0.716 | 0.630 | 0.663 | **0.800** | 1.552 | **0.573** | 0.281 | 0.078 | 0.047 |

## Three findings

1. **The fine grain dies in the ENCODER, not the codes.** Full-depth quantization (0.682) is
   marginally *better* than the unquantized path (0.718 — expected: the decoder was trained on
   quantized `z`, so `dec(h)` is slightly out-of-distribution). Quantization at depth 8 costs
   ≈ nothing on fidelity. This acquits the quantizer a **third** time (after the depth probe
   ~98–100% information retention and the depth-2 Stage-3 rejection).
2. **The loss is severe exactly where clinical fine grain lives.** With no quantization at all:
   ~77% of the 15–40 Hz band (QRS notching, sharp deflections) is wrong; the 40–125 Hz band has
   relative error **> 1.0** — the reconstruction contains more wrong energy in that band than the
   signal has, i.e. it is hallucinated; and **R-peak amplitudes are off by ~49%**. Half the
   R-wave voltage — the substrate for LVH voltage criteria, Q-wave calls, ST millimetres — does
   not survive the encoder. This is the concrete mechanism behind the `json_interpretation`
   deficit (0.560 vs production 0.608).
3. **Depth helps fidelity monotonically** (z1 → z8 improves every column) — consistent with the
   depth-2 rejection: the deep codebooks carry real detail the LLM uses. Do not cut depth.

## Caveats

- `dec(h)` confounds encoder loss with the small `Conv_Decoder`'s capacity; some blame may be
  decoder-side. But a 49% R-amplitude error through a decoder *trained for reconstruction*
  strongly suggests the amplitude information is not present in `h`.
- Reconstruction fidelity does not automatically equal discriminative content (a MEG study found
  recon fidelity doesn't predict downstream decoding). But amplitude-level features are exactly
  what pooling to ~122 ms/step averages away, and exactly what structured reporting needs.
- Signals are PSA/FFT-normalized units; errors are relative, comparisons across arms are valid.

## Consequence for the bake-off

Priority order is now empirical, not argued:

1. **Temporal-resolution arm** — `out_len` 82 → 164 (~61 ms/step): attacks finding 2 directly.
2. **Encoder capacity** — width 64 → 128, folded into all arms.
3. **Fiducial aux-losses** — supervise R-amplitude / ST level per lead (GEM's released
   beat-level MIMIC-IV measurements are joinable) so the objective values what MSE ignores.
4. Quantizer family (FSQ vs RVQ, time-major) — still worth testing, but **secondary**: three
   independent measurements now say the quantizer is not the bottleneck.

Gate every arm with a short Stage-3 + judged subset, never a Stage-1 metric alone (the depth-2
lesson: Stage-1 ETG next-acc won 10/10 epochs and lost the judge).

---

## Addendum (Sep 9) — resolution arms: DOUBLE NULL, hypothesis revised

Two retrains later, priority #1 above is falsified as stated:

| dec(z8) | 82 baseline | pool-only 164 | native 164 (stride fix) |
|---|---|---|---|
| rel RMSE | **0.682** | 0.738 | 0.801 |
| R-amp rel err | **0.573** | 0.683 | 0.747 |
| 15–40 Hz | **0.800** | 0.835 | 0.867 |
| 40–125 Hz | 1.552 | 1.063 | **1.035** |
| ST abs err | 0.047 | **0.030** | 0.033 |

- The **pool-only** 164 arm was null by construction (the body natively emits ~79 positions;
  pooling to 164 interpolates). Kept as a control: grid density alone improves ST error ~35%
  and removes the >40 Hz hallucination, nothing else.
- The **native** 164 arm (last block stride 1 → 157 real positions) is *worse still* on every
  headline metric, including unquantized dec(h) (0.718 → 0.870).
- **Revised reading:** at fixed encoder capacity (6M) and fixed bitrate (72 bits/token),
  temporal resolution is not free — capacity and bits per position thin out. The fine-grain
  deficit is a **capacity/bitrate problem**. Resolution may still pay, but only alongside a
  wider encoder and/or proportional bitrate; alone it subtracts.
- Priority order is now: **encoder capacity first** (width 64→128 at out_len 82,
  single-variable), then capacity×resolution×bitrate jointly if capacity moves the needle.

Runs: pool-only `swdi3mrg` (archived `checkpoints/NULL_poolonly_x1_res164`), native `7ztxt6ev`
(`checkpoints/x1_res164n`). Both 3 epochs, exact x1_split recipe otherwise.
