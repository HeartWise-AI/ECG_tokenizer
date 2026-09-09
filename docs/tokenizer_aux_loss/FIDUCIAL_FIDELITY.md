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

---

## Addendum 2 (Sep 9) — capacity and decoder also null; representation verified; the objective is what remains

Completing the elimination series (all dec(z8), n=1000):

| lever | arm | R-amp err | 15–40 Hz | verdict |
|---|---|---|---|---|
| — | baseline (6M enc, 42k dec) | 0.573 | 0.800 | reference |
| resolution ×2 (pool) | `swdi3mrg` | 0.683 | 0.835 | null (worse) |
| resolution ×2 (native) | `7ztxt6ev` | 0.747 | 0.867 | null (worse) |
| encoder capacity ×4 | `hbjg5oen` (23.8M) | 0.565 | 0.792 | null (~3% RMSE) |
| decoder capacity ×50 | big-decoder on frozen codes | 0.551 | 0.802 | null |
| quantization depth | z1→z8 | monotone helps | — | codes ≈ z (again) |

**Representation check (important):** the tokenizer trains on mV (`npy_path` × 0.00488, MHI
manifest) while every probe above fed `waveform_path_psa`. Re-evaluated in the EXACT trainer
representation on held-out manifest rows: rel RMSE 0.673 / R-amp **0.565** / 15–40 Hz **0.813**
— the same numbers. The finding is not a representation artifact. (A blanket-scaled
`waveform_path_original` eval IS wrong — per-source ADC scales — and must not be used.)

**Conclusion of the elimination:** the fine-grain loss is real, in-distribution, and is not
fixed by resolution, encoder capacity, decoder capacity, or quantization depth. What every arm
shared is the **objective**: plain MSE reconstruction (+ aux). MSE is the textbook cause of
smooth, transient-averaging reconstructions; audio codecs solved exactly this with multi-scale
STFT/spectral losses and adversarial terms (SoundStream, EnCodec). Step-0's priority #3
(objective) is now the only surviving lever, with two concrete arms:

1. **Multi-scale spectral loss** (STFT L1 across window sizes) ± high-band weighting — the
   SoundStream/EnCodec recipe, directly portable to `train_tokenizer_aux.py`.
2. **Fiducial supervision** — R-amplitude / ST-level regression targets per lead (GEM's
   released beat-level MIMIC-IV measurements).

Remember throughout: reconstruction fidelity is an intermediate proxy. Whatever wins here still
gates through a short Stage-3 + judged subset (the depth-2 lesson) before any claim.

---

## Addendum 3 (Sep 9) — corrections from the adversarial review, and the objective arm

Seven statements above are corrected by measurements on the production checkpoint (full
record: `SPECTRAL_LOSS_ARM.md` §1, `evidence_spectral_vs_axis/04_adversarial_review_fable.md`):

1. The loss is **L1/MAE**, not "plain MSE".
2. The 40–125 Hz "> 1.0 hallucinated energy" is the **legacy decoder tail**: `Upsample(nearest,2)`
   → `ConvTranspose1d(k=2,s=2)` duplicates sample pairs (verified `max|r[4k+2]−r[4k+4]| = 0`),
   giving a ~32 Hz passband and images at 63.4 ± f Hz. Projecting the *original* signal onto that
   structure reproduces 40–125 Hz = 1.40 with no encoder. Withdrawn as a target; the band holds
   2.2 % of ECG power and is mostly noise floor + 60 Hz hum.
3. "Half the R-wave voltage does not survive the encoder" → **≈ half is rendering (shrinkage) bias**
   (signed −0.55); a ridge readout of the frozen codes recovers \|R\| at 0.31 vs 0.40 for a constant
   and 0.17 for the architectural floor.
4. Addendum 1's "grid density alone removes the > 40 Hz hallucination" → both res-164 arms used
   `Conv_Decoder(164)`, which has no final nearest-upsample; that drop is a **decoder-tail** effect.
5. Addendum 2's "decoder capacity ×50 — null" is **void** (MSE, 3,750 steps, 9,000 PSA ECGs into an
   mV-trained encoder; ended worse than the 42k decoder on broadband RMSE).
6. Bit-rate **is** eliminated, by `x2_depth16` (2× bits, same L1): worse on every column incl.
   `dec(h)` (R-amp 0.649 vs 0.583). Codebook usage is 97.9 % bit-rate-efficient.
7. The elimination arms ran `endp_weight 0.0`; production x1_split ran 1.0. Not "exact recipe".

Net: the objective remains the surviving lever, but only **together with a decoder tail that can
render it**. The arm (3 runs, 2×2 with the x1_split baseline) is described in `SPECTRAL_LOSS_ARM.md`.
