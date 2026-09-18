# Objective arm — multi-scale spectral loss (Sep 9 2026)

**Decision:** after a four-agent evidence review (two Opus literature reviews at maximum depth,
one Fable internal audit, one Fable adversarial review — full reports in
`evidence_spectral_vs_axis/`), the next tokenizer experiment is the **multi-scale spectral
reconstruction loss**, run as a single-variable change on the `x1_split` recipe. The
**time-major tokenizer** is *not* run now: the token axis cannot affect the unquantized path
(`dec(h)` already carries the full deficit), the bridge already harvests the axis gain
(R1: +0.011 Stage-1, `R1_RESULT.md`), and a time-major retrain is a three-variable confound
(axis + 36 % bit-rate cut + 128→82 tokens) that invalidates every downstream comparison until
Stage-1 + Stage-3 + judge are redone. It stays a bake-off arm with restored bits and residual
structure (the time-slice gate passed at 98 % retention only with a 2-level residual).

## 1. What the review changed (verified on the production checkpoint, not argued)

| # | Finding | Consequence |
|---|---|---|
| 1 | **The legacy `Conv_Decoder(82)` tail cannot render > ~32 Hz.** `Upsample(nearest,2)` → `ConvTranspose1d(k=2,s=2)` duplicates sample pairs: `max|r[4k+2]−r[4k+4]| = 0` on the real checkpoint, 1,268 free values per 2,500 samples, zero-order-hold images at 63.4 ± f Hz. Projecting the **original** signal onto that structure alone gives 15–40 Hz rel err 0.36, R-amp 0.17, and 40–125 Hz **1.40** — the "> 1.0 hallucination" reproduced with no encoder at all. | A spectral loss against that tail is null by construction (confirmed: decoder-only spectral refit on frozen codes, R-amp 0.58 vs 0.55 for the L1 refit, 40–125 Hz energy ratio rose to 3.0). New `Conv_Decoder(tail="v2")`: five overlapping k=4/s=2 stages + k=7 refine, 82 → 2500, 68k params, no pair identity. Both res-164 arms used a different tail (`Conv_Decoder(164)` has no final nearest-up), so their 40–125 Hz drop was a tail effect, not "grid density". |
| 2 | **40–125 Hz is not a target.** It holds 2.2 % of ECG power (0.8–5.8 % across sources, §4); 85–125 Hz is a flat noise floor; the single worst error bin is 60.0 Hz mains. Low-passing the recon at 40 Hz *improves* global rel RMSE (0.670 → 0.660). | Loss weights 40–125 Hz bins × 0.25; the band is reported as a diagnostic only. |
| 3 | **R-amp is ≈ half shrinkage bias.** Signed bias −0.55 (the L1 conditional median of a peak whose location is uncertain by ±24 ms is a broad, low peak); ridge readout from the frozen codes recovers per-beat \|R\| at 0.31 (constant 0.40, architectural floor 0.17). | Probe now reports windowed (±20 ms) R-amp, signed bias, peak offset and per-band recon/orig energy ratios. Pre-registered ceiling for a decoder-side fix ≈ 0.30; anything below that means the *encoder* stored more under the new objective. |
| 4 | **The trainer loss is L1/MAE, not MSE** (`(recon − sig).abs().mean()`). | Doc correction only; L1 shrinks uncertain peaks *more* than MSE. |
| 5 | **Bit-rate is now eliminated.** `x2_depth16` (2× bits, same L1 recipe) is *worse* on every fidelity column incl. unquantized `dec(h)` (R-amp 0.649 vs 0.583). Codebook health is fine: all 512 codes used in all 8 codebooks, 70.5 / 72 bits = 97.9 % bit-rate efficiency. | The objective is the surviving lever *with* the decoder tail — the strongest pro-objective evidence in the repo. |
| 6 | **The three elimination arms ran `endp_weight 0.0`**, production ran 1.0 (`FIDUCIAL_FIDELITY.md` says "exact recipe"). | This arm matches production exactly (`--endp_weight 1.0 --sem_codebooks 2 --enc_width 64`). |
| 7 | **Big-decoder "×50 null" is void**: MSE, 3,750 steps on 9,000 PSA ECGs into an mV-trained encoder, ended *worse* than the 42k decoder on broadband RMSE. | Withdrawn from the elimination table. |

## 2. Literature verdicts (strength) that fixed the recipe

- Multi-scale beats single-scale / none — **strong** (Parallel WaveGAN Tab 2: MOS 1.36 → 4.06; DAC Tab 2: SI-SDR 7.68 → 9.12; LifWavNet ECG Tab VI: **single-window STFT is worse than no spectral loss** on HR/HRV, multi-res halves both errors).
- Log-magnitude as the sole spectral term — **contraindicated** (Braun & Tashev Tab 2: worst of ~20 losses; log compression de-emphasises the high-energy bins where R-peaks live). Keep Yamamoto's *relative linear* term `L_sc` alongside the log term.
- Magnitude-only objectives destroy waveform fidelity — **strong** (Wang 2021: SI-SDR −9.09 dB while achieving the best magnitude spectrum). Keep the waveform L1 at full weight; add a sin/cos phase term (NeuroRVQ: circular phase −80 % ECG val MSE vs −41 % for log-amp; BioCodec [1.0, 0.2, 0.2]).
- No GAN — every biosignal precedent (BioCodec, NeuroRVQ, LifWavNet, DAC-on-EEG) is GAN-free; adversarial ECG decoders hallucinate plausible morphology.
- Linear frequency, not mel (MIDT-ECG's mel warping deliberately favours the low band).
- Reconstruction ≠ downstream — **the transfer risk is real** (MagiCodec, X-Codec: best reconstruction, worst downstream). Gate on code-probe AUROC and Stage-3 + judge, never on the band metric, which improves almost by construction.

## 3. Loss and arms

`scripts/spectral_loss.py::multiscale_spectral_loss` — per scale n ∈ {32, 64, 128, 256, 512, 1024}
samples @ 250 Hz (128 ms … 4.1 s; hop n/4, Hann, per lead):

```
L_sc  = ‖w·(|X|−|X̂|)‖_F / ‖w·|X|‖_F               relative linear magnitude
L_mag = mean w·|log(|X|+ε) − log(|X̂|+ε)| / mean w    log magnitude, ε = 1e-3 mV-STFT units
L_ph  = mean p·(|cos φ−cos φ̂| + |sin φ−sin φ̂|)        p = w·|X| / mean|X|  (magnitude-weighted phase)
L_spec = mean_n [ L_sc + L_mag + 0.2·L_ph ],   w = 1 (f < 40 Hz), 0.25 (40–125 Hz)
L_total = L1_waveform + λ_spec·L_spec + commit + 0.3·(diag + phys + endp)      λ_spec = 0.3
```

Calibration on real ECGs (n=256, mV, production checkpoint): L1 = 0.060; the recon carries only
**19 %** of the original 15–40 Hz energy, 48 % of 4–15 Hz, 64 % of 0.5–4 Hz — the under-powered
signature of an L1 minimiser, exactly FAME's Parseval argument (`‖x−x̂‖² ∝ Σ_f |X_f|²·|r_f|²`).

**2×2 completion vs the x1_split baseline (L1 + legacy tail), launched Sep 9 ≈12:10 UTC:**

| arm | loss | decoder tail | GPU | wandb | out |
|---|---|---|---|---|---|
| `x1_spec03_v2` | L1 + 0.3·spec | v2 | 0 | `wsf9b4u2` | `checkpoints/x1_spec03_v2` |
| `x1_l1_v2` | L1 | v2 | 1 | `q4xxhnkr` | `checkpoints/x1_l1_v2` |
| `x1_spec03_legacy` | L1 + 0.3·spec | legacy | 2 | `so6dzlyn` | `checkpoints/x1_spec03_legacy` |

Recipe otherwise identical to production x1_split (mV manifest, `--endp_weight 1.0
--sem_codebooks 2 --enc_width 64 --aux_weight 0.3`, 3 epochs, OneCycle 3e-4). One rank at
batch 64 instead of two ranks at batch 32: identical effective batch (64), identical 31,392
steps and schedule; only BatchNorm statistics differ (64 vs 32 per rank). ~7 h each.
Eval chain armed: `scripts/run_spectral_arm_eval.sh` (waits on the artifact, hazard R11).

**Pre-registered read-out** (n = 1,000; psa rows = comparator of `FIDUCIAL_FIDELITY.md`,
manifest rows = trainer representation):
- Primary: windowed R-amp (baseline 0.49 manifest), signed bias (−0.47), 15–40 Hz rel err (0.81)
  and 15–40 Hz energy ratio (0.19), on **both** `dec(h)` and `dec(z8)`.
- Guardrails: 0.5–15 Hz rel err and ST abs err must not regress; 77-label probe macro AUROC
  (0.865) and per-label T-inversion / ST-depression / LAE rows; endpoint AUROCs LVEF≤40 0.85,
  AFib 0.78, SHD 0.69, ACS 0.83 (2 dp, 95 % CI).
- Attribution: decoder effect = `x1_l1_v2` − x1_split; loss effect = `x1_spec03_v2` − `x1_l1_v2`;
  interaction from `x1_spec03_legacy`. If the loss arm clears ≈ 0.30 windowed R-amp, the
  encoder stored more fine grain under the new objective; if it plateaus there, only shrinkage
  was removed and the deficit is upstream.
- **No claim before a short Stage-3 + judged subset** (the depth-2 lesson).

## 4. Generalisation check — CLSA, MHI, PTB-XL, Harvard-Emory (Sep 9)

n = 300 ECGs per source, 2500 × 12 @ 250 Hz, all brought to **mV**, scored through the
production tokenizer with the corrected probe (`analysis/tokenizer_axis_probe/generalization_check_x1split.json`):

| source (scale) | median R\|II\| mV | power 15–40 / 40–125 / 60 Hz | STFT p5 (n=32) | x1_split R-amp / windowed / bias | 15–40 rel err / energy ratio |
|---|---|---|---|---|---|
| MHI manifest (×0.00488) | 0.59 | 10.6 % / 2.2 % / 0.1 % | 0.002 | 0.57 / 0.49 / −0.47 | 0.82 / 0.19 |
| CLSA scaled (×1.0, documented mV) | 0.65 | 15.5 % / 1.6 % / 0.2 % | 0.007 | 0.59 / 0.53 / −0.52 | 0.78 / 0.24 |
| CLSA B1 raw (×0.00488, MUSE units) | 0.62 | 14.5 % / 1.3 % / 0.1 % | 0.008 | 0.59 / 0.52 / −0.51 | 0.77 / 0.25 |
| PTB-XL `X_PTB_cleaned` (×0.00488) | 0.66 | 14.4 % / 0.8 % / 0.0 % | 0.002 | 0.57 / 0.50 / −0.47 | 0.79 / 0.21 |
| Harvard MGH I0001 (×1.0, documented mV) | 0.69 | 11.2 % / 5.8 % / 0.2 % | 0.000 | 0.68 / 0.62 / −0.60 | 0.82 / 0.19 |
| Emory I0006 (×1.0, documented mV) | 0.69 | 12.1 % / 1.2 % / 0.1 % | 0.003 | 0.63 / 0.58 / −0.55 | 0.81 / 0.20 |

What this establishes:
- **One mV convention covers all five sources.** Median lead-II R amplitude 0.59–0.69 mV
  everywhere; CLSA's pre-scaled array and CLSA raw × 0.00488 agree (0.65 vs 0.62), which
  independently confirms the MUSE 4.88 µV/unit factor. `X_PTB_cleaned.npy` is in MUSE-like units
  (median R 136 units), not PTB-XL's native µV — apply 0.00488; provenance of that file is not
  documented, so re-derive from the WFDB source before any publication-grade PTB-XL number.
- **Cross-checked against the WCR v2 Notion pages** (DeepECG-SSL v2 Amp-Preserved `3250855e…`, WCR v1-vs-v2
  `3230855e…`): MHI 0.00488, MIMIC 0.001 (500 Hz → 250), CODE-15 0.4694, UKBB/CLSA 1.0 (pre-scaled
  `X_CLSA_cleaned_SCLAED_no_zeros_nans.npy`), **PTB-XL raw ≈ 0.005 "similar ADC to MUSE GE"** — which
  matches the 0.00488 inferred here from R amplitudes. Harvard-Emory is not on those pages; its
  `.npy` are documented as mV in `HARVARD_EMORY_ECG_GUIDE.md` and the R amplitudes agree.
- **The spectral recipe's constants transfer.** 15–40 Hz carries 11–16 % of power on every
  source, 40–125 Hz ≤ 2.2 % (MGH 5.8 %, see below), 60 Hz hum ≤ 0.2 %; the STFT noise floor
  (5th percentile |X| at n=32) is 0.002–0.008, so ε = 1e-3 sits at or below it on all sources.
- **The deficit the arm targets is present on every source, out-of-distribution included.**
  R-amp bias −0.47 … −0.60, 15–40 Hz energy ratio 0.19–0.25. Harvard-Emory (never in the
  tokenizer's training set: MHI/MIMIC/CODE-15) is the worst — the expected direction, and the
  right external test for the retrained arms.
- ⚠ **Harvard MGH I0001 has zero-filled leads**: 24 % of ECGs have ≥ 1 lead that is > 50 %
  exact zeros (mean 2.65 flat leads per such ECG; mean zero fraction 17 %). Emory is clean
  (0 %). Any MGH training or evaluation must mask flat leads; the spectral loss on a zero lead
  is a log(ε)-vs-log(ε) match and is harmless, but band metrics on MGH are biased by it.

## 5. Corrections to `FIDUCIAL_FIDELITY.md` (recorded there as Addendum 3)

"plain MSE" → L1; 40–125 Hz "hallucination" → decoder imaging + hum, withdrawn as a target;
"half the R-wave voltage does not survive the encoder" → half is rendering bias; the res-164
40–125 Hz drop was a decoder-tail change; the ×50-decoder null is void; depth-16 is the actual
bit-rate elimination; the elimination arms were not the exact production recipe (`endp_weight`).

## 6. Results (Sep 9, 19:20 UTC) — 2×2 read-out

All four cells scored with the corrected probe, n = 1,000, **manifest rows** (trainer
representation; psa rows in `analysis/tokenizer_axis_probe/fiducial_fidelity_<arm>.json` agree
within ±0.02). `dec_z8` = full quantized path (what a decoder from the codes achieves);
`dec_h` = unquantized.

| arm (dec_z8) | rel RMSE | R-amp | **R-amp windowed** | **signed bias** | 15–40 rel err | **15–40 energy ratio** | 40–125 energy | 0.5–4 / 4–15 rel | ST abs err |
|---|---|---|---|---|---|---|---|---|---|
| x1_split (L1, legacy) | 0.673 | 0.565 | 0.486 | −0.461 | 0.813 | 0.199 | 0.58 | 0.618 / 0.661 | 0.057 |
| x1_l1_v2 (L1, v2 tail) | 0.650 | 0.477 | 0.406 | −0.352 | 0.727 | 0.448 | 0.01 | 0.624 / 0.648 | 0.063 |
| **x1_spec03_v2 (spec, v2)** | **0.612** | **0.344** | **0.285** | **−0.143** | **0.695** | **0.770** | 0.28 | **0.571 / 0.607** | 0.069 |
| x1_spec03_legacy (spec, legacy) | 0.627 | 0.400 | 0.321 | −0.278 | 0.738 | 0.533 | **1.06** | 0.574 / 0.606 | 0.068 |
| x1_spec03_v2 **dec_h** | 0.626 | 0.342 | 0.306 | **−0.039** | 0.721 | **0.936** | 0.38 | 0.587 / 0.616 | 0.070 |

**Attribution (windowed R-amp / 15–40 Hz energy ratio):**
- decoder tail alone (x1_l1_v2 − x1_split): −0.08 / +0.25 — the tail cap was real.
- spectral loss on top of the v2 tail: −0.12 / +0.32.
- spectral loss through the *legacy* tail: −0.165 / +0.33 — the loss reaches the **encoder**
  even when the decoder cannot render it, but the legacy tail then dumps the energy into the
  40–125 Hz artifact band (1.06 vs 0.01 for L1+v2).
- Effects are additive (−0.08 −0.12 = −0.20 = measured −0.20). The unquantized path renders
  R-peaks at full height (bias −0.04, 94 % of 15–40 Hz energy); quantization now costs 0.02
  windowed R-amp and 17 points of 15–40 Hz energy — for the first time the codes, not the
  objective, are the residual limit on fine grain.
- Windowed R-amp 0.285 sits on the adversarial review's ≈0.30 readout ceiling (measured on the
  *frozen* encoder), so most of the gain is the shrinkage bias removed, with a small encoder
  gain on top (0.30 → 0.285). The pre-registered "encoder stored more" threshold of 0.25 was
  **not** reached.

**Guardrails.** Low band improved (0.5–4 / 4–15 Hz rel err 0.618/0.661 → 0.571/0.607).
**ST absolute error regressed** 0.057 → 0.069 mV (half of that from the tail alone: 0.063), i.e.
12 µV against a 100 µV clinical threshold — flagged, not fatal. 40–125 Hz energy 0.28 is the
cost of down-weighting that band ×0.25 rather than 0.

**Frozen-code probes** (n = 10,000, patient-grouped, AUROC, 95 % CI):

| | x1_split | x1_l1_v2 | x1_spec03_v2 | x1_spec03_legacy |
|---|---|---|---|---|
| 62-label macro | 0.87 | **0.88** | 0.86 | 0.86 |
| LVEF ≤ 40 | 0.85 (0.81–0.88) | 0.85 (0.81–0.88) | 0.85 (0.81–0.88) | 0.86 (0.83–0.89) |
| AFib-5y | 0.78 (0.75–0.81) | 0.77 (0.74–0.80) | 0.76 (0.73–0.79) | 0.76 (0.73–0.79) |
| SHD | 0.69 (0.66–0.73) | 0.71 (0.67–0.74) | 0.69 (0.66–0.73) | 0.71 (0.68–0.74) |
| ACS acute | 0.83 (0.77–0.88) | 0.84 (0.79–0.89) | 0.82 (0.77–0.87) | 0.80 (0.74–0.85) |
| T-inv inferior / ST-dep lateral / LAE | 0.72 / 0.79 / 0.77 | 0.75 / 0.79 / 0.78 | 0.71 / 0.76 / 0.75 | 0.70 / 0.76 / 0.73 |

Every endpoint is within its CI of baseline. The spectral arms sit ≈0.01–0.03 **below** the
L1 arms on the low-frequency morphology rows the adversarial review flagged (T inversion,
ST depression, LAE) — consistent with bits reallocated toward QRS detail at fixed bit-rate.
The decoder-tail-only control has the best probe (macro 0.88, +0.014). Neither is decisive
(R2: probe ≠ generation).

**Decision:** the objective hypothesis is confirmed on fidelity and the arm passes its
guardrails except a 12 µV ST regression. Per the decision rule the call is made at Stage-3:
- Stage-1 time-axis bridge on `x1_spec03_v2` launched 19:35 UTC (`spec03v2_cb8_fullETG_timeaxis.yaml`,
  wandb `mu61kahl`, GPUs 0,1, recipe identical to `6aeuhpxo`; 7.2 s/step = same throughput as the champion, ≈6 h/epoch, ≈2.5 days for 10 epochs), then MedGemma retrain + s3000 judge.
- λ sweep cell `x1_spec03_v2` → `x1_spec01_v2` (λ = 0.1, v2 tail) training on GPU 2 (wandb
  `x1_spec01_v2`) to test whether the ST / morphology-probe cost disappears at lower weight.
- `x1_l1_v2` adapted (`checkpoints/x1_l1_v2_adapted/`) as the second Stage-1 candidate if the
  spectral bridge does not beat `72g2pvq9` at the judge.

## 7. λ sweep cell (Sep 10, 02:25 UTC) — λ = 0.1 dominates λ = 0.3 on the guardrails; Stage-1 switched to it

`x1_spec01_v2` (λ_spec = 0.1, v2 tail, otherwise identical; wandb `dy2i3u3j`), manifest rows, dec_z8:

| arm | rel RMSE | R-amp windowed | signed bias | 15–40 energy | 0.5–4 / 4–15 rel | ST abs err | probe macro | LVEF≤40 | AFib | SHD | ACS | T-inv inf / ST-dep lat / LAE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x1_split | 0.673 | 0.486 | −0.461 | 0.199 | 0.618 / 0.661 | 0.057 | 0.87 | 0.85 | 0.78 | 0.69 | 0.83 | 0.72 / 0.79 / 0.77 |
| λ = 0.3 (v2) | 0.612 | 0.285 | −0.143 | 0.770 | 0.571 / 0.607 | 0.069 | 0.86 | 0.85 | 0.76 | 0.69 | 0.82 | 0.71 / 0.76 / 0.75 |
| **λ = 0.1 (v2)** | **0.598** | 0.295 | −0.241 | 0.613 | **0.566 / 0.588** | 0.064 | **0.87** | **0.87 (0.85–0.90)** | 0.77 | 0.71 | 0.82 | 0.72 / 0.77 / 0.77 |

λ = 0.1 keeps essentially the whole R-amplitude gain (0.295 vs 0.285), has the best broadband and
low-band error of any arm, and returns the ST error and the T-inversion / LAE probe rows to
baseline (ST-depression lateral 0.77 vs 0.79 baseline, within noise). It gives up part of the
15–40 Hz energy recovery (0.61 vs 0.77) and keeps more shrinkage bias (−0.24 vs −0.14). All endpoint
AUROCs are within CI of baseline. (LVEF≤40 0.87 (0.85–0.90) looked like the best of any tokenizer; the seed
replicate in §7.2 gives 0.85 — it was seed noise.)

**Decision (autonomous, per "continue with the plan"):** the λ = 0.3 Stage-1 (`mu61kahl`, ~7 h /
1.2 epochs done) was stopped and Stage-1 relaunched on `x1_spec01_v2`
(`config/ecg_text_stage1/spec01v2_cb8_fullETG_timeaxis.yaml`, adapted ckpt
`checkpoints/x1_spec01_v2_adapted/`, GPUs 0,1, ≈2.5 days). Rationale: only one Stage-1 + Stage-3 +
judge chain fits the calendar at a time (matched batch needs 2 GPUs, hazard from R1), and the
guardrail-safe cell should be judged first. The λ = 0.3 adapted checkpoint is kept for a second
chain if the judge result is ambiguous. Reconstruction panels for every arm:
`analysis/recon_panels/*.png` and `recon/panel_final` in each wandb run.

### 7.1 Generalisation of the new arms (Sep 10, n = 300 per source, mV, dec_z8)

Windowed R-amp error / signed bias / 15–40 Hz energy ratio / ST abs err (mV):

| source | x1_split | x1_l1_v2 | x1_spec03_v2 | x1_spec01_v2 |
|---|---|---|---|---|
| MHI (train source) | 0.49 / −0.47 / 0.19 / 0.056 | 0.40 / −0.35 / 0.43 / 0.061 | 0.28 / −0.14 / 0.76 / 0.069 | 0.30 / −0.24 / 0.60 / 0.063 |
| CLSA | 0.53 / −0.52 / 0.24 / 0.041 | 0.40 / −0.37 / 0.54 / 0.045 | 0.26 / −0.17 / 0.79 / 0.053 | 0.27 / −0.24 / 0.64 / 0.048 |
| PTB-XL | 0.50 / −0.47 / 0.21 / 0.057 | 0.39 / −0.31 / 0.49 / 0.064 | 0.30 / −0.12 / 0.75 / 0.073 | 0.29 / −0.22 / 0.60 / 0.067 |
| Harvard MGH (unseen) | 0.62 / −0.60 / 0.19 / 0.045 | 0.53 / −0.51 / 0.43 / 0.050 | 0.34 / −0.26 / 0.73 / 0.057 | 0.37 / −0.34 / 0.59 / 0.053 |
| Emory (unseen) | 0.58 / −0.55 / 0.20 / 0.048 | 0.48 / −0.44 / 0.46 / 0.053 | 0.32 / −0.24 / 0.72 / 0.060 | 0.36 / −0.32 / 0.61 / 0.056 |

The ordering baseline → tail-only → λ = 0.1 → λ = 0.3 holds on every source, and the largest
absolute gains are on the out-of-distribution Harvard-Emory data (Emory windowed R-amp 0.58 → 0.32).
The ST cost is also uniform (+0.01 mV on every source). File:
`analysis/tokenizer_axis_probe/generalization_check_arms.json`.

### 7.2 Seed replicate of λ = 0.1 (Sep 10, 09:44 UTC) — fidelity reproduces; probe noise floor measured

`x1_spec01_v2_s2` (identical recipe, different shuffle/init; wandb `1mod7j9d`), manifest rows, dec_z8:

| | seed 1 | seed 2 | seed spread |
|---|---|---|---|
| rel RMSE / windowed R-amp / bias / 15–40 energy / ST | 0.598 / 0.295 / −0.24 / 0.61 / 0.064 | 0.609 / 0.300 / −0.17 / 0.72 / 0.066 | ±0.01 / ±0.005 / ±0.04 / ±0.06 / ±0.001 |
| probe macro (62 labels) | 0.867 | 0.869 | ±0.001 |
| LVEF≤40 / AFib / SHD / ACS | 0.87 / 0.77 / 0.71 / 0.82 | 0.85 / 0.77 / 0.70 / 0.84 | **±0.01–0.02** |
| T-inv inferior / ST-dep lateral / LAE | 0.72 / 0.77 / 0.77 | 0.72 / 0.78 / 0.77 | ±0.005 |

Consequences: (1) the fidelity gain is fully reproducible; the 15–40 Hz energy ratio is the noisiest
fidelity number (0.61 vs 0.72). (2) **Correction to §7 and the Notion note: "LVEF≤40 0.87, best of
any tokenizer" was seed noise** — seed 2 gives 0.85 (0.81–0.88), the baseline value; endpoint probe
AUROCs cannot resolve arm differences below ≈0.03 at n = 10,000. (3) The 62-label macro is stable to
±0.001 across seeds, so `x1_l1_v2`'s 0.879 vs 0.867–0.869 for λ = 0.1 (and 0.859 for λ = 0.3) is
above seed noise for that metric; a seed replicate of `x1_l1_v2` is running to confirm before it
weighs on the Stage-3 candidate choice. Per-label morphology rows are within ±0.005.

### 7.3 Seed replicate of the tail-only control (Sep 10, 16:45 UTC) — its probe lead is real

`x1_l1_v2_s2` (wandb `1uw4qzsz`): fidelity reproduces (windowed R-amp 0.401 vs 0.406, bias −0.35,
15–40 energy 0.44 vs 0.45); 62-label macro **0.880 vs 0.879** (seed 1). Full picture, two seeds each:

| tokenizer | macro (s1 / s2) | windowed R-amp | T-inv inf | reg. irregular | ST-dep lat | LAE |
|---|---|---|---|---|---|---|
| x1_split (baseline) | 0.865 | 0.49 | 0.72 | 0.71 | 0.79 | 0.77 |
| **tail-only (L1 + v2)** | **0.879 / 0.880** | 0.40 | **0.75 / 0.74** | **0.81 / 0.82** | 0.79 / 0.80 | 0.78 / 0.77 |
| spectral λ = 0.1 + v2 | 0.867 / 0.869 | **0.30** | 0.72 / 0.72 | 0.79 / 0.79 | 0.77 / 0.78 | 0.77 / 0.77 |
| spectral λ = 0.3 + v2 | 0.859 | 0.29 | 0.71 | 0.72 | 0.76 | 0.75 |

With macro seed noise at ±0.001, the ordering tail-only > λ 0.1 > λ 0.3 on the frozen-code probe is
real: the spectral term costs ≈0.012 macro at λ = 0.1 and ≈0.02 at λ = 0.3 relative to the
decoder-fixed L1 tokenizer, concentrated on T-inversion / rhythm-regularity rows — the bit-reallocation
cost the adversarial review predicted. Endpoints are indistinguishable (all within ±0.03 seed noise).
So there are **two live candidates with opposite strengths**: the spectral tokenizer wins fidelity
by a wide margin (R-amp 0.30 vs 0.40, bias −0.2 vs −0.35), the tail-only tokenizer wins the linear
probe by 0.012. Which matters for generated reports is exactly what the Stage-3 + judge gate
measures (R2: probe ≠ generation) — both should reach it. Stage-1 on λ = 0.1 continues
(`k5osz5he`); the tail-only Stage-1 is scheduled as the second chain.

## 8. Stage-1 complete (Sep 12, 17:13 UTC) — spectral bridge ties/edges the champion; Stage-3 running

Stage-1 on `x1_spec01_v2` (`k5osz5he`, 10/10 epochs, zero crashes) vs the champion's Stage-1
(`6aeuhpxo`, same recipe on `x1_split`), final two validation epochs:

| epoch | run | ETG next-acc | R@1 | R@5 | tail@5 | ETM acc | loss |
|---|---|---|---|---|---|---|---|
| 9 | spectral | 0.896 | 0.257 | 0.775 | 0.098 | 0.764 | 3.237 |
| 9 | champion | 0.900 | 0.229 | 0.756 | 0.100 | 0.768 | 3.263 |
| **10** | **spectral** | **0.901** | **0.252** | **0.758** | 0.072 | 0.805 | **3.216** |
| 10 | champion | 0.898 | 0.237 | 0.737 | 0.073 | 0.809 | 3.232 |

Spectral is +0.003 next-acc, +0.015 R@1, +0.021 R@5 at epoch 10 — i.e. **a tie to a slight edge**.
⚠️ This is NOT evidence of anything: the depth-2 arm won Stage-1 next-acc at 10/10 matched epochs
and then **lost** the judge (`DEPTH2_RESULT.md`), which is exactly why Stage-1 is not a gate. Recorded
only to show the bridge trained healthily on the new tokenizer.

**Stage-3 launched automatically** at 17:18 UTC (`scripts/chain_stage3_spec01.sh`) on GPUs 0,1 with
`gradient_accumulation_steps: 24` (effective batch 768, matched to the champion's 16×16×3).
Throughput 1.10 it/s over 227,324 micro-batches ⇒ **≈57 h, not the ~38 h the champion took on 3
GPUs** — the optimizer trajectory is matched, the wall-clock is not, because GPU 2 is held by the
tail-only Stage-1. Expected finish ≈ Sep 15 02:00 UTC, then `scripts/chain_judge_spec01.sh` runs
s3000 generation → GT-hash check vs the champion's CSV → 8-shard MiniMax judge.

## 9. Bridge-level linear probe (Sep 13) — a gap that was open until today, and a broken instrument

Everything in §6–§8 probed the **frozen tokenizer codes**. The representation the LLM actually
consumes is the tokenizer *plus the bridge*, and that had never been probed for any arm of this
program. Worse, the tool for it was wrong: `scripts/probe_bridge.py::load_bridge` never passed
`bridge_token_axis` / `bridge_kv_source` / `bridge_codebook_dim` to the constructor, so a
time-axis bridge was rebuilt on the **channel axis**, `load_state_dict(strict=False)` silently
dropped `time_proj.*`, and the script would have printed a plausible AUROC for a model that
never existed. `attach_quantizer(rvq)` — mandatory for `kv_source='continuous'` — was never
called either. **This is hazard R7 firing for at least the sixth time.** Fixed in `a5e5b6c`:
the knobs are threaded, the quantizer is attached, and missing ECG-path weights now raise
instead of warning.

Probe on the pooled ETC embedding, n = 10,000, patient-grouped, identical harness to the
tokenizer probe (AUROC, 95 % CI):

| | codes only (x1_split) | **+ champion bridge** | codes only (spectral) | **+ spectral bridge** |
|---|---|---|---|---|
| 62-label macro | 0.865 | **0.879** | 0.868 | **0.887** |
| axis left / right | 0.85 / 0.92 | 0.87 / 0.92 | 0.85 / 0.94 | **0.88 / 0.94** |
| LVEF ≤ 40 | 0.85 | **0.79** (0.74–0.83) | 0.86 | **0.82** (0.78–0.86) |
| AFib-5y | 0.78 | **0.73** (0.70–0.76) | 0.77 | **0.73** (0.70–0.76) |
| SHD | 0.69 | **0.66** (0.63–0.70) | 0.70 | **0.66** (0.63–0.69) |
| ACS acute | 0.83 | 0.84 (0.79–0.89) | 0.83 | 0.84 (0.78–0.89) |

Two findings, both new:

1. **The bridge trades endpoints for diagnostic labels, in BOTH tokenizers.** Going codes →
   bridge, the 62-label macro *rises* (+0.014 champion, +0.019 spectral) while LVEF drops
   **0.85 → 0.79** and **0.86 → 0.82**, AFib 0.78 → 0.73, SHD ~0.70 → 0.66. The bridge is trained
   contrastively against diagnostic text, so it sharpens exactly what the text names and discards
   the rest. Note this happens despite the bridge representation being 768-d against the codes'
   128-d, i.e. the linear probe has *more* capacity and still does worse on endpoints. This
   sharpens hazard R4 from "endpoints are tokenizer-capped" to "**the bridge actively destroys
   ~0.05 AUROC of endpoint information the codes already carry**" — a concrete, addressable
   target that the endpoint-readout work (Step A) has been routing around.
2. **The spectral tokenizer's advantage survives the bridge and grows slightly**: +0.003 macro at
   the codes, **+0.008 at the bridge**; LVEF +0.03 at the bridge; axis left +0.01, right +0.02.
   Everything else ties. Consistent with, but not proof of, a Stage-3 win.

⚠️ Still a probe, still not a gate (R2). The tail-only control's bridge cannot be probed until its
Stage-1 finishes (~Sep 15), so the three-way bridge comparison is incomplete.

## 10. Audit findings (Sep 13) — one contamination, two corrections to this document

Three Fable agents audited the codebase and this record. Reports:
`evidence_spectral_vs_axis/` (`audit1_evalpath_gaps.md`, `audit2_experiment_record.md`,
`audit3_process_guardrails.md`). The fidelity results of §6–§7 reproduce from the artifacts to the
printed precision, and §9's bridge probe is confirmed to have run on fixed code
(`token_axis=time kv_source=continuous`, missing 0). What did not survive:

### 10.1 Endpoint-probe contamination (new hazard R12) — VERIFIED
`output/mhi_mv_manifest.parquet` is 664,697 train + **5,000 test** rows; the trainer had no split
filter. Verified directly: **all 5,000 MHI rows of the probe's 10,000-ECG sample are manifest
test rows, and all 5,000 were in the tokenizer's training set.** Those rows carry EF (2,656),
SHD (3,039) and AFib (3,121) labels — exactly what `--endp_weight 1.0` supervises. Every endpoint
AUROC in this program, in `REPRODUCE.md` and on Notion, for any `endp_weight > 0` tokenizer
(x1_split included) is therefore measured on ECGs whose endpoint labels the model was trained to
predict.

**Clean, verified by name-overlap = 0:** the 62 diagnostic labels, the physiologic targets, and
ACS. So the 62-label macro comparisons (§7.3's tail-only lead) and the fidelity results stand.
**Also reassuring:** the psa fidelity rows are 1,000 MIMIC ECGs the tokenizer never saw, and they
reproduce the manifest numbers — the headline fidelity gain is measured on genuinely unseen data.

**What this does and does not change.** It does **not** invalidate the live experiment: the
spectral tokenizer and the champion's `x1_split` carry *identical* contamination, so the
spectral-vs-champion comparison — and the judge gate it feeds — remains a fair one. It **does**
invalidate absolute endpoint capability claims, including hazard R4's "raw codes cap at LVEF 0.85 /
AFib 0.78" and the memory note that aux losses lifted LVEF 0.77→0.85 "unsupervised". Fixed in the
trainer (`split_filter="train"`, default, loud); a clean re-probe needs an x1_split retrain
(~3.5 h on 2 GPUs) once a GPU frees.

### 10.2 "Effects are additive" (§6) was a tautology — CORRECTED
`(A−B) + (B−C) ≡ A−C` for any three numbers, so the "−0.08 −0.12 = −0.20 = measured −0.20" line
proved nothing. This is the same error `R1_RESULT.md` retracted on Sep 5. The real 2×2 interaction:
the tail effect is −0.080 at L1 but −0.036 at λ=0.3 (equivalently, the loss effect is −0.165
through the legacy tail vs −0.121 through v2) ⇒ **+0.044, sub-additive**, n=1 per cell.

### 10.3 "psa and manifest agree within ±0.02" (§6) — CORRECTED
They differ by up to 0.034 on the 15–40 Hz energy ratio, and the legacy-tail arm's 40–125 Hz
energy ratio is **2.71 (psa) vs 1.06 (manifest)**. The two sets differ in source (MIMIC vs MHI)
and exposure (unseen vs trained-on), not only representation.

### 10.4 Smaller corrections
"77-label macro" is **62 labels** throughout (the probe drops labels with too few positives).
`x2_depth16` is not the "same L1 recipe": it ran `sem_codebooks 0` at effective batch 32 for
62,784 steps, so §1 row 5's bit-rate elimination is a two-variable change on one seed.
The trainer had **no seed at all** until today, so "seed replicate" means "unseeded re-run" and no
run in this program is bit-reproducible; `--seed` added.

### 10.5 `origin/main` merged into this branch (Sep 13, 19:50 UTC) — the enforcement finally travels with the code
The Aug-25 hardening commit `7abe4a1` (fail-closed bridge structural validator in
`ECG_Tokenizer_Wrapper._load_state_dict`, `utils/patient_identity.py`, `utils/artifact_provenance.py`,
`scripts/eval_workflow_utils.py`, the hardened judge wrapper with absolute-path and immutable-identity
checks, and ~1,900 lines of tests including the loader-propagation test that names `probe_bridge.py`)
was merged into this branch in the live tree. Eight conflicts resolved: this branch's `kv_source` /
`codebook_dim` logic kept everywhere; main's stricter checks adopted; main's judge scripts taken
whole. Extensions on top of main: `bridge_kv_source` added to `BRIDGE_STRUCTURE_OPTIONS` and threaded
through all 17 full-checkpoint loaders + the 2 direct Stage-1 loaders (the propagation test now
enforces three knobs, not two); `time_embed_tables` / `chan_proj` added to the structural-tensor
markers; `attach_quantizer` relaxed to allow a bridge that keeps fewer levels than the quantizer has
(the depth-2 case main's version rejected). Full non-slow suite: **389 passed, 23 skipped**. Running
GPU jobs were unaffected (`runner.sh` is identical on main; Python jobs hold their imports). The
judge chain was relaunched with the identities the hardened wrapper now requires.

### 10.6 Judge-chain incident (Sep 13, 19:46 UTC) — fired on an intermediate checkpoint; no number was produced
The runner writes `best_model.pt` mid-training (best-by-validation-snapshot), so the chain's
"wait for `best_model.pt`" trigger fired at step ~4,000 of 227k (01:10 UTC), generated s3000 reports
from a 2 %-trained model, and — after the merge — handed them to the hardened wrapper, whose shards
all failed because `FIREWORKS_API_KEY` was not in the environment (the old wrapper `cd`'d into the
judge repo whose `.env` supplies it; main's does not). **Correction on re-inspection:** the *old*
branch wrapper had already run at 01:25 UTC on those half-trained generations and written a judge
JSON (overall 0.463 — a number for a 2 %-trained model). It was never read or reported, and it is
now quarantined with the generations under
`analysis/x1split_judge/STALE_intermediate_ckpt_do_not_use/` (README inside). Nothing from it is
in this document, on Notion, or in memory. The chain now waits for the Stage-3
*process* to exit with a clean wandb finish line, aborts on a Traceback, and exports the judge
repo's `.env` before judging. This is hazard R11 in a new costume: wait on the thing that means
"finished", not on a file that can exist early.

## 11. Sep 15–16 — both Stage-1 runs done, spectral Stage-3 done, control Stage-3 launched, judge chain re-armed

- **Spectral Stage-3 (`mrizl8a0`) finished cleanly** Sep 15 12:15 UTC (227,324 micro-batches, 2 GPUs,
  accum 24, effective batch 768; wall ≈ 67 h because another project's jobs shared the GPUs from
  Sep 14). The corrected chain triggered on the *process exit* as designed, but the s3000 generation
  aborted: main's `generate_batch_with_isolation` hard-failed on **one empty generation** (row 21,
  an interpretation prompt the champion answers "Sinus rhythm (HR: 62.0 bpm);Inferior infarct. old").
  An empty answer is the model's real output and is scored as wrong by the judge, exactly as every
  historical comparator was scored, so `390eb3d` publishes empties as `""`, aborts only if > 1 % of
  the subset is empty (a degenerate model), and reports the offending text for real `[ERROR:`
  outputs. Chain relaunched Sep 16 ≈00:00 UTC; its result is the decision gate.
- **Control Stage-1 (`akqmggzi`, single-GPU matched recipe) finished 10/10** Sep 15 ~23:00 UTC:
  final next-acc **0.911** (spectral 0.901, champion 0.898), R@5 0.795, tail@5 0.069, ETM acc 0.785.
  Bridge probe on its epoch-10 checkpoint running (completes the three-way bridge comparison of §9).
- **Control Stage-3 launched** Sep 15 ≈23:58 UTC (`config/llm_finetuning/medgemma/l1v2_cb8_timeaxis_retrain.yaml`,
  wandb pending) on **all three GPUs with the champion's exact accum-16 recipe** — 151,550 micro-batches,
  the champion's own step count — so this candidate reaches the judge with zero recipe deviation.
  ≈ 38–45 h.
- Also fixed on the way: a duplicated `token_axis` kwarg the merge left in `probe_bridge.py`
  (`ast.parse` does not catch repeated keywords; `py_compile` does — every merged `.py` now
  compile-checked, 0 failures).

### 9.1 Three-way bridge probe (Sep 16, 00:05 UTC) — the control's code-level lead does NOT survive the bridge
Same harness as §9 (pooled ETC embedding, n = 10,000, patient-grouped; `probe_bridge.py` post-merge,
strict load, `missing 0 / unexpected 0` for all three; AUROC, 2 dp):

| bridge on … | 62-label macro | LVEF ≤ 40 | AFib | SHD | ACS | axis L | T-inv inf | ST-dep lat | LAE |
|---|---|---|---|---|---|---|---|---|---|
| champion tokenizer (x1_split) | 0.879 | 0.79 (0.74–0.83) | 0.73 | 0.66 | 0.84 | 0.87 | 0.77 | 0.80 | 0.75 |
| **control tokenizer (tail-only)** | 0.883 | 0.80 (0.76–0.84) | 0.72 | 0.67 | **0.86** | 0.87 | 0.76 | 0.81 | 0.73 |
| **spectral tokenizer (λ = 0.1)** | **0.887** | **0.82** (0.78–0.86) | 0.73 | 0.66 | 0.84 | **0.88** | 0.76 | 0.80 | 0.75 |

At the **codes**, the control led the spectral tokenizer on macro by 0.012 (0.880 vs 0.868, two seeds
each). After the bridge the order **inverts**: spectral 0.887 > control 0.883 > champion 0.879, and the
T-inversion / ST-depression / LAE rows that separated them at the codes are now within 0.01 of each
other. Reading: the bridge's contrastive training re-weights what the codes carry, and the
low-frequency-morphology advantage of the L1 tokenizer is not among the things it keeps. Caveats:
one bridge per tokenizer (no seed replicate at this level), 0.004–0.008 macro gaps, all endpoint CIs
overlapping, and the endpoint rows remain label-contaminated (R12) for every tokenizer equally.
Still not a gate — but the one representation-level measurement that favoured the control is gone.

### 11.1 The "degenerate model" that wasn't — hazard R13: mixed-prompt batching corrupts greedy decoding (Sep 16, 01:30 UTC)
The relaunched judge chain was stopped by the new degeneracy cap: **347 / 3,000 (11.6 %) empty
generations** from the spectral Stage-3 model. Yet its end-of-training validation was healthy and
*ahead* of the champion (structured F1 39.9 vs 26.0, ROUGE-L 0.766 vs 0.766, loss 0.1113 vs 0.1114).
Controlled diagnosis on the first 200 rows of s3000 (all `interpretation` prompts, 15 phrasings):

| generator setting | champion (72g2pvq9) | spectral (mrizl8a0) |
|---|---|---|
| batch 16, mixed prompts (the chain's default) | **0 / 200** empty | **49 / 200** empty (24.5 %) |
| batch 1 | — | **0 / 200** |
| batch 16, `--group_by_prompt` | — | **0 / 200** |

Empty rate varied by prompt phrasing (0–50 %) with no batch-position effect; the decode path is a
plain `decode(skip_special_tokens=True)`. So the empties are the **left-padding artifact of
mixed-length prompt batches** that `rlvr_eval_subset.py`'s own `--group_by_prompt` help text warns
about ("mixed prompt batches can corrupt greedy decoding"). The spectral model is more sensitive to
it than the champion; the model is not degenerate, and its non-empty outputs are fluent and close
to the champion's. Consequences: (1) both judge chains now generate with `--group_by_prompt`;
(2) the champion is being **re-generated under the identical grouped protocol** and re-judged so
the decision pair is like-for-like (the recorded August champion number used mixed batches and
may itself carry padding corruption short of empties); (3) padding sensitivity is a real
generation-path defect (position ids / attention mask under left padding) to fix in the wrapper
before any batched deployment — logged as **R13** in `NEXT_STEPS.md`.

### 11.2 Correction to §11.1 — the corruption was the MERGED JUDGE HARNESS, not padding sensitivity (hazard R14, Sep 16 02:45 UTC)
`main`'s `scripts/eval_judge_csv.py` (taken whole in the merge) delegates generation to
`rlvr_eval_subset.generate_batched`, whose `build_prompt` is a **different chat template from
training** (`"Question: … Respond concisely with the key finding or answer."`, a different system
message) with hand-rolled left padding. The pre-merge `eval_judge_csv.py` — the protocol behind
**every recorded judge number** — deliberately did not use it (its own docstring says so) and instead
drove `ECGClinicalReportDataset` + `custom_collate_fn`, i.e. the exact training prompt. Evidence on
the same 200 s3000 rows, champion checkpoint 72g2pvq9:

| harness | clean outputs | row-identical to the August CSV |
|---|---|---|
| August CSV (pre-merge harness, batch 16) | 227 / 244 | — |
| merged harness, batch 16 mixed prompts | 54 / 244 (123 junk-prefix, 52 off-task, 10 role-prefix) | **0.08** |
| pre-merge harness restored (`eval_judge_csv_trainprompt.py`), batch 16 | 196 / 200 | **0.81** |

So the "347 empty generations" (§11.1) were the merged harness's out-of-distribution prompt plus
its padding, not a property of the spectral model; the spectral model merely fails *differently*
(empties) than the champion (junk prefixes) under that harness. The residual 19 % non-identity vs
August is the known greedy-decoding drift across the transformers upgrade (memory: "~7 % of greedy
outputs change") plus GPU sharing. **Rule (R14): MedGemma judge generations must use the
training-template harness; `scripts/eval_judge_csv.py` from main is not a valid generator for these
models.** R13 (padding) stays as a real defect of `generate_batched`, but it is not on the judge path.

**Deterministic, judge-free comparison on the same 200 interpretation rows, training-template
harness, batch 16 (bootstrap 95 % CI, 2,000 resamples):**

| model | HR found | HR MAE (bpm) | Normal/Borderline/Abnormal verdict acc | findings-set F1 |
|---|---|---|---|---|
| champion (72g2pvq9) | 1.00 | 0.99 | 0.81 | 0.41 (0.36–0.47) |
| spectral (mrizl8a0) | 1.00 | 0.93 | 0.81 | 0.44 (0.38–0.49) |

Indistinguishable on every measure, consistent with the matched Stage-1 metrics, the Stage-3
training curves and the bridge probe: the spectral tokenizer neither helps nor hurts the generated
report at this resolution. The s3000 judge under the corrected protocol (running) is the last word;
the comparator is the champion's recorded August judge (same judge model, same GT hash `2e1659ac549c`).
`chain_judge_champion_grouped.sh` is superseded and must not be used (OOD harness).

## 12. VERDICT (Sep 16, 05:30 UTC) — the spectral tokenizer does not improve generated reports. REJECTED per the pre-registered rule.

s3000 judge, corrected protocol: training-template harness (`eval_judge_csv_trainprompt.py`, batch 16,
96 new tokens — identical to the champion's August generation), legacy sharded wrapper, same MiniMax
judge (repo unchanged since Mar 2026), **GT hash `2e1659ac549c` = champion's**. Files:
`analysis/x1split_judge/judge_spec01v2_s3000.json`, paired table
`judge_spec01v2_vs_champion_paired.json`. Comparator: the champion's recorded August judge
(`judge_timeaxis_s3000.json`, 72g2pvq9).

**Text categories — paired per example** (same ECG + question; 5,000-resample bootstrap):

| category | n paired | champion | spectral | paired Δ (95 % CI) |
|---|---|---|---|---|
| **json_interpretation (primary)** | 576 | 0.559 | 0.560 | **+0.002 (−0.028, +0.032)** |
| interpretation | 597 | 0.607 | 0.614 | +0.007 (−0.009, +0.023) |
| classification | 410 | 0.475 | 0.496 | +0.021 (−0.002, +0.045) |
| rhythm | 184 | 0.722 | 0.722 | −0.000 (−0.021, +0.020) |
| conduction | 44 | 0.759 | 0.702 | −0.057 (−0.139, +0.014) |
| infarct/ischemia | 77 | 0.562 | 0.575 | +0.013 (−0.055, +0.075) |
| **ALL, example-weighted** | 2,022 | 0.579 | 0.584 | **+0.005 (−0.007, +0.017)** |

**Endpoints — unpaired, all rows** (endpoint rows share identical GT/answer text so per-row pairing
is degenerate; two-sample bootstrap):

| category | n | champion | spectral | Δ (95 % CI) |
|---|---|---|---|---|
| LVEF | 161 | 0.858 | 0.850 | −0.008 (−0.059, +0.042) |
| AFib-5y | 188 | 0.772 | 0.781 | +0.009 (−0.073, +0.087) |
| SHD | 183 | 0.656 | 0.634 | −0.022 (−0.120, +0.071) |
| ACS severity | 61 | 0.541 | 0.482 | −0.059 (−0.200, +0.082) |

Both weightings (R1c): example-weighted **+0.005** (tie); macro over the 9 categories with n ≥ 20
**−0.010**; the summary-file macro over all 19 categories reads 0.658 vs 0.686 but −0.026 of that gap
is one n = 1 category (`localization_t_wave` 1.0 → 0.5) — not evidence.

**Decision.** The rule (NEXT_STEPS §2) accepts only on generated-output metrics, primary
`json_interpretation`, with no endpoint regression. `json_interpretation` moved +0.002 with a CI
of ±0.03; nothing else moved outside its CI; ACS is nominally −0.06 on n = 61. **Not accepted.
Production stays `72g2pvq9`.** This is the same outcome as every prior representation win in this
project (contrastive encoder, bridge aux heads, encoder unfreeze): a representation-level gain —
here a large and reproducible one (R-peak error 0.49 → 0.30, band energy 0.20 → 0.61, on unseen
data across five sources) — that the language model does not turn into better reports.

**What the program established, positively:** (1) the objective, not capacity/resolution/depth/
bit-rate, was the fidelity bottleneck, and a multi-scale spectral term with a decoder tail that
can render it fixes it; (2) the fidelity of the codes is *not* what limits `json_interpretation` at
this stage — the deficit vs production e4d (0.560 vs 0.608) lives elsewhere; (3) the bridge discards
endpoint information the codes carry (§9), a concrete lever this experiment did not touch.

**Still running:** the decoder-tail-only control's Stage-3 (`l1v2_cb8_timeaxis_retrain`, exact
champion recipe, ~34 h) — judged the same way; it completes the two-candidate design and tests
whether the tail fix alone (best frozen-code probe) transfers. No further spectral arms are planned.

## 13. Control verdict (Sep 17, 21:00 UTC) — the decoder-tail-only tokenizer ties the champion too. PROGRAM CLOSED.

Control Stage-3 (`hz853gf7`, exact champion recipe: 3 GPUs, accum 16, 151,550 micro-batches) finished
cleanly; judged under the identical corrected protocol (training-template harness, legacy wrapper,
GT hash `2e1659ac549c`). Files: `judge_l1v2_s3000.json`, `judge_l1v2_vs_champion_paired.json`.

| paired category (ECG + question) | n | champion | control | Δ (95 % CI) |
|---|---|---|---|---|
| **json_interpretation (primary)** | 576 | 0.559 | 0.568 | **+0.009 (−0.021, +0.039)** |
| interpretation | 599 | 0.607 | 0.612 | +0.005 (−0.010, +0.020) |
| classification | 412 | 0.470 | 0.486 | +0.017 (−0.007, +0.040) |
| rhythm | 183 | 0.709 | 0.722 | +0.013 (−0.011, +0.037) |
| **conduction** | 44 | 0.770 | 0.668 | **−0.102 (−0.198, −0.007)** |
| infarct / ischemia | 81 | 0.558 | 0.553 | −0.005 (−0.065, +0.057) |
| ALL, example-weighted | 2,031 | 0.578 | 0.584 | +0.006 (−0.005, +0.018) |

Endpoints (unpaired, all rows): LVEF 0.853 vs 0.858, AFib 0.756 vs 0.772, SHD 0.617 vs 0.656, ACS
0.505 vs 0.541 — every CI crosses zero; conduction unpaired 0.812 vs 0.871 (−0.059, CI −0.145…+0.023).
Control vs spectral, paired: +0.001 overall, +0.008 json, all within CI.

**Three-way, all 3,000 rows, example-weighted: champion 0.6598 · spectral 0.6630 · control 0.6598.
Macro over categories with n ≥ 20: 0.707 · 0.697 · 0.695.** Three models, one score.

**Decision.** Not accepted: no primary improvement, and the only category outside its CI is a
conduction *regression*. **Production stays `72g2pvq9`.** Both tokenizer candidates of this program
— the one that wins reconstruction fidelity by a wide margin and the one that wins the frozen-code
probe — produce reports the judge cannot distinguish from the champion's. The tokenizer's code
fidelity and its linear-probe content are, at this stage of the pipeline, not what the language
model's report quality depends on.

**What this program leaves behind:** a fixed reconstruction objective and decoder tail (real,
reproducible, cross-source); the finding that the bridge discards ~0.05 AUROC of endpoint content
(§9) — the one measured, untouched lever; three evaluation-pipeline hazards found and closed
(R12 test-label contamination, R13/R14 generation harness, R14b judge wrapper); a hardened, merged
codebase with 389 passing tests; and a clean negative result that closes "make the tokenizer
better" as the route to `json_interpretation` — the 0.560 vs 0.608 gap to production e4d lives in
the bridge/LLM/data stages, not the codes.

**Next (not launched from this program): (a) the R12-clean `x1_split` retrain so the endpoint probes
in `REPRODUCE.md`/Notion can be re-quoted honestly; (b) the bridge's endpoint-information loss
(§9) as a Stage-1 objective question; (c) the LLM-side `json_interpretation` gap.**

### 10.1a R12 contamination — effect measured: ≈ 0 (Sep 18, 00:47 UTC)
`x1_split_clean` (wandb `y5kfb18q`): the exact production recipe (2 ranks × 32, endp_weight 1.0,
sem_codebooks 2) with the 5,000 held-out ECGs **excluded** (`split_filter=train`, seed 42),
31,155 steps. Same probe harness, same 10,000-ECG patient-grouped sample (whose MHI half the
tokenizer has now never seen):

| | contaminated x1_split | **clean x1_split** |
|---|---|---|
| 62-label macro | 0.865 | 0.867 |
| LVEF ≤ 40 | 0.85 | 0.84 (0.81–0.88) |
| AFib-5y | 0.78 | 0.76 (0.73–0.79) |
| SHD | 0.69 | 0.70 (0.67–0.73) |
| ACS acute | 0.83 | 0.86 (0.80–0.90) |
| axis L / R | 0.85 / 0.92 | 0.84 / 0.92 |
| fidelity, dec_z8 manifest: windowed R-amp / bias / 15–40 rel | 0.486 / −0.461 / 0.813 | 0.494 / −0.464 / 0.829 |

Every difference is inside the seed noise measured in §7.2 (±0.01–0.03 on endpoints, ±0.001 on
macro). **The endpoint heads did not memorise the test labels in a way that inflated the probe**, and
the "held-out" fidelity rows were not inflated either. Consequence: hazard R12 stands as a design
defect and stays fixed, but the historical endpoint AUROCs (R4's "codes cap at LVEF 0.85 / AFib
0.78", the aux-loss program tables, the Notion tables) are **not materially wrong** and need a
footnote, not a retraction. The §6/§7 relative comparisons were already unaffected.

## 14. Tier 1 next-step experiments (Sep 18) — the bridge readout, the JSON readout, and Step C.1

Three cheap experiments proposed after the program closed (§13), run Sep 18 on the frozen champion
stack. All three are *readout* questions: none retrains a tokenizer or a bridge.

### 14.1 JSON readout — the champion's json_interpretation score was a truncation artifact

`json_interpretation` is 578 of the 3,000 s3000 rows (weight 0.25 in the fixed-weight headline). The
recorded protocol generates every row with `max_new_tokens 96` (Aug 22 harness default) and the
judge for this category is the **deterministic** `JSONInterpretationJudge` (no LLM call): a
prediction that does not parse as a JSON object scores **0.0**.

Diagnosis on the champion's recorded generations (`timeaxis_s3000_generations.csv`, 578 rows):

| | value |
|---|---|
| strict-parse rate, ground truth | 1.000 |
| strict-parse rate, champion generation | 0.723 |
| generations at the 96-token cap (≥ 95 tokens) | 28.7 % |
| parse-failing rows that are at the cap | **95 %** |
| parse-passing rows at the cap | 3.3 % |
| ground-truth JSON longer than 96 tokens | 20.8 % (max 205) |
| recorded per-row score = 0 | 27.7 % |

So 27.7 % of the JSON rows score zero because the answer was cut mid-string, not because the model
was wrong; the ground truth itself does not fit in 96 tokens one time in five. Every arm ever judged
under this protocol (e4d, x1_split, time-axis, spec01v2, l1v2) carried the same handicap, so the
§12/§13 *relative* verdicts are unaffected, but the absolute json score (0.56) is not the model's.

Three arms on the frozen champion 72g2pvq9, scored with the judge repo's own `JSONInterpretationJudge`
in-process (`scripts/judge_json_local.py`; the in-process scorer reproduces the recorded 578 per-row
scores exactly, max |Δ| = 0.0000, so the pairing is against the recorded judge and no re-judge noise
enters), paired bootstrap over the 578 rows:

| arm | what changes | parse rate | mean score | Δ vs recorded (95 % CI) | zero-score share |
|---|---|---|---|---|---|
| recorded champion (96 tokens) | — | 0.723 | 0.560 | — | 27.7 % |
| **B. deterministic repair** of the recorded outputs (close open string / brackets, drop dangling pair) | post-processing only, no regeneration | 1.000 | **0.680** | **+0.120 (0.103 – 0.137)** | 0.2 % |
| A. regenerate at 256 tokens | decoding cap | 0.946 | **0.726** | **+0.166 (0.140 – 0.194)** | 5.0 % |
| C. regenerate at 256 tokens + `force_json` (decoder's own `JsonMustCloseProcessor`: EOS masked while braces are unbalanced) | decoding cap + constraint | 0.946 | 0.726 | +0.166 (identical to A) | 5.0 % |

Arm B alone lifts the category by +0.12 with the CI far from zero, and it is free at inference. The
decoder already ships a task-aware `json` decoding profile (196 tokens, `force_json=True`,
`models/decoder/medgemma_decoder.py` `_decoding_profile`) that the judge harness bypasses by passing
an explicit 96-token cap and `force_json=False`; arms A/C test whether letting the model finish beats
repairing what it was cut off from.

**A wins.** Regenerating at 256 tokens (greedy, otherwise identical) drops the raw-parse failure rate
from 27.7 % to 5.4 % and lifts the paired score **+0.166 (95 % CI 0.140–0.194)** — the largest of the
three arms, about 40 % more than post-hoc repair (arm B, +0.120) recovered from the same 96-token
outputs. **Arms A and C are byte-identical** (same MD5): with 256 tokens of headroom the model closes
its own JSON before proposing EOS on every row but one at the cap (99.7 % finish under 250 tokens), so
the `force_json` constraint never had an unbalanced-brace EOS to block — it is provably a no-op at this
budget, not a null result. Of arm A's remaining 5.0 % zero-score rows, 96.8 % are genuine model errors
(duplicate/malformed keys) rather than truncation (only 0.3 % of all 578 rows are still at the 256
cap). **Conclusion: the fix is a one-line decoding-cap change** (96 → ≥256 tokens for
`json_interpretation`, or route through the decoder's existing `json` profile), not a repair
post-process and not constrained decoding. This is a readout fix only — no retraining, and it applies
identically to every model in this program (all were judged under the same 96-token protocol, so the
§12/§13 relative verdicts are still valid; only the absolute json number for every arm was
undercounted by roughly this margin).

### 14.2 Bridge readout — the 32 query tokens the LLM reads carry no more endpoint information than the pooled bridge; the loss happens in the bridge, identically for all three tokenizers

§9 measured the bridge on its *pooled* output (ETC mean). What MedGemma actually sees is the 32
Q-Former query tokens. `probe_bridge.py --repr query32_meanmax` (mean ‖ max over the 32 tokens,
1536-d, same patient-grouped 10,000-ECG sample, same ridge probe, seed 0) for the three Stage-1
bridges. AUROC with 95 % bootstrap CI:

| tokenizer | representation | 62-label macro | LVEF ≤ 40 | AFib-5y | SHD | ACS acute |
|---|---|---|---|---|---|---|
| champion x1_split | codes (8 quantizers, frozen) | 0.865 | 0.85 (0.81–0.88) | 0.78 (0.75–0.81) | 0.69 (0.66–0.73) | 0.83 (0.77–0.88) |
| champion x1_split | pooled bridge (ETC mean, 768-d) | 0.879 | 0.79 (0.74–0.83) | 0.73 (0.70–0.76) | 0.66 (0.63–0.70) | 0.84 (0.79–0.89) |
| champion x1_split | **32 query tokens the LLM reads** (mean‖max, 1536-d) | 0.864 | 0.79 (0.75–0.83) | 0.70 (0.66–0.73) | 0.64 (0.61–0.68) | 0.86 (0.81–0.90) |
| spec01v2 | codes (8 quantizers, frozen) | 0.867 | 0.87 (0.85–0.90) | 0.77 (0.74–0.80) | 0.71 (0.67–0.74) | 0.82 (0.77–0.87) |
| spec01v2 | pooled bridge (ETC mean, 768-d) | 0.887 | 0.82 (0.78–0.86) | 0.73 (0.70–0.76) | 0.66 (0.63–0.69) | 0.84 (0.78–0.89) |
| spec01v2 | **32 query tokens the LLM reads** (mean‖max, 1536-d) | 0.872 | 0.82 (0.78–0.85) | 0.71 (0.67–0.74) | 0.66 (0.63–0.69) | 0.81 (0.75–0.86) |
| l1v2 (tail-only control) | codes (8 quantizers, frozen) | 0.879 | 0.85 (0.81–0.88) | 0.77 (0.74–0.80) | 0.71 (0.67–0.74) | 0.84 (0.79–0.89) |
| l1v2 (tail-only control) | pooled bridge (ETC mean, 768-d) | 0.883 | 0.80 (0.76–0.84) | 0.72 (0.69–0.76) | 0.67 (0.63–0.70) | 0.86 (0.81–0.90) |
| l1v2 (tail-only control) | **32 query tokens the LLM reads** (mean‖max, 1536-d) | 0.870 | 0.79 (0.75–0.82) | 0.68 (0.64–0.71) | 0.64 (0.60–0.68) | 0.84 (0.79–0.88) |

Reading (identical pattern for all three tokenizers, so this is a property of the bridge recipe, not
of any tokenizer):

- **Codes → pooled bridge** loses **LVEF ≤ 40 −0.05 to −0.06** and **AFib-5y −0.05** (AFib CIs
  disjoint for all three; LVEF CIs disjoint for spec01v2, overlapping by 0.02 for the other two),
  while the 62-label diagnostic macro *rises* (+0.01) and ACS is flat.
- **Pooled bridge → 32 query tokens** loses nothing further on LVEF and a further **−0.02 to −0.04
  on AFib / SHD** (inside the CIs). The macro drops back to the codes' level.
- So the endpoint information the champion cannot express in text (LVEF 0.85 → 0.79, AFib
  0.78 → 0.70 at the LLM's input) is **already gone at the bridge's pooled output**; the query
  tokens are not a second bottleneck. The bridge is trained on report text only (Stage-1 next-token
  objective), and report text does not encode LVEF / 5-year AFib, so the Q-Former learns to keep
  what the reports name (diagnostic labels: macro up) and discard what they do not.
- This makes the July finding (`e4d aux bridge heads`: aux BCE heads on the pooled Q-Former vector)
  the right lever again, now with a clean measurement to gate it: a bridge whose *query tokens*
  probe at the codes' LVEF 0.85 / AFib 0.78. Tokenizer-side work (this whole program) cannot move
  this number — all three tokenizers land at the same place after the bridge.

Artifacts: `analysis/tokenizer_probe/probe_QUERY32_{CHAMPION,SPEC01V2,L1V2}.json`,
`logs/probe_query32_*.log`.

### 14.3 Step C.1 (q64) — Stage-1 was finished on Aug 25 and never taken to Stage-3

`jzzwnanq` (config identical to the champion's Stage-1 except `num_query_tokens 64`): 10/10 epochs,
next-token acc 0.891, R@5 0.776, tail@5 0.077. No Stage-3 was ever launched on it. Launched Sep 18:
`config/llm_finetuning/medgemma/q64_x1split_cb8_timeaxis_retrain.yaml` (champion recipe, three
changes: Stage-1 path, `num_query_tokens 64`, accum 24 on 2 GPUs = effective batch 768), wandb
**gfmrrw6d**, GPUs 0,1. Judge vs 72g2pvq9 on s3000 with the training-template harness when it lands
(~2 days), and — given §14.1 — the json category should be compared under *both* the recorded
96-token protocol and the repaired/256-token protocol.
