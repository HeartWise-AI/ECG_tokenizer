# Adversarial review — "the objective is the surviving lever" (FIDUCIAL_FIDELITY.md)

**Reviewer:** Fable (read-only; CPU checks only). **Date:** 2026-09-09.
**Claim under review:** the fine-grain reconstruction deficit (R-amp rel err 0.57, 15–40 Hz 0.80, 40–125 Hz > 1.0) is caused by the plain point-wise reconstruction objective, and a multi-scale STFT/spectral loss will fix it.

Note on file paths in the brief: `models/conv_encoder.py`, `models/decoders/`, `models/quantizers.py` do not exist. The relevant code is all in `/volume/ECG_tokenizer/models/ecg_tokenizer_wrapper.py` (`Residual_Conv_Encoder` L67–116, `ECG_Tokenizer_Quantizer` L778–830, `Conv_Decoder` L832–876), `ScalableEncoder` in `/volume/ECG_tokenizer/scripts/train_tokenizer_aux.py` (L~97–125), and `BigDecoder` in `/volume/ECG_tokenizer/scripts/train_big_decoder.py` (L30–56).

---

## 0. Verdict summary

| # | Question | Verdict on the claim | One-line reason |
|---|---|---|---|
| 1 | Architectural capacity | **WEAKENED** | The production decoder tail (`Upsample(nearest,2)` → `ConvTranspose1d(k=2,s=2)`) forces `y[4k+2]==y[4k+4]` and `y[4k+3]==y[4k+5]` exactly (1,268 free values per 2,500 samples), a clean passband of ≈32 Hz, and zero-order-hold images at 63.4 ± f Hz. Projecting the **original** signal onto that structure alone gives 40–125 Hz rel err **1.40**, R-amp **0.17**, 15–40 Hz **0.36** — the ">1.0 hallucination" is reproduced with no encoder at all. The big-decoder "null" is uninformative: undertrained (3,750 steps, worse broadband RMSE than the 42K decoder it was meant to dominate), MSE not spectral, PSA input to an mV-trained encoder. |
| 2 | Encoder path separability | **WEAKENED (not separated by existing evidence; partially supported)** | `dec(h) ≈ dec(z8)` is a tautology of joint VQ training (commitment loss pulls h onto the codebook), not evidence that h is the bottleneck. A ridge/GBM readout from the frozen local codes recovers per-beat \|R\| at rel err **0.29–0.31** (r = 0.67) vs decoder raw **0.52–0.58**, decoder linearly calibrated **0.33**, constant predictor **0.40**, architectural floor **0.17**. So ≈ half of the headline 0.57 is decoder-side shrinkage bias (objective-fixable, or trivially calibratable); the other half is information absent from h/z (codes carry only ±24 ms of R timing inside a 122 ms step). A spectral loss on the decoder will plausibly reach ≈0.30 and stop. Neither arm of the elimination ever varied the objective, so the claim is untested. The one competitor I could check for free — **bitrate** — is now also null: `x2_depth16` (16 codebooks, same L1 recipe) is *worse* on the same ECGs (R-amp 0.649 vs 0.583, §4), which does strengthen the "objective, not rate" reading. |
| 3 | Metric validity | **REFUTED for 40–125 Hz; R-amp metric is confounded** | 40–125 Hz holds **2.2 %** of original power; 85–125 Hz is a flat white-noise floor; the single worst error bin is **60.0 Hz mains hum**; low-passing the recon at 40 Hz *improves* global rel RMSE (0.670 → 0.660). A spectral loss weighting that band trains the model to reproduce hum, noise and the decoder's own images. R-amp is a single-sample, lead-II-only, pooled per-beat MAE that conflates bias, timing and amplitude; the raw decoder scores **worse than a constant** (0.56 vs 0.40), and 94 % of the error is signed under-shoot (bias −0.555). 15–40 Hz is legitimate but architecture-capped (floor 0.36; decoder recon/orig energy falls to 0.08 at 27–30 Hz). |
| 4 | Downstream path | **UNSUPPORTED** | The decoder is not in the LLM path (Q-Former/ETG bridge consumes `indices`; continuous bridge consumes pre-quant h). A decoder-only spectral retrain changes the LLM input by exactly zero. The frozen-code probe already puts voltage criteria at 0.88–0.91 (RaVL>11 mm 0.905, SV1+RV5/6>35 mm 0.884), LBBB/RBBB/QS/R-complex ≥ 0.95; the weak labels are **T-wave inversions 0.72–0.77, ST depressions 0.79, LAE 0.77, "regularly irregular" 0.71** — low-frequency (0.5–8 Hz) morphology and rhythm timing, which a high-band-weighted spectral loss would *de-prioritise* at fixed bitrate. "Half the R-wave voltage does not survive the encoder" is not the mechanism behind the json_interpretation gap. |
| 5 | Time-axis alternative | **Not testable on frozen h; plausibly relevant only end-to-end** | For fidelity, the axis matters only through what a retrained encoder+codebook can express (channel-major RVQ must learn 82-d whole-profile codewords for every beat phase; time-major codes local phase/amplitude natively). The existing "time-slice gate" measured probe AUROC on k-means'd frozen z (0.82–0.84 vs 0.865 continuous), not waveform fidelity. Its real value is temporal addressability for the LLM, which is a separate question. |

**Bottom line:** the claim is not refuted — and the depth-16 null (§4) removes bitrate as a rival — but the evidence offered for it does not discriminate it from the decoder tail, and the headline metrics that motivated it are ≈ half bias and one-third artifact. Run the decoder-only spectral arm first (hours), *with the corrected metrics and a non-degenerate decoder tail*, and read it against the 0.29–0.31 readout ceiling. Do not spend days on an end-to-end spectral retrain until that number is in hand, and never judge it on reconstruction alone.

---

## 1. What I measured (CPU, x1_split production checkpoint)

Scripts: `/tmp/claude-0/-volume-ECG-tokenizer/1175247b-a14a-4385-ac06-706e490fb8b9/scratchpad/cpu_probe.py`, `cpu_probe2.py` (encodings cached in `enc_cache_1200.npz`). Data: last 1,200 rows of `output/mhi_mv_manifest.parquet` (`npy_path` × 0.00488 — the trainer's exact representation), 13,718 lead-II beats from 1,181 ECGs.

Sanity: my `probe_fiducial_fidelity.metrics` on dec(z8) = rel RMSE 0.670 / r 0.739 / bands 0.613, 0.658, 0.811, 1.273 / R-amp 0.569 / ST 0.057 — matches the doc's manifest row (0.673 / 0.565 / 0.813 / 1.254). The finding reproduces; my disagreement is with the interpretation.

### 1a. Decoder output structure (item 1)
```
Conv_Decoder(82): 82 -ConvT(k4,s2,p2)-> 162 -GELU-> nearest×2 -> 324 -ConvT(k4,s2,p8)-> 634 -GELU-> nearest×2 -> 1268 -ConvT(k2,s2,p18)-> 2500
```
- Each output sample depends on exactly 2 latent steps (≈244 ms) — receptive field is *not* the limit.
- Final `nearest×2` followed by a non-overlapping `k=2,s=2` transposed conv ⇒ within every 4-sample block the pattern is `[W0·y, W1·y, W0·y, W1·y]`. Verified on the real checkpoint: `max|r[4k+2]-r[4k+4]| = 0.0`, `max|r[4k+3]-r[4k+5]| = 0.0` (vs 0.50 between adjacent samples). Effective free values: 634 × 2 = 1,268 for 2,500 samples.
- Consequence: the 634-position grid is a 63.4 Hz zero-order hold. Clean passband ≈ 31.7 Hz. Above that, output exists only as ZOH images (63.4 ± f) and a 2-sample alternation.
- Measured recon/orig energy ratio by band (dec(z8)): 0.5–2 Hz 0.63 → 8–10 Hz 0.48 → 15–18 Hz 0.28 → 24–27 Hz 0.11 → **27–30 Hz 0.08** → then *rising* 36–40 Hz 0.27, 40–45 Hz 0.58 (images). Error/orig ≥ 0.96 from 30 Hz up.
- Fine 40–125 Hz bins: recon/orig 1.02–1.16 at 45–55 Hz and 1.24–1.33 at 70–80 Hz (images of 8–15 Hz QRS energy around 63.4 Hz), 0.24 at 60–65 Hz (ZOH null), 0.12–0.34 at 85–125 Hz. That is a structured artifact spectrum, not "hallucinated fine grain".
- **Architectural floor:** project the *original* signal onto the pair-identity constraint (MSE-optimal pair means): rel RMSE 0.238, **R-amp 0.174, 15–40 Hz 0.361, 40–125 Hz 1.396**, ST 0.001. The 40–125 > 1.0 finding is fully reproduced with perfect information and no encoder.
- For scale: low-passing the original at 32 Hz alone costs R-amp 0.111 / 15–40 Hz 0.252; at 25 Hz, 0.176 / 0.455.
- `Conv_Decoder(164)` removes the last `nearest×2` (`ConvT(k2,s2,p40)` acts on an overlapping-conv output): no identity constraint (min-over-offset max diff 0.50). Both res-164 arms used this decoder. Their 40–125 Hz drop (1.55 → 1.03/1.06) is therefore a **decoder-tail change**, not "grid density" as the addendum says; the arms confounded encoder resolution with decoder architecture.
- `BigDecoder` keeps the same tail but the 3×k7 refine convs (RF 19 samples = 76 ms) break the identity (post-refine diff 0.005 at init).

### 1b. Big-decoder arm (item 1/2)
`train_big_decoder.py`: `loss = nn.functional.mse_loss(dec(z), x)` (L106) — **MSE**, not L1, not spectral. Trained on frozen **z8** (not h), 80,000 `waveform_path_psa` ECGs × 3 epochs / bs 64 = **3,750 steps**, while the frozen encoder was trained on mV (the probe's own `--representation` help text calls PSA→mV-encoder "a ~2x amplitude mismatch"). Result (`fiducial_fidelity_bigdec.json`, PSA eval, n=1000): bigdec_z8 rel RMSE **0.698 vs 0.682** for the 42K `Conv_Decoder` on the same eval; 0.5–4 Hz 0.659 vs 0.630; 4–15 Hz 0.692 vs 0.663; 15–40 Hz 0.802 vs 0.800; R-amp 0.551 vs 0.573; 40–125 Hz 1.003 vs 1.552. A 24× decoder that ends *worse* than the tiny one on broadband fidelity did not converge; its "null" cannot be read as "decoder capacity is not the lever", and since it never used a spectral loss it was not a test of the objective hypothesis either. The only thing it demonstrates is that once the identity constraint is broken, an MSE-optimal decoder outputs ≈ nothing above 40 Hz (1.003 ≈ "recon band is empty").

### 1c. R-amplitude decomposition (items 2, 3)
Lead II, test split 4,136 beats / 355 ECGs (ECG-grouped), mean |R| 0.674 mV, CV 0.65.

| readout of \|R\| per beat | rel err (probe formula) | r |
|---|---|---|
| constant = train mean / median | 0.404 / 0.385 | — |
| decoder value at original peak index (the doc's metric) | **0.559** | 0.48 |
| decoder max within ±20 ms (timing-tolerant) | 0.517 | 0.48 |
| decoder windowed, linearly calibrated (gain 0.69, +0.46 mV) | **0.327** | 0.48 |
| ridge on local z window (3 steps × 128, quantized codes) | **0.307** | 0.67 |
| GBM on same z window | 0.287 | 0.61 |
| ridge / GBM on local h (pre-quant) | 0.297 / 0.290 | 0.68 / 0.57 |
| architectural floor (perfect info through decoder structure) | 0.174 | — |

- Signed bias: mean(|rec@pk| − |true|)/mean|true| = **−0.555** (windowed −0.506). The recon renders R peaks at roughly half height. Recon peak offset: |Δ| mean 2.1 samples (8 ms), P(|Δ| ≥ 2) = 0.58.
- Codes' knowledge of sub-step R phase (GBM from local z): r = 0.55, MAE **24 ms** vs 31 ms for a constant — i.e. the codes locate the R peak only to ≈ ±24 ms inside a 122 ms step.
- Per-ECG mean |R| from the full flattened z (10,496-d, n≈830 train): rel err 0.383 vs constant 0.402; the decoder's per-ECG mean |R| has r = 0.67 with truth but rel err 0.55 — again bias-dominated.

Reading: **≈ 45 % of the headline R-amp error is shrinkage bias**, the classic point-wise-loss response to positional uncertainty (L1 → conditional median of a peak whose location is uncertain by ±24 ms ⇒ a broad, low peak). That part *is* objective-caused and would be removed by a phase-tolerant loss — or by a one-line calibration. The remaining ≈ 0.30 (vs 0.17 floor) is information the codes do not carry linearly or via a 384-d GBM, and no decoder-side loss can create it.

### 1d. Band power of the original (item 3)
0–0.5 Hz 6.3 %, 0.5–4 Hz 45.5 %, 4–15 Hz 36.3 %, 15–40 Hz 9.7 %, 40–60 Hz 0.76 %, 60–90 Hz 0.71 %, 90–125 Hz 0.78 %. The 85–125 Hz bins are flat (10.5–11.5 × 10⁻⁴ of total per 5 Hz bin) = white noise; top error bins ≥ 40 Hz are 60.0, 40, 47, 48, 52 Hz. The signal-to-noise structure of the original already tells you a loss that matches this band is matching noise and hum.

Note also that the reconstruction is poor **everywhere**, not just in fine grain: error/orig energy is 0.31 at 0.5–2 Hz, 0.44 at 2–4 Hz, 0.50 at 4–6 Hz. The absolute error budget is dominated by the 0.5–15 Hz bands (82 % of power). The rise of relative error with frequency is what any rate-limited point-wise codec does (reverse water-filling): the smallest-variance components are zeroed first. "The loss is severe exactly where clinical fine grain lives" is true but not specific — it is severe where the *energy* is small.

### 1e. Loss actually used
`train_tokenizer_aux.py`: `rec = (recon - sig).abs().mean()`; `loss = rec + 1.0 * cmt + aux_weight * (...)`. This is **L1/MAE**, not "plain MSE" as Addendum 2 says (goal.md has it right). Immaterial to the thesis but the doc should be corrected; L1's median optimum shrinks uncertain peaks *more* than MSE's mean would.

---

## 2. Item-by-item

### Item 1 — Architectural capacity: WEAKENED
- Receptive field / non-linearity: adequate (2 latent steps per output sample, 2 GELUs; QRS fits in one step).
- Hard cap: yes. The decoder cannot represent 32–125 Hz content except as ZOH images and a 2-sample alternation, regardless of loss. Its clean passband (< ~32 Hz) sits *inside* the 15–40 Hz band the doc treats as the fine-grain target; the perfect-information floor is 15–40 Hz 0.36 and R-amp 0.17.
- Max frequency it could produce "in principle": the 63.4 Hz grid Nyquist ≈ 31.7 Hz cleanly; anything above is artifact. A spectral loss applied to *this* decoder would push it to satisfy 30–40 Hz magnitude targets through the alternation degree of freedom, i.e. more artifacts.
- Big decoder: architecture is fine (refine convs remove the constraint) but the run is undertrained and off-representation; treat its null as void. Its 40–125 → 1.00 supports the imaging explanation, not the objective one.
- Any spectral-loss experiment must first replace the tail (overlapping `ConvT k=4` at every stage, or PixelShuffle + a final k≥7 smoothing conv). Otherwise the arm is null by construction, exactly like the pool-only res-164 arm was.

### Item 2 — The encoder path: NOT SEPARATED (partially supported)
- Why the existing evidence is circular: the encoder is trained through the RVQ with `commitment_weight=0.25` plus `1.0 × commit` in the trainer; h is optimised to sit on the codebook. `dec(h) ≈ dec(z8)` is what joint training produces whether or not the codebook is the binding constraint. The doc's "acquits the quantizer a third time" rests on this; two of the three acquittals are the same measurement. The one non-circular piece — the z1→z8 curve — is **unsaturated** (R-amp 0.97 → 0.91 → 0.74 → 0.57; 15–40 Hz 0.99 → 0.88 → 0.80), which *looked* like bitrate was binding. It is not: `x2_depth16` (never run through the fiducial probe before) is worse on every column (§4). Reading the two together: extra residual levels help a fixed encoder decode what it already encodes, but a retrained encoder given twice the bits under the same L1 objective does not put more fine grain into h. That is consistent with the objective hypothesis — it is the strongest single piece of evidence for it, and the doc does not currently cite it.
- What would separate "objective" from "encoder discarded it": train a decoder on the **frozen** encoder's h (and separately on z8), with the objective as the only variable, to convergence, with a non-degenerate tail, in the mV representation. If R-amp (windowed, and bias-corrected) falls well below the ≈0.30 readout ceiling, the information was in h and the objective was the cause; if it lands at ≈0.30, the objective only removes shrinkage and the deficit is upstream (encoder + rate).
- `train_big_decoder.py` used L1? No — MSE. Neither is a test of the objective hypothesis; the elimination series therefore did *not* include the objective as a varied factor, which makes "objective is the only survivor" an argument from exclusion over an incomplete set (the decoder tail was not eliminated; bitrate now is, per §4).
- Recommendation: **(a) then (b)**, with (a) read against the readout ceiling and (b) gated on code-side metrics (§3).

### Item 3 — Metric validity: 40–125 Hz REFUTED; R-amp confounded; 15–40 Hz partially valid
- `metrics()` (probe L52–94): bands are rFFT masks over the full 10 s, pooled RMS over all ECGs × leads (so high-amplitude ECGs dominate); R-amp is `mean|rec[pk]−sig[pk]| / mean|sig[pk]|` on **lead II only**, at the **single original peak sample**, unsigned, averaged per ECG then over ECGs. It cannot distinguish (i) a shrunk peak, (ii) a correct-height peak shifted by 1–2 samples, (iii) missing amplitude information. My decomposition: (i) dominates.
- 40–125 Hz: denominator is 2.2 % of signal power and mostly noise/hum; numerator is decoder imaging. A loss that forces this band to match trains hum + noise reproduction. **Drop it**, or replace with 40–60 Hz excluding 58–62 Hz and report it as a diagnostic, never as a target.
- Defensible weighting for ECG: diagnostic band 0.05–150 Hz (AHA) is a *recording* spec; QRS energy is overwhelmingly < 40 Hz (here 15–40 Hz = 9.7 % of power, > 40 Hz = 2.2 %). If a multi-scale STFT loss is used, weight by log-magnitude with windows 32–256 samples (128 ms–1 s) and **do not up-weight > 40 Hz**; consider a 0.5–40 Hz band-limit on both signal and recon before the spectral term so mains and noise never enter the target.
- Replace the fiducial metric with: windowed (±20 ms) R amplitude, signed bias, peak offset, *and* a code-side readout probe (ridge/GBM from local z → |R|, currently 0.29–0.31). The latter is the only one of these that says anything about what the LLM can see.

### Item 4 — Interaction with the downstream goal: UNSUPPORTED
- Causal path: the LLM reads codes (or pre-quant h on the continuous bridge). The `Conv_Decoder` is never executed at LLM train or inference time. Only an end-to-end retrain changes the codes, and then the question is what the encoder chooses to spend 128 × 72 bits on.
- Evidence that fine grain is not the LLM's bottleneck: frozen-code probe on x1_split — voltage criteria 0.88–0.91, LBBB 0.95, RBBB 0.97, QS V1–V3 0.96, R V5–V6 0.96, Q waves 0.83–0.95, LVH 0.87. Weakest: regularly irregular 0.71, T-wave inversion inferior/septal/lateral/anterior 0.72–0.77, LAE 0.77, PAC 0.77, ST depressions 0.79, ST upsloping 0.80. These are P/T/ST features living at 0.5–8 Hz plus beat-to-beat timing.
- Risk: a spectral loss with any high-band emphasis reallocates rate from those bands into QRS sharpness; at fixed bitrate this is zero-sum. ST abs err (0.047–0.057 now) and T-wave labels are the first casualties to watch.
- Guardrails for any objective change: keep the aux heads and `sem_codebooks=2`; gate on (1) 77-label probe macro AUROC (0.865 reference) **and the per-label T-inversion / ST-depression / LAE rows**, (2) the four endpoint probe AUROCs, (3) code-side R-amp readout (0.31 reference), (4) low-band (0.5–15 Hz) recon error must not regress, (5) short Stage-3 + judged subset before any claim (the depth-2 lesson). Report each AUROC to 2 d.p. with a 95 % CI.

### Item 5 — Time-axis alternative
- Current quantizer: `ResidualVQ(dim=82, implicit_neural_codebook=True)` over `(B,128,82)` — 128 channel-tokens, each an 82-step time profile quantized by 8 residual codebooks of 512. A codeword is a whole-10-s template for one channel; sub-step phase of a beat must be expressed by the sum of 8 such templates. A time-major quantizer (`dim=128` over 82 slices) makes position implicit in the token index and lets codes spend bits on local morphology/amplitude — architecturally more natural for exactly the fine grain in question.
- But this cannot be evaluated on frozen h (same joint-training tautology as item 2): h was shaped by the channel-major codebook. The time-slice gate (`time_slice_quantization_gate.json`) k-means'd frozen z along time and measured probe AUROC (0.82–0.84 vs 0.865 continuous) and latent MSE — not waveform fidelity. So "time-major gate passed" says nothing about R-amp.
- Where it plausibly matters: temporal addressability for the LLM (which beat, which segment) and per-step local features — the same low-frequency, per-beat features (T inversion, ST, PAC) that are the actual weak labels. That is a better-motivated end-to-end arm than a high-band spectral loss, and it should be tested with the same code-side gates.

---

## 3. Recommended experiment design (cheapest decisive test first)

**Step 0 — fix the instrument (hours, no GPU).** Extend `probe_fiducial_fidelity.py` with windowed R-amp, signed bias, peak offset, per-band recon/orig energy ratio, and the code-side readout probe (ridge on local z → |R|, and → sub-step phase). Drop 40–125 Hz as a target. Add a decoder-output structure assert (pair identity) so nobody reads imaging artifacts as hallucination again. Re-run on x1_split, x1_w128, x1_res164n, x2_depth16 (CPU is fine — 1,200 ECGs ≈ 3 min).

**Step A — decoder-only objective bake-off on the FROZEN x1_split encoder (1 GPU, hours).**
- Inputs: frozen h and frozen z8, mV manifest rows (never PSA), eval rows excluded.
- Decoder: non-degenerate tail (BigDecoder's `refine` is acceptable; better: five overlapping `ConvT(k=4,s=2)` stages + final `Conv1d(k=7)`), identical across arms.
- Arms: L1 (control — also fixes the undertrained big-decoder confound), MSE, L1 + multi-scale log-STFT (windows 32/64/128/256, 0.5–40 Hz band-limited targets), L1 + fiducial regression (R-amp and ST level at original fiducials as auxiliary decoder loss).
- Train each to the production sample count (≥ 30k steps at bs 32), same LR schedule.
- Read-out: windowed R-amp and bias, 15–40 Hz, 0.5–15 Hz (must not regress), ST abs err.
- Decision rule (pre-registered): if the spectral or fiducial arm gets windowed R-amp ≤ **0.25** on h, information was in h and the objective is the cause → proceed to Step B expecting transfer. If it plateaus at ≈ **0.30** (the readout ceiling) — my prediction — the objective only removes shrinkage; the deficit is upstream and Step B must be justified by bitrate/encoder arguments, not by this table.

**Step B — end-to-end (days), only if Step A clears 0.25 or a code-side argument exists.** Retrain with the winning objective *plus* aux heads, same recipe; gate exclusively on the §2/Item 4 guardrails and a short Stage-3 + judged subset. Do not re-run a bitrate arm: depth-16 is already null on fidelity (§4) and ties on endpoints (REPRODUCE.md), so more bits under the same objective is closed.

**Do not:** train a spectral loss against the existing `Conv_Decoder(82)` tail; weight > 40 Hz; evaluate in PSA; or accept any reconstruction-metric win without the code-side probes.

---

## 4. Depth-16 (bitrate) check — the arm the elimination skipped

`checkpoints/x2_depth16/tokenizer_aux_final.pt` (same 6M encoder, 16 × 512 codebooks = 2× bits/token, `sem_codebooks=0`, step 62,784, mV). Fiducial probe on the same 400 cached held-out mV ECGs, both checkpoints side by side (`scratchpad/depth16_probe.py`):

| arm | rel RMSE | r | 0.5–4 | 4–15 | 15–40 | 40–125 | R-amp | QRS RMSE | ST |
|---|---|---|---|---|---|---|---|---|---|
| x1_split (8 cb) dec(h) | 0.695 | 0.741 | 0.645 | 0.676 | 0.766 | 1.793 | 0.490 | 0.295 | 0.067 |
| x1_split (8 cb) dec(z8) | **0.656** | 0.738 | **0.592** | **0.651** | **0.801** | 1.439 | **0.583** | **0.299** | 0.057 |
| x2_depth16 dec(h) | 0.714 | 0.669 | 0.651 | 0.715 | 0.813 | 1.503 | 0.605 | 0.322 | 0.069 |
| x2_depth16 dec(z16) | 0.709 | 0.673 | 0.646 | 0.714 | 0.822 | 1.388 | 0.649 | 0.327 | 0.065 |

Doubling the bitrate under the same L1 objective is **worse on every fidelity column**, including the unquantized path — the retrained encoder did not put more fine grain into h when given twice the bits. Caveats: `sem_codebooks=0` and a single-GPU run, so it is a recipe change as well as a bitrate change; but as a test of "rate is the lever" it is a clean null. This is the best evidence in the repo *for* the objective hypothesis and belongs in the doc's elimination table.

Side observation from the same table: quantization is not quite free on the fiducial metric — dec(h) → dec(z8) costs R-amp 0.490 → 0.583 (0.492 → 0.573 in the doc) even as global RMSE improves. The decoder was trained on z, so dec(h) is mildly out-of-distribution; treat the 0.09 gap as an upper bound on quantization's cost to peak amplitude, not zero.

---

## 5. Specific corrections to FIDUCIAL_FIDELITY.md

1. "Plain MSE reconstruction" → L1/MAE (`(recon - sig).abs().mean()`).
2. Finding 2's 40–125 Hz "hallucinated energy" → withdraw; it is decoder zero-order-hold imaging (reproduced at 1.40 from the original signal alone) plus unreproduced 60 Hz hum and noise floor.
3. "R-peak amplitudes are off by ~49 % … half the R-wave voltage does not survive the encoder" → the decoder renders peaks at ≈ half height (bias −0.55); a linear readout of the frozen codes recovers |R| at rel err 0.31 (r = 0.67) vs 0.40 for a constant and 0.17 for the architectural floor. Roughly half the deficit is rendering bias, half is missing information.
4. Addendum 1's "grid density alone … removes the >40 Hz hallucination" → both 164 arms used `Conv_Decoder(164)`, which lacks the final nearest-upsample; the 40–125 Hz drop is a decoder-tail effect, confounded with resolution.
5. Addendum 2's "decoder capacity ×50 — null" → void: undertrained (3,750 steps; broadband RMSE 0.698 vs 0.682 for the 42K decoder), MSE, PSA-fed mV encoder.
6. "Quantization depth — codes ≈ z (again)" → the z1→z8 curve is unsaturated, which by itself does not eliminate bitrate; add the depth-16 row (§4: 2× bits, same objective, worse on every column) — that is the actual bitrate elimination, and it is the strongest pro-objective evidence available.
7. "The objective is the only surviving lever" → the objective was never varied; the decoder tail was not eliminated; and the doc's own probe shows the LLM-relevant weak labels are low-frequency morphology, not 15–40 Hz fine grain.
