# Evidence report: does a multi-scale spectral (STFT) loss restore high-frequency / transient / peak-amplitude fidelity in neural codecs — and for ECG?

**Claim under test.** "Switching from waveform-MSE/L1 to a multi-scale spectral (STFT L1 + log-magnitude) loss, optionally with high-band weighting, restores high-frequency / transient / peak-amplitude fidelity in neural codecs, and does so for biosignals (ECG/EEG/PPG) specifically."

**System under study.** 12-lead ECG, 10 s, 250 Hz, 2500 samples → conv encoder → 82 latent steps × 128 features → RVQ 8×512 → conv decoder. Loss = L1/MSE on the raw waveform + commitment + aux classification heads. Measured, n=1000 held out: **~57% relative R-peak amplitude error; ~80% relative error in 15–40 Hz; >100% relative error ("hallucinated energy") in 40–125 Hz; ~0.63 relative error in 0.5–4 Hz.** Temporal resolution ×2, encoder width ×4, decoder capacity ×50, and quantizer depth all failed; the **unquantized** encoder→decoder path is equally bad.

---

## 0. Verdict summary

| # | Claim | Verdict | Basis |
|---|---|---|---|
| 1 | **Multi-scale** spectral loss beats single-scale / none for HF + transients in neural codecs | **STRONG** | Yamamoto 2020 Tab 2: single-STFT MOS 1.36 → multi-res 4.06. DAC Tab 2: single-scale-mel → multi-scale-mel SI-SDR 7.68 → 9.12; "low-hop reconstruction is critical to … fast transients and high frequencies". DEMUCS Tab 3: removing MR-STFT from L1 costs PESQ 2.86 → 2.68 |
| 2 | Biosignal codecs use spectral losses, and that is what buys HF fidelity | **MODERATE.** The frequency-domain *family* is well supported; the specific "log-magnitude STFT" ingredient is not, and the exact ablation you want does not exist | LifWavNet (ECG): L1-only → L1+MR-STFT, ρ 0.633→0.723, HR err 0.95→0.52 bpm, HRV err 23.4→12.3 ms. NeuroRVQ (ECG): log-amp+temporal cuts val MSE 1.417→0.843 (−41%) — but the **circular phase term alone is twice as strong** (−80%). **LaBraM's own Fourier-vs-raw-waveform arm is a wash tilting to raw waveform.** No biosignal paper ablates spectral-vs-waveform loss against a peak-amplitude or band-resolved readout |
| 3 | 8.2 Hz frames / 0.197 bits-per-input-sample is not the cause | **STRONG for frame rate and bitrate; the residual risk is stride schedule / receptive field, not rate** | Working codecs run at Nyquist/frame ratios 160–5000× vs your 15×. SoundStream Tab III: 4× frame-rate change at fixed bitrate → ViSQOL 4.01/4.01/4.01. arXiv 2606.16969: the "6.25 Hz cliff" was a token-count config bug; codebook saturation and collision both null. **But** arXiv 2607.08545: strided downsampling causes 31–35% frequency-primitive alias collapse and learned bandwidths sit 10–35× above Δf = f_s/R — architecture-determined, loss-independent |
| 4 | Spectral loss **alone** suffices for transient sharpness / peak amplitude | **WEAK — and the magnitude-only version is actively contraindicated** | Wang 2021 Tab II: magnitude-STFT-only → **SI-SDR −9.09 dB**, worse than the unprocessed mixture, vs +4.22 dB for waveform-L1, while achieving the *best* magnitude spectrum. DAC: reconstruction-only → SI-SDR 9.12→1.07, buzzing, "has not learned to reconstruct phase". FreeGAN: all 5 vocoders lose UTMOS without a GAN; BigVGAN won't converge. Vocos oracle ablation: the bottleneck is **entirely phase**. Counter: DEMUCS, LifWavNet, NeuroRVQ, BioCodec all succeed GAN-free — but all keep a waveform term, and the two strongest add an explicit phase term |
| 5 | Reconstruction gains transfer to downstream discriminative quality of the codes | **WEAK. Explicit inversions in speech/vision; positive but uncontrolled in biosignals** | MagiCodec Tab 6+7: 100 Hz config wins **every** reconstruction metric and loses emotion accuracy 0.70 → 0.58. X-Codec: DAC has the best reconstruction, the **worst** ABX (33.2) and worst VALL-E WER (85.55). Semantic-VAE: vanilla VAE beats mel on all reconstruction metrics, 19% worse TTS WER. Counter: NeuroRVQ-ECG doubles HuBERT-ECG balanced accuracy on 43-class PTB-XL; your own aux-loss run moved code-probe LVEF AUROC 0.77 → 0.85 |
| 6 | Counter-evidence: spectral loss not helping / hurting / artifacts | **STRONG AND SPECIFIC** | log-magnitude (LSD) is the **worst** of ~20 magnitude losses tested (Braun & Tashev Tab 2: L1-on-linear-magnitude beats LSD by 0.21 PESQ / 1.14 dB SI-SDR) because log compression *down*-weights the high-energy bins where peaks live. FAME: unnormalized spectral targets **inherit** MSE's power weighting. MSS loss is 2.2× worse than a naive parameter MSE on percussive transients. Spectral loss on ODE data: "predicted amplitudes collapse … while spectral coherence remains high" |

### The one-paragraph answer

**Run the arm — but not the arm as specified.** The literature strongly supports moving the reconstruction objective into a **multi-resolution frequency domain**, and your elimination sequence has removed every competing explanation. It does *not* support the specific recipe in the claim. Three corrections, each with hard numbers behind it:

1. **Log-magnitude is the wrong headline ingredient.** In the only controlled 20-loss sweep, log-spectral-distance was the **worst** magnitude loss tested, because log compression amplifies low-energy bins and *de*-emphasises the high-energy bins where R-peaks live. And per FAME's Parseval derivation, an unnormalized L1/L2 on STFT magnitude reproduces exactly the power-weighting pathology you are trying to escape. **The mechanism that actually removes the pathology is per-band normalization with equal band weighting.**
2. **Phase, not magnitude, is the dominant term.** NeuroRVQ's own ECG numbers: circular phase loss −80% val MSE vs log-amplitude −41%. Vocos' oracle ablation shows magnitude is nearly trivial given true phase and phase is the worst-performing run in the paper given true magnitude. Wang et al. show a magnitude-only objective produces SI-SDR of −9.09 dB — worse than doing nothing — while achieving the best magnitude spectrum in the paper. A magnitude-only loss will make your band-error metric look better and could make your R-peak amplitude worse.
3. **Two of your three headline numbers have metric artifacts.** The >100% error in 40–125 Hz is very likely a near-zero-denominator artifact (documented and clamped in MBD); and a shift-tolerant magnitude loss will make an unaligned per-index R-peak amplitude metric look like a regression. Fix both before the run or the arm is unreadable.

**Recommended arm: multi-resolution, linear-frequency, per-band-normalized log-power spectral loss + circular (sin/cos) phase term + retained waveform L1, no GAN.** Gate the decision on code-probe AUROC, not on the band-error metric.

---

## 1. Neural audio codecs and vocoders: the loss ablations

### 1.1 The decisive number — multi-resolution vs single-resolution

**Yamamoto, Song & Kim, Parallel WaveGAN (arXiv 1910.11480), Table 2.** 24 kHz speech, identical generator, identical adversarial loss; the only change is the STFT-loss resolution set.

| Sys | Model | STFT loss | Adversarial | MOS |
|---|---|---|---|---|
| 1 | WaveNet (AR) | none | – | 3.61 ± 0.12 |
| 2 | ClariNet | L_s^(1) only | – | 3.88 ± 0.11 |
| 3 | ClariNet | L_s^(1)+L_s^(2)+L_s^(3) | – | **4.21 ± 0.09** |
| 4 | ClariNet | L_s^(1)+L_s^(2)+L_s^(3) | Yes | **4.21 ± 0.09** |
| 5 | Parallel WaveGAN | L_s^(1) only | Yes | **1.36 ± 0.07** |
| 6 | Parallel WaveGAN | L_s^(1)+L_s^(2)+L_s^(3) | Yes | **4.06 ± 0.10** |
| 7 | Recording | – | – | 4.46 ± 0.08 |

**+2.70 MOS, non-overlapping CIs, purely from making the spectral loss multi-resolution.** Resolutions: FFT/window/shift = 1024/600/120 (25 ms/5 ms), 2048/1200/240 (50/10 ms), 512/240/50 (10/2 ms). Note also Systems 3 vs 4: **the adversarial term added exactly nothing in copy-synthesis** (4.21 vs 4.21).

Canonical loss form (reused by EnCodec, SoundStream, DEMUCS, LifWavNet):
- `L_sc = ‖ |STFT(x)| − |STFT(x̂)| ‖_F / ‖ |STFT(x)| ‖_F` — spectral convergence, **linear** magnitude, globally normalized
- `L_mag = (1/N) ‖ log|STFT(x)| − log|STFT(x̂)| ‖_1` — log-magnitude
- `L_stft = L_sc + L_mag`; `L_aux = (1/M) Σ_m L_stft^(m)`; `L_G = L_aux + 4.0·L_adv`

Their stated mechanism: *"By combining multiple STFT losses with different analysis parameters, it greatly helps the generator to learn the time-frequency characteristics … Moreover, it also **prevents the generator from being overfit to a fixed STFT representation**, which may result in suboptimal performance in the waveform-domain."* And System 1 vs 3/6: WaveNet lost because it was conditioned on a band-limited 70–8000 Hz mel, *"while the other systems were able to **directly learn full-band frequency information via STFT loss**"*; listeners *"were unsatisfied with the high-frequency noise"* from WaveNet.

### 1.2 DAC / Improved RVQGAN (arXiv 2306.06546)

Reconstruction loss is **100% spectral, with no waveform term at all**: L1 on log-mel with windows **[32, 64, 128, 256, 512, 1024, 2048]**, mels **[5, 10, 20, 40, 80, 160, 320]**, hop = win/4. Weights: **mel 15.0**, feature-matching 2.0, adversarial 1.0, codebook 1.0, commitment 0.25. Waveform/phase fidelity comes entirely from the multi-period + complex multi-band multi-scale-STFT discriminators.

Table 2 (baseline top row: mel 1.09, STFT 1.82, ViSQOL 3.96, SI-SDR 9.12, bitrate efficiency 99%):

| Ablation | Mel ↓ | STFT ↓ | ViSQOL ↑ | SI-SDR ↑ | Bitrate eff ↑ |
|---|---|---|---|---|---|
| Baseline | 1.09 | 1.82 | 3.96 | **9.12** | 99% |
| **Recon loss: single-scale high-hop mel (80 mels, win 512)** | 1.10 | 1.87 | 4.01 | **7.68** | 99% |
| **Discriminators: none (reconstruction loss only)** | 1.13 | 1.92 | **4.12** | **1.07** | **62%** |
| Activation relu instead of snake | 1.17 | 1.81 | 3.83 | 6.92 | 99% |
| Latent dim 2 | 1.44 | 2.08 | 3.65 | 2.22 | 84% |
| 24 kbps instead of 8 | 0.73 | 1.62 | 4.16 | 13.83 | 99% |

Verbatim: *"We find that low-hop reconstruction is critical to both the waveform loss and the modeling of fast transients and high frequencies … we find significantly lower SI-SDR (7.68 from 9.12). Subjectively, we find that this model does much better at capturing certain sorts of sounds, such as cymbal crashes, beeping and alarms, and singing vocals."* And §3.5: *"using the lowest hop size of 8 improves modeling of very quick transients."*

**Two things a reviewer will hit you with, and they are fair:**
- **The effect on spectral metrics is tiny.** Multi-scale vs single-scale mel: STFT distance 1.87 → 1.82 (2.7% relative), mel 1.10 → 1.09, and **ViSQOL is better for the single-scale variant** (4.01 vs 3.96). The +1.44 dB is in SI-SDR — a *waveform* metric.
- **Effect ordering puts the loss change last.** Adversarial +8.05 dB SI-SDR ≫ snake activation +2.20 dB > multi-scale mel loss +1.44 dB. The loss change is the smallest of DAC's three levers.

Also from §3.5, directly relevant: *"EnCodec uses a similar loss formulation, but with … a fixed mel bin size of 64. We find that **fixing mel bin size leads to holes in the spectrogram especially at low filter lengths**."* At 250 Hz with a 32-sample window this would be crippling → use **linear** bins (§7.1). And DAC's metric section: *"STFT distance … We use window lengths [2048, 512]. **This metric captures the fidelity in higher frequencies better than the mel distance.**"*

### 1.3 EnCodec (arXiv 2210.13438)

`L_G = λ_t·ℓ_t + λ_f·ℓ_f + λ_g·ℓ_g + λ_feat·ℓ_feat + λ_w·ℓ_w`, with `ℓ_t = ‖x−x̂‖_1`; `ℓ_f = (1/|α||s|) Σ_i ‖S_i(x)−S_i(x̂)‖_1 + α_i‖·‖_2`, S_i = 64-bin mel, window 2^i, hop 2^i/4, **i = 5…11**, α_i = 1; weights **λ_t = 0.1, λ_f = 1, λ_g = 3, λ_feat = 3**. **The spectral term carries 10× the waveform term** — the most-copied ratio in the field, and a key λ anchor.

EnCodec also contributes the **loss balancer** (Eq. 5): `g̃_i = R·(λ_i/Σλ_j)·g_i/⟨‖g_i‖₂⟩_β`, so λ becomes "fraction of total gradient," decoupled from each loss's natural scale. Worth adopting given the mV-vs-PSA scaling hazards in this repo.

Discriminator ablation (Table 2) — note the inversion between waveform accuracy and perceived quality:

| Discriminator | SI-SNR | ViSQOL | MUSHRA |
|---|---|---|---|
| MSD+Mono-STFT | 5.99 | 4.22 | 62.91 ± 2.62 |
| MPD only | **7.35** | 4.24 | **60.7 ± 2.8** |
| MS-STFT + MPD | 6.55 | 4.34 | **79.0 ± 1.9** |
| MS-STFT only | 6.67 | **4.35** | 77.5 ± 1.8 |

An STFT-domain critic *alone* is enough. MPD-only has the best SI-SNR and the worst MUSHRA.

### 1.4 SoundStream (arXiv 2107.03312)

`L_G = λ_adv·L_adv + λ_feat·L_feat + λ_rec·L_rec` with **λ_adv = 1, λ_feat = 100, λ_rec = 1**, and
`L_rec = Σ_{s ∈ 2^6…2^11} Σ_t ‖S_t^s(x)−S_t^s(Ĝ)‖_1 + α_s Σ_t ‖log S_t^s(x) − log S_t^s(Ĝ)‖_2`, 64-bin mel, hop s/4, **α_s = √(s/2)**.

That α_s = √(s/2) is the only published per-scale weighting: the log-magnitude term is weighted **more** at longer windows (√32 ≈ 5.7 at s=64 up to 32 at s=2048).

**Table III is the cleanest frame-rate evidence in the literature** (§3):

| Strides (total) | Frame rate @24 kHz | Latency | N_q | ViSQOL |
|---|---|---|---|---|
| (1,4,5,8) = 160 | 150 Hz | 7.5 ms | 4 | 4.01 ± 0.02 |
| (2,4,5,8) = 320 | 75 Hz | 13 ms | 8 | 4.01 ± 0.03 |
| (4,4,5,8) = 640 | 37.5 Hz | 26 ms | 16 | 4.01 ± 0.02 |

**4× frame-rate change at matched bitrate → ΔViSQOL = 0.00.** Also: halving decoder capacity costs only ViSQOL 3.96 → 3.84 (Table I); quantizer trades at fixed 6 kbps are nearly free (Table II: 8×1024 → 4.01, 16×32 → 3.98, 80×2 → 3.92).

### 1.5 Vocos and its 2026 re-examination — the phase bottleneck

**Vocos (arXiv 2306.00814)** removes transposed-conv upsampling and predicts complex STFT coefficients, inverting with iSTFT, keeping temporal resolution fixed throughout. Motivation: *"Traditional methods often use transposed convolutions that can introduce **aliasing artifacts**."* Its reconstruction loss is only a **single-scale** mel L1 — it can afford that because its output parameterization is already Fourier and it has MPD+MRD critics. It also records iSTFTNet's warning: replacing more than the last two upsample blocks with iSTFT *"drastically degrades the quality."*

**"Revisiting Vocos" (arXiv 2607.24323), Table 2 — the oracle decomposition, and the single most important counter-datum for a magnitude loss:**

| Model | params | ℒmel ↓ | SCOREQ ↓ | Periodicity RMSE ↓ | LSC (dB) ↓ |
|---|---|---|---|---|---|
| BigVGANv2-base (time-domain) | 14.4M | 1.172 | .144 | .1119 | −13.70 |
| Vocos (best recipe) | 13.5M | 1.308 | .188 | .1262 | −12.39 |
| **Vocos-Mag** (oracle phase, predicts magnitude only) | 13.2M | **0.495** | **.073** | **.0273** | **−29.18** |
| **Vocos-Phase** (oracle magnitude, predicts phase only) | 13.2M | **1.560** | **.495** | **.1755** | **−10.39** |

Given true phase, the magnitude objective is nearly trivially satisfied (best numbers in the paper). Given true magnitude, phase prediction is the **worst run in the paper**. Vocos still loses to a parameter-matched BigVGANv2 under *identical* loss (15·ℒmel + adv + fm) and *identical* discriminator stack, confirmed by a 16-listener MUSHRA at p < 0.0001. And Table 3: swapping Conv1D→Conv2D on phase-difference prediction improves ℒwa 0.646 → 0.112 and LSC −20.24 → −29.56 dB with **400× fewer parameters** — architecture, not loss.

Their conclusion is a direct warning against the claim: *"the freedom to predict an 'inconsistent' magnitude spectrogram (instead of being forced to predict the ground truth) is instrumental for Vocos' plausible waveform synthesis. This implies that approaches such as **regularizing the predicted STFT coefficients to be closer to the ground-truth ones may be counterproductive**."*

### 1.6 Multi-Band Diffusion (arXiv 2308.02560) — the Goodhart case study, and the metric fix you need

Table 3, 6 kbps, band-wise Mel-SNR (L/M/H = low/mid/high thirds of the mel scale):

| Setting | ViSQOL | Mel-SNR-L | Mel-SNR-M | **Mel-SNR-H** | Mel-SNR-A |
|---|---|---|---|---|---|
| MBD @6.0 kbps | 3.67 | 13.33 | 9.85 | **9.26** | 10.81 |
| EnCodec @6.0 kbps | **3.92** | 13.19 | **12.91** | **15.21** | **13.75** |

The spectral-loss-trained model wins the **high band by 5.95 dB** and every other objective metric, and **loses the human MUSHRA** (81.85 vs 84.15 avg at 6 kbps; 62.75 vs 70.56 at 1.5 kbps). Verbatim: *"It is notable that overall Encodec achieves better objective reconstruction metrics while being outperformed in subjective evaluations. We argue that such models are better in spectral distance metrics **due to their specific training for content reconstruction**."* Qualitatively: *"GAN-based methods have a tendency to introduce very sharp and straight harmonics that can lead to metallic artifacts. On the other hand, our diffusion method produces more blurred high-frequency content."*

FOR: a spectral loss demonstrably and causally produces the best band-wise spectral metrics, high band included — exactly your target. AGAINST: the link is partly tautological, and a 6 dB high-band advantage inverted under human judgment.

**MBD's metric protocol is the fix for your 40–125 Hz number.** They clamp band SNR to ±25 dB because *"we clamp the SNR value between −25 dB, +25 dB, considering that any distortion lower than −25 dB would have a limited impact … and beyond +25 dB, all distortions would be equally bad. Indeed, due to the limited precision used in the computation and training of a neural network, **it is virtually impossible to output a perfectly null level of energy in any given frequency band, although such empty bands could happen in real signals**."* Their EQ processor that rebalances band energies also bought +0.2 ViSQOL, *"the figures indicate that the high frequencies (Mel-SNR-H) are primarily affected"* — supporting evidence for band weighting.

### 1.7 High-band / frequency-dependent weighting: a trade, not a free win

**Song et al. 2021 (arXiv 2101.07412).** A time-invariant frequency weight `W` inside both L_sc and L_mag, derived from an averaged LP spectrum, emphasizing **spectral valleys** (low-energy bins). Table 4:

| System | KRF MOS | KRM MOS |
|---|---|---|
| WaveNet | 3.64 ± 0.14 | 3.60 ± 0.13 |
| WaveNet + noise shaping | 4.36 ± 0.11 | 4.32 ± 0.10 |
| Parallel WaveGAN (plain MR-STFT) | 4.02 ± 0.10 | 4.11 ± 0.11 |
| **PWG + noise shaping (target-domain pre-emphasis)** | **2.34 ± 0.10** | **1.72 ± 0.09** |
| **PWG + perceptual weighting (loss-domain)** | **4.26 ± 0.10** | **4.21 ± 0.10** |
| Raw | 4.64 ± 0.07 | 4.59 ± 0.09 |

Three transferable facts: (i) loss-domain frequency weighting works, +0.24/+0.10 MOS; (ii) the weight range was deliberately **tiny** — *"the masking filter's magnitude response was normalized to have a range from 0.5 to 1.0 … For a stable convergence"* (a 2× dynamic range); (iii) achieving the same emphasis by pre-emphasizing the **target signal** was catastrophic for the non-autoregressive model (4.02 → 2.34; 4.11 → 1.72), because *"the characteristics of a noise-shaped residual signal were difficult for the model to capture without previous time-step information."* **Never pre-emphasize the ECG target; weight the loss.**

**Counter-evidence on band weighting, two papers:**

**arXiv 2608.30739 (spectrally adaptive loss).** Documents that *"when phase estimation is unreliable, the phase-aware loss **drives the estimated magnitude toward zero** to minimise its value, resulting in over-attenuation"* and that *"the compensation effect empirically exhibits spectrally non-uniform over-attenuation across frequency, **predominantly concentrated in mid-to-high frequency regions**."* i.e. a standard compressed phase-aware STFT loss *causes* the high-band deficit. Their fix's numbers (DNS, HyST-Net, m ∈ {320,512,768}):

| Loss | DNSMOS | PESQ | SI-SDR | HF 4–8 kHz C-RMSE | HF M-RMSE | HF LSD |
|---|---|---|---|---|---|---|
| ℒMR_Mix (standard MR-STFT) | **3.23** | **2.86** | **17.41** | 0.0273 | 0.0237 | 8.67 |
| ℒMR_Sig (sigmoid freq-weighted) | 3.21 | 2.81 | 17.36 | **0.0247** | **0.0201** | **7.48** |
| ℒMR_Adp (signal-adaptive) | 3.21 | 2.85 | 17.33 | **0.0246** | **0.0200** | 7.49 |

Every overall metric gets **worse** (DNSMOS −0.02, PESQ −0.05, SI-SDR −0.08); HF gains are modest (−9.5% C-RMSE, −15.2% M-RMSE, −1.18 dB LSD); and residual HF LSD is still **7.49 dB** (unprocessed 12.16). The high band is less broken, not restored. The authors call uniform magnitude weighting *"an inherent compromise rather than a principled solution."*

**UniSRCodec (arXiv 2601.02776), Table II.** Band-weighted reconstruction loss is a **within-paper null on the band it targets**, while the discriminator is worth 39%:

| Variant | Mel-44 ↓ | STFT-44 ↓ | Mel-16 ↓ | STFT-16 ↓ |
|---|---|---|---|---|
| Full | 0.904 | 2.250 | 0.900 | 2.330 |
| **w/o Discriminator** (spectral recon loss retained) | **1.261** | **2.493** | 1.278 | 2.645 |
| **w/o Sub-band** (plain full-spectrogram L1) | 0.909 | **2.247** | 0.922 | 2.347 |

### 1.8 The closest methodological analogues: adding MR-STFT to an L1 regression model, no GAN

**DEMUCS / Denoiser (arXiv 2006.12847).** Waveform→waveform U-Net regression, **no adversarial term**, `(1/T)[‖y−ŷ‖_1 + Σ_i L_stft^(i)]`, MR-STFT with FFT ∈ {512,1024,2048}, hop ∈ {50,120,240}, window ∈ {240,600,1200} at 16 kHz, **STFT weight 0.5** vs L1 = 1.0. Table 3:

| Configuration | PESQ | STOI (%) |
|---|---|---|
| Reference (all components) | 2.91 | 95 |
| no BandMask | 2.87 | 95 |
| no BM, no remix | 2.86 | 95 |
| **no BM, no remix, no STFT loss** (→ L1 only) | **2.68** | **94** |
| + no shift | 2.38 | 93 |

*"the **STFT loss** and time shift augmentation produc[e] the biggest increase in performance."* This is the only clean audio-domain "L1-only vs L1+MR-STFT" ablation, in a non-adversarial regression setting like yours. Real but modest: 0.18 PESQ. Note the weight: **0.5, not 10**.

**Kolbæk et al. 2020 (arXiv 1909.01019).** Six losses under matched conditions. Two conclusions: (i) *"if the goal is to perform optimally with respect to a specific performance metric, it is generally advantageous to optimize with respect to a loss function designed specifically to resemble that particular … metric"* — the general-principle argument for the arm, and the Goodhart warning; (ii) *"**waveform matching performance metrics such as SDR and SI-SDR … must be used with caution** … may severely under-estimate the performance of systems that are trained using loss functions that do not penalize time-shifts. We observed on multiple occasions that both SDR and SI-SDR **failed completely**, when the reference signal and the processed signal were not perfectly aligned."* This applies directly to your per-index R-peak amplitude metric (§6.2). They also note STSA-MSE *"is only sensitive to variations in spectral amplitudes and not to variations in the short-time phase spectrum"*, and that **the learning rate must be re-tuned per loss** — a sub-optimal LR "can lead to sub-optimal results and erroneous conclusions when systems trained to optimize different loss functions are compared." Budget an LR sweep inside the arm or the comparison is invalid.

### 1.9 GAN-free spectral training: Gritsenko / GED (arXiv 2008.01160)

Trains a parallel synthesizer with **no adversarial loss**, using a generalized energy distance whose distance is exactly the candidate loss, plus a **repulsive term** `−d(y_i, y_i′)`:

| Model | MOS | valid cFDSD ↓ |
|---|---|---|
| Natural speech | 4.41 ± 0.06 | – |
| GAN-TTS (re-impl.) | 4.16 ± 0.06 | 0.077 |
| **GED (same generator, no GAN)** | **4.03 ± 0.06** | **0.038** |
| **GED, no repulsive term** (= plain multi-scale spectral loss) | **3.00 ± 0.07** | 0.048 |
| GED + iSTFT generator | 4.10 ± 0.06 | 0.037 |
| GED + unconditional GAN | **4.25 ± 0.06** | 0.040 |

FOR: purely spectral, non-adversarial training reaches MOS 4.03 and **2× better** conditional Fréchet distance than the GAN. AGAINST: *"a comparison between the results for GED and GED-no-repulsive-term … shows a significant decrease in MOS scores when the repulsive term is not present; and qualitatively, in the absence of the repulsive term, **the generated speech sounds metallic**. Since using spectrogram-based losses without the repulsive term is standard practice, we feel that comparison against this baseline is most informative."* Plain multi-scale spectral loss = MOS 3.00, with a regression-to-the-mean diagnosis: *"If the conditional distribution of training data is multi-modal, regression losses without repulsive term can produce samples that lie far away from any individual mode … Even if the conditional distribution … is unimodal, such losses will tend to produce samples that are atypical of training data when applied in high dimensions."*

**How much applies to you: less than to TTS.** The repulsive term addresses *stochastic conditional generation* (many valid waveforms per condition). You are doing **deterministic autoencoding** — one correct output per input — which is why DEMUCS, LifWavNet, NeuroRVQ and BioCodec all succeed with plain spectral+temporal losses and no GAN.

---

## 2. Biosignal codecs and tokenizers

Until late 2025 the honest answer was "nobody has done this for ECG." Two 2025 papers now come close. But the ablation you actually want — spectral vs waveform loss, measured against peak amplitude or band-resolved error — **does not exist for any biosignal.**

### 2.1 NeuroRVQ (arXiv 2510.13068) — the closest analogue; and it ranks log-amplitude *last*

Modality-adaptive RVQ tokenizer for EEG / **ECG** / EMG. Multi-scale temporal-conv branches → per-scale hierarchical RVQ (4 branches × 8 codebooks for ECG); ECG resampled to **200 Hz**, patch **w = 200 ms** ("sufficiently long to capture the QRS complex while remaining short enough to isolate individual waveform components without mixing adjacent cardiac features") → ~160 tokens/s. No GAN.

Their framing is your problem statement: *"their performance depends on the tokenizer's ability to **preserve high-frequency dynamics** and reconstruct signals with high fidelity."*

**Loss (Eq. 6), all terms weight 1:**
```
L_T = Σ_i ‖log(1+Â_i) − log(1+A_i)‖²₂                                    [log-amplitude]
    + [1 − Σ_i (ĉ_i cos φ_i + ŝ_i sin φ_i)/√(ĉ_i²+ŝ_i²)]                 [circular phase, cosine similarity]
    + ‖X̂_i − X_i‖²₂                                                       [temporal MSE]
    + L_Q                                                                  [commitment]
optional  L_reg = λ_circle Σ (ĉ²+ŝ²−1)²
```

**Table 2 (validation MSE, averaged over last 10 epochs; ECG set = PTB):**

| Row | Configuration | EEG | **ECG** | EMG |
|---|---|---|---|---|
| 1 | 1-branch, 1 CB, MSE-phase + MSE-amplitude | 1.509 | **1.956** | 1.996 |
| 2 | 4-branch, 8 CB, MSE-phase + MSE-amplitude | 0.946 | **1.417** | 1.651 |
| 3 | 4B/8CB, MSE-phase + **log(A)** + temporal | 0.603 | **0.843** | 1.000 |
| 4 | 4B/8CB, **circular phase loss** + MSE-amplitude | 0.167 | **0.287** | 0.903 |
| 5 | 4B/8CB, circular phase + log(A) + temporal (full) | 0.035 | **0.115** | 0.447 |

ECG decomposition: architecture (1→2) −28%; **log-amplitude + temporal (2→3) −41%**; **circular phase alone (2→4) −80%**; full 1.956 → 0.115 (**17×**). λ_circle sensitivity (Table 3, ECG): 0.0 → 0.115, 0.1 → 0.144, 0.4 → 0.144, 0.8 → 0.180, 1.0 → 0.143 — **λ = 0 is best.**

**The single most important reading of this table: the phase term is roughly twice as strong a lever as the log-amplitude term.** The claim under test emphasises log-magnitude and treats phase as optional. NeuroRVQ's own numbers invert that priority.

Mechanism they state for log-amplitude, which is the FOR argument: *"This logarithmic scaling compresses the large dynamic range of signal spectra and **places relatively greater emphasis on reconstructing high-frequency components**."* And they **keep** the waveform term: *"although reconstructing raw biosignal waveforms might lead to instability issues (Jiang et al. 2024 [LaBraM]), we found that incorporating a temporal-domain reconstruction loss provides additional guidance"*, with a stated synergy — *"the temporal term provides stable time-domain gradients that enable the phase term to fully exploit its directional optimization."*

Also, on raw-phase MSE (Appendix A): with `L_φ = ‖φ̂−φ‖²`, two angles at ±π∓ε give a loss approaching **4π²** despite being nearly identical, *"leading to unstable gradients and poor convergence."* Use sin/cos + cosine similarity.

**Downstream:** NeuroRVQ-ECG *"doubles the balanced accuracy of HuBERT-ECG on the fine-grained 43-class task"* on PTB-XL (10-fold patient-stratified, fold 10 test); ECGFounder leads on 5-class. EEG: +4.2 balanced-accuracy points over next-best across 5 tasks, with 5.9M backbone params. OOD reconstruction MSE 0.191 vs BrainOmni 0.450. Their thesis: *"high-fidelity tokenization is the critical ingredient"*, *"the tokenizer, not model scale, is the primary driver."*

**Caveats.** Every arm reconstructs the Fourier spectrum — **there is no waveform-only arm**, so this is an ablation of loss *form within* the frequency domain, not spectral-vs-waveform. Val MSE only: **no band-resolved figures for ECG** (they exist for EEG Fig. 12 and EMG Fig. 11), no QRS/R-peak metric. Log-amplitude and temporal are introduced together in one row. And the architecture differs from yours.

**Their ECG bandwidth note, relevant to your 40–125 Hz number:** *"The clinically relevant frequency content of ECG signals is largely concentrated below 100 Hz, with high-frequency components above this range primarily reflecting noise (Kligfield et al., 2007)"* — hence 200 Hz resampling.

### 2.2 LifWavNet (arXiv 2510.27692) — the only ECG paper with a spectral-loss ablation *and* an R-peak readout

Radar → ECG (cross-modal regression, not a codec), 200 Hz, 5.12 s / 1024-sample segments scaled to [−1,1].
`L = L_T + α·L_MS`, α = **0.1**; `L_T = ‖S_E−S_GT‖_1`; `L_MS = (1/3) Σ_i ‖STFT^{W_i}(S_E) − STFT^{W_i}(S_GT)‖_1`, Hanning **W = 800, 400, 200** samples (4 s, 2 s, 1 s). **Waveform is weighted 10× the spectral term** — the opposite of BioCodec.

**Table VI (Med-Radar; R-peaks via BioSPPy):**

| Loss | ρ ↑ | MRE ↓ | MAE_HR (bpm) ↓ | MAE_RMSSD (ms) ↓ |
|---|---|---|---|---|
| L_T only (L1 time-domain) | 0.633 | 0.518 | 0.95 | 23.38 |
| L_T + 0.1·STFT (single W = 600) | 0.671 | **0.409** | 1.35 | 71.94 |
| L_T + 0.1·STFT (single W = 800) | 0.661 | 0.526 | 1.52 | 36.54 |
| **L_T + 0.1·MR-STFT (3 windows)** | **0.723** | 0.451 | **0.52** | **12.29** |

- **L1-only → L1+MR-STFT: ρ 0.633 → 0.723; HR error halved (0.95 → 0.52 bpm); HRV error halved (23.38 → 12.29 ms).** HR/HRV are R-peak-derived, so this is the closest published thing to "a spectral loss improved R-peak fidelity in ECG."
- **A single-window STFT loss is worse than no spectral loss at all** on the R-peak metrics (0.95 → 1.35/1.52 bpm; 23.4 → 71.9/36.5 ms). Multi-resolution is load-bearing; "add a spectral loss" is not sufficient.
- **MRE is non-monotone** — best for the single-window variant (0.409), not the full loss (0.451). Expect the same ambiguity in your amplitude-style metrics.

Rationale: *"the ECG signal has PQRST waveforms, each with a different frequency component … This loss ensures that both transient features (e.g., QRS complexes) and low-frequency morphology (P/T waves, baseline) are faithfully preserved."* Caveat: signals are scaled to [−1,1], so this says nothing about absolute mV amplitude.

### 2.3 BioCodec (arXiv 2510.09095) — the named paper. EEG and EMG only; **no ECG**; no loss ablation

SEANet encoder/decoder + LSTM + RVQ. `L_total = λ_t·L_t + λ_f·L_f + λ_w·L_w` with
- `L_t = Huber(x, x̂; β = 0.7)` — chosen for *"robustness against isolated EEG artifacts."*
- `L_f = Σ_{i=n_l}^{n_h} [L1(S_i) + L2(S_i)]` — **multi-scale STFT**, nFFT = window = 2^i, hop = 2^i/**8**; each complex spectrogram decomposed into **log-magnitude, cosine and sine components weighted [1.0, 0.2, 0.2]**. *"We observed that **explicitly enforcing phase alignment through the sine terms helped the model avoid drifting to inverted waveforms**."*
- **λ_t = 0.2, λ_f = 1.0, λ_w = 0.25 → spectral carries 5× the waveform term.**
- **Adversarial loss deliberately omitted**: *"biosignal inputs lack the semantic structure that could provide a meaningful distinction between 'real' and 'fake' reconstructions."*

Rates: EEG single-channel 250 Hz, encoder stride 12 → 105 codes / 5 s ≈ **20.8 Hz frame rate**; N_q = 6 × K = 256 → ~1,000 bits/s vs 8,000 raw = **8× compression**. Reconstruction: Pearson **r = 0.89**, **SI-SDR 9.81 dB**, 100% codebook utilization / 0 dead codes. Downstream: Eyes O/C balanced accuracy 0.851 ± 0.026 (best reported); PhysioNet-MI 0.553 ± 0.007 at 1.1M params (LaBraM 0.487, CSBrain 0.566).

**Category (a): no ablation of L_f vs L_t, no HF or peak metric, no ECG.** One finding matters a lot to you though: their perturbation analysis shows **a 20% amplitude gain shift destabilizes more than half of code assignments even in the first quantizer.** RVQ codes are extremely amplitude-sensitive — which compounds both your peak-amplitude problem and the repo's known PSA-vs-mV scaling hazard.

### 2.4 The verbatim failure-mode report: DAC adapted to EEG (arXiv 2511.23142)

Kastrati, Lanzendörfer et al. (ETH Zurich), workshop paper. DAC fine-tuned on TUH EEG at 512 Hz, 512 samples/token (= 1 s at 512 Hz), 9 RVQ × 1024. The full DAC composite loss **with the mel-spectrogram loss replaced by a plain linear spectrogram loss** to suit EEG.

> **"The waveform loss was initially weighted more heavily to guide adaptation to EEG, then gradually reduced to prevent smoothing effects that diminished peak amplitudes and biased outputs toward the signal mean."**

That is your failure mode, stated as a design lesson, with the remedy (anneal λ_waveform down relative to the spectral term). Also: *"**Adversarial losses proved unstable on EEG data, often diverging due to domain mismatch**"* → two-phase schedule, reduced-weight GAN then removed. Results: test spectrogram reconstruction loss — audio-pretrained no-FT 2.50, from-scratch 1.46, **audio→EEG fine-tuned 1.05** (DAC on audio: 1.09). 9→6 codebooks costs <10%; 9→3 doubles the loss. **No numbers on peak amplitude** — a qualitative report in a 4-page workshop paper. Two independent design decisions here corroborate the recipe in §7: **linear (not mel) spectrogram target, and no GAN.**

### 2.5 FAME (arXiv 2608.01898) — the theory, and the reason the naive recipe is insufficient

Not a codec; a masked autoencoder for EEG. **This is the paper to cite for the mechanism, and it is also the strongest technical objection to the claim as written.**

**The Parseval argument (Eq. 1):**
```
‖x − x̂‖²₂  ∝  Σ_f |X_f − X̂_f|²  =  Σ_f |X_f|² · |r_f|² ,     r_f = (X_f − X̂_f)/(|X_f| + ε)
```
*"Thus, mask-reconstruction **implicitly weights relative errors by the signal power |X_f|²**. Because EEG power is typically concentrated at low frequencies, this objective provides substantially stronger low-frequency supervision."* Compounded by network spectral bias. Consequence: *"**accurate signal reconstruction does not necessarily require a spectrally balanced representation.**"*

This transfers to ECG exactly and **predicts your measured error ordering quantitatively**: ECG power is concentrated in the P/T/ST band; QRS energy at 15–40 Hz is a small fraction of total power, so under L1/L2 it earns a correspondingly small share of the gradient → relative error must grow with frequency: 0.63 (0.5–4 Hz) → 0.80 (15–40 Hz) → >1.0 (40–125 Hz).

**The warning that invalidates the naive fix:** *"**explicitly modeling frequency does not guarantee balanced supervision: in reconstruction-based pretraining, unnormalized targets preserve large power differences across frequency components, causing high-power components to dominate the loss even in the time–frequency domain.**"* A plain L1 or L2 on STFT magnitude **inherits the same power-weighting pathology.** Only per-band normalization removes it.

**Their objective (Eqs. 12–17) — the mechanistically complete fix:**
```
a_{c,f,u} = log(|T(x)_{c,f,u}|² + ε)                       # log-power TF map
A_{c,b,u} = mean over bins in band b of a_{c,f,u}          # one target per band
Ã_{c,b,u} = (A_{c,b,u} − μ_b)/(σ_b + ε)                    # per-band, CORPUS-LEVEL standardization
L_FAME  = (1/|B|) Σ_b (1/|Ω_b|) Σ_{(c,u)∈Ω_b} (Â − Ã)²     # EQUAL weight per band
```
Bands: δ/θ/α/β/γ at scale, or 9 consecutive 5-Hz bands over 0–45 Hz in the controlled study. Dense supervision (masked *and* unmasked positions).

**Results.** Controlled MAE-vs-FAME (both 6-layer MLPs, single-channel TUAB, 10 epochs): conventional MAE's normalized band-wise loss trajectories **diverge** — low-frequency losses fall fast, high-frequency losses become progressively harder — while FAME's stay aligned. The low-frequency bias **gets worse with model capacity** and does not improve with data scale (which independently explains why your ×4 width and ×50 decoder sweeps were null, and predicts they would have been null at any size). Downstream: SOTA on **24 of 41** OmniEEG-Bench tasks at 1B params. Correlation between the low-frequency-bias metric and linear-probe performance reaches **r = −0.77** on TUEV.

**Measurement instruments worth porting to ECG** (their Eqs. 2–10): (i) Wasserstein distance between broadband and 5-Hz band-limited embedding distributions under a shared 100-component PCA; (ii) **frequency-specific recoverability** — train a small MLP per band to decode that band from the frozen broadband embedding, with targets standardized **per band**; (iii) three scalars: `B_low = 100[exp(q̄_high − q̄_low) − 1]`, frequency imbalance `I_freq`, signed slope `S_10` (% per 10 Hz), q_f = log ℓ_f.

**Their honest caveat:** the benefit is **task-dependent**. *"For ADHD classification, better relative preservation of high-frequency information is associated with stronger downstream performance"*, but *"tasks driven predominantly by low-frequency activity may derive little benefit."* Frequency balance is *"a means of learning less spectrally constrained representations, rather than a universally optimal spectral prior."* For ECG this maps cleanly onto endpoint: conduction/QRS-morphology endpoints should benefit; rhythm and repolarization endpoints may not.

### 2.6 LaBraM (arXiv 2405.18765, ICLR 2024) — **its own Fourier-vs-waveform ablation is a wash. Do not cite it as support.**

LaBraM's EEG tokenizer predicts DFT amplitude and phase (plain MSE on both, z-scored per sample) instead of the waveform. Stated motivation is **stability, not HF fidelity**: *"unlike images that are of high signal-to-noise ratio, EEG signals are of low signal-to-noise ratio … **In our previous experiments, the loss fails to converge while directly reconstructing raw EEG signals.**"*

**Appendix G, Table 7** (AUROC quoted to 2 dp per house style; papers report **SDs, not 95% CIs**, so CIs cannot be given):

| Setting | TUAB BAC | TUAB AUC-PR | TUAB AUROC | TUEV BAC | TUEV κ | TUEV wF1 |
|---|---|---|---|---|---|---|
| LaBraM (spectrum tokenizer + discrete codes) | 0.8140 ± 0.0019 | 0.8965 | **0.90** | **0.6409 ± 0.0065** | **0.6637** | **0.8312** |
| Setting 1 (predict tokenizer embeddings, no codebook) | 0.8058 ± 0.0044 | 0.8949 | **0.90** | 0.6162 | 0.6376 | 0.8170 |
| **Setting 2 (no tokenizer, raw-EEG-patch MSE)** | **0.8261 ± 0.0030** | **0.9150** | **0.91** | 0.5630 ± 0.0313 | 0.5910 | 0.7979 |
| **Setting 3 (no tokenizer, Fourier amp+phase MSE)** | 0.8166 ± 0.0073 | 0.9062 | **0.91** | 0.5730 ± 0.0133 | 0.5643 | 0.7819 |

Settings 2 vs 3 is the clean spectral-vs-waveform contrast and it is **essentially a tie tilting to raw waveform**: raw wins TUAB BAC (0.8261 vs 0.8166), AUC-PR (0.9150 vs 0.9062), AUROC (0.9067 vs 0.9053 unrounded); Fourier wins TUEV BAC by 0.010 but **loses** TUEV κ (0.5910 vs 0.5643) and wF1 (0.7979 vs 0.7819). Both non-tokenizer settings **beat full LaBraM on TUAB**. LaBraM's gain comes from the **codebook**, not the Fourier target. Appendix E concedes *"the reconstruction of the phase is not as good as the amplitude."*

### 2.7 BrainCodec (arXiv 2502.17462) — and the measurement lesson that should change your eval

SoundStream-derived, iEEG→EEG. `L_G = λ_t·ℓ_t + λ_s·ℓ_s + λ_l·ℓ_l + λ_f·ℓ_f + λ_g·ℓ_g + λ_q·ℓ_q` (λ_t = λ_q = 1, EnCodec balancer). Two design details worth stealing:
- `ℓ_s = Σ_{i∈{5..11}} **(1/|S_i(x)|)**·(‖S_i(x)−S_i(x̂)‖_1 + α‖·‖_2)` — the spectral term is **normalized by the ground-truth magnitude**, a partial per-bin power correction, i.e. a step toward FAME's relative weighting.
- `ℓ_l` = a **relative line-length loss**, `Σ_w Σ_t | |Δx| − |Δx̂| | / |Δx|`, explicitly **amplitude-invariant**, introduced because *"the amplitude of a seizure sample is much larger than the amplitude of a non-seizure sample … the weight updates are mainly driven by seizure samples."* The MS-STFT discriminator (windows 2048/1024/512/256/128) is adopted verbatim *"to improve the reconstruction of high frequencies."*

**Table A5, 64× compression, iEEG SWEC — the most important measurement datum in the entire report:**

| Line-length loss | PRD ↓ | PRD-spec ↓ | RMSE ↓ | SNR ↑ | PSNR ↑ |
|---|---|---|---|---|---|
| Yes | 15.74 | 10.93 | 16.14 | 17.96 | 36.73 |
| No | 15.95 | **10.87** | 16.26 | 17.93 | 33.84 |

Scalar metrics are a **wash** (PRD-spec is even marginally better without it), **yet Figure A1 shows the model without the line-length loss has "clear artifacting above 40 Hz"** on ictal samples. **PRD, RMSE and SNR do not detect a >40 Hz reconstruction failure that is obvious in the spectrogram.** If you evaluate the arm with scalar reconstruction error you will not see the thing you are trying to fix. Band-resolved measurement is mandatory.

Depth/codebook trades: residual depth 1/4/8/16 → CR 256/64/32/16, PRD 38.36/15.74/10.26/8.74, PRD-spec 31.75/10.93/6.08/4.32. Codebook 64→1024 → PRD 21.09→12.74, PRD-spec 17.82→7.85.

### 2.8 TFM-Tokenizer (arXiv 2502.16060) — states the mechanism; ablates the input, not the target

`L_token = Σ_{f,t} ‖S(f,t) − Ŝ(f,t)‖²₂ + α Σ_i ‖sg[E_i]−v_i‖²₂ + β Σ_i ‖E_i−sg[v_i]‖²₂`. The reconstruction target is **STFT magnitude only — no time-domain term at all**. Joint frequency-band + temporal masking (0.5 each), symmetric.

Its motivation is the cleanest statement of your problem anywhere: *"In real-world signals, time-domain observations inherently mix multiple frequency components, and **high-energy, low-frequency signals often dominate the spectrum** … Models tend to **overemphasize the dominant low-frequency features while neglecting the high-frequency details.** This issue can lead to a lack of capturing various EEG waveforms and degenerating data representation."*

**But its Table 7 ablation varies the encoder *input*, not the reconstruction target** (the target is the masked spectrogram in every arm): TFM-Tokenizer-R (raw patches in) TUEV BAC 0.4898 / κ 0.5194, TUAB BAC 0.8033 / AUROC 0.88; -S (spectrogram in) 0.4708 / 0.5275, 0.7927 / 0.88; full (both) 0.4943 / 0.5337, 0.8152 / 0.89. Supporting evidence it does supply: token spectral entropy 0.26 (frequency encoder) vs 0.14 (temporal encoder) on TUEV. Masking ablation: random 0.4351 → frequency-band 0.4673 → +temporal 0.4946.

### 2.9 Other biosignal entries

- **Neuro-BERT / neuro2vec (arXiv 2204.12440).** Fourier Inversion Prediction: predict masked-patch magnitude+phase, IDFT back, **MSE in the time domain**. A real spectral-vs-time-*target* ablation, modest effect: MaskedAE 85.08 ± 0.89 → +FIP 85.94 ± 0.82; GPT 84.56 → 85.03. No HF or peak metric, not a VQ codec.
- **BrainRVQ (arXiv 2602.16951).** Dual-domain (time + frequency) RVQ, 3 layers × 8192 per domain. Plain MSE on raw DFT amplitude *and raw phase* (the LaBraM form). Reconstruction quality by domain (Table 14, n = 7,928): time r 0.904 ± 0.030 / SNR 8.1 dB; amplitude r 0.956 ± 0.016 / SNR 11.2 dB; **phase r 0.577 ± 0.042 / SNR 2.0 dB** — phase is again the weak link. Ablation (Table 3): dropping the *frequency* codebook hurts more than dropping the *time* codebook on 3 of 4 tasks (Mental AUROC 0.86 → 0.85 vs 0.86; CHB-MIT AUROC 0.93 → 0.89 vs 0.90; TUEV κ 0.690 → 0.639 vs 0.655). Codebooks, not losses.
- **MIDT-ECG (arXiv 2510.05492) — an ECG paper with a multi-resolution spectral loss that deliberately points the *wrong way* for your objective.** `L = L_MSE + β·L_MIDT`, L_MIDT = L1 between multi-resolution **mel**-spectrograms, β unstated, citing DAC. Verbatim: *"we then warp the frequency axis of these spectrograms onto the perceptually-motivated Mel scale. The Mel scale's non-linear compression of frequencies is uniquely suited for ECG analysis, as it **naturally places greater emphasis on the diagnostically-rich low-frequency bands where information about ST segments and T-wave morphology resides.**"* Numbers vs SSSD-ECG: RMSE 0.2015 vs 0.2114; Hausdorff 1.0860 vs 1.1870; SSIM 0.6313 vs 0.6004; inter-lead correlation error avg 0.042 vs 0.140, max 0.108 vs 0.491. Ablation (Discussion, no table): removing the mel supervision → **+45% inter-lead correlation error and visibly distorted P and T waveforms**. Note what is *never* reported: QRS amplitude, band-resolved error. And their outlier analysis finds conditioned models show *"narrower QRS durations"*. **A mel-warped spectral loss would work against your QRS objective. Use linear frequency.**
- **TF-TransUNet1D (arXiv 2508.20398).** ECG denoising; `L = w_t·SmoothL1 + w_s·(global FFT magnitude MSE)`, weights unstated. Best mechanism sentence for ECG: *"Incorporating L_spectral is especially beneficial under heavy noise conditions, as it **prevents the network from simply smoothing the signal, a strategy that may minimize MSE but also attenuate important high-frequency components.**"* But the comparison is across architectures, not with/without the term.
- **PhysioWave (arXiv 2506.10351).** ECG foundation model whose masked target is **learnable-wavelet subband patches** (`SmoothL1` over masked frequency-band patches), 500 Hz, frequency-guided masking. Wavelet-basis ablation on ECG (Georgia): random-Xavier 62.38% acc / 48.75 F1 → best multi-wavelet db6+coif4+sym8 **64.38 / 50.65** (+2.00%). No time-vs-wavelet-target ablation.
- **MMR (PPG, arXiv 2601.12215, Samsung).** Level-3 Haar DWT coefficient map, 75% masked, MSE on masked wavelet coefficients. 17M segments. Better or equal on **17 of 19** downstream tasks. Two ablations directly analogous to your QRS problem: **Haar beats smoother wavelets** because *"Haar's compact and sharply changing basis functions … are well-suited to capturing **abrupt waveform changes** … In contrast, smoother wavelets like db4 and bior4.4 can **miss these fine transients**"*; and **decomposition depth L3 best** — L5 costs 7–8% AUROC on hypertension, PVC detection L3 >80% AUROC vs L5 75%; **patch (1,25) best**, (1,100) costs 6–7% because *"larger patches tend to smooth out fine-grained events."* No per-band normalization, so it inherits FAME's power-weighting problem.
- **SpO₂ TF PPG reconstruction (arXiv 2607.07996):** *"time-domain waveform loss on PPG signals alone **insufficiently preserves frequency structure**."*
- Others, less verified: f-GAN (2406.16896, PPG→ECG frequency-constrained), LSM-GAN (2108.05272, log-spectral matching), ECG-DPM (IEEE SWC 2024), TFANet (PMID 40674203, motivated by *"the loss of high-frequency information at extreme compression ratios"*), BandVQ (2605.24921), CodeBrain/TFDual-Tokenizer (2506.09110), CoCoT-EEG (2607.09543). **SpecMoE (2603.16739) argues the opposite direction** — that temporal+spectral masking of raw signals biases learning toward *high*-frequency oscillations because low-frequency rhythms are inferable from the unmasked context. Worth knowing a counter-claim exists.

### 2.10 Every published ECG tokenizer uses a plain time-domain loss or none

| Model | Reconstruction loss | Notes |
|---|---|---|
| **HeartLLM** (2508.15338) | `L = (1/LT) Σ (x−x̂)²` — **plain time-domain MSE only** | FSQ 6 levels × 4 dims → 1296 vocab; 12-lead 10 s @500 Hz; LLaMA-3.2-3B + LoRA |
| **ECG-Byte** (2412.14373) | **none** — 26-level uniform scalar quantization of percentile-normalized amplitude → letters a–z → Rust BPE | 12.66× compression. **R-peaks above the 99th percentile are clipped into the top bin by construction** — a peak-amplitude failure mode built into the tokenizer, unmeasured in the paper |
| HeartLang / "Reading Your Heart" (2502.10707) | VQ over heartbeat words/sentences; no spectral term | — |
| RhythmBERT (2602.23060); Beat-Synchronous Tokenization (2608.30367); ECG-aBcDe (2509.12625); BEAT-Net (2601.07316); DCGCNet (2608.18451); CodeAR (PMID 38968921); 12-lead VQ-VAE (PMID 32674047) | time-domain reconstruction / classification | — |
| **This project's own QINCo tokenizer** (doi 10.64898/2026.07.22.26358591) | plain time-domain loss | — |

**Consequence: no ECG tokenizer or ECG neural codec in the literature uses a multi-scale STFT loss.** The nearest are NeuroRVQ (patch-level Fourier log-amplitude + circular phase, no STFT) and PhysioWave (wavelet subbands). This is simultaneously the strongest argument for running the arm and the reason there is no direct precedent to copy.

### 2.11 The classic ECG-compression literature: MSE has been known to be the wrong ECG objective for 25 years

- **Kovács, Böck, Tschoellitsch, Huemer & Meier** (arXiv 2210.00218 / *Comput Biol Med* 2022, PMID 36191392). The cleanest statement in the field: *"The PRD is a numerical quantity that assumes **equal error contribution over the whole ECG**. This is not appropriate for evaluating diagnostic distortion, since **numerical error of the same degree, for instance, in the approximations of the QRS complex and the P wave, do not imply the same level of diagnostic error**."* And: *"Common metrics in signal processing, such as SNR, MSE and STDERR, quantify the numerical error, but not the loss of diagnostic information."* Concrete disagreement (record mgh184): PRD 67.5 / WWPRD 29.0 / WEDD 59.7 all flag high distortion, yet three cardiologists independently judged the low-dimensional representation **improved** with no diagnostic loss. Inter-method Cohen's κ: QRS morphology 0.72–0.80 vs P wave 0.25–0.73.
- **Němcová et al.** (*BioMed Res Int* 2018:1868519, PMC6077674). *"The correlation between the objective methods **without** diagnostic information and diagnostic distortion is **quite weak**."* And the concrete QRS finding: *"**the QRS complex is more distorted than the P wave** in signals compressed with lower avL (approx. 0.1–0.4 bps)."* Also documents that **pacemaker spikes were entirely removed** at avL ≤ 0.6 bps — sharp-transient obliteration. Recommends PRDN1 + WEDD.
- **Zigel, Cohen & Katz — WDD.** *IEEE TBME* 47(11):1422–1430, 2000, PMID 11077735. `WDD = Δβᵀ Λ⁻¹ Δβ / (Δβᵀ Λ⁻¹ Λ) × 100` over **18 delineated PQRST features** (wave amplitudes, durations, shapes), weighted by diagnostic relevance. Built precisely because PRD/MSE does not track diagnostic loss.
- **Al-Fahoum — WWPRD** (*IEEE TITB* 10(2):182–191, 2006): per-wavelet-subband PRD weighted by diagnostic significance.
- **Manikandan & Dandapat — WEDD** (*Biomed Signal Process Control* 2(2):80–96, 2007): reweights WWPRD by **relative subband energy** to suppress low-energy HF noise. **Important: this reweighting goes the wrong way for your purpose — it deliberately discounts high-frequency subbands.** Use **WDD**, not WEDD, as your diagnostic anti-Goodhart metric.
- **ECG coding by wavelet-based linear prediction** (PMID 9401225): *"while the error is nearly uniform throughout the cycle, the **diagnostically crucial QRS region is kept free of maximal reconstruction error**"* — QRS protection had to be engineered explicitly.
- **ECG data compression by modeling** (PMID 8325008 / PMC2248130): *"Improved **high frequency reconstruction** is achieved by **separately modeling the low and the high frequency regions** of the transformed signal."*
- **Six-band sub-band coder** (PMID 1453784): *"In the lower frequency bands, which contain most of the ECG spectrum energy, a larger number of bits per sample is used"* — the canonical rate allocation that explicitly sacrifices high frequency, i.e. the hand-engineered version of what L2 does implicitly.
- **QRS-preserving smoothing** (PMID 28601028 / 28475486): *"The weights are chosen so as to give preference to **preservation of QRS complexes over P- and T-waves while smoothing**."*

### 2.12 A terminology trap to avoid

**"Masked Autoencoders that Feel the Heart" / LEAST (arXiv 2506.22495)** is citable for ECG simplicity bias but **uses inverted frequency vocabulary**: it calls QRS complexes *"low-frequency features representing dominant coarse-grained characteristics"* and P/T/fibrillatory waves *"high-frequency features."* Its claim is that supervised ECG models **over**-attend the QRS and **under**-attend P/F waves — the reverse of your finding. Spectrally, QRS carries the highest content of the PQRST complex (~10–40 Hz) and P/T are ~0.5–10 Hz. Results: PTB-XL AUROC 0.94, CPSC2018 AUROC 0.98. Easy to miscite; don't.

### 2.13 The loss-weight landscape: nobody has justified these

The λ_spectral : λ_waveform ratio varies by **~50×** with no principled basis and no published sweep:

| Paper | Modality | λ_waveform | λ_spectral | Ratio |
|---|---|---|---|---|
| **BioCodec** (2510.09095) | EEG/EMG | 0.2 (Huber β=0.7) | 1.0 (MS-STFT, L1+L2, log-mag/cos/sin = [1.0, 0.2, 0.2]) | **spectral 5×** |
| **LifWavNet** (2510.27692) | **ECG** (radar) | 1.0 (L1) | 0.1 (MR-STFT, 3 windows) | **waveform 10×** |
| **NeuroRVQ** (2510.13068) | EEG/**ECG**/EMG | 1.0 (temporal MSE) | 1.0 log-amp + 1.0 phase | **1 : 2** |
| BrainCodec (2502.17462) | iEEG/EEG | 1.0 (L1) | balancer-set; ℓ_s normalized by 1/\|S_i(x)\| | balancer |
| DAC-on-EEG (2511.23142) | EEG | high → **annealed down** | linear spectrogram | annealed |
| DEMUCS (2006.12847) | speech | 1.0 (L1) | 0.5 (MR-STFT) | waveform 2× |
| EnCodec (2210.13438) | audio (GAN) | 0.1 | 1.0 | spectral 10× |
| DAC (2306.06546) | audio (GAN) | **0 — none** | 15.0 (multi-scale mel) | ∞ |
| MIDT-ECG (2510.05492) / TF-TransUNet1D (2508.20398) | ECG | 1.0 / unstated | β / w_s **unstated** | unknown |

Note the pattern: **the GAN-trained audio codecs sit at 10:1 and ∞:1 (because the discriminator supplies phase); every non-adversarial model sits between 1:10 and 2:1.** You have no discriminator, so you belong in the second group. **No biosignal paper sweeps this ratio against a peak-amplitude or band-resolved readout — that sweep is your experiment, and it is publishable.**

---

## 3. Can 8.2 Hz frames + a conv decoder reproduce 15–40 Hz and 40–125 Hz?

**Yes, with a very large margin, on the frame-rate and bitrate axes. The residual risk is stride schedule / receptive field, which is a different thing and also loss-independent.**

### 3.1 The two ratios, computed

| System | f_s | Nyquist | Frame rate | Downsample | **Nyquist / frame rate** | Bitrate | **bits / input sample** |
|---|---|---|---|---|---|---|---|
| **This ECG tokenizer** | 250 Hz | 125 Hz | **8.2 Hz** | 30.5× | **15.2×** | 8·log₂512·8.2 = **590 bps** (12 leads) | **0.197** |
| SoundStream / EnCodec 24k @6 kbps | 24 kHz | 12 kHz | 75 Hz | 320× | 160× | 6 kbps | 0.250 |
| EnCodec 24k @1.5 kbps | 24 kHz | 12 kHz | 75 Hz | 320× | 160× | 1.5 kbps | 0.063 |
| DAC 44.1k @8 kbps | 44.1 kHz | 22.05 kHz | 86.1 Hz | 512× | 256× | 8 kbps | 0.181 |
| DAC 44.1k @1.78 kbps | 44.1 kHz | 22.05 kHz | 86.1 Hz | 512× | 256× | 1.78 kbps | 0.040 |
| Mimi (Moshi) | 24 kHz | 12 kHz | 12.5 Hz | 1920× | 960× | 1.1 kbps | 0.046 |
| WavTokenizer-40 | 24 kHz | 12 kHz | 40 Hz | 600× | 300× | 480 bps | 0.020 |
| BioCodec (EEG) | 250 Hz | 125 Hz | 20.8 Hz | 12× | 6× | ~1 kbps | 0.125 |
| DAC-16k @6.25 Hz (fixed-K) | 16 kHz | 8 kHz | 6.25 Hz | 2560× | 1280× | 750 bps | 0.047 |
| DAC-16k @1.6 Hz (fixed-K) | 16 kHz | 8 kHz | 1.6 Hz | 10000× | **5000×** | 192 bps | 0.012 |

Your Nyquist/frame ratio (15×) is **10–330× more generous** than every working neural audio codec, and your bits-per-input-sample (0.197) is comparable to DAC-at-8-kbps (0.181) and EnCodec-at-6-kbps (0.250) — both of which reconstruct full-band audio at MUSHRA 80+. ECG is far *more* redundant than audio (12 correlated leads, quasi-periodic, most diagnostic energy under 40 Hz). And **BioCodec runs an EEG codec at the same 250 Hz sample rate with only a 12× stride and 6× ratio** — i.e. a comparable biosignal system deliberately chose a *gentler* temporal compression than yours, which is the one direction worth checking.

### 3.2 Direct experimental evidence

- **SoundStream Table III (§1.4):** at fixed 6 kbps, frame rates 150/75/37.5 Hz all give ViSQOL 4.01. Frame rate, decoupled from bitrate, is inert.
- **"Probing Low Frame Rate Degradation" (arXiv 2606.16969).** DAC frame-rate sweep, LibriSpeech train-clean-100, 16 kHz, n_q = 12, |V| = 1024 fixed. Standard training (T_clip = 0.38 s), Table 2: 12.5 Hz → STOI 0.89 / WER 10.62%; **6.25 Hz → STOI 0.46 / WER 107.40% / MCD 20.17 / SPK-SIM 0.09** (a 10× WER cliff for a 2× frame-rate drop). Diagnosis: **a training misconfiguration.** At 6.25 Hz the fixed 0.38 s clip yields only K=2 tokens per example, so *"the decoder is trained almost exclusively on single-token reconstruction and never learns to produce coherent audio across token boundaries."* Fixing to K=19 tokens (Table 4):

| Frame rate | STOI ↑ | WER (%) ↓ | MCD ↓ | SPK-SIM ↑ | UTMOS ↑ |
|---|---|---|---|---|---|
| 100 Hz | 0.98 | 5.02 | 1.45 | 0.96 | 3.99 |
| 50 Hz | 0.97 | 5.38 | 2.00 | 0.93 | 3.98 |
| 25 Hz | 0.95 | 5.79 | 2.50 | 0.90 | 3.99 |
| 12.5 Hz | 0.93 | 7.17 | 3.06 | 0.82 | 4.00 |
| **6.25 Hz** | **0.89** | **15.37** | **3.72** | **0.62** | **3.80** |
| 3.125 Hz | 0.84 | 29.36 | 4.63 | 0.48 | 3.24 |
| 1.6 Hz | 0.76 | 63.22 | 5.67 | 0.32 | 2.67 |

  At **1.6 Hz frames** (625 ms/token, >6 phonemes/token) and **192 bps**, a plain DAC still reaches STOI 0.76 on 8 kHz-bandwidth speech. They also **rule out codebook saturation** (utilization ≥98.7%, entropy efficiency varying <0.05 across the whole range) and phonemic collision. *"The performance cliff is therefore not a consequence of any information-theoretic limit imposed by low frame rates."*

  **Two transfers.** (a) 8.2 Hz frames for 125 Hz Nyquist is nowhere near the frontier. (b) **Check your training crop length.** 10 s → 82 tokens is fine; a 1–2 s crop → 8–16 tokens is exactly the regime that produced a catastrophic *apparent* resolution failure that was actually a config bug. Given your repo already logs `resolution arms double null — fine-grain deficit is capacity/bitrate, not grid`, this is the cheapest possible check and it should happen before you spend a training run.

### 3.3 The residual architectural risk: stride schedule and receptive field, not rate

**"Structural Bottlenecks on Frequency Representation" (arXiv 2607.08545)** analyses EnCodec, DAC and Stable Audio and identifies two **architecture-determined, loss-independent, pre-training-predictable** bottlenecks:
- **Injectivity failure.** Strided downsampling collapses distinct frequency components into alias equivalence classes. Predicted vs observed collapse rates correlate at **r ≈ 0.99** across 643 signal configurations, with collapse rates of **31–35%** on well-structured signals. Verbatim: *"injectivity failure cannot be corrected post-hoc and requires **upstream stride schedule design**."* Sample rates with low factor complexity (22.05/44.1 kHz) substantially reduce collapse versus highly composite rates (16/24/48 kHz).
- **Separability failure.** Learned filter bandwidths sit **10–35× above** the receptive-field resolution bound `Δf = f_s/R`. Table 2: EnCodec best bandwidth 14.16 Hz (10× the RF bound), DAC 8.30 Hz (**35×**), Stable Audio 1.47 Hz (31×) — predicted from kernel geometry alone, **no learned weights used**.

**Actionable for you, and cheap.** Compute `Δf = f_s / R` for your encoder's total receptive field R (in samples), and compare it to the 15–40 Hz band you want resolved. If R is small, no loss function can give the encoder the frequency resolution to separate 15 Hz from 40 Hz. Also audit your stride factorization: 2500/82 ≈ 30.5 is not an integer, which means your stride product is something like 30 or 32 with cropping/padding — and highly composite strides are exactly what this paper flags for alias collapse. **This is a spreadsheet exercise, not a training run, and it could pre-empt a null arm.**

### 3.4 The honest caveat about importing the audio recipe

Audio codecs achieve those ratios with **generative/adversarial decoders that synthesize plausible texture** rather than reconstruct the exact waveform. EnCodec at 1.5 kbps has **SI-SDR = −0.02 dB** — no waveform-level correlation whatsoever — yet MUSHRA 49–68. DAC at 1.78 kbps has SI-SDR 2.16 dB with ViSQOL 3.76. For ECG this is not cosmetic: **R-peak amplitude in mV is a diagnostic quantity, and a decoder that hallucinates plausible QRS morphology is clinically worse than one that visibly blurs.** Take the *frame-rate* conclusion from the audio literature; be very cautious about the *adversarial* part (§4). Note that both biosignal codecs that considered it declined: BioCodec omitted the GAN by design; DAC-on-EEG found adversarial losses *"unstable … often diverging due to domain mismatch."*

### 3.5 Where rate genuinely will bind — after the fix

72 bits/frame ÷ 12 leads = **6 bits per lead per 122 ms frame** for everything (amplitude, sub-frame timing, morphology). Since your *unquantized* path is equally bad, this cannot be the current cause — but it may be the **ceiling after the loss fix.** Compounding this: BioCodec's finding that a **20% amplitude gain shift flips more than half of first-quantizer code assignments** means RVQ codes are extremely amplitude-sensitive, so precise per-lead mV amplitude is genuinely expensive in code space. **Instrument the quantized and unquantized paths separately in the arm.** If continuous improves and quantized doesn't, the next lever is rate (more quantizers, larger codebooks, per-lead or per-group codes), not loss.

---

## 4. Spectral loss alone vs adversarial / feature-matching

**Split verdict, and the split is not where the claim puts it. The dividing line is not "spectral vs adversarial" — it is "does the objective constrain phase."**

### 4.1 Magnitude-only objectives destroy waveform fidelity — the key number

**Wang, Wichern & Le Roux, "On the Compensation Between Magnitude and Phase" (arXiv 2108.05470, IEEE SPL).** SMS-WSJ, Table II:

| Approach | Loss | SI-SDR (dB) | PESQ | eSTOI (%) | **mSNR (dB)** | WER (%) |
|---|---|---|---|---|---|---|
| Unprocessed | — | −5.5 | 1.50 | 44.1 | −4.44 | 79.43 |
| **Wav (time-domain L1 only)** | Eq. 7 | **+4.22** | 1.79 | 66.3 | 8.33 | 47.50 |
| Wav + Mag | Eq. 8 | 3.42 | 2.07 | 68.9 | 8.33 | 39.22 |
| **Wav × 0 + Mag (magnitude-STFT loss ONLY)** | Eq. 12 | **−9.09** | 2.67 | 80.6 | **11.36** | — |

**Training with a magnitude-STFT loss and zero waveform loss produces SI-SDR of −9.09 dB — worse than the unprocessed mixture (−5.5 dB) and 13.3 dB below pure waveform-L1 — while achieving the best magnitude spectrum in the table (mSNR 11.36 dB).** The geometric mechanism (their Fig. 1): when phase error exceeds π/2, **the magnitude that minimizes the loss is zero.** Also from WHAMR! Table I: the phase-only model has the best pSNR (12.4 dB) and **adding a magnitude loss degrades phase** (RI 10.8 → RI+Mag 10.4 dB); and *"the improvement over the mixture phase comes from using a strong DNN model for direct complex- or time-domain prediction, rather than from adding the magnitude loss."*

This is the single most damaging datum against the claim as written, and it is exactly on-point for peak amplitude.

### 4.2 Removing the discriminator hurts, consistently

- **DAC Table 2:** reconstruction-loss-only → SI-SDR **9.12 → 1.07 dB**, bitrate efficiency **99% → 62%**, *"many artifacts, including buzzing, **as it has not learned to reconstruct phase**."* The trap: **ViSQOL went *up* (3.96 → 4.12)** and Mel/STFT distances barely moved. *"The other metrics capture spectral distance, and are relatively unaffected."* **A magnitude-spectral loss can make your magnitude-spectral metrics look good while waveform fidelity collapses — and your band-relative-error metric is in that family.**
- **FreeGAN / "Is GAN Necessary for Mel-Spectrogram-based Neural Vocoder?" (arXiv 2508.07711), Table III** — UTMOS on VCTK, 2937 utterances:

| Vocoder | with GAN | w/o GAN | w/o GAN + their fixes |
|---|---|---|---|
| HiFi-GAN | 3.93 | 3.71 | 3.78 |
| iSTFTNet | 3.93 | 3.69 | 3.70 |
| Vocos | 3.91 | 3.76 | 3.77 |
| APNet2 (explicit phase) | 4.00 | 3.89 | 3.95 |
| FreeV (explicit phase) | 3.97 | 3.89 | 3.95 |
| **BigVGAN** | 3.97 | **failed to converge** | — |

  *"for all vocoders tested, removing GAN results in a significant drop in UTMOS"*; *"the mel spectrogram loss lacks phase information … the supervision provided by discriminators implicitly includes phase information"*; and critically **"Our preliminary experiments showed that high-frequency phase prediction degraded noticeably after removing GAN."** Their recovery came from an **explicit phase-prediction architecture + a frequency-weighted anti-wrapping *phase* loss**, not a better magnitude term — and only closed the gap for vocoders that explicitly predict phase; for HiFi-GAN, iSTFTNet and Vocos *"a significant gap remains."* Their own lever ordering (Table II): removing the amplitude-prior *architecture* costs most (SNR 7.73 → 7.38, MCD 0.65 → **1.40**); removing the frequency-weighted phase loss costs less (SNR → 7.59, MCD → 0.72).
- **UniSRCodec Table II (§1.7):** removing the discriminator while keeping the full spectral reconstruction loss degrades Mel-44 by **+39%** (0.904 → 1.261), with "audible electronic artifacts."
- **ScoreDec (arXiv 2401.12160):** GAN training is *required* for waveform codecs *"because of the difficulty of direct phase modeling"* — but also *"such adversarial learning hinders these codecs from preserving the original phase information."*

### 4.3 Yet every non-adversarial success in the literature is in your regime

- **Yamamoto Systems 3 vs 4:** multi-res STFT + **no** adversarial = 4.21 ± 0.09; with adversarial = 4.21 ± 0.09. Identical in copy-synthesis. The adversarial term paid off only in the full TTS pipeline (4.00 → 4.14), i.e. as robustness to *upstream prediction error*.
- **DEMUCS:** no GAN; L1 + 0.5·MR-STFT matched then-SOTA.
- **LifWavNet:** no GAN; L1 + 0.1·MR-STFT halves ECG HR and HRV error.
- **NeuroRVQ:** no GAN; 17× lower ECG reconstruction MSE, SOTA PTB-XL 43-class.
- **BioCodec:** GAN deliberately omitted; r = 0.89, SI-SDR 9.81 dB on EEG.
- **DAC-on-EEG:** GAN attempted, found unstable, removed.
- **EnCodec Table 2:** if you ever do add adversarial pressure, an **STFT-domain critic alone** is enough (MUSHRA 77.5 ± 1.8 vs 79.0 ± 1.9 with MPD added).

**Synthesis.** The papers that need the adversary are doing *generation* (many valid outputs, or robustness to a noisy conditioner). The papers that don't are doing *deterministic reconstruction* — your regime. **Start non-adversarial.** But the phase constraint is not optional: satisfy it with (a) the retained waveform L1 — your only phase constraint if you do nothing else — and/or (b) NeuroRVQ's circular sin/cos phase term, which on ECG was worth **−80%** val MSE versus **−41%** for log-amplitude. Reserve an STFT-domain critic as arm 4, weighed against the clinical risk of a decoder that hallucinates morphology, and against the two biosignal reports of adversarial instability.

---

## 5. Does reconstruction fidelity transfer to downstream discriminative quality? (Your actual target)

**This is the weakest link. Speech and vision provide explicit inversions; biosignals provide positive but uncontrolled evidence. Measure it; do not assume it.**

### 5.1 The cleanest inversion, inside one model: MagiCodec (arXiv 2506.00385), Tables 6 + 7

Same model, only the token rate varies:

| Config | Recon WER ↓ | Recon STOI | Recon PESQ | Recon ViSQOL | Recon SPK-SIM | TTS WER ↓ | **Emotion ACC ↑** | **Non-verbal ACC ↑** |
|---|---|---|---|---|---|---|---|---|
| 25 Hz | 6.59 | 0.88 | 1.90 | 3.85 | 0.61 | 5.47 | 0.54 | 0.57 |
| 50 Hz (mask 30%) | 3.17 | 0.93 | 2.56 | 4.16 | 0.76 | **3.30** | **0.70** | **0.63** |
| **100 Hz** | **2.23** | **0.95** | **3.00** | **4.34** | **0.87** | — | **0.58** | **0.57** |

**The 100 Hz config wins every reconstruction metric by a wide margin and loses emotion recognition by 12 points (0.70 → 0.58)**, back to the level of the badly-reconstructing 25 Hz config. *"doubling the rate to 100 Hz pushes reconstruction to its best numbers … but the longer sequences complicate autoregressive generation and thus does harm to downstream tasks."* Cross-codec: BigCodec has strong reconstruction (STOI 0.91, PESQ 2.17, UTMOS 3.73) but **TTS WER 6.49**, worse than WavTokenizer's 3.83 at similar reconstruction.

### 5.2 X-Codec / "Codec Does Matter" (arXiv 2408.17175) — three tables that line up devastatingly

Reconstruction (Table 6): baseline acoustic codec n_q=8 → Mel 0.54 / STFT 0.58 / UTMOS 3.72; X-Codec n_q=8 → Mel 0.62 / STFT 0.63 / UTMOS 4.01. **X-Codec is worse on reconstruction.**

Phonetic ABX error rate (Table 2, lower better): hubert-ls-960 3.3/4.1; EnCodec n_q=8 17.5/27.0; **DAC n_q=12 21.7/33.2**; baseline acoustic 20.1/28.3; SpeechTokenizer 3.6/4.5; **X-Codec 3.3/4.3**.

Downstream VALL-E (Table 1): GT WER 2.23; EnCodec AR 47.17 / AR+NAR 6.37; **DAC AR 85.55** / AR+NAR 6.81; baseline acoustic 22.32 / 7.70; **X-Codec-hubert 5.27 / 4.07**.

**DAC — the best-reconstruction codec in audio, and the one whose loss recipe the claim proposes copying — has the worst phonetic ABX and by far the worst AR-stage downstream WER.** X-Codec's authors deliberately traded reconstruction away and acknowledge it: *"the integration of semantic layers can slightly impair certain acoustic metrics such as Mel and STFT distance."* Their diagnosis is transferable to an ECG→LLM pipeline: *"most audio codecs focus on acoustic reconstruction which ignores the semantic information. As a result, LLM essentially tries to predict the local fluctuations of the audio signal, which is difficult."*

### 5.3 Semantic-VAE (arXiv 2509.22167) — the inversion again

| Front end | PESQ | STOI | UTMOS (recon) | → **TTS WER ↓** | TTS SIM |
|---|---|---|---|---|---|
| Vocos (mel) | 3.57 | 0.96 | 3.24 | **2.23** | 0.60 |
| **Vanilla VAE (64-d, 40 Hz)** | **3.75** | **0.97** | **3.57** | **2.65** | 0.60 |
| Semantic-VAE | 3.74 | 0.96 | 3.56 | 2.10 | 0.64 |

The vanilla VAE **beats the mel front-end on every reconstruction metric and is 19% worse on downstream WER.** Stated as a law (their Fig. 1): *"higher-dimensional latents improve reconstruction quality and speaker similarity but **degrade intelligibility**, while lower-dimensional latents improve intelligibility at the cost of reconstruction fidelity."*

### 5.4 A clean dissociation datapoint, and the latent-diffusion "HF is harmful" body

arXiv 2606.16969 Table 1: the **Qwen3-TTS tokenizer has STOI 0.65** (worst waveform fidelity in the table) and **WER 5.43%** (best-in-class intelligibility), *"reflecting its design objective of preserving semantic content and speaker identity over waveform fidelity."* WavTokenizer-75: STOI 0.90 but WER 11.37%. Not monotonically related.

A large converged body argues the *opposite of the claim's premise* — that HF latent content is what *harms* downstream generation:
- **"Improving the Diffusability of Autoencoders" (arXiv 2502.14831).** DCT analysis of FluxAE/CogVideoX-AE latents finds *"inordinate high-frequency components"*, and *"as the number of channels in the autoencoder's bottleneck increases, high-frequency components become more pronounced."* Suppressing them improves FID by 19% and FVD by ≥44% — while *"increasing the SE regularization strength naturally **worsens** the total reconstruction quality."* KL regularization is *"a double-edged sword"* that injects more HF.
- **arXiv 2511.22249:** *"decoders depend strongly on high-frequency latent components to recover details, whereas encoders under-represent high-frequency."*
- Same direction: GigaTok (2504.06561, *"scaling visual tokenizers improves image reconstruction quality, [but] it often degrades downstream generation quality"*), 2501.01423, 2412.16326, 2508.00413, 2511.12633, 2603.14645, 2604.16479. Audio versions: Re-Bottleneck (2507.07867), STAR-VAE (2606.23064, "Rate–Distortion–Regularity Trilemma"), XY-Tokenizer (2506.23325), ReLMCodec (2608.08286, *"tokens that support high-fidelity reconstruction are not necessarily easy for autoregressive models to predict"*), OmniCodec (2603.20638), AffectCodec (2605.23373, traces emotion loss to *"reconstruction-driven bit allocation"*).

### 5.5 The counter-direction, in biosignals

- **NeuroRVQ:** the paper is *designed* to test this and comes out positive — best mean balanced accuracy across 5 EEG tasks (+4.2 points), **doubles** HuBERT-ECG balanced accuracy on 43-class PTB-XL, beats PhysioWave and TinyMyo on all 4 EMG tasks, with a 5.9M backbone. *"high-fidelity tokenization is the critical ingredient for effective biosignal foundation models."* Caveat: **no controlled fidelity-vs-downstream sweep**, so it doesn't rule out the trade-off, it just doesn't observe it.
- **LifWavNet:** the MR-STFT loss improved *derived* quantities (HR, HRV from R-peak detection) **more** than it improved raw MRE — transfer better than the reconstruction metric suggested.
- **FAME:** correlation between the low-frequency-bias metric and linear-probe performance reaches **r = −0.77** on TUEV — i.e. spectral balance *predicts* downstream quality — but with the explicit caveat that it is **task-dependent** (helps ADHD, may not help low-frequency-driven tasks).
- **Your own prior result, and the best evidence you have:** the recon+aux tokenizer program raised the code-probe ceiling — **LVEF AUROC 0.77 → 0.85 and AFib AUROC 0.59 → 0.68, unsupervised, disjoint CIs — with reconstruction improving simultaneously.** A within-project demonstration that a reconstruction-objective change moved the discriminative content of the codes.

### 5.6 Why the two literatures disagree, and which applies

The speech/vision counter-examples are all **semantic/acoustic disentanglement** problems: the downstream target (text, class label) is a discrete low-rate variable that the reconstruction loss does not reward, so pushing on reconstruction spends bits on timbre, room acoustics, or texture the LM cannot use. **ECG has no analogous separation.** The diagnostic content *is* the morphology — QRS amplitude, ST deviation, notching, T-wave shape are simultaneously the "acoustic" detail and the "semantics." A 15–40 Hz deficit is not spending bits on the wrong thing; it is *losing* exactly the features (QRS slurring/notching, high-frequency QRS, intraventricular conduction detail) that carry the labels.

So I judge the transfer risk **real but lower for ECG than for speech**, and weight NeuroRVQ + FAME's r = −0.77 + your own aux-loss result above the speech counter-examples. But it is cheap to measure, and FAME's own caveat says the benefit will be **endpoint-specific**. **Gate on the probe, per endpoint.**

---

## 6. Counter-evidence, artifacts, and things that will bite you

### 6.1 Two of your three headline numbers likely have metric artifacts. Fix these before the run.

**(a) The ">100% relative error in 40–125 Hz" is probably mostly a near-zero-denominator artifact.** MBD hit this exactly and documented the fix (§1.6): clamp band SNR to ±25 dB, because *"it is virtually impossible to output a perfectly null level of energy in any given frequency band, although such empty bands could happen in real signals."* Your ECGs at 250 Hz were anti-alias filtered and are band-limited by acquisition; true energy in 40–125 Hz can be 30–50 dB below the 0.5–4 Hz band and, in the upper part, at the digitization floor. **Plot the absolute ground-truth PSD in 40–125 Hz and re-report with clamping and an absolute-energy floor before interpreting >100% as hallucination.** If the true energy is at the floor, this band is not a defect, and weighting it in the loss will teach the model to reproduce quantization noise.

Resolve the tension explicitly: NeuroRVQ (citing Kligfield 2007) treats >100 Hz as "primarily noise" and resamples ECG to 200 Hz — but the same AHA/ACC/HRS standardization recommends a **150 Hz** upper cutoff for adults *precisely because low upper cutoffs underestimate R-peak amplitude*. So **15–40 Hz definitely matters** for your 57% R-peak error; **40–125 Hz is genuinely ambiguous.** Weight accordingly.

**(b) Your R-peak amplitude error may be inflated by misalignment, and will become more so under a magnitude-spectral loss.** Kolbæk et al.: *"SDR and SI-SDR may severely under-estimate the performance of systems … trained using loss functions that do not penalize time-shifts … both **failed completely** when the reference and the processed signal were not perfectly aligned."* A magnitude-STFT loss is shift-tolerant within a window. **Measure R-peak amplitude error after per-beat alignment (or as max over a ±3-sample window), and report R-peak timing error separately.**

**(c) Scalar reconstruction metrics are blind to >40 Hz failures.** BrainCodec Table A5 vs Figure A1 (§2.7): PRD, PRD-spec, RMSE, SNR are all a wash between two models, one of which has *"clear artifacting above 40 Hz."* **Band-resolved measurement is not optional.**

### 6.2 Single-resolution spectral loss is worse than no spectral loss

Two independent demonstrations, one of them on ECG:
- Yamamoto Table 2: single-STFT MOS **1.36** vs multi-res **4.06**.
- LifWavNet Table VI: L1-only MAE_HR 0.95 bpm → single-window STFT **1.35 / 1.52 bpm** (worse) → MR-STFT **0.52**. MAE_RMSSD 23.4 → **71.9 / 36.5** (much worse) → 12.3 ms.

**Ship ≥4 scales or don't ship the arm** — a single-scale implementation is the most likely cause of a false negative.

### 6.3 **Log-magnitude is the wrong ingredient** — the claim's named mechanism is the loser in the one controlled sweep

**Braun & Tashev, "A consolidated view of loss functions for supervised deep learning-based speech enhancement" (arXiv 2009.12286), Table 2.** ~20 losses, one fixed architecture, Chime-2 WSJ-20k, PESQ (SI-SDR):

| Loss form | magnitude | complex | combined |
|---|---|---|---|
| **LSD (log-magnitude)** | **3.04 (8.59)** | 3.03 (8.31) | — |
| magMSE / cMSE | 3.16 (9.57) | 3.10 (9.58) | 3.17 (9.58) |
| **magMAE / cMAE (L1 on linear magnitude)** | **3.25 (9.73)** | 3.08 (9.68) | **3.25 (9.75)** |
| Comp (power-compressed, c = 0.3) | 3.25 (9.45) | 2.88 (9.21) | **3.31 (9.42)** |
| wLSD (energy-weighted log) | 3.19 (9.12) | 3.21 (8.88) | — |

**Plain L1 on linear magnitude beats log-magnitude by 0.21 PESQ and 1.14 dB SI-SDR — log-magnitude is the *worst* magnitude loss in the table.** The reason given is the mechanism that matters for peaks: *"the standard LSD suffers from the problem of producing **large errors also at low energy bins, which are perceptually less relevant**"* — log compression **inverts the weighting away from the high-energy bins where R-peaks live.** Also: fully-complex compressed loss shows *"a significant performance drop"* (2.88); *"combining magnitude-only with phase-aware objectives always leads to improvements"* (magnitude alone is never optimal); and a portability warning — *"we also could not confirm the effectiveness of perceptually motivated weightings, such as the AMR weighting … which performed significantly worse than the unweighted MSEs"*, with SDW's optimal λ drifting 0.3 → 0.5 → 0.6 across papers.

**Consequence for the recipe: do not build the loss on log-magnitude alone.** Yamamoto's `L_sc + L_mag` already pairs a *linear*-magnitude relative term with the log term, which is why it works; keep both, and sweep their balance.

### 6.4 Unnormalized spectral targets inherit MSE's power weighting

FAME (§2.5), verbatim: *"explicitly modeling frequency does not guarantee balanced supervision: in reconstruction-based pretraining, **unnormalized targets preserve large power differences across frequency components, causing high-power components to dominate the loss even in the time–frequency domain**."* This is the deepest objection to the claim and the reason the recipe in §7 adds per-band normalization rather than relying on log compression alone. Partial mitigations that exist in the wild: Yamamoto's `L_sc` (globally normalized), BrainCodec's `1/|S_i(x)|` per-bin normalization, SoundStream's `α_s = √(s/2)` per-scale weighting. FAME's per-band, corpus-level standardization with equal band weights is the complete version.

### 6.5 Magnitude/phase compensation *causes* mid-to-high-band attenuation

arXiv 2608.30739 (§1.7): *"when phase estimation is unreliable, the phase-aware loss **drives the estimated magnitude toward zero**"*, with the over-attenuation *"predominantly concentrated in mid-to-high frequency regions."* Wang et al. 2108.05470 give the geometry: when phase error exceeds π/2, the loss-minimizing magnitude is zero. Scope note: this bites hardest for **compressed complex / phase-aware** losses; a pure magnitude loss has the different failure (§4.1). Either way, **a well-constrained phase is the precondition for a magnitude loss to help the high band.**

### 6.6 Spectral loss can be outright worse than a naive loss on transient targets

**PNP Sound Matching (arXiv 2301.02886), Table 1.** 100k synthetic drum sounds — transient-dominated, inharmonic — EfficientNet-B0:

| Loss | Pitch | JTFS distance ↓ | **MSS metric** ↓ |
|---|---|---|---|
| P-loss (parameter MSE) | Known | **22.23 ± 2.17** | **0.31 ± 0.013** |
| Multi-scale spectral (MSS) | Known | 31.86 ± 0.332 | 0.335 ± 0.005 |
| PNP (JTFS) | Known | 23.58 ± 0.877 | 0.335 ± 0.005 |
| P-loss | Unknown | 61.91 ± 6.26 | 1.02 ± 0.094 |
| **Multi-scale spectral (MSS)** | Unknown | **138.95 ± 37.12** | **1.59 ± 0.307** |
| PNP (JTFS) | Unknown | 61.21 ± 1.207 | 0.97 ± 0.019 |

Training with a multi-scale spectral loss is **2.2× worse than a naive parameter MSE** on the perceptual metric — **and worse even measured by the MSS metric itself** (1.59 vs 1.02), with exploding variance (±37.12 vs ±6.26). Diagnosis: *"spectral loss is a poor predictor of pitch intervals and its gradient may be computationally expensive; hence a slow convergence"* and *"extreme deformation of the optimization landscape may lead to … numerical instability facing stochastic gradient descent with spectral loss."*

**FNO + spectrogram loss (arXiv 2511.08753)** — written by proponents, and documents three failure modes: (i) **gradient conflict** — for linear dynamics, PSD-shape error with the spectrogram loss is *non-monotonic* in dataset size, degrading at 2¹⁰ and 2¹¹ where plain MSE improves monotonically, *"the spectrogram term can induce gradient conflict and slightly degrade accuracy relative to plain MSE … For linear systems trained on large datasets, it can be reduced or removed"*; (ii) **it makes transient/OOD test signals worse** — on chirps, impulses and step changes, *"the model cannot adapt because it has been explicitly trained to suppress exactly the spectral features these test signals require"*; (iii) the exact failure your project is trying to avoid — ***"predicted amplitudes collapse — energy ratios can fall to small values, though spectral coherence remains high. That contradiction is important, as the model tracks the shape of the frequency distribution while losing magnitude"***, and *"Broadband training increases robustness but **lowers peak accuracy**."*

### 6.7 Goodhart / tautology

MBD Table 3 is the case study (§1.6): the spectral-loss model wins high-band Mel-SNR by 5.95 dB and loses the human test. Kolbæk's "optimize the loss that resembles your metric" cuts both ways. **Your band-relative-error metric will improve almost by construction. Pre-register readouts that are not the loss** (§7.6).

### 6.8 Spectral bias is not purely a loss phenomenon

The F-principle literature (Xu et al. arXiv 1901.06523, 1807.01251; Rahaman et al. 1806.08734) predicts your error ordering exactly. But arXiv 1811.10146 shows **the F-principle holds for general loss functions, not just MSE**, and arXiv 2105.11675 argues there is *"a critical [upper] limit of the decaying rate w.r.t. frequency."* FAME independently reports the low-frequency bias **worsens with model capacity** and does not improve with data scale. So a reweighted loss fights the optimizer; it does not abolish the bias. **Expect a partial fix.** If the arm takes 15–40 Hz relative error from 0.80 to ~0.45, that is a success consistent with the literature, not a failure. Also: RouteTS (2608.14682) notes *"frequency-domain models over-smooth transient spikes"* — the bias has a mirror image.

### 6.9 STFT vs wavelet for transients is a published NULL

**arXiv 1903.12392** is the direct head-to-head: neural vocoder, CMU-ARCTIC SLT, 162 crowdsourced evaluators, 40 evaluations/pair. Result: *"the proposed CWT loss was **as good as** our previous STFT-based loss"* and *"we could not observe **any benefits** from combining the proposed CWT loss and STFT-based loss."* All pairwise comparisons significant **except** STFT vs STFT+CWT. Plus a buried warning: *"it was found that a **noisy speech waveform was generated when CWT phase spectral loss was used**. Thus, we omitted this loss."* This undercuts "switch to wavelets for transients" as much as it undercuts "STFT's fixed resolution is the problem" — **so treat the wavelet variant (§7.5) as a cheap alternative, not an upgrade.** Note the discriminator-side pattern though: multiple papers replace STFT with CQT or wavelets specifically because fixed TF resolution is inadequate for transients (arXiv 2311.14957, 2404.17161, 2512.03486, 2609.03357, 2202.10690) — but always in the **discriminator**, never in a reconstruction loss.

### 6.10 Competing levers the ablations rank at or above the loss change

From DAC Table 2, by SI-SDR effect: adversarial (+8.05 dB) ≫ **snake / periodic activation (+2.20 dB)** > multi-scale mel loss (+1.44 dB). From Vocos/iSTFTNet/FreeGAN: output parameterization and the amplitude-prior architecture dominate loss terms. From arXiv 2607.08545: stride schedule determines 31–35% alias collapse before training starts.

You have swept width, depth, resolution and quantizer depth — but **not activation function, not output parameterization, and not stride schedule.** Two of these are nearly free and should go in the same sweep (§7.5).

---

## 7. Recommended recipe for a 250 Hz, 10 s, 12-lead ECG

### 7.1 Loss — arm A (primary)

Three terms, all with published biosignal precedent, no GAN:

```
L_total = 1.0 · L1_waveform                 [phase constraint + stable gradients — NeuroRVQ, BioCodec, LifWavNet, DEMUCS all keep this]
        + λ_spec · L_MS_SPEC                 [the intervention]
        + λ_phase · L_phase                  [CO-PRIMARY, not optional — NeuroRVQ's largest single lever on ECG]
        + L_commit + L_aux                   [unchanged]
```

**L_MS_SPEC — multi-resolution, linear-frequency, and per-band normalized.** Two variants; run both, they are the actual scientific question:

*A1 — the classical MR-STFT (Yamamoto/DEMUCS/LifWavNet form), per lead:*
```
L_MS_SPEC = (1/M) Σ_m [ L_sc^(m) + L_mag^(m) ]
L_sc^(m)  = ‖ |X_m| − |X̂_m| ‖_F / (‖ |X_m| ‖_F + ε)          # LINEAR magnitude, relative — keep this, per §6.3
L_mag^(m) = (1/N) ‖ log(|X_m|+ε) − log(|X̂_m|+ε) ‖_1          # log term — necessary but NOT sufficient alone
```

*A2 — FAME-style per-band-normalized log-power (the mechanistically complete version):*
```
a_{f,u}   = log(|X_{f,u}|² + ε)
A_{b,u}   = mean over the bins of band b                       # bands: 0.5–5, 5–15, 15–25, 25–40, 40–70, 70–125 Hz
Ã_{b,u}   = (A_{b,u} − μ_b) / (σ_b + ε)                        # μ_b, σ_b from the TRAINING CORPUS, per band, per lead
L_MS_SPEC = (1/|B|) Σ_b (1/|Ω_b|) Σ_u (Â_{b,u} − Ã_{b,u})²     # EQUAL weight per band
```
A2 is the only formulation that provably removes the |X_f|² power weighting that FAME's Parseval derivation identifies as the root cause of your error ordering. A1 only partially removes it (L_sc is globally, not per-band, normalized; L_mag inverts the weighting per §6.3). **If you can only run one, run A2 — but A1 is the one with ECG precedent (LifWavNet), so running both is the informative comparison.**

Implementation notes:
- **Per lead, averaged over the 12 leads.** Each lead has its own spectrum; do not concatenate.
- **Linear frequency, NOT mel.** Mel is an auditory warping with no ECG justification; MIDT-ECG's own rationale for mel is that it *"places greater emphasis on the diagnostically-rich low-frequency bands"* — the opposite of your objective. DAC documents that fixed mel bin counts create *"holes in the spectrogram especially at low filter lengths."* DAC's own HF metric uses linear STFT. DAC-on-EEG replaced mel with a linear spectrogram for exactly this reason. And a linear-STFT loss is directly commensurate with your band-error diagnostic.
- **ε matters more than any other constant.** Set it from the *measured* ground-truth PSD so it sits at or just below the true noise floor of the 40–125 Hz band. This single number decides whether the loss teaches morphology or teaches quantization noise (§6.1a).

**Window set (Hann), hop = window/4:**

| Scale | Window (samples @250 Hz) | Duration | Hop | Δf = f_s/n_fft | Purpose |
|---|---|---|---|---|---|
| 1 | **32** | 128 ms | 8 | 7.8 Hz | QRS upstroke / notching — DAC: "lowest hop … critical for fast transients and high frequencies" |
| 2 | **64** | 256 ms | 16 | 3.9 Hz | Whole QRS + adjacent ST; ≈ NeuroRVQ's 200 ms ECG patch |
| 3 | **128** | 512 ms | 32 | 2.0 Hz | Single beat / QT interval |
| 4 | **256** | 1.02 s | 64 | 0.98 Hz | ≈1 RR interval; = LifWavNet's shortest (W=200 @200 Hz) |
| 5 | **512** | 2.05 s | 128 | 0.49 Hz | Resolves 0.5–4 Hz; ≈ LifWavNet W=400 |
| 6 | **1024** | 4.10 s | 256 | 0.24 Hz | Baseline wander / respiratory; ≈ LifWavNet W=800 |

Provenance: scales 4–6 mirror LifWavNet's validated ECG set (200/400/800 @200 Hz) rescaled to 250 Hz. Scales 1–2 add the short windows that DAC and Yamamoto both identify as transient-critical and that **LifWavNet lacks** — its shortest window is 1 s, which is plausibly why its MRE gain was equivocal even as its R-peak-derived metrics halved. Scale 1 at hop 8 gives ~3–4 frames across an 80–100 ms QRS, the direct analogue of DAC's hop-8 finding. If you must economise, drop scale 6 first. **Never fewer than 4 scales** (§6.2).

**λ_spec.** The GAN-trained audio codecs sit at 10:1 and ∞:1 because a discriminator supplies phase; every non-adversarial model sits between 1:10 and 2:1 (§2.13). You have no discriminator, so the waveform L1 is your primary phase constraint and must not be drowned. **Sweep λ_spec ∈ {0.1, 0.3, 1.0}, primary = 0.3** — 0.1 is the ECG-validated point (LifWavNet), 1.0 is the biosignal-tokenizer point (NeuroRVQ), 0.3 sits near DEMUCS's 0.5. Consider also DAC-on-EEG's **annealing** schedule (waveform weight high early, reduced later *"to prevent smoothing effects that diminished peak amplitudes"*) as a fourth cell.

Strongly consider **EnCodec's loss balancer** (Eq. 5) so λ means "fraction of total gradient" rather than an unscaled multiplier — important here because your ECG is in mV while the log-power term is dimensionless, and because this repo has a documented history of PSA-vs-mV scale confusion.

**L_phase — co-primary, not optional.** NeuroRVQ's ECG numbers put the circular phase term at −80% val MSE vs −41% for log-amplitude; Vocos' oracle ablation says phase is the entire bottleneck; Wang et al. show a magnitude-only objective produces SI-SDR −9.09 dB. Use the sin/cos + cosine-similarity form, **λ_circle = 0** (NeuroRVQ Table 3: ECG 0.115 at λ=0 vs 0.144 at λ=0.1):
```
L_phase = 1 − Σ_i (ĉ_i cos φ_i + ŝ_i sin φ_i)/√(ĉ_i² + ŝ_i² + ε)
```
**Never raw-phase MSE** — discontinuous at ±π, loss → 4π² for two nearly identical angles (NeuroRVQ App. A). A lighter-weight alternative with its own precedent: BioCodec's decomposition of each complex spectrogram into log-magnitude / cos / sin components with weights **[1.0, 0.2, 0.2]**, which they report *"helped the model avoid drifting to inverted waveforms."* Caveat: arXiv 1903.12392 found a CWT *phase* loss generated noisy output, so validate the phase term on its own before combining.

### 7.2 Optional high-band weighting — arm A3, only after A

Follow Song et al. on both form and magnitude: a time-invariant frequency weight inside the spectral terms, **normalized to [0.5, 1.0]** — a 2× dynamic range, *"for a stable convergence."* Shape: emphasize **15–40 Hz**, hold 0.5–15 Hz at baseline, **taper 40–125 Hz back down** (per §6.1a). Note that A2's equal-band weighting already achieves most of this more principledly.

Expected magnitude from the literature: small and two-sided. Song et al. +0.10 to +0.24 MOS; arXiv 2608.30739 −9.5% HF C-RMSE at the cost of −0.02 DNSMOS / −0.05 PESQ / −0.08 SI-SDR; UniSRCodec's band-weighted reconstruction loss was a **null** on the high band (STFT-44 2.250 → 2.247). **Run it as a sweep and report the low-band and overall cost, not just the HF gain.** And **never pre-emphasize the target signal** (§1.7: PWG MOS 4.11 → 1.72).

### 7.3 Do NOT do

- Do not drop the waveform L1. It is your only phase constraint absent a phase term or a discriminator. Wang et al.: magnitude-only → SI-SDR −9.09 dB.
- Do not use a mel-warped spectral loss. It up-weights exactly the band you already reconstruct well (MIDT-ECG).
- Do not use log-magnitude as the sole spectral term. It is the worst of ~20 magnitude losses tested and it de-emphasizes the high-energy bins where R-peaks live (§6.3).
- Do not use a single window size (§6.2).
- Do not pre-emphasize / high-pass the target ECG (§1.7).
- Do not add a GAN in the first arm. Two biosignal papers report adversarial instability on physiological data, and an adversarial ECG decoder that hallucinates plausible QRS morphology is a clinical liability, not a win (§3.4).

### 7.4 Near-free things to change in the same run

1. **Snake activation** `x + (1/a)sin²(ax)` in encoder and decoder. DAC's largest *architectural* lever (SI-SDR 6.92 → 9.12; mel 1.17 → 1.09), and a periodic inductive bias for a quasi-periodic signal. One line.
2. **Verify the training crop yields ≥ ~40–80 tokens per example.** arXiv 2606.16969 showed a short fixed clip at a low frame rate starves the decoder of inter-token context and produces a *catastrophic apparent* resolution failure (STOI 0.46 → 0.89, WER 107.4% → 15.37%) that is purely a config bug. At 8.2 Hz you are exactly in that regime. **Check before spending a run.**
3. **Audit the stride schedule and receptive field.** Compute Δf = f_s/R for the encoder's total receptive field and compare to the 15–40 Hz separation you need; check the stride factorization for the alias-collapse pattern in arXiv 2607.08545 (31–35% frequency-primitive collapse, r ≈ 0.99 predictable, *"cannot be corrected post-hoc"*). A spreadsheet exercise that could pre-empt a null arm.
4. **Confirm mV-scaled `npy_path`, not FFT-normalized `waveform_path_psa`.** A spectral loss on an FFT-power-normalized signal measures a transform of a transform, and the repo memory flags PSA as the accidental default in most configs. Compounding this: BioCodec found a **20% amplitude gain shift flips >half of first-quantizer code assignments** — amplitude scaling is not a cosmetic preprocessing choice here.
5. **Budget a learning-rate sweep inside each loss cell.** Kolbæk et al.: a sub-optimal LR *"can lead to sub-optimal results and erroneous conclusions when systems trained to optimize different loss functions are compared."*

### 7.5 A cheap alternative worth one cell — wavelet subbands (arm B)

Both the ECG-compression literature (WWPRD/WEDD are wavelet-subband distortion measures) and MMR's PPG ablation (Haar > db4/bior4.4 because smoother wavelets *"miss these fine transients"*; L3 > L5; small patches > large) argue a dyadic wavelet decomposition is a well-matched multi-resolution basis for transient-carrying biosignals, and PhysioWave already applies learnable wavelets to ECG. A DWT-subband L1 + per-band-normalized log-energy loss is ~20 lines.

**But hold expectations down:** the one direct head-to-head (arXiv 1903.12392) found a CWT spectral loss *"as good as"* an STFT loss, with **no benefit from combining them**, and a CWT phase loss that produced noisy output. Treat this as a cheap alternative basis, not an upgrade.

### 7.6 Evaluation panel — pre-register before the run

| Layer | Metric | Why |
|---|---|---|
| Target symptom | Relative error in 0.5–5 / 5–15 / **15–40** / 40–70 / 70–125 Hz, **clamped ±25 dB with an absolute-energy floor** (MBD protocol) | Your headline; the clamp is what makes the top bands interpretable (§6.1a) |
| Anti-Goodhart, waveform | Per-lead Pearson ρ, PRD, **PRDN1**, SI-SDR | Guards against DAC's "spectral metrics fine, SI-SDR 9.12 → 1.07" and Wang's −9.09 dB failure |
| Anti-Goodhart, clinical | **WDD** (18 delineated PQRST features, Zigel & Cohen), **aligned** R-peak amplitude error in mV (±3-sample tolerance), R-peak **timing** error, QRS duration, ST level | Domain-standard and not the thing you optimize. **Use WDD, not WEDD — WEDD deliberately discounts high-frequency subbands** (§2.11) |
| Spectral balance | FAME's band-wise **recoverability** from the frozen embedding (per-band-standardized targets) + `B_low`, `I_freq`, `S_10` | Measures the thing the loss is supposed to fix, in representation space rather than output space; FAME reports r = −0.77 with linear-probe performance |
| Decision variable | **Code-probe AUROC** for LVEF ≤40, AFib, SHD — 2 dp, with 95% CI | The actual gate. Your aux-loss program moved LVEF AUROC 0.77 → 0.85 and AFib AUROC 0.59 → 0.68 this way |
| Real target | LLM-judge / downstream interpretation score | §5 says this can move the opposite way; must be measured |
| Both paths | Every metric above for **quantized AND unquantized** reconstruction | Separates "the loss fixed it" from "rate now binds" in one run (§3.5) |

---

## 8. Final recommendation

**Run it. Confidence: high that a multi-resolution frequency-domain objective moves the measured band error; moderate that it moves the code probe; low-to-moderate that it moves LLM interpretation quality. But run the corrected recipe, not the recipe in the claim.**

**Why it is the right next experiment.**
1. **Your elimination sequence is dispositive on everything else.** Capacity (×4 width, ×50 decoder), resolution (×2), quantizer depth, and rate (the unquantized path being equally bad) are all ruled out by your own experiments. §3 independently confirms frame rate and bitrate cannot be the cause: you sit at a 15× Nyquist/frame ratio and 0.197 bits per input sample, 10–330× and ~1× respectively versus codecs that reconstruct full-band audio. FAME independently reports that the low-frequency bias **worsens with capacity and does not improve with data scale** — which retrospectively explains why your capacity sweeps were null and predicts they would have been null at any size. The objective is the surviving lever.
2. **The mechanism is derived, not hand-waved, and predicts your exact numbers.** FAME's Parseval identity: `‖x−x̂‖² ∝ Σ_f |X_f|²·|r_f|²`, so a waveform loss implicitly weights *relative* error by *signal power*. On an ECG spectrum falling tens of dB from 1 Hz to 40 Hz, relative error is forced to grow with frequency — 0.63 → 0.80 → >1.0, exactly as measured. Corroborated verbatim by TFM-Tokenizer (*"high-energy, low-frequency signals often dominate the spectrum … models tend to overemphasize the dominant low-frequency features while neglecting the high-frequency details"*), by TF-TransUNet1D on ECG (*"prevents the network from simply smoothing the signal, a strategy that may minimize MSE but also attenuate important high-frequency components"*), and by 25 years of ECG-compression work (*"the PRD … assumes equal error contribution over the whole ECG … numerical error of the same degree in the QRS complex and the P wave do not imply the same level of diagnostic error"*).
3. **Your exact failure mode is documented, in a biosignal codec, with the remedy.** DAC-on-EEG: *"The waveform loss was initially weighted more heavily … then gradually reduced to prevent smoothing effects that diminished peak amplitudes and biased outputs toward the signal mean."*
4. **Two 2025 ECG-relevant papers ablate close to this and both come out positive.** LifWavNet: L1-only → L1+MR-STFT gives ρ 0.633 → 0.723, HR error 0.95 → 0.52 bpm, HRV error 23.4 → 12.3 ms. NeuroRVQ: log-amplitude + temporal cuts ECG val MSE 41% at matched architecture, and the tokenizer doubles HuBERT-ECG's balanced accuracy on 43-class PTB-XL.
5. **It is cheap and non-destructive**, and every biosignal precedent achieves it with no GAN.

**The three corrections that decide whether the result is real and readable.**
1. **Do not build the loss on log-magnitude.** In the one controlled 20-loss sweep, log-spectral-distance is the *worst* magnitude loss, because log compression amplifies low-energy bins and de-emphasizes the high-energy bins where R-peaks live. And FAME shows unnormalized spectral targets inherit the very power weighting you are escaping. **Use per-band-normalized log-power with equal band weights (arm A2), keep the linear-magnitude relative term (L_sc), and run the classical MR-STFT (arm A1) as the ECG-precedented comparator.**
2. **Treat phase as co-primary, not optional.** NeuroRVQ's ECG ablation puts the circular phase term at −80% versus log-amplitude's −41%; Vocos' oracle decomposition says phase is the entire bottleneck; Wang et al. show a magnitude-only objective yields SI-SDR of −9.09 dB — worse than doing nothing — while achieving the best magnitude spectrum. A magnitude-only loss can make your band-error metric better and your R-peak amplitude worse. Keep the waveform L1 **and** add the sin/cos circular phase term.
3. **Fix the metrics first, and gate on the probe.** Clamp band error to ±25 dB with an absolute floor so 40–125 Hz stops being division by a noise floor; align R-peaks before measuring amplitude so a shift-tolerant loss doesn't read as a regression; and remember BrainCodec's demonstration that PRD/RMSE/SNR are *blind* to >40 Hz artifacting that is obvious in a spectrogram. Then gate on **code-probe AUROC (2 dp, 95% CI)** and the LLM-judge score — not on the band-error metric, which will improve almost by construction. DAC, whose loss recipe the claim proposes copying, has the worst phonetic ABX (33.2) and worst downstream WER (85.55%) of any codec tested; MagiCodec's best-reconstruction configuration loses 12 points of emotion accuracy. **If band error improves and the probe does not, that is a valuable negative result** — it says the 15–40 Hz deficit was not what was capping interpretation, and you should redirect to the semantic-side levers (bridge, readout, aux heads) your own notes already show move the probe.

**Concretely, the run.** Arms A1 and A2 × λ_spec ∈ {0.1, 0.3, 1.0} (+ one annealed cell), 6 linear-frequency scales at windows [32, 64, 128, 256, 512, 1024] samples with hop = win/4, per lead, waveform L1 retained at 1.0, circular sin/cos phase term with λ_circle = 0, no GAN, snake activation swapped in, EnCodec loss balancer, per-cell LR sweep, on mV-scaled data, evaluated on the quantized *and* unquantized paths against the §7.6 panel. Before launching: check tokens-per-training-crop, and compute Δf = f_s/R plus the stride factorization. GPUs 2,3 per project convention.

**Publication note.** No biosignal paper ablates λ_spectral : λ_waveform against a peak-amplitude or band-resolved readout, and no ECG tokenizer uses a multi-scale spectral loss at all. If this arm works, that is the paper.

---

## Bibliography

**Audio codecs / vocoders.** SoundStream arXiv 2107.03312 (α_s=√(s/2); Table III frame-rate null; capacity/quantizer trades) · EnCodec arXiv 2210.13438 (λ_t=0.1/λ_f=1; loss balancer Eq. 5; Table 2 discriminator ablation) · DAC arXiv 2306.06546 (Table 2: multi-scale-mel 9.12 vs 7.68 SI-SDR; no-discriminator 9.12→1.07 + buzzing; relu→snake 6.92→9.12; mel weight 15, no waveform term; mel-bin "holes") · Parallel WaveGAN arXiv 1910.11480 (Table 2: single-STFT 1.36 vs multi-res 4.06; ClariNet ±adversarial identical) · Perceptually Weighted MR-STFT arXiv 2101.07412 (loss-domain weighting +0.24 MOS, W ∈ [0.5,1.0]; target pre-emphasis catastrophic) · Vocos arXiv 2306.00814 · **Revisiting Vocos arXiv 2607.24323** (oracle mag/phase decomposition; "regularizing predicted STFT coefficients … may be counterproductive") · **FreeGAN arXiv 2508.07711** (5 vocoders lose UTMOS without GAN; BigVGAN fails to converge; "high-frequency phase prediction degraded noticeably after removing GAN") · **UniSRCodec arXiv 2601.02776** (Table II: discriminator −39%, band-weighted loss ≈ null on the high band) · **BSCodec arXiv 2511.06150** (HF fixed by band-splitting; 5-band config much worse on narrow-band speech: PESQ 1.961 vs 2.915) · Multi-Band Diffusion arXiv 2308.02560 (Table 3 Mel-SNR-H 15.21 vs 9.26 with inverted MUSHRA; ±25 dB clamping protocol) · Gritsenko GED arXiv 2008.01160 (GAN-free MOS 4.03; no-repulsive-term 3.00, "metallic") · ScoreDec arXiv 2401.12160 · Probing Low Frame Rate Degradation arXiv 2606.16969 (frame-rate cliff = config bug; 1.6 Hz/192 bps still intelligible; codebook and collision nulls; STOI/WER dissociation) · **Structural Bottlenecks on Frequency Representation arXiv 2607.08545** (31–35% alias collapse, r≈0.99 predictable; bandwidths 10–35× above Δf = f_s/R) · Upsampling artifacts arXiv 2010.14356, 2111.11773; Aliasing-Free Synthesis arXiv 2512.20211; Fourier is Frontier arXiv 2608.19843 · CQT/wavelet discriminators arXiv 2311.14957, 2404.17161, 2512.03486, 2609.03357, 2202.10690.

**Speech enhancement (non-adversarial regression — closest task structure).** DEMUCS arXiv 2006.12847 (Table 3: removing MR-STFT costs PESQ 2.86→2.68; weight 0.5) · Kolbæk et al. arXiv 1909.01019 ("optimize the loss that resembles your metric"; SDR/SI-SDR fail under time-shift; per-loss LR retuning) · **Braun & Tashev arXiv 2009.12286** (Table 2: **log-magnitude is the worst magnitude loss**; L1-on-linear-magnitude +0.21 PESQ / +1.14 dB; perceptual weightings did not port) · **Wang, Wichern & Le Roux arXiv 2108.05470** (Table II: magnitude-only → **SI-SDR −9.09 dB** vs waveform-L1 +4.22; optimal magnitude = 0 when phase error > π/2) · Spectrally Adaptive Loss arXiv 2608.30739 (phase-aware loss *causes* mid-to-high-band over-attenuation; HF gains small, overall metrics worse) · STFT-vs-CWT spectral loss arXiv 1903.12392 (**null**; CWT phase loss produced noisy output).

**Downstream / reconstruction-vs-semantics.** X-Codec arXiv 2408.17175 (DAC: best reconstruction, ABX 33.2, VALL-E WER 85.55; X-Codec trades Mel 0.54→0.62 for WER 22.32→5.27) · **MagiCodec arXiv 2506.00385** (Tables 6+7: 100 Hz wins every reconstruction metric, loses emotion ACC 0.70→0.58) · **Semantic-VAE arXiv 2509.22167** (vanilla VAE beats mel on all reconstruction metrics, 19% worse TTS WER) · **Improving the Diffusability of Autoencoders arXiv 2502.14831** (HF latent content is *harmful*; suppressing it improves FID 19%/FVD ≥44% while worsening reconstruction) · arXiv 2511.22249, 2501.01423, 2504.06561 (GigaTok), 2412.16326, 2508.00413, 2511.12633, 2603.14645, 2604.16479 · Audio: Re-Bottleneck 2507.07867, STAR-VAE 2606.23064, XY-Tokenizer 2506.23325, ReLMCodec 2608.08286, OmniCodec 2603.20638, AffectCodec 2605.23373, LLM-Codec 2604.17852.

**Biosignals.** **NeuroRVQ arXiv 2510.13068** (Table 2 ECG 1.956→1.417→0.843→0.115; phase −80% > log-amp −41%; circular phase Appendix A; λ_circle=0 best; ECG 200 ms patch @200 Hz; PTB-XL 43-class doubled) · **LifWavNet arXiv 2510.27692** (Table VI: L1-only ρ 0.633/0.95 bpm/23.38 ms → +MR-STFT 0.723/0.52/12.29; single-window worse than none; W=800/400/200 @200 Hz, α=0.1) · **BioCodec arXiv 2510.09095** (λ_t=0.2 Huber β=0.7, λ_f=1.0 MS-STFT log-mag/cos/sin [1.0,0.2,0.2], λ_w=0.25; GAN omitted by design; r=0.89, SI-SDR 9.81; 20.8 Hz frames; **20% gain shift flips >half of first-quantizer codes**; EEG/EMG only) · **DAC-on-EEG arXiv 2511.23142** (the verbatim peak-flattening report + annealing remedy; mel→linear spectrogram; adversarial unstable) · **FAME arXiv 2608.01898** (Parseval derivation; "unnormalized targets … dominate the loss even in the time–frequency domain"; per-band standardization; bias worsens with capacity; r = −0.77 with linear probe; task-dependent caveat) · **LaBraM arXiv 2405.18765** (Table 7: **Fourier-vs-raw-waveform is a wash tilting to raw**; motivation was convergence, not HF) · **BrainCodec arXiv 2502.17462** (1/|S_i(x)| normalization; amplitude-invariant line-length loss; **Table A5 vs Fig A1: PRD/RMSE/SNR blind to >40 Hz artifacting**) · TFM-Tokenizer arXiv 2502.16060 (low-frequency-dominance mechanism; ablates input not target) · BrainRVQ arXiv 2602.16951 (phase is the weak domain: r 0.577 / SNR 2.0 dB) · Neuro-BERT arXiv 2204.12440 (FIP; +0.86/+0.47 accuracy) · **MIDT-ECG arXiv 2510.05492** (mel warping deliberately favours low frequencies; removing it → +45% inter-lead correlation error, distorted P/T; never QRS) · TF-TransUNet1D arXiv 2508.20398 · PhysioWave arXiv 2506.10351 · MMR (PPG) arXiv 2601.12215 (Haar > smooth wavelets for "abrupt waveform changes"; L3 > L5; small patches > large) · SpO₂ TF PPG arXiv 2607.07996 · SpecMoE arXiv 2603.16739 (counter-claim) · LEAST arXiv 2506.22495 (**inverted frequency vocabulary — miscitation hazard**) · ECG tokenizers with no spectral loss: HeartLLM 2508.15338, ECG-Byte 2412.14373 (99th-percentile R-peak clipping by construction), HeartLang 2502.10707, RhythmBERT 2602.23060, Beat-Synchronous 2608.30367, and this project's QINCo tokenizer doi 10.64898/2026.07.22.26358591.

**Classical ECG distortion measures.** Zigel, Cohen & Katz, WDD, IEEE TBME 47(11):1422–1430, 2000, PMID 11077735 · **Kovács et al., arXiv 2210.00218 / Comput Biol Med 2022, PMID 36191392** ("the PRD … assumes equal error contribution over the whole ECG"; mgh184 case) · **Němcová et al., BioMed Res Int 2018:1868519, PMC6077674** ("the QRS complex is more distorted than the P wave"; pacemaker spikes removed) · Al-Fahoum, WWPRD, IEEE TITB 10(2):182–191, 2006 · Manikandan & Dandapat, WEDD, Biomed Signal Process Control 2(2):80–96, 2007 (**deliberately discounts HF subbands — use WDD instead**) · PMID 9401225, 8325008/PMC2248130, 1453784, 28601028/28475486 · Kligfield et al. 2007 AHA/ACC/HRS ECG standardization.

**Other domains.** **PNP Sound Matching arXiv 2301.02886** (Table 1: MSS loss 138.95 vs parameter-MSE 61.91 on percussive transients, and worse on the MSS metric itself) · **FNO + spectrogram loss arXiv 2511.08753** (gradient conflict at scale; worsens transient/OOD; "predicted amplitudes collapse … while spectral coherence remains high"; "broadband training … lowers peak accuracy") · Turbulence zone-weighted log-spectral loss arXiv 2606.11691 (strongest pro-claim datum: dissipation-range retained power 25%→94%) · RouteTS arXiv 2608.14682, FreIE arXiv 2510.25800, BSP loss arXiv 2502.00472 · FastSpeech-2 over-smoothing arXiv 2306.01442, 2202.13066, 2512.00937.

**Theory.** Xu et al. Frequency Principle arXiv 1901.06523, 1807.01251 · Rahaman et al. Spectral Bias arXiv 1806.08734 · **F-Principle with general loss functions arXiv 1811.10146** (the bias is not MSE-specific) · **Upper limit of decaying rate arXiv 2105.11675** (a critical limit on accelerating high-frequency learning).
