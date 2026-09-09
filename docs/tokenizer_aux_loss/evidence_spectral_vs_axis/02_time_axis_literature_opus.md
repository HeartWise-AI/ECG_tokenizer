# Evidence report — token axis vs. reconstruction objective in the ECG tokenizer

**Date:** 2026-09-09 · **Scope:** the two candidate next experiments — (A) time-major tokenizer
(RVQ dim=128 over 82 time slices) vs. (B) multi-scale spectral (STFT) reconstruction loss on the
existing channel-major tokenizer — and specifically the *interaction* between axis and loss.

**Method.** Literature: arXiv semantic search + full-text reads (not abstracts) of the primary
neural-codec, biosignal-tokenizer and spectral-bias papers; PubMed for ECG-domain compression /
reconstruction. Internal: the project's own committed diagnostics
(`docs/tokenizer_aux_loss/FIDUCIAL_FIDELITY.md`, `R1_RESULT.md`, `GOAL.md`) and result JSONs in
`analysis/tokenizer_axis_probe/`. AUROC is reported to 2 dp and labelled AUROC per project
convention; the underlying JSONs carry 4 dp and those raw values are given where a sub-0.01
difference is load-bearing.

---

## 0. Bottom line

| # | Question | Answer | Strength of evidence |
|---|---|---|---|
| 1 | Does the quantization axis change **high-frequency reconstruction** fidelity, encoder+objective fixed? | **No published result for any 1-D biosignal** — a gap confirmed four independent ways (§1.1). Cross-domain analogues say the axis *can* matter for the **quantized** path, and they **split by what "channel" means**: where channels are learned latent features it favours **channel-major** (CVQ rFID 4.97→2.63 matched-budget; DVQ 4.67→3.15 bits/dim vs spatial 5.85) — the *opposite* of the proposal; where channels are physical sensors, channel-wise quantization **loses** (−13 pts CER reduction). For the **unquantized** path the axis is provably a no-op for a fixed encoder/decoder pair, and the project already measured the deficit there. | **Strong** on the theory and the gap; **moderate** on the analogues; **absent** for ECG |
| 2 | What loss did time-major discrete tokenizers feeding LLMs use, and did any ablate loss → downstream? | Outside ECG: **unanimously** multi-scale spectral / Fourier / distillation targets, never bare L1. Inside ECG: two systems (HeartLang, DiagECG) still use plain raw MSE. Loss/target ablations are **large and replicated** (ECG2TOK −8.20 macro AUC; HeartLang −7.8 to −17.0; NeuroRVQ 12×) but **task-dependent** (LaBraM's TUAB/TUEV reversal; AnyECG says codebook health ≫ reconstruction domain on ECG). Two firm negatives: **no GAN**, **never drop the time term**. One firm positive: **multi-scale, not single-scale**. | **Strong** for recipes and for reconstruction; **moderate** for loss→downstream |
| 3 | Does time-major make spectral loss *more* effective, or is spectral loss axis-agnostic? | **Essentially axis-agnostic.** The loss acts on decoder output; encoder/decoder are shared; the mechanism that breaks HF (power-weighted MSE, via Parseval) is a property of the signal spectrum and the loss, not of the latent partition. Bit-rate arithmetic says our 5,904 bits/10 s is **not** the binding constraint. ⚠️ New constraint: a band-*normalized* spectral target would destroy the absolute millivolt scale that R-amp/ST depend on (§3.2b). | **Strong** (mechanistic + Parseval + bit-rate anchors) |
| 4 | Does the literature support that temporal addressability matters for **localised** findings? | **Layout matters — strongly.** But the *localised-specific* dissociation is **contested: 2 papers for (ST-MEM T17 Form +0.102 vs Rhythm +0.046; MaeFE AMI-vs-IMI), 5 against** (HeartLang, K-MERL, MELP, CG-DMER, ECG-LENS all gain ≥ as much on global findings). ST-MEM's own fine-tuning column **reverses** the time-vs-lead ordering, so the probe gap is readout accessibility, not information. Literature endorses **lead × time**, not time-only. | **Strong** that layout matters; **weak-to-moderate and mixed** for the localised claim |
| 5 | Ordering | **Spectral loss FIRST**, on the existing channel-major tokenizer — preceded by a zero-cost codebook-entropy check. | **Strong** — the confound is asymmetric, the elimination series already nominates the objective, and the axis evidence is weaker and more contested than the internal probe suggests |

**Recommendation in one line:** measure codebook entropy / bit-rate efficiency today (free, and one
ECG ablation says it may dominate everything else); then run the multi-scale-STFT arm as a
single-variable change on the current channel-major tokenizer, copying **BioCodec**'s biosignal recipe
(time-domain Huber + multi-scale STFT with log-mag/cos/sin, **no GAN**); hold the time-major arm for
the bake-off and, when it runs, run it **at matched bit-rate** (8 × 2048 or 8 × 4096) and as a
**(time patch × lead)** grid, not 82 whole-heart slices.

---

## 1. Is there published evidence that the quantization *axis* changes high-frequency fidelity?

### 1.1 Direct evidence for 1-D physiological signals: none found

After targeted semantic searches across arXiv (`cs.LG`, `eess.AS`, `eess.SP`) and PubMed I found
**no paper that ablates per-time-step vs. per-channel-time-profile quantization for an ECG, EEG,
EMG, PPG or any 1-D biosignal tokenizer, holding the encoder and the objective fixed.** Every
biosignal codebook tokenizer I could identify is time-major by construction and none reports the
counterfactual:

- **NeuroRVQ** (arXiv 2510.13068, v4 May 2026) — EEG/ECG/EMG RVQ tokenizer. Tokens are
  **(temporal patch × electrode)**: for ECG, 200 ms patches at 200 Hz, with learned temporal
  embeddings `TE` and spatial (lead) embeddings `SE`. No channel-major arm.
- **LaBraM**, **BrainOmni** — single-codebook EEG tokenizers, time-major patches (used as
  NeuroRVQ's baselines).
- The project's own `probe_time_slice_quantization.py` gate is, as far as I can tell, the **only
  measurement of a time-major ECG quantizer that exists anywhere**, published or not.

**Four independent corroborations that this is a genuine gap, not a search failure:**
1. **CVQ's own related work** (verified): *"To the best of our knowledge, [49] is the only work that
   performs quantization along channels. However, it solely serves as an auxiliary component… and has
   not been systematically studied or evaluated as an independent vector quantization method. So far,
   dominant VQ methods remain patch-wise."* Its Future Work names the missing arm verbatim:
   *"extending the channel-wise quantization paradigm to the temporal dimension represents a
   promising direction."*
2. **Depthwise VQ** (arXiv 2004.05462) §5: *"We couldn't find any works, recent or past, that have
   presented and evaluated results by directly considering codebooks on different subsets of the
   feature space."*
3. **TOTEM** (ICML 2024, arXiv 2402.16412) names all three candidate axes (example / sensor /
   temporal) and settles it **by argument, never by experiment**: *"because the sensors associated
   with each domain have distinct semantic meanings, performing sensor- or example-wise tokenization
   will capture domain-specific relations, hindering the tokenizer's generalization. Thus, we choose
   to exclusively tokenize over the temporal dimension."*
4. The field's comprehensive survey (arXiv 2507.22920, *Discrete Tokenization for Multimodal LLMs*)
   taxonomises by modality and by quantizer family (VQ / RVQ / FSQ / LFQ / BSQ / GART) — **there is no
   "quantization axis" category at all.**

There is also a *structural* reason the arm is missing in EEG: **every discrete EEG tokenizer is
channel-independent by construction** (verified in LaBraM, NeuroLM, CodeBrain, NeuroRVQ, BandVQ,
BrainRVQ, BrainBERT, BioCodec, TFM-Tokenizer), and the stated motivation is always **montage
heterogeneity** — variable, unordered electrode sets. **A fixed 12-lead ECG does not have that
constraint.** That asymmetry is the strongest argument that the question is genuinely open in this
setting.

So: **state this as a genuine gap.** If the project runs the time-major arm and reports it against
the channel-major baseline at matched bit-rate, that is a novel, publishable ablation. (`GOAL.md`
already notes the FSQ arm would be "the first VQ-vs-FSQ on any biosignal"; the axis arm is in the
same category.) A third axis nobody has tried on a biosignal: **TimeVQVAE** (arXiv 2303.04743)
quantizes in the **time–frequency** domain with an LF/HF split, so its latent retains a *frequency*
axis — the option that Fourier-is-Frontier and HARP both point at.

### 1.2 Can the axis matter for the *unquantized* path? No — for a fixed encoder/decoder pair

This is worth stating precisely because it is the crux of the ordering argument.

In the project's implementation the encoder emits `h ∈ R^(B×128×82)` and the decoder consumes a
tensor of the same shape. The axis choice is a `transpose` applied immediately **before** the
quantizer and undone immediately **after** it. Therefore:

```
dec(h)                     is identical in both configurations   (the transpose is never reached)
dec(quantize_82(h))        channel-major
dec(transposeᵀ(quantize_128(transpose(h))))   time-major
```

`dec(h)` — the arm the project measured — does not contain the quantizer, so **the axis cannot
change it.** The measured deficit lives there:

| arm (production `x1_split`, n=1,000) | rel RMSE | 15–40 Hz | 40–125 Hz | R-amp rel err |
|---|---|---|---|---|
| `dec(h)` — **no quantization at all** | 0.718 | 0.771 | 1.984 | **0.492** |
| `dec(z8)` — full 8-codebook | 0.682 | 0.800 | 1.552 | **0.573** |
| re-measured in the exact trainer (mV) representation | 0.673 | 0.813 | — | **0.565** |

Full-depth quantization is *marginally better* than the unquantized path (the decoder was trained
on quantized `z`, so `dec(h)` is slightly out-of-distribution). **The quantizer contributes ≈ 0 to
the fine-grain deficit.** An axis change is a change to the quantizer's input partition. It
therefore cannot, as a matter of function composition, repair a deficit that is fully present with
the quantizer removed.

**The one loophole, stated honestly.** The above holds for a *fixed* encoder/decoder pair. Two
tokenizers *trained* under different axes will not have the same encoder: the straight-through
gradient and the commitment loss that shape `h` differ, so a time-major model's `h` is a different
function. So the strict claim is: *the axis is not the proximate cause of the deficit in the current
model, and there is no mechanism by which it becomes the cause other than by changing what the
encoder learns.* Two things bound the plausibility of that indirect route:
1. The project has already run four independent "change what the encoder learns" arms —
   resolution ×2 (two ways), encoder width ×4 (6M → 23.8M), decoder capacity ×50, quantization
   depth 1→8 — and all were null on `R-amp` (0.573 → 0.683 / 0.747 / 0.565 / 0.551) and on
   15–40 Hz (0.800 → 0.835 / 0.867 / 0.792 / 0.802). Every one of those changes altered the
   encoder's optimization problem. None moved the fine grain.
2. The axis change moves bits in the **wrong direction** (§3), so its indirect effect on the
   encoder is, if anything, expected to be adverse for fine grain at fixed codebook width.

### 1.3 Can the axis matter for the *quantized* path? Yes — and the cross-domain evidence is mixed-to-adverse

Four distinct mechanisms, with published evidence for each:

**(a) Codebook utilization / token redundancy — favours channel-major.**
**Channel-wise Vector Quantization (CVQ, arXiv 2605.26089)** is the cleanest published axis
ablation anywhere: same encoder, same decoder, same VQGAN objective (ℓ2 + commitment + LPIPS +
PatchGAN), only the quantization axis changes — patch tokens (`1×1×c`) vs. channel tokens
(`h×w×1`).

| setting | rFID ↓ | PSNR ↑ |
|---|---|---|
| patch-wise VQ, 256 res | 4.84 | 19.93 |
| **channel-wise VQ (CVQ), 256 res** | **0.88** | **25.02** |
| patch-wise VQ, matched 256-token budget | 4.97 | 19.56 |
| **CVQ, matched 256-token budget** | **2.63** | **21.06** |
| patch-wise VQ, 1024 tokens @512 res | 2.05 | 22.01 |
| **CVQ, 1024 tokens @512 res** | **0.96** | **24.55** |

CVQ's diagnosis: **patches are mutually redundant**, so patch embeddings from different images
collapse onto the same codebook entries → dead codes → codebook collapse; channel slices are far
more separable, giving 100 % utilization at a 16 K+ codebook with no tricks. Their appendix Table 8
(progressively unmasking channels) also shows channels self-organise coarse→fine, with **"later
channels mainly refine local structure and high-frequency texture."**

This matters a great deal for the ECG case and cuts *against* the time-major hypothesis on
reconstruction grounds: **a 10-s ECG is the most redundant time series imaginable** — the same beat
recurs 10–15 times, so 82 time slices are far more mutually similar than 128 conv channels are.
That is exactly CVQ's failure condition for the position-major axis. Concretely testable
prediction: a time-major RVQ at 512 entries will show *lower* codebook entropy / bit-rate
efficiency than the current channel-major RVQ. **Measure per-codebook entropy and DAC-style
bit-rate efficiency (Σ per-codebook entropy ÷ total bits) in both arms** — DAC (arXiv 2306.06546)
shows this quantity is causally upstream of reconstruction quality (its no-adversarial ablation:
bit-rate efficiency 99 % → 62 % and SI-SDR 9.12 → 1.07 dB).

**(b) Which axis you split into separate codebooks matters, and the *more independent* axis wins.**
**Depthwise Discrete Representation Learning (arXiv 2004.05462)** splits the latent's *feature*
axis into `L` disjoint slices with one codebook each (DVQ) and compares against splitting the
*spatial* axis (SVQ), identical encoder/decoder (`D=250`, `K=512`, `L=8`):

| model | CIFAR-10 (bits/dim ↓) | ImageNet 32² | ImageNet 64² |
|---|---|---|---|
| VQ-VAE (joint) | 4.67 | 4.92 | 4.66 |
| **DVQ (feature axis)** | **3.15** | **3.76** | **3.50** |
| SVQ (spatial axis) | 5.85 | — | — |

A 33 % reconstruction improvement from choosing the feature axis, and splitting along the
*position* axis is **worse than not splitting at all**. Their stated reason: spatial positions are
strongly dependent, features are closer to independent, and the codebooks are marginal density
estimators. Also relevant: they report VQ fails to converge to a good solution for vector
dimension > ~16 regardless of codebook size — our time-major arm raises the quantized vector
dimension from 82 to 128, pushing further into that regime at unchanged codebook size.

**(c) Bit allocation across the latent's frequency structure — the strongest "axis matters"
evidence, and it is a loss/partition change, not a token-layout change.**
- **MUFFIN / MBS-RVQ** (arXiv 2505.07235) applies an FFT *to the encoder latent*, isolates
  frequency bands of the latent, and allocates RVQ codebooks per band. Controlled ablation
  (Appendix C, Table 7 — everything else identical, matched bit-rate):

  | LibriTTS test-clean | STFT dist ↓ | Mel dist ↓ | PESQ ↑ | STOI ↑ | UTMOS ↑ | ViSQOL ↑ |
  |---|---|---|---|---|---|---|
  | vanilla RVQ | 1.627 | 0.768 | 2.856 | 0.940 | 3.875 | 4.328 |
  | **MBS-RVQ** | **1.555** | **0.692** | **2.996** | **0.954** | **4.017** | **4.516** |
  | vanilla RVQ @12.5 Hz | 1.755 | 0.879 | 2.260 | 0.924 | 3.785 | 4.017 |
  | **MBS-RVQ @12.5 Hz** | **1.663** | **0.807** | **2.360** | **0.932** | **4.074** | **4.225** |

  So restructuring *how the quantizer partitions the latent* buys **~4–5 % on STFT distance and
  ~10 % on mel distance**. Real, but single-digit-percent — an order of magnitude smaller than what
  loss changes buy (§2).
- **HARP** (arXiv 2607.16657) documents the underlying pathology it fixes: standard RVQ is
  **"spectrally entangled"** — measuring per-codebook spectral centroids over 9 DAC stages, "stage 1
  covers roughly the same frequency mix as stage 9", so truncating stages removes an unpredictable
  mix of frequencies. HARP imposes a frequency hierarchy on the RVQ stages and — the key point for
  this report — **"HARP modifies only the training objective. Architecture and inference are
  identical to standard RVQ."** The one published intervention that gives an RVQ a frequency
  structure is a *loss* change, not an architecture or axis change.
- **MambaVideo with channel-split quantization** (arXiv 2507.04559): CS-FSQ vs FSQ at matched token
  count, Xiph-2K PSNR/LPIPS 31.43/0.168 → **32.54/0.151**; vs residual-FSQ 32.68 → **34.47**. But it
  **saturates at K ≥ 4 splits** (Table 4). **HiFi-Codec GRVQ** (arXiv 2305.02765): splitting the
  feature dim into 2 groups and RVQ-ing each, matched rate/downsample/#codebooks — PESQ 3.62 → **3.92**,
  and GRVQ with **4** codebooks (3.63) matches RVQ with **8** (3.62), i.e. it halves the quantizer
  count. (⚠️ HiFi-Codec reports PESQ/STOI only — it has no subjective evaluation, contrary to how it
  is sometimes cited.) **EG-GRVQ** (arXiv 2603.01476) does entropy-guided grouping along the channel
  axis for ultra-low-bitrate speech.

**(c′) ⚠️ The one axis ablation on a genuinely *multi-channel signal* goes the other way.**
*Multi-channel neural transducer* (arXiv 2408.02945), 2-microphone ASR, same 8-layer multi-channel
Conformer, three quantization axes: **joint 62.1 / channel-wise 49.1 / feature-wise 66.0 relative CER
reduction.** Channel-wise quantization **loses 13 points** to joint and 17 to feature-wise. This is
the most transferable analogue in the whole sweep, because its "channels" are *physical sensors* —
like ECG leads — not learned latent features.

**The load-bearing tension, stated cleanly.** The analogues split by *what the channel axis means*:
- channels = **learned latent features** (CVQ, DVQ, MambaVideo, HiFi-Codec GRVQ) → **splitting the
  feature axis wins**, mechanism always codebook utilization (CVQ: usage 20.3 % → 1.1 % as the
  codebook scales 1 K → 65 K for patch-VQ, vs 100 % → 96.1 % held for CVQ, with rFID 5.25 → 4.86 vs
  3.64 → **2.32**);
- channels = **physical sensors** (2408.02945 microphones; DiagECG leads) → **per-channel
  *quantization* loses** while **per-channel *encoding* wins**. The winning configuration in both is
  *channel-independent encoding + a quantizer that pools across channels at each time step* —
  exactly TOTEM's and DiagECG's layout.

**The project's 128 conv channels are learned latent features, not leads** — the encoder already mixes
all 12 leads. So the CVQ/DVQ family is the right analogue for the *quantizer*, and it favours the
status quo; while the DiagECG/2408.02945 family is the right analogue for the *encoder*, and it says
keep lead-independent encoding. **These are two separate levers and they are compatible**: split the
latent *feature* dimension into groups (CVQ/GRVQ-style, for codebook health) while keeping *token
positions* time-major (for cross-lead pooling at each instant). Nobody has published that combination
on a biosignal, and it is arguably a better bake-off arm than pure time-major.

**(d) Token ordering / addressability for the consumer LLM — the *real* case for time-major,
and it is not a reconstruction argument.** CVQ's own motivation is symmetric to ours: patch tokens
have "a structural mismatch... suboptimal token ordering for unidirectional AR modelling", so they
move to channel tokens and next-*channel* prediction. Our situation is the mirror image: our
channel tokens carry no temporal order and our consumer is a text LLM that must emit *localised*
statements ("ST elevation in II, III, aVF"). That is an interface argument (see §4), and it is
where the project's own +0.011 ETG effect and the accepted Step-3.2 judge win live. It is not an
argument about HF reconstruction fidelity.

**Also worth citing (input-axis, not quantizer-axis): "Fourier is Frontier"** (arXiv 2608.19843).
Five matched-budget autoencoder representations — identical latent shape `(B,128,25·s)`, identical
±5 % parameter count, identical multi-resolution STFT loss, identical 4-scale STFT discriminator,
100 k steps each. The complex-STFT and waveform-patch arms share the *same* Conv2D backbone and
differ only in **what the vertical axis means** (physical frequency vs. within-patch sample
position):

| representation | STFT ↓ | STFT_HF (>8 kHz) ↓ | STFT_LF (<2 kHz) ↓ | SI-SDR ↑ | Mel ↓ |
|---|---|---|---|---|---|
| waveform patch (Conv2D) | 1.294 | 1.513 | **0.986** | **+3.98** | **1.184** |
| **complex STFT (real/imag)** | **1.122** | **1.178** | 1.137 | −10.49 | 1.523 |
| magnitude-only | 1.228 | 1.376 | 1.213 | −42.16 | 1.568 |
| waveform (Conv1D) | 1.589 | 1.740 | 1.358 | −33.56 | 2.009 |
| patch Transformer | 2.222 | 2.350 | 1.749 | −52.04 | 2.828 |

Two lessons. (i) The *meaning of the second axis* does change HF fidelity — 22 % lower HF spectral
distance for the frequency axis — so "axis choice is irrelevant" is too strong as a blanket claim.
(ii) But the axis that helps is a **frequency** axis giving "a handle for targeted per-band
correction", and the paper's framing is that HF loss in waveform autoencoders has a *structural
root*: "waveform autoencoders lack an explicit frequency axis, leaving no handle for targeted
per-band correction." Note also that this is a **continuous-latent VAE with no quantizer at all**,
and it still exhibits the HF-loss failure mode — independent confirmation that the quantizer is not
the cause. Finally, note the metric reversal: complex STFT wins full-band and HF spectral distance
while **losing badly on SI-SDR and Mel** — the frequency-aware arm is worse on the time-domain
alignment metric. Directly relevant to how the project should pre-register its metrics (§5.4).

### 1.4 The project's own axis-at-the-quantizer evidence (already collected)

`analysis/tokenizer_axis_probe/time_slice_quantization_gate.json` (Sep 6), n = 10,000, codebook
fit on TRAIN patients only, same probes as the axis probe:

| arm on time-major slices (dim 128) | bits/slice | macro AUROC (mil_time_lse) | localised AUROC | recon MSE |
|---|---|---|---|---|
| continuous (no quantization) | — | 0.86 (raw 0.8636) | — | — |
| k-means k=512 | 9 | 0.82 (0.8190) | — | 0.0169 |
| k-means k=1024 | 10 | 0.82 (0.8224) | — | 0.0155 |
| k-means k=4096 | 12 | 0.83 (0.8345) | — | 0.0128 |
| **residual 2×512** | **18** | **0.85 (0.8463)** | 0.79 (0.7924) | **0.0112** |

Compare the **production channel-major RVQ at 8×512 = 72 bits/token**: quantized code probe macro
AUROC **0.87** (raw 0.8653 at depth 8; 0.85 raw 0.8541 at depth 1) versus continuous 0.86 —
i.e. ~100 % information retention. Read together: the time-major discrete interface is *viable*
(98.0 % retention at 18 bits, which passed the pre-registered ≥0.83 gate) but it is **not yet shown
to be better**, and at low bits it is measurably worse than the channel-major RVQ is at 72 bits.
The gate result is a licence to enter the bake-off, not evidence of superiority — `GOAL.md` states
this correctly.

**Verdict for item 1.** No ECG/biosignal evidence exists. The unquantized-path answer is "no, by
construction" and the project has already measured it. For the quantized path the axis *can* matter,
by codebook-utilization and bit-allocation mechanisms; the two cleanest published axis ablations
(CVQ, DVQ-vs-SVQ) both favour the **channel/feature** axis for reconstruction, and the redundancy
argument that drives them is *stronger* for 10-s ECG than for images. Effect sizes from
quantizer-structure changes are single-digit percent on spectral metrics (MUFFIN).

---

## 2. Time-major discrete tokenizers feeding LLMs: what loss, and did anyone ablate loss → downstream?

### 2.1 The loss recipes (all verified from full text)

| tokenizer | frame rate | codebooks × bits | bit-rate | time-domain loss | spectral loss | adversarial | semantic/aux |
|---|---|---|---|---|---|---|---|
| **SoundStream** (2107.03312) | 75 Hz | ≤24 × 10 | 3–18 kbps | — | multi-scale spectral: 64-bin mel, windows 2⁶…2¹¹, hop w/4, **L1 on magnitude + L2 on log-magnitude with α_s = √(s/2)** | STFT-D + 3-scale waveform-D, hinge; λ_adv 1, λ_feat 100, λ_rec 1 | — |
| **EnCodec** (2210.13438) | 75 Hz (24 kHz) | ≤32 × 10 | 1.5–24 kbps | L1 on waveform | ℓ_f = Σ_{i=5..11} ‖S_i(x)−S_i(x̂)‖₁ + α_i‖·‖₂, 64-bin mel, window 2^i, hop 2^i/4 | MS-STFT discriminator (5 scales, windows 2048…128), hinge + relative feature matching | loss **balancer** (weights = gradient fractions) |
| **DAC / Improved RVQGAN** (2306.06546) | 86.1 Hz (44.1 kHz) | 9 × 10 | 8 kbps | — | **multi-scale mel**, windows [32,64,128,256,512,1024,2048], mels [5,10,20,40,80,160,320], hop w/4, weight **15.0** | multi-period D + **multi-band complex multi-scale STFT D**, HingeGAN, feature matching 2.0 | — |
| **SpeechTokenizer** (2308.16692) | 50 Hz | 8 × 10 | 4 kbps | L1 on waveform | mel L1+L2 over scales 2⁵…2¹¹ | MS-STFT + MPD + MSD | HuBERT distillation into RVQ-1 ("D-axis" CE loss) |
| **Mimi / Moshi** (2410.00037) | **12.5 Hz** | 8 × 11 (2048) | **1.1 kbps** | (baseline: EnCodec recipe) | (baseline: multi-scale mel) | MS-STFT D + feature loss | WavLM cosine distillation into a **split** RVQ (1 semantic VQ ∥ 7 acoustic) |
| **WavTokenizer** (2408.16532) | 40 / 75 Hz | **1** × 12 (4096) | 0.48 / 0.9 kbps | — | mel L1 | MPD + MRD + complex multi-scale STFT D, hinge | — |
| **NeuroRVQ** (2510.13068) — EEG/ECG/EMG | ECG: 200 ms patches @200 Hz | 4 branches × 8 codebooks, 8192 × 128 | ECG ≈2,080 bits/s/lead | temporal-domain **regularizer** only | **log-amplitude Fourier loss "to emphasise high-frequency content"** + **circular phase loss** (cosine similarity on phase angles); decoder predicts the **Fourier spectrum**, not the waveform | — | — |
| **BioCodec** (2510.09095) — EEG/ECG/EMG codec | ~48 ms frames (stride 12 @250 Hz), **single-channel** | 256 × 16, **N_q = 6** RVQ | **≈1,000 bits/s/channel**, 8× compression | 0.2 × **Huber (β = 0.7)** | **1.0 × multi-scale STFT**, split into log-mag / cos / sin weighted [1.0, 0.2, 0.2], each scored L1 **and** L2 | **deliberately omitted** — *"biosignal inputs lack the semantic structure that could provide a meaningful distinction between 'real' and 'fake'"* | 0.25 commitment |
| **DiagECG = HeartLLM** (2508.15338) — **the closest ECG→LLM analogue** | **time-major**: 12 lead-wise encoders → concat along the *lead* dim → FSQ on `z_t` at each timestep | FSQ K=6 levels × D=4 ⇒ 1,296 vocab | T′ not reported | **plain MSE on raw waveform** | **none** | **none** | AR CE on ECG tokens + LoRA SFT |
| **HeartLang** (2502.10707) | one lead × one QRS-centred heartbeat, t=96 @100 Hz | 8192 × 128 (5,394 used), 1 level | ~333 bits/s (12 leads) | **MSE on the RAW waveform**, and it **explicitly rejects the spectrum** | none | none | cosine VQ + EMA |
| **BandVQ** (2605.24921) — EEG | (channel, **frequency band**, 1 s); 5 separate VQ-VAEs (δθαβγ) | (512…1024) × 32 per band | ≈47 bits/s/ch + 35 bits/s power tokens | 1.25 × MAE + 0.5 × MSE | 0.25 × multi-scale STFT-magnitude | none | **RMS-normalises each token, then re-injects absolute scale as separate quantized log-power tokens** |
| **ECG-Byte** (2412.14373) | **no VQ at all** — scalar uniform binning of each sample to 26 levels, then frequency-BPE | 256 + 3,500 merges ≈ 3,756 | ~250 tok/s | **none** (rule-based, no decoder, no gradient) | — | — | only AR NLL on the answer text |

**The single most important pattern: essentially no competitive discrete tokenizer *outside ECG* is
trained with plain L1/MSE on the raw signal** — every audio codec and every EEG tokenizer has a
multi-scale spectral term, an adversarial term, a Fourier target, or a distillation target. The
biosignal-specific references are unambiguous:

- **NeuroRVQ**: *"Directly reconstructing raw biosignals has been shown to yield unstable training
  and poor performance, due to the inherently noisy and high-dimensional nature of these signals.
  Therefore, we leverage the Fourier spectrum (more specifically the phase φ and spectral amplitude
  A) as a more structured target."*
- **LaBraM** (ICLR 2024, arXiv 2405.18765) quantizes a **Fourier amplitude + phase** target and
  states *"the loss fails to converge while directly reconstructing raw EEG signals"* (§2.2).
  ⚠️ **This is a prose claim, not a table** — LaBraM has **no** raw-vs-Fourier *tokenizer-target*
  ablation. **CodeBrain** (arXiv 2506.09110) Appendix F independently reproduced the failure with
  numbers: *"the training loss plateaued at a high value (between 0.128 and 0.131), showing no
  convergence."* Cite CodeBrain for the hard evidence, LaBraM for the design.
- **BioCodec** (arXiv 2510.09095) is the reference recipe a biosignal codec should be copied from,
  and it is the closest published thing to what Arm B should be: **0.2 × Huber + 1.0 × multi-scale
  STFT (log-mag/cos/sin, L1 and L2) + 0.25 × commitment, no GAN**, RVQ 6 × 256 at ~1 kbit/s/channel.

⚠️ **But the ECG-specific literature contains two genuine counter-data, and they must be stated.**
- **HeartLang** (ICLR 2025) trains its ECG codebook with **MSE on the raw waveform** and explicitly
  rejects the spectral target: *"Due to the high SNR of ECG signals, reconstructing the raw signals
  directly can efficiently train an ECG vocabulary."* Mitigating context: HeartLang runs at **100 Hz**
  (Nyquist 50 Hz), so it never encounters the 15–40 / 40–125 Hz regime where the project's deficit
  lives, and its tokens are already **QRS-centred 96-sample beats**, i.e. morphology-aligned by
  construction — which removes the transient-averaging problem a different way.
- **DiagECG / HeartLLM** — the closest published analogue of the project's entire stack — also uses
  **plain MSE on the raw waveform** with no spectral or adversarial term, and still posts the best
  ECG→LLM report-generation and QA numbers in its benchmark. So plain-MSE ECG tokenizers are not
  *disqualifying*; the claim is that they leave fine grain on the table, not that they fail.

⚠️ **Naming/dedup corrections:** **DiagECG and HeartLLM are the same paper** (arXiv 2508.15338,
retitled between versions) — cite once. **Q-Heart** (arXiv 2505.06296) is **not** a discrete
tokenizer (continuous C-MELTv2 + ET-Mapper prefix embeddings); nor are **ECG-Chat** (2408.08849),
**MEIT** (2403.04945), **PULSE** (image-based), **EEGPT** or **BrainBERT**. **Chronos** uses uniform
binning (B = 4094 bins), not learned VQ.

The project's current objective (`rec = (out-signal).abs().mean(); combined = rec + 1.0*commit`,
`runners/tokenizer_runner.py:491`) is therefore the configuration that the *audio* and *EEG* fields
have moved away from, and that two ECG-specific systems still successfully use.

### 2.2 Loss ablations — reconstruction (large, well-replicated)

**DAC, Table 2** (250 k steps each, one variable at a time, baseline = top row):

| ablation | Mel dist ↓ | STFT dist ↓ | ViSQOL ↑ | SI-SDR ↑ | bit-rate efficiency ↑ |
|---|---|---|---|---|---|
| baseline (multi-scale mel + MPD + 5-band STFT-D) | 1.09 | 1.82 | 3.96 | **9.12** | **99 %** |
| **no adversarial loss (reconstruction loss only)** | 1.13 | 1.92 | 4.12 | **1.07** | **62 %** |
| **single-scale high-hop mel instead of multi-scale** | 1.10 | 1.87 | 4.01 | **7.68** | 99 % |
| relu instead of snake activation | 1.17 | 1.81 | 3.83 | 6.92 | 99 % |
| latent dim 2 / 256 (vs 8) | 1.44 / 1.31 | 2.08 / 1.97 | 3.65 / 3.79 | 2.22 / 5.09 | 84 % / 59 % |

Text: *"low-hop reconstruction is critical to both the waveform loss and the modeling of fast
transients and high frequencies"*; *"adversarial losses are critical to both the quality of the
output audio, as well as the bitrate efficiency."* Note also that with the GAN removed the
**spectral-distance metrics barely move** (Mel 1.09→1.13, STFT 1.82→1.92, ViSQOL even *improves* to
4.12) while SI-SDR collapses by 8 dB — a warning that loss changes move different metrics in
different directions.

**EnCodec, Table 2** (discriminator setup, MUSHRA):

| discriminator setup | SI-SNR | ViSQOL | MUSHRA |
|---|---|---|---|
| MSD + mono-STFT (SoundStream-style) | 5.99 | 4.22 | 62.9 ± 2.6 |
| MPD only | 7.35 | 4.24 | 60.7 ± 2.8 |
| **MS-STFT** | 6.67 | **4.35** | 77.5 ± 1.8 |
| MS-STFT + MPD | 6.55 | 4.34 | **79.0 ± 1.9** |

A ~16-point MUSHRA swing from the *perceptual loss configuration alone*, holding architecture and
bit-rate fixed. For calibration: EnCodec's architecture ablation (Table A.3) moves SI-SNR by 0.35 dB
and ViSQOL by 0.06 across a 4× channel-count change. **Objective ≫ capacity.** SoundStream's own
ablation says the same from the other side: encoder/decoder capacity from 8.4 M → 4.4 M params
moves ViSQOL 4.01 → 3.90, whereas replacing the learned encoder with a fixed mel filterbank costs
0.63 (3.96 → 3.33).

**Mimi, Table 4** (the counter-intuitive one, and the most important caveat):

| Mimi variant, 12.5 Hz / 1.1 kbps | ABX ↓ | ViSQOL ↑ | MOSNet ↑ | MUSHRA ↑ |
|---|---|---|---|---|
| EnCodec-style reconstruction + adversarial | 8.1 % | **2.82** | 2.89 | 58.8 ± 1.8 |
| **adversarial losses only** (no reconstruction/mel term) | 8.7 % | 1.84 | 3.10 | **81.0 ± 1.3** |
| (ground truth) | — | — | 3.08 | 90.6 ± 1.0 |

Removing the reconstruction losses entirely **raises human MUSHRA from 58.8 to 81.0** while
**halving ViSQOL** (2.82 → 1.84). Their conclusion: *"a concerning lack of correlation between
objective and subjective audio quality metrics... changing the training objective (e.g. removing
reconstruction losses) moves the score in directions that are completely decorrelated from human
perception."* Mimi also documents the **conflict between reconstruction and semantic objectives**:
adding WavLM distillation moves MUSHRA 65.9 → 57.8; the split-RVQ fix recovers it to 64.0 at
ABX 6.5 % → 8.1 %.

⚠️ **Do not port the adversarial-only recipe to ECG.** In audio, a GAN that hallucinates
*plausible* HF is a win because the target is perceptual. In ECG, R-wave amplitude and ST level are
**absolute clinically-scored quantities** (LVH voltage criteria, ST millimetres, Q-wave depth). A
generator rewarded for plausibility will manufacture confident, wrong millivolts. The project's own
`dec(h)` 40–125 Hz relative error > 1.0 — "the reconstruction contains more wrong energy in that
band than the signal has" — is already a mild version of this failure. The safe transplant is the
**deterministic multi-scale spectral term**, optionally with a discriminator held at low weight and
gated on fiducial-error metrics, never on a perceptual proxy.

### 2.3 Loss / target ablations against **downstream** quality — the biosignal evidence

This is where the decision actually lives, so the numbers are given in full. Ranked by how directly
the paper isolates the reconstruction target.

**(i) ECG2TOK (IJCAI 2025, doi:10.24963/ijcai.2025/1110) — the cleanest "raw-waveform recon vs.
something else" ablation on ECG.** Same backbone, ST-MEM-style (lead, time-patch) grid, online
k-means over target-encoder features with data2vec self-distillation, 75 % masking, V = 128 × 768.
Mean macro-AUC over 18 cells (6 tasks × 3 label fractions):

| training target | macro AUC (mean ± SE) |
|---|---|
| **raw-waveform reconstruction** ("w/o semantic tokenizer") | **72.98 ± 2.25** |
| discrete-label prediction, no self-distillation | 77.82 ± 2.21 |
| continuous **feature** reconstruction ("w/o clustering") | 78.10 ± 2.39 |
| **ECG2TOK (self-distilled discrete labels)** | **81.18 ± 2.18** |

Raw-waveform reconstruction costs **−8.20 macro AUC**. Its abstract states the thesis outright:
*"Existing SOTA SSL methods rely on time-frequency detail reconstruction, but due to the inherent
redundancy of ECG signals and individual variability, these approaches often yield suboptimal
performance. In contrast, discrete label prediction becomes a superior pre-training objective."*
Codebook-size sweep (Table 4, 100 % data): 32 → 88.31, **128 → 88.85**, 512 → 86.10, 1024 → 86.88.

**(ii) HeartLang (ICLR 2025) Table 3 — same comparison, per PTB-XL category** ("w/o ECG Vocabulary"
replaces discrete-code prediction with MSE reconstruction of masked segments; linear-probe macro
AUC ×100, 100 % labels):

| | Super | Sub | **Form** | **Rhythm** |
|---|---|---|---|---|
| w/o ECG Vocabulary (MSE recon) | 79.68 | 73.16 | **63.25** | 77.65 |
| **HeartLang (discrete codes)** | **87.52** | **88.91** | **80.23** | **90.34** |
| Δ | +7.84 | +15.75 | **+16.98** | +12.69 |

Note the gain is *largest on Form* (localised morphology) here — the one place in this sweep where an
objective change shows a localised-specific dissociation. Codebook size 64 → 8192 is worth
+1.29/+2.03/**+4.54**/+1.83.

**(iii) AnyECG (arXiv 2411.17711) Table VII — the only ECG *loss-component* ablation, and it is a
moderating result you should not skip.** Anomaly detection; multi-view decoders (morphology/waveform
+ frequency/wavelet + demographic attributes + codebook + commitment):

| loss configuration | Accuracy | AUC-PR | **AUROC** | weighted F1 |
|---|---|---|---|---|
| **full loss** | 0.8188 | 0.9517 | **0.85** | 0.8863 |
| w/o **morphology** (waveform) | 0.8059 | 0.9373 | **0.84** | 0.8754 |
| w/o **frequency** (wavelet) | 0.8125 | 0.9412 | **0.85** | 0.8621 |
| w/o demography | 0.8134 | 0.9487 | 0.84 | 0.8801 |
| **w/o codebook loss** | 0.7522 | 0.8950 | **0.79** | 0.8150 |
| w/o commitment | 0.7855 | 0.9275 | 0.82 | 0.8575 |

On ECG, **codebook health (ΔAUROC ≈ −0.06) dominates the choice of reconstruction domain
(−0.012 waveform, −0.003 wavelet) by 5–20×.** Honest reading of what this does and does not say: the
four reconstruction terms are partially redundant, so removing any *one* is cheap — this is not
"which domain you pick doesn't matter", it is "with several reconstruction views present, each is
individually near-redundant, whereas a broken quantizer is catastrophic". It is nevertheless the
strongest single argument in this report for instrumenting **codebook entropy / utilization first**
(§5.5 step 3), and for not expecting a spectral term alone to be transformative on ECG.

**(iv) LaBraM (ICLR 2024) Table 7 — a genuine double dissociation, task-dependent:**

| setting | TUAB BalAcc | TUAB **AUROC** | TUEV BalAcc | TUEV κ | TUEV wF1 |
|---|---|---|---|---|---|
| **LaBraM** (discrete Fourier codes) | 0.8140 | **0.90** | **0.6409** | **0.6637** | **0.8312** |
| predict tokenizer *embeddings* (cosine) | 0.8058 | 0.90 | 0.6162 | 0.6376 | 0.8170 |
| **no tokenizer, raw-waveform MSE** | **0.8261** | **0.91** | 0.5630 | 0.5910 | 0.7979 |
| no tokenizer, Fourier amp+phase MSE | 0.8166 | **0.91** | 0.5730 | 0.5643 | 0.7819 |

The codebook is worth **+0.078 BalAcc on TUEV** (high-level event typing) but **tokenizer-free raw
MSE actually wins on TUAB** (AUROC 0.91 vs 0.90) — and raw-MSE beat Fourier-MSE on TUAB, so the
Fourier target's advantage is specific to *feeding a codebook*, not intrinsic. **Corollary for this
project: check the endpoint mix. Objective changes are not uniformly good; they trade
low-level discrimination against high-level typing.** This is the same shape as the project's own
history (aux pattern head on the LLM helped probes, hurt generation; narrow LVEF head helped both).

**(v) NeuroRVQ Table 2 — the largest single loss lever measured anywhere, and it decomposes
architecture vs. objective *on ECG*** (validation MSE, lower better):

| configuration | EEG | **ECG** | EMG |
|---|---|---|---|
| 1 branch, 1 codebook, MSE phase + MSE A *(≈ LaBraM tokenizer)* | 1.509 | **1.956** | 1.996 |
| 4 branches, 8 codebooks, MSE phase + MSE A | 0.946 | **1.417** | 1.651 |
| 4 branches, 8 codebooks, MSE phase + **log A** + temporal | 0.603 | 0.843 | 1.000 |
| 4 branches, 8 codebooks, **cosine-similarity phase loss** + MSE A | **0.167** | 0.287 | 0.903 |
| **full (cosine phase + log A + temporal)** | **0.035** | **0.115** | **0.447** |

Read the ECG column as a decomposition: **architecture** (1→4 branches, 1→8 codebooks) buys
1.956 → 1.417 (**−28 %**); **objective**, on top of that architecture, buys 1.417 → 0.115
(**−92 %, a 12× further reduction**). Head-to-head against their LaBraM reimplementation on identical
data (Table 12), raw-signal MSE 1.071 → 0.016. Caveats: same research line as LaBraM++ (treat as one
group, not two independent confirmations), and Table 3 reports λ_circle = 0.0 as best while Table 6
ships 0.1 — an unexplained internal inconsistency.

**(vi) EGGCodec (arXiv 2508.08924) — a biosignal codec with an explicit spectral-vs-time-domain loss
ablation, and the asymmetry is the finding.** Electroglottography, EnCodec backbone, Table I:

| configuration | PPMCC ↑ | MAE (Hz) ↓ | RPA (%) ↑ | GPE (%) ↓ | VDE (%) ↓ |
|---|---|---|---|---|---|
| **optimal** (multi-scale mel L1+L2 **+** time L1/L2/cos **+** GAN) | 0.834 | **13.69** | 86.0 | 9.1 | **5.5** |
| **w/o time term** (frequency-only) | **0.002** | 40.30 | 56.6 | 35.8 | 9.2 |
| **w/o frequency term** (time-only) | 0.820 | 15.31 | 86.5 | 10.2 | 6.0 |
| cosine only (time) | 0.818 | 15.76 | 85.4 | 10.1 | 5.9 |
| L1/L2 only (time) | 0.468 | 54.74 | 72.9 | 24.8 | 23.2 |
| **w/o GAN** | 0.812 | 14.17 | 86.1 | 9.5 | **5.5** |

Three actionable conclusions: **(a) never drop the time-domain term** — spectral-only collapses
(PPMCC 0.834 → 0.002); **(b) the spectral term is an increment, not a replacement** (time-only
degrades only mildly, MAE 13.69 → 15.31); **(c) the GAN is nearly free to drop on biosignals**
(MAE 13.69 → 14.17), which independently corroborates BioCodec's principled omission of the
discriminator. Together with the Mimi warning in §2.2, this settles the adversarial question for
ECG: **do not add a GAN.**

**(vii) CodeBrain Table 3 — decoupled time vs frequency codebooks** (Cohen's κ, FACED / SEED-V /
ISRUC_S3): Dual **0.5406 / 0.2735 / 0.7671**; temporal-only 0.4618 / 0.2633 / 0.7314;
frequency-only 0.5006 / 0.2665 / 0.7390; mixed (one shared codebook) 0.4676 / 0.2708 / 0.7400.
Frequency-only beats temporal-only on all three, but the effect is decisive on FACED, moderate on
ISRUC_S3 and **null on SEED-V** (0.2633–0.2735, within ±SD). Table 4: dropping the tokenizer for
direct raw reconstruction costs only **+0.017 κ** — far smaller than LaBraM's TUEV gap.

**(viii) BrainRVQ (arXiv 2602.16951) Table 3** — full model AUROC **0.86** (Mental) / **0.93**
(CHB-MIT), TUEV κ 0.690; w/o frequency codebook 0.85 / 0.89 / 0.639; w/o temporal 0.86 / 0.90 /
0.655; collapsing 3-layer RVQ to a single VQ costs **−17.3 % κ** on 4-class motor imagery
(0.388 → 0.321). **Depth matters — consistent with the project's own z1→z8 monotone finding and its
depth-2 rejection.**

**(ix) TFM-Tokenizer (arXiv 2502.16060) Table 7 — raw *input* vs spectrogram *input*** (target held
at masked STFT magnitude): TUEV BalAcc 0.4898 (raw) / 0.4708 (spec) / **0.4943 (both)**; TUAB AUROC
0.88 / 0.88 / **0.89**. Gaps ≤ 0.01 — dual-path helps but is not transformative.

**(x) BrainBERT (ICLR 2023) Table 1 — a caution against elaborate spectral targets:** plain **STFT
beats the fancier superlet by +0.09 task-average accuracy** (0.83 ± 0.09 vs 0.74 ± 0.12); removing
the content-aware term costs 0.02–0.03. More sophisticated ≠ better; start with plain MR-STFT.

**(xi) The discrete-vs-continuous ECG penalty you will be asked about.**
arXiv 2608.12695 holds the encoder (6-layer Transformer), the SSL objective (InfoNCE) and the
protocol fixed and swaps only the front end — continuous 1D-CNN patch embedding vs **frozen offline
k-means VQ (K = 256, 160-sample = 0.64 s patches)**. Icentia11k AFib/AFL vs N, 10-min frozen:
CNN AUROC **0.98** / AUPRC 0.88 / R@1 0.91 vs VQ AUROC **0.94** / 0.61 / 0.35; at 16 s frozen,
CNN 0.98 / 0.71 vs VQ **0.78** / 0.19. Their conclusion: *"discretization imposes a quantization
bottleneck that degrades both fine-grained morphological modeling and preservation of
patient-specific structure."* **Caveat that defuses most of it:** the VQ arm is a frozen offline
k-means codebook with no decoder and no residual levels — the weakest possible tokenizer, and not
comparable to an 8-level trained RVQ. Counter-evidence from the other direction: **DiagECG's
`w/o DISC` arm — feeding continuous embeddings instead of quantized tokens — is *worse* across report
generation and all three QA types** (*"symbolic ECG tokens are more compatible with LLMs than
continuous embeddings"*), consistent with the project's own finding that quantization costs only
~0.02 AUROC.

### 2.4 Loss ablations against downstream quality — the non-biosignal evidence

- **LifWavNet** (arXiv 2510.27692) — an **ECG-domain** MR-STFT loss ablation, Table VI, Med-Radar,
  identical architecture, `L = L_T + 0.1·L_MS`, MR-STFT windows {800, 400, 200} @200 Hz:

  | loss | ρ ↑ | MRE ↓ | HR MAE (bpm) ↓ | RMSSD MAE (ms) ↓ |
  |---|---|---|---|---|
  | `L_T` — L1 time-domain only | 0.633 | 0.518 | 0.95 | 23.38 |
  | `L_T + 0.1·STFT(W=600)` single window | 0.671 | **0.409** | 1.35 | 71.94 |
  | `L_T + 0.1·STFT(W=800)` single window | 0.661 | 0.526 | 1.52 | 36.54 |
  | **`L_T + 0.1·MR-STFT(800/400/200)`** | **0.723** | 0.451 | **0.52** | **12.29** |

  Multi-scale beats single-scale beats time-only on correlation (+0.090 ρ) and on the *downstream
  physiological* readouts (HR MAE −45 %, HRV RMSSD MAE −47 %). **But the time-domain relative-error
  metric MRE is non-monotone** — best for the single-window arm (0.409), and the proposed loss
  (0.451) is only second-best while being clearly better everywhere else. This is the closest
  published analogue to the project's exact decision and it delivers both the encouragement and the
  warning.
- **FAME** (arXiv 2608.01898, Aug 2026) — EEG foundation model; controlled MAE-vs-FAME with the
  *same* pretraining data, same 50 M model, same hyperparameters and seed, differing only in the
  reconstruction head/target: **FAME better on 27 of 42 downstream tasks**. At 1 B params, SOTA on
  **24 of 41** OmniEEG-Bench tasks (50 M: 14/41); also best mean performance on 13 NeuralBench tasks
  under full fine-tuning. See §3.2 for its mechanism, which is the single most transferable result
  in this report.
- **NeuroRVQ** (arXiv 2510.13068) — states directly that among its two contributions,
  **"the phase-aware loss delivers the largest reconstruction improvement"** (larger than the
  multi-scale branch architecture or RVQ depth), and that the resulting fidelity transfers:
  **NeuroRVQ-ECG doubles HuBERT-ECG's balanced accuracy on 43-class PTB-XL**; NeuroRVQ-EEG is
  +4.2 points mean balanced accuracy over the next-best EEG foundation model. Their headline claim
  is verbatim the project's hypothesis: *"high-fidelity tokenization (rather than model scale or
  architectural complexity) is a critical ingredient for effective biosignal modeling."*
- **WavTokenizer** ablations (Tables 5–7) — codebook 1024 → 4096: UTMOS 3.50 → 4.05, PESQ 1.78 →
  2.37, STOI 0.866 → 0.914 at 100 % utilization; 16384 drops utilization to 27 % and regresses.
  The multi-scale STFT discriminator improves reconstruction, attributed to sub-band gradient
  signal "improving high-frequency prediction and mitigating aliasing artifacts". Downstream: with
  **one** quantizer and 75 tokens/s it beats DAC's 9-quantizer 900-token representation on TTS
  CMOS-Q/CMOS-P (0.00/0.00 vs −0.35/−0.29) and leads on 12 ARCH probing tasks.
- ⚠️ **Reconstruction quality does not reliably predict downstream quality.**
  - *Investigating Neural Audio Codecs for SLM-based Speech Generation* (arXiv 2409.04016,
    Microsoft) retrains EnCodec/Vocos/DAC on the **same 54 k h data and the same loss functions**,
    then plugs each into two SLMs. Headline: **"better speech reconstruction in codec systems does
    not guarantee improved speech generation in SLM."** DAC-16 kHz has the best reconstruction
    (PESQ 3.99, STOI 0.97, MCD 1.95, SIM 0.94, WER 1.12 %) yet in SLM continuation generation it
    scores SIM-O **0.54** vs. the *weaker-reconstruction* baseline's **0.59–0.61**, and WER 1.37 %
    vs. 1.22 %. Reconstruction correlated with generated-speech *naturalness* (NISQA 3.33 → 3.80)
    but **not** with speaker similarity or intelligibility.
  - *Discrete Audio Tokens: More Than a Survey!* (arXiv 2506.10274, DASB): **"Increasing the number
    of codebooks (e.g. 2, 8, 32) improves signal reconstruction but often reduces downstream task
    performance"**; *"optimizing tokenizers purely for reconstruction often fails to preserve
    task-relevant features"*; medium bit-rates give the best balance. Also documents that DAC and
    WavTokenizer post **negative SI-SNR** (down to −9.5 dB) because they carry no time-domain
    waveform loss, while remaining perceptually strong — i.e. adopting a spectral/adversarial
    objective can *degrade* exactly the class of metric the project currently uses as its headline.
  - *ReLMCodec* (arXiv 2608.08286): "tokens that support high-fidelity reconstruction are not
    necessarily easy for autoregressive models to predict."

**Verdict for item 2.** Loss recipes: near-unanimous outside ECG — multi-scale spectral (± Fourier
target, ± distillation), never bare L1; inside ECG, two systems (HeartLang, DiagECG) still use plain
raw MSE successfully, so the case is "leaves fine grain on the table", not "fails". Loss/target
ablations: **large and replicated** — ECG2TOK −8.20 macro AUC for raw-waveform recon, HeartLang
−7.8 to −17.0 points, NeuroRVQ 12× further MSE reduction from the objective *after* architecture,
DAC/EnCodec/LifWavNet/FAME all in the same direction — and consistently an order of magnitude larger
than capacity ablations. Loss ablations vs. *downstream LLM specifically*: they exist (DiagECG
encoder-layout up to +5.0 EM, FAME 27/42, LifWavNet HR/HRV, HeartLang per-category) and are positive,
but **four independent results warn the link is task-dependent or absent** (LaBraM's TUAB/TUEV double
dissociation, AnyECG's codebook-dominates-domain finding, arXiv 2409.04016's "better reconstruction
≠ better generation", DASB's codebooks↑/downstream↓). Two firm negative recommendations fall out:
**do not add a GAN** (EGGCodec ΔMAE 0.48 Hz, BioCodec's principled omission, Mimi's ECG-inapplicable
perceptual win) and **do not drop the time-domain term** (EGGCodec PPMCC 0.834 → 0.002). And one firm
positive: **multi-scale, not single-scale** (LifWavNet single-window STFT is *worse than time-only* on
HR error).

---

## 3. Does a time-major layout make spectral losses more effective?

### 3.1 Architecturally: no. The loss and the axis touch disjoint parts of the graph

A multi-scale STFT loss is a function of `(x, x̂)` only. `x̂ = dec(q(enc(x)))`. Changing the axis
changes `q`'s partition of `enc(x)`; it changes neither `enc`, nor `dec`, nor the domain of the
loss. There is no term in an STFT loss that references the token layout. The only coupling is
indirect and second-order: the axis changes the *distortion* the decoder must tolerate, so it
changes how much residual error the spectral loss is fighting.

Two published facts pin this down:
- **HARP** achieves per-band structure in RVQ stages **by changing only the loss**, explicitly
  leaving architecture and inference identical. If the loss can impose spectral structure on the
  quantizer without touching the quantizer, then the quantizer's layout is not the lever for
  spectral structure.
- **Fourier-is-Frontier**'s HF-loss failure mode appears in a **continuous** VAE — no quantizer at
  all — with a multi-resolution STFT loss already in the recipe. The axis that fixed it was the
  *input/latent frequency* axis plus per-band correction (`Spec-SnakeBeta`, banded refiner), not a
  quantization axis.

### 3.2 The actual mechanism of the HF deficit — and it is axis-blind

This is the keystone result. **FAME** (arXiv 2608.01898) derives it from Parseval's theorem:

```
‖x − x̂‖²₂  ∝  Σ_f |X_f − X̂_f|²  =  Σ_f |X_f|² · |r_f|²      where r_f = (X_f − X̂_f)/(|X_f|+ε)
```

A time-domain MSE (or L1) weights the **relative** spectral error at each frequency by the
**signal power** at that frequency. For a signal with a steeply decaying (1/f^α-like) spectrum, the
loss is dominated by the low band; the model can drive the loss down by recovering slow, high-energy
activity while *receiving substantially weaker supervision for high-frequency dynamics*. Compounded
with the network's own spectral bias (Rahaman et al., ICML 2019, arXiv 1806.08734; Xu et al.
F-Principle, arXiv 1901.06523; and FreIE, arXiv 2510.25800, for time series specifically), the
result is a persistent low-frequency preference.

FAME's empirical corroboration is the part that should stop any further capacity experiments:

- The low-frequency bias **persists across pretraining objectives, dataset scales and model
  capacities**, and (Fig. 3C) **becomes *more* pronounced as model capacity increases**; more
  pretraining data does not consistently alleviate it.
- Controlled MAE-vs-FAME (same encoder, same hidden dims, differing only in reconstruction
  head/target): conventional MAE's per-band normalized loss trajectories diverge — low bands fall
  fast, high bands stall — while FAME's are aligned.
- Fix: reconstruct **band-wise standardized log-power time–frequency targets** with **equal weight
  per band**, `L_FAME = (1/|B|) Σ_b (1/|Ω_b|) Σ (Â − Ã)²`. Explicitly: *"explicitly modelling
  frequency does not guarantee balanced supervision: in reconstruction-based pretraining,
  unnormalized targets preserve large power differences across frequency components, causing
  high-power components to dominate the loss even in the time-frequency domain."*
- Downstream link: representation frequency-bias metrics correlate with linear-probe performance,
  strongest **r = −0.77** (TUEV). Caveat they state themselves: task-dependent — ADHD prefers HF
  preservation, slow-activity-dominated tasks gain little, and the model-count is small so the
  association is "exploratory".

**This is the project's failure signature, band for band.** The measured relative error rises
monotonically with frequency in the unquantized path: 0.5–4 Hz **0.687** → 4–15 Hz **0.681** →
15–40 Hz **0.771** → 40–125 Hz **1.984**. That is precisely `|X_f|²`-weighted supervision acting on
a 1/f-like ECG spectrum. And the project's elimination series reproduces FAME's scale/capacity
nulls exactly.

⚠️ One ECG-specific correction to make before over-weighting the 40–125 Hz number: AHA/ACC/HRS
standards (Kligfield et al. 2007), cited by NeuroRVQ for exactly this reason, hold that
**clinically relevant ECG content is largely below 100 Hz and content above that is primarily
noise**. The 40–125 Hz relative error > 1.0 is therefore partly hallucinated *noise*, not
necessarily a diagnostic loss. The clinically load-bearing deficits are **R-amplitude ≈ 57 %** and
the **15–40 Hz band ≈ 80 %** (QRS notching/slurring, sharp deflections, Q-wave definition) — and
those are exactly the bands a multi-scale spectral loss with per-band normalization targets. Frame
the spectral-loss arm around 15–40 Hz + R-amp + ST, not around 40–125 Hz.

### 3.2b ⚠️ The band-normalization trap: FAME's fix would destroy the thing the project is trying to fix

FAME's mechanism works by **standardizing each band's target** (`Ã = (A − μ_b)/σ_b`) so that the
band's intrinsic power no longer sets the gradient magnitude. In EEG that is free — nobody scores
absolute microvolts. **In ECG it is not free: R-wave amplitude in millivolts *is* the diagnostic
quantity** (LVH voltage criteria, Q-wave depth, ST millimetres), and it is exactly the number the
project measured at 57 % error. A per-band standardized target discards absolute scale.

There is a directly relevant empirical result. **BandVQ** (arXiv 2605.24921) RMS-normalises every
token before quantization — destroying amplitude — and then re-injects absolute scale as **separate
quantized log-power tokens** (128 uniform bins). Table 4, removing those power tokens:

| dataset | accuracy cost of removing amplitude tokens |
|---|---|
| Dreyer | **−12.71** |
| N-back | −10.08 |
| DSR | −8.22 |
| WG | −7.57 |
| WBCIC-3 | −6.82 |
| WBCIC-2 | −2.71 |

**2.7 to 12.7 accuracy points**, fully recoverable by an explicit amplitude channel. (Caveat: BandVQ
is fine-tuned while its baselines are frozen-feature SVMs, so the headline comparison is not
controlled — the authors say so. The *within-model* amplitude ablation is clean.) This is the
empirical version of the project's own PSA-vs-mV finding, and it converts into a hard design rule:

> If you use band-normalized spectral targets, you **must** add an explicit absolute-amplitude term
> — either keep the existing time-domain L1 at full weight (which already carries scale), or add a
> per-lead R-amplitude / band-log-power regression head. Otherwise you will improve the *shape* of
> the 15–40 Hz band while making the R-amplitude error worse.

This is why the recommendation in §5.5 puts **plain multi-resolution STFT magnitude (which preserves
scale) + the existing time-domain L1** ahead of a pure FAME-style band-standardized target, and why
the fiducial-supervision arm (Step-0 priority #3) is a natural companion rather than a competitor.

### 3.3 Bit-rate: 5,904 bits per 10 s is not the binding constraint

Bits-per-frame and bits-per-input-sample anchors (computed; DAC frame rate = 44100/512 = 86.1 Hz):

| system | frames/s | codebooks × bits | bits/frame | bit/s | **bits per input sample** |
|---|---|---|---|---|---|
| SoundStream 24 kHz @6 kbps | 75 | 8 × 10 | 80 | 6,000 | 0.250 |
| EnCodec 24 kHz @6 kbps | 75 | 8 × 10 | 80 | 6,000 | 0.250 |
| EnCodec 24 kHz @24 kbps | 75 | 32 × 10 | 320 | 24,000 | 1.000 |
| DAC 44.1 kHz @8 kbps | 86.1 | 9 × 10 | 90 | 7,752 | 0.176 |
| **Mimi 24 kHz @1.1 kbps** | **12.5** | 8 × 11 | 88 | 1,100 | **0.046** |
| WavTokenizer 24 kHz @0.9 kbps | 75 | 1 × 12 | 12 | 900 | 0.037 |
| **OURS, time-major** | **8.2** | 8 × 9 | **72** | **590** | **0.197** |
| OURS, channel-major | (12.8 tokens/s, no time order) | 8 × 9 | 72 | 922 | 0.307 |

Read this three ways:

1. **Per frame, we are already in codec territory.** 72 bits/frame time-major vs. Mimi's 88,
   DAC's 90, EnCodec-6k's 80. Mimi reconstructs 24 kHz speech at MUSHRA 81/100 (ground truth 90.6)
   from 88 bits per 80 ms frame. We would be describing 122 ms × 12 leads × 250 Hz = 366 input
   samples with 72 bits.
2. **Per input sample, we are *richer* than every codec that reconstructs its band well.** 0.197
   bits/sample time-major sits between DAC-8k (0.176) and EnCodec-6k (0.250), and is **4.3× Mimi's
   0.046**. Compression ratio from 16-bit: ours 81×, EnCodec-6k 64×, DAC 90×.
3. **Per hertz of bandwidth we are ~50× richer than any audio codec** (4.72 bits/Hz vs. 0.09–0.50),
   because ECG bandwidth is 125 Hz and audio's is 12–22 kHz. And 12-lead ECG is far from 12
   independent channels — leads III, aVR, aVL, aVF are exact linear combinations of I and II, and
   the cardiac source is ≈3-dimensional, so the effective information rate is lower still.

**Conclusion:** the time-major bit-rate cut from 9,216 to 5,904 bits per ECG is a real 36 % cut and
a real confound, but 5,904 bits is not remotely near an information floor for reproducing 15–40 Hz
QRS detail. Codecs at comparable or lower bits-per-sample reproduce full-band audio well **because
of their objectives**. Bit-rate is not the reason the fine grain is missing; the objective is.
Nonetheless, for a clean axis experiment **restore the bits**: 8 × 2048 (11 bits) = 88 bits/frame
→ 7,216 bits, or 8 × 4096 (12 bits) = 96 bits/frame → 7,872 bits; or add levels. Note WavTokenizer's
warning that codebooks can be widened only to the point where utilization holds (4096 → 100 %,
16384 → 27 %), and DAC's that low codebook *latent* dimension (8, via factorized + L2-normalized
lookup) is what makes wide codebooks usable at all.

**Verdict for item 3.** Spectral loss is effectively **axis-agnostic**: it acts on the decoder
output, the mechanism it corrects (power-weighted supervision) is a property of the signal spectrum
and the loss, and the one published way to give a quantizer spectral structure is itself a loss
change. Time-major neither amplifies nor blunts a spectral loss. It does cut the bit-rate, which is
an independent (and adverse-direction) change that must be neutralized.

---

## 4. Temporal addressability and localised findings

### 4.1 The project's internal chain (strong, and mutually consistent)

- **Continuous-`z` axis probe** (`axis_probe_X1_SPLIT.json`, n = 10,000, patient-grouped, matched
  linear-MIL estimator): tokens-as-timesteps (128-d features) vs. tokens-as-channels (82-d
  features): macro-62 AUROC **0.86 vs. 0.58–0.60**; localised ST/Q/T battery (19 labels) AUROC
  **0.82 vs. 0.54**; ST-elevation-inferior **0.92 vs. 0.64**; Q-wave-anterior **0.90 vs. 0.52**;
  QS-complex-V1–V3 mil_time 0.95 vs. mil_chan 0.63. Channel-view is near chance on all clinical
  endpoints.
- **The important internal caveat, already recorded:** plain time-mean of channel vectors
  (`marg_chan`) **ties** MIL-over-time (0.86 vs. 0.86; localised 0.83 vs. 0.82). The failure is not
  the absence of a time axis per se — it is that channel-token attention with shared per-token
  projections and simplex weights cannot form cross-channel contrasts. **So the probe result is an
  interface/estimator result, not proof that time-indexed *codes* are required.**
- **R1 2×2 disentanglement** (`R1_RESULT.md`, 4 cells × 10 epochs, matched effective batch 240): the
  axis effect on ETG next-token accuracy replicates under both content conditions —
  **+0.0133 (95 % CI +0.0060 to +0.0206, p = 0.0025)** at discrete content and **+0.0084
  (95 % CI +0.0038 to +0.0130, p = 0.0024)** at continuous content; content replicates only at the
  channel axis (+0.0064, p = 0.0046) and is null at the time axis (+0.0015, p = 0.61); mild
  sub-additivity (−0.0049). **Correction to the brief:** the "+0.011" is the *axis* main effect on
  **ETG next-token accuracy**, not on the judge score. The judge-level result is the accepted
  Step-3.2 outcome: example-weighted **0.6598 vs. 0.6353** (concat_linear) / 0.6181 (champion), and
  macro **0.686 vs. 0.644** — i.e. +0.025 example-weighted for the *pair* (axis + continuous
  content), of which R1 attributes ~+0.011 to the axis and ~+0.004 to content on the ETG metric.
  Full-test (49,776 rows): example-weighted 0.6649 / macro 0.6991; ACS AUROC **0.75 (95 % CI
  0.72–0.77)**, LVEF≤40 AUROC **0.84 (95 % CI 0.82–0.86)**, AFib AUROC **0.73 (95 % CI 0.72–0.75)**,
  SHD AUROC **0.68 (95 % CI 0.66–0.70)**.
- **What did NOT survive:** the epoch-1 tail-recall signal (2.3× champion) that originally motivated
  the localised-findings hypothesis **reversed by epoch 10** (time-axis tail R@1 0.0092 vs. champion
  0.0161). `axis_probe_time_vs_channel.md` records explicitly that this evidence "must not be
  cited". The localised case now rests on generation/judge quality and the continuous-`z` probe.
- **Also note the honest counter-datum:** the axis-effect measurements above are all for the
  **bridge** (a Q-Former reading a transposed continuous/rebuilt `z`), where the axis is free. A
  *tokenizer* rebuild is a much more expensive way to obtain a time axis that the bridge already
  supplies. The marginal value of a time-major **tokenizer** over the time-axis **bridge** has not
  been measured, and is the question the bake-off must answer — not "does the time axis help".

### 4.2 External evidence: layout matters, but the *localised-specific* claim is contested

**ST-MEM** (ICLR 2024, arXiv 2402.09450) contains the one backbone-matched time-vs-lead ablation in
the field — ViT-B, same 188,480-ECG corpus, same 75 % masking, same decoder; only the patch
projection changes. `MTAE` = temporal patches (token = one time slice across all 12 leads);
`MLAE` = spatial patches (token = one whole lead); `ST-MEM` = the 12 × n grid.

| arm | token = | PTB-XL **linear** | CPSC **linear** | PTB-XL **fine-tuned** | CPSC **fine-tuned** |
|---|---|---|---|---|---|
| MTAE | time slice | **0.81** AUROC (0.807 ± 0.006) | **0.82** (0.818 ± 0.010) | 0.91 (0.910 ± 0.001) | 0.96 (0.961 ± 0.001) |
| MLAE | whole lead | **0.78** (0.779 ± 0.008) | **0.79** (0.794 ± 0.016) | **0.92 (0.915 ± 0.001)** | **0.97 (0.973 ± 0.002)** |
| ST-MEM | (lead, time) | 0.84 (0.838 ± 0.011) | 0.94 (0.938 ± 0.002) | 0.93 (0.933 ± 0.003) | 0.98 (0.980 ± 0.001) |

*(no 95 % CIs are reported in any of these sources — only ±SD over 3–5 seeds; the extra decimals are
given because several layout contrasts are smaller than 0.01)*

Three facts from this table matter more than the headline:

1. **Time-as-token beats lead-as-token by +0.028 AUROC under a frozen linear readout** — the same
   direction as the project's probe.
2. **The sign flips under fine-tuning** (MLAE 0.915 > MTAE 0.910 on PTB-XL; 0.973 > 0.961 on CPSC)
   and in the low-label regime (PTB-XL 1 %/5 %: MLAE 0.793/0.838 vs MTAE 0.707/0.713). So the
   linear-probe gap measures **readout accessibility, not information content.** ST-MEM's own tables
   refute the claim "channel tokens lose the information".
   → This is precisely the project's own recorded nuance: `marg_chan` (plain time-mean of channel
   vectors) **ties** MIL-over-time, and mil_chan's linear analogue is at chance because shared
   per-token projections with simplex weights cannot form cross-channel contrasts. The literature
   and the internal data agree: **the channel-token deficit is an interface artefact.**
3. **The 2-D grid alone buys almost nothing.** ST-MEM Table 5, linear eval: spatiotemporal
   patchifying alone = 0.81 AUROC (0.805) on PTB-XL, statistically indistinguishable from time-only
   MTAE (0.807). The full 0.838 comes from the **lead-wise decoder + lead identity embeddings**
   (Table 21: lead embedding is load-bearing, `[SEP]` alone is inert). Geometry is not the lever;
   *signalling which lead a token came from* is.

Supporting mechanism: ST-MEM Table 4 — GMM clustering of per-lead representations into
frontal vs horizontal plane on Chapman: **ST-MEM 0.895 accuracy, MTAE 0.607, MoCo v3 0.506
(chance 0.5)**. Time-only tokens barely encode lead of origin, which is the concrete reason
"ST elevation *in II, III, aVF*" should be hard to express from them.

**The localised-vs-global dissociation: two papers for, five against.**

*For* — ST-MEM Table 17, PTB-XL fine-tuning AUROC by label category (Form = QWAVE, STD_, STE_,
ABQRS, INVT, LVOLT, VCLVH, NDT, … = localised morphology; Rhythm = SR, AFIB, STACH, … = global):

| method | Subclass (23) | **Form (19)** | **Rhythm (12)** |
|---|---|---|---|
| Supervised | 0.91 (0.914) | 0.83 (0.829 ± 0.021) | 0.93 (0.934) |
| MTAE (time-only) | 0.91 (0.911) | **0.79 (0.793 ± 0.014)** | 0.92 (0.920) |
| ST-MEM (lead+time) | 0.93 (0.929) | **0.90 (0.895 ± 0.008)** | 0.97 (0.966) |
| **Δ** | +0.018 | **+0.102** | **+0.046** |

The gain is 2.2× larger on localised morphology than on rhythm, and MTAE is the only arm that falls
*below supervised* on Form while matching it elsewhere. **Strength: moderate** — 3 seeds, SD 0.014–
0.021, no CIs or tests; MLAE is absent so this is time-only vs time+lead, not time vs lead; Form is
the smallest PTB-XL subset (7,197 train / 880 test); and the ST-MEM arm bundles geometry with lead
embeddings and a lead-wise decoder.

*Also for* — **MaeFE** (IEEE TIM 72:2502015, 2023, DOI 10.1109/TIM.2022.3228267; the origin of the
MTAE/MLAE names) states the dissociation explicitly and tested it: *"MTAE … pay[s] more attention to
morphological features, whereas MLAE focuses more on the relationship among leads. Information about
the relationship reflects the location of cardiac activity or the lesion. … MLAE will be suitable
for downstream tasks that rely more on the relationship among leads. For example, … identifying the
site of MI."* Their Table III is a binary AMI-vs-IMI (anterior vs inferior MI) test run specifically
*"to prove that MLAE is operative in some tasks."* On the global 5-superclass task MTAE wins
(fine-tuned AUROC 0.92 / 0.917; MTAE beats MaskUNet by +3.23 AUROC and +11.80 macro-F1 on linear
probe). **Strength: weak — Table III's numbers are rasterised and could not be recovered.** Cite the
direction and the authors' own conclusion only; and note n = 354 AMI / 2,685 IMI, so it is
low-powered. *This is the single most on-point published citation for the thesis and it is worth
20 minutes on IEEE Xplore to recover the table.*

*Against* — five independent papers show layout gains that are **equal or larger on global
findings**, all macro AUC (%) at 100 % labels on the PTB-XL subsets:

| paper | layout change | Δ Form | Δ Rhythm | Δ Super / Sub |
|---|---|---|---|---|
| HeartLang (ICLR 2025, 2502.10707) T2 | fixed time windows → heartbeat tokens | **+4.20** | +4.29 | **+7.01 / +10.58** |
| HeartLang T3 | drop temporal emb. / drop spatial emb. | −2.73 / −1.13 | −2.53 / −1.09 | — |
| K-MERL (NAACL 2025, 2502.17900) T1 | lead-agnostic → lead-specific patching | **+1.83** | **+2.70** | +1.16 / +3.28 |
| MELP (ICML 2025, 2506.21803) T5 | global-only → +token +beat supervision | **+1.23** | **+1.93** | — |
| CG-DMER (2602.21154) T1 | lead-agnostic → per-lead tokens | **+1.36** | **+2.42** | +1.64 / +2.95 |
| ECG-LENS (2608.05893) T2 (F1-ECGBERT) | + lead-specific encoders | **+0.013** | +0.065 | +0.109 / +0.067 |

And the best PTBXL-Form score in MELP's benchmark table belongs to **ECG-FM, a purely
time-tokenised wav2vec2 model (85.54)** — above MELP 83.30, HeartLang 80.23, MERL 79.65 and ST-MEM
66.07. **Note also that ST-MEM is the *worst* eSSL method in MERL's own benchmark** (Form 66.07,
Sub 63.59) despite being SOTA in its own paper — same architecture, different corpus and probing
protocol. A layout advantage measured in one lab's protocol does not transfer. And a **randomly
initialised ResNet-18 scores 73.00 on PTBXL-Form**, beating every eSSL method including ST-MEM;
PTBXL-Form is a fragile endpoint on which to hang a localisation argument.

**⚠️ The project's own gap is an order of magnitude larger than anything published.** ST-MEM's
controlled MTAE-vs-MLAE gap is 0.028 AUROC; DLTM-ECG's token-count-matched lead-separation gap is
+0.010 macro AUC. The project measured 0.86 vs 0.58 (localised 0.82 vs 0.54) — a ~0.28 gap. Combined
with the internal finding that `marg_chan` ties `mil_time`, the most likely reading is that the
channel arm's MIL head is degenerate, not that channel tokens destroy 0.28 AUROC of information.
**Do not publish the 0.86-vs-0.58 figure as an axis effect without a matched-capacity readout on the
channel view** (e.g. allow per-token projections or a bilinear head so cross-channel contrasts are
formable). This is the same failure mode ST-MEM's fine-tuning column exposes.

**What is genuinely well-established, and it points at the objective, not the axis.**
**Beat-Synchronous Tokenization** (arXiv 2608.30367) is a tokenization-only ablation: same
Transformer (d=256, 8 heads, 4 layers), same masked-reconstruction SSL on MIMIC-IV-ECG, same
downstream protocol, 5 runs. PTB-XL 5-superclass:

| tokenizer | tokens/record | macro AUROC | macro AUPRC |
|---|---|---|---|
| fixed p = 50 | 100 | 0.89 (0.8903 ± 0.0014) | **0.74 (0.7419 ± 0.0025)** |
| fixed p = 100 | 50 | 0.89 (0.8858) | 0.73 (0.7345) |
| fixed p = 250 | 20 | 0.87 (0.8717) | 0.70 (0.7033) |
| fixed p = 500 | 10 | 0.85 (0.8479 ± 0.0019) | 0.65 (0.6530 ± 0.0055) |
| resampled beats (Tok1) | 11.2 | **0.89 (0.8945 ± 0.0012)** | 0.74 (0.7414) |
| adaptive-pooled beats (Tok2) | 11.2 | 0.83 (0.8276 ± 0.0034) | 0.63 (0.6328) |

Coarsening the temporal grid costs **−0.042 AUROC / −0.089 AUPRC** from 100 → 10 tokens. But
**token count is not the mechanism**: fixed p=500 (10 tokens, 0.85) vs Tok1 (11.2 tokens, 0.89)
differ by 0.047 at matched length, and Tok1 vs Tok2 share *identical beat boundaries* yet differ by
0.067 — Tok2 fails because average-pooling each beat to one token *"discards morphology needed for
downstream diagnosis."* The authors' conclusion, verbatim: *"the main conclusion is not simply that
'beats are better,' but that beat-synchronous tokens must preserve morphology."*

**This is the single most transferable published result for the project's decision.** Restated for a
VQ tokenizer: *do not let a token summarise more waveform than it can reconstruct.* Our tokens each
cover 122 ms of 12-lead signal and reconstruct R-wave amplitude at 57 % error — i.e. we are in Tok2's
failure mode, and Tok2's remedy is not a different axis (it had the *same* boundaries as the winner)
but better intra-token morphological fidelity. That is an objective problem.
Counterpoint from the same paper, which also matters: on a purely **global rhythm** endpoint
(Icentia11k 60 s AFib/AFL) coarse fixed patching **wins** — fixed p=160 AUROC 0.99 (0.9888 ± 0.0031)
vs beat tokens 0.97 (0.9715 / 0.9669) — so temporal granularity is an endpoint-specific lever, not a
universal one. Optimal temporal token size is ~0.2 s (K-MERL Fig. 7a: p = 100 @500 Hz optimal, 200
worse than 25; independently replicated by CG-DMER).

**LLM-generated structured reports — the two ablations that exist.**
- **ECG-LENS** (2608.05893) Table 4, identical splits/tokenizer/decoder: adding 12 lead-specific
  encoders on top of a global encoder is worth **+0.052 METEOR, +0.027 ROUGE-L, +0.067 ROUGE-1,
  +0.034 BLEU-2** on PTB-XL report generation. Its motivation is verbatim the project's: *"early
  aggregation can dilute localized evidence; for example, ST elevation in leads II, III, and aVF
  conveys a specific diagnostic pattern indicative of inferior myocardial infarction rather than a
  generic global abnormality."* But its per-category F1 gain is **smallest on Form (+0.013)** and
  largest on Superclass (+0.109), and its lead tokens are GAP-pooled (one token per lead, no
  intra-lead time addressability) — so it is lead-as-token added to a global token, not the
  time-vs-lead contrast.
- **HeartLLM** (arXiv 2508.15338, AAAI 2026) is the closest published analogue of the project's
  entire stack: 12 lead-wise Inception encoders → concatenated along the lead dimension into
  **T′ time-ordered latent vectors each carrying all 12 leads** → **FSQ** (K=6 levels, D=4 →
  |V| = 1,296 tokens) → tokens appended to the LLM vocabulary → next-ECG-token pretraining → LoRA
  instruction tuning on LLaMA-3.2-3B. Encoder-layout comparison with the LLM, quantizer, prompts and
  tuning all fixed (Table 2, exact-match %): the layout moves accuracy by **up to +5.03 pts**
  (MIMIC QA-Verify 73.09 MultiCNN → 78.12 ours), with the largest relative gains on the open-ended
  **QA-Query** type (MIMIC 16.71–20.28 → **22.05**; PTB-XL 29.45–31.14 → **32.55**). Two further
  results worth carrying: (i) `w/o DISC` — feeding continuous embeddings instead of quantized tokens
  — is **worse** across report generation and all three QA types (*"symbolic ECG tokens are more
  compatible with LLMs than continuous embeddings"*); (ii) a token-masking attribution analysis
  (Fig. 4) shows the discrete token stream is temporally attributable to the right waveform region
  per clinical question (T-wave segments for a T-abnormality query). Report generation: BLEU-4 33.60
  / METEOR 53.90 / ROUGE-L 59.24, vs an **ST-MEM encoder at 22.20 / 41.11 / 49.30**.
  **Strength: moderate** — QA-Query is not split by finding type, and the encoder comparison varies
  architecture family, not layout alone; ablation magnitudes are figure-only.
- **Absent:** no ECG→LLM paper (MEIT, ECG-Chat, PULSE, ECG-ReGen, ECG-Byte, anyECG-chat, ECG-LLM,
  CAMEL, ECG-aBcDe, BiECG-LLM) ablates the **number or layout of the tokens handed to the LM**. Also
  absent: any paper reporting **per-lead-group ST-elevation or infarct-territory AUROC as a function
  of token layout**, and any MIL-over-**time** localisation result with a layout-matched comparator.

**Do not lean on iTransformer** (ICLR 2024, arXiv 2310.06625) as support for either side. Its
variate-as-token layout beats PatchTST decisively only where the variate count is large and rapidly
fluctuating (ECL 321 var: MSE 0.178 vs 0.205; PEMS: 0.119 vs 0.217, −45 %), ties at Weather (21 var:
0.258 vs 0.259) and **loses marginally at ETT (7 var: 0.383 vs 0.381)**. Its stated mechanism is
inter-variate **phase offset** ("systematical time lags", e.g. a traffic jam propagating with delay)
and heterogeneous physical units — *neither of which holds for 12 synchronous mV projections of one
cardiac dipole*. Cite it as a disanalogy, not as support.

**Verdict for item 4.** Layout matters — that is strong and replicated across ST-MEM, DLTM-ECG
(+0.010 macro AUC at matched token count), ECG-JEPA's CroPA (up to +0.076 AUROC from restricting
attention to the lead∪time cross), K-MERL (−2.29 to −3.14 AUC from removing lead-specific
tokenization; −7.42 from removing lead masking, ~3× the cost of removing temporal masking), and
HeartLLM (up to +5.0 EM). **But the specific claim that temporal addressability helps *localised*
findings more than global ones is unsettled: 2 papers for, 5 against, and the one direct
infarct-territory test has unrecoverable numbers.** What *is* well-established is (a) lead identity
must be explicitly representable, (b) temporal granularity matters and the mechanism is intra-token
morphological fidelity rather than token count, and (c) a lead × time grid beats either pure axis —
so a time-major tokenizer emitting 82 whole-heart slices would trade one missing axis for another
and should instead be designed as a **(time patch × lead)** grid in the ST-MEM / NeuroRVQ /
HeartLLM style. `NeuroRVQ` independently lands on exactly that: per-electrode spatial embeddings
`SE` against the standard 12-lead montage plus temporal patch embeddings `TE`, with ECG patches set
to 200 ms because that window "is sufficiently long to capture the QRS complex while remaining short
enough to isolate individual waveform components without mixing adjacent cardiac features."

---

## 5. Ordering: spectral loss first, time-major second

### 5.1 The confounding asymmetry is decisive

| | changes the objective | changes bit-rate | changes token count | changes what the LLM/bridge sees | changes encoder/decoder |
|---|---|---|---|---|---|
| **(B) multi-scale spectral loss** | ✅ (the variable) | ❌ | ❌ | ❌ (identical code grid, 128 × 8 ids) | ❌ |
| **(A) time-major axis** | ❌ | ✅ **9,216 → 5,904 bits (−36 %)** | ✅ 128 → 82 | ✅ (must re-plumb bridge, re-run Stage-1 + Stage-3) | ❌ but retrains differently |

The spectral-loss arm is a **single-variable** experiment. The axis arm is a **three-variable**
experiment unless the bits are restored, and it invalidates every downstream comparison until
Stage-1 and Stage-3 are re-run. `GOAL.md`'s own standing rule — gate on Stage-3 + judge, never
Stage-1 alone; epoch-to-epoch SD ≈ 0.0065 — means the axis arm costs a full Stage-1 (≈5 days) plus
Stage-3 (≈3–4 days) plus judge before it produces an interpretable number. The spectral-loss arm
produces its primary read-out (`probe_fiducial_fidelity.py`, n = 1,000, plus the frozen-code probe)
in tokenizer-training time alone, on the harness that already exists.

### 5.2 The elimination series already nominated the objective

Resolution ×2 (two ways), encoder ×4, decoder ×50, depth 1→8 — all null on R-amp and 15–40 Hz;
representation-faithful re-eval reproduces the numbers (R-amp 0.565, 15–40 Hz 0.813). The one thing
every arm shared is `rec = |out − signal|.mean()`. FAME reports the same nulls for the same reason
in EEG at 50 M and 1 B params, and gives the Parseval mechanism. NeuroRVQ, on ECG among other
modalities, reports that its **loss** change (log-amplitude Fourier + circular phase) gave the
largest reconstruction gain — larger than its multi-scale branch architecture or its RVQ depth.
Three independent lines, one nomination.

### 5.3 Effect-size arithmetic

| lever | controlled comparison | effect |
|---|---|---|
| quantizer **structure** at matched bit-rate | MUFFIN MBS-RVQ vs vanilla RVQ | STFT dist −4.4 %, mel −9.9 %, ViSQOL +0.19 |
| quantizer **axis** (images) | CVQ vs patch-VQ, matched token budget | rFID 4.97 → 2.63 |
| quantizer **axis** (multi-channel *signals*) | joint / channel-wise / feature-wise VQ | rel. CER reduction 62.1 / **49.1** / 66.0 → channel-wise **loses 13 pts** |
| encoder/decoder **capacity** | SoundStream 8.4 M → 4.4 M params | ViSQOL 4.01 → 3.90 |
| encoder/decoder **capacity** | EnCodec channels 16 → 64 | SI-SNR 6.40 → 6.70, ViSQOL 4.32 → 4.38 |
| encoder **capacity** (this project) | 6 M → 23.8 M | R-amp 0.573 → 0.565 (null) |
| tokenizer **architecture** (ECG) | NeuroRVQ 1 branch/1 CB → 4/8 | val MSE 1.956 → 1.417 (**−28 %**) |
| **objective** (ECG, same architecture) | NeuroRVQ MSE-phase → cosine-phase + log-A + temporal | val MSE 1.417 → **0.115** (**−92 %**) |
| **objective** (ECG) | ECG2TOK raw-recon → self-distilled discrete labels | macro AUC 72.98 → **81.18** |
| **objective** (ECG) | HeartLang MSE recon → discrete codes | Form 63.25 → **80.23** |
| **objective** (ECG) | LifWavNet time-only → MR-STFT | ρ +0.090, HR MAE −45 %, HRV MAE −47 % |
| **objective** (audio) | DAC multi-scale vs single-scale mel | SI-SDR +1.44 dB |
| **objective** (audio) | DAC with vs without adversarial | SI-SDR +8.05 dB, bit-rate efficiency 62 → 99 % |
| **objective** (EEG) | FAME vs matched MAE | better on 27/42 downstream tasks |
| ⚠️ **codebook health** (ECG) | AnyECG w/o codebook loss | **ΔAUROC −0.06** — 5× the reconstruction-domain terms |

**The objective lever is roughly an order of magnitude larger than the quantizer-structure or
capacity levers in every controlled comparison found — with one important exception: on ECG, the one
paper that ablated loss components against a working baseline (AnyECG) found codebook health
dominating the reconstruction-domain choice by 5–20×.** That does not reverse the ordering — it adds
a free, zero-cost instrumentation step in front of it (§5.5 step 3).

### 5.4 Not "joint" — and here is why

A joint arm (time-major + spectral loss) is tempting because both will eventually run, but:
- If joint **wins**, attribution is unavailable and the project cannot decide whether to keep the
  cheap change or the expensive one. Given that the axis arm carries a 36 % bit-rate cut and a full
  bridge/Stage-3 re-plumb, "which half did it" is the decision-relevant question.
- If joint **loses**, the project cannot tell whether the loss is bad or the axis/bit-rate cut ate
  the gain — and it will have burned ~10 GPU-days concluding nothing. This is precisely the
  `bridge_mix_strategy` failure recorded in `R1_RESULT.md` correction #2 (two changes shipped
  together, one turned out inert) and the original Step-3.2 headline error (+0.025 attributed to
  the axis when the axis was worth ~+0.011).
- The one legitimate joint design is a **2×2** (axis × loss), which is 4 tokenizer trainings plus
  4 Stage-1/Stage-3 chains. That is bake-off scale (`GOAL.md` estimates 25–40 GPU-days) and should
  be scheduled as the bake-off, not as "the next experiment".

### 5.5 Concrete recommendation

**Now — Arm B, single variable, on the existing channel-major tokenizer.**

0. Implementation seam — two lines, both already isolated:
   `scripts/train_tokenizer_aux.py:257` (`rec = (recon - sig).abs().mean()`) and
   `runners/tokenizer_runner.py:491` (`rec_loss = (out - signals).abs().mean()`;
   `combined_loss = rec_loss + alpha * cmt_loss.mean()`). Note `criterion: mae_loss` in the YAML is
   dead — never read — so the loss must be gated on a new config key, and the legacy path must stay
   byte-identical when `λ_spec = 0` (same discipline as the `out_len` and `bridge_token_axis` knobs).
1. Loss: `L = L_rec + λ_vq·L_commit + λ_aux·L_aux + λ_spec·L_MS`, **keeping the existing time-domain
   L1 at full weight** (EGGCodec: dropping the time term collapses PPMCC 0.834 → 0.002; and the time
   term is what carries absolute millivolt scale — see §3.2b) so this is genuinely single-variable.
   The reference recipe to copy is **BioCodec** (arXiv 2510.09095), the only published biosignal
   codec with this exact structure: `0.2 × Huber(β=0.7) time + 1.0 × multi-scale STFT
   (log-magnitude / cos / sin weighted [1.0, 0.2, 0.2], each scored L1 **and** L2) + 0.25 ×
   commitment`, **no GAN**. Concretely, in order of preference:
   - **Multi-resolution STFT magnitude — the primary recommendation.** Windows scaled for 250 Hz:
     LifWavNet used {800, 400, 200} at 200 Hz over 5.12 s; at 250 Hz over 10 s, {1024, 512, 256,
     128, 64} with hop = w/4 is the direct analogue of EnCodec's 2⁵…2¹¹.
     **It must be multi-scale — single-window STFT is worse than time-only on LifWavNet's downstream
     HR error (0.95 → 1.35/1.52 bpm).** **Include the log-magnitude term with SoundStream's
     α_s = √(s/2) weighting** — a plain-magnitude L1 term alone re-imports the same power weighting
     the arm is meant to remove; the log term is what equalizes low-energy bins. Start at `λ_spec`
     such that the spectral term is ~10 % of the gradient (LifWavNet's α = 0.1; or use EnCodec's
     balancer, where weights *are* gradient fractions, which removes the tuning problem entirely).
     Also consider BioCodec's cos/sin decomposition of the STFT at low weight (0.2) — it is the
     cheap version of the phase term that NeuroRVQ found to be the single biggest lever
     (EEG val MSE 0.946 → 0.167 from cosine-similarity phase alignment alone).
   - **Band-normalized (FAME-style) — second, and only with an amplitude guard.** Per-band
     standardized log-power targets with equal band weights over {0.5–4, 4–15, 15–40, 40–100} Hz —
     which are already the project's own diagnostic bands, so loss and metric align by construction,
     and it attacks the power-weighting directly rather than hoping multi-scale windows do it
     implicitly. **But per §3.2b it destroys absolute scale**, so it must be paired with the
     unmodified time-domain L1 and/or an explicit R-amplitude term (BandVQ: 2.7–12.7 accuracy points
     ride on absolute amplitude, recoverable by an explicit amplitude channel).
   - **Do NOT add a discriminator.** EGGCodec: removing the GAN costs 0.48 Hz MAE (13.69 → 14.17);
     BioCodec omits it on principle for biosignals; and Mimi's adversarial-only win is a *perceptual*
     result that is actively dangerous for a signal whose millivolts are clinically scored.
   - **Do NOT reach for an exotic spectral target first.** BrainBERT: plain STFT beats the superlet
     by +0.09 task-average accuracy.
2. **Pre-register the metric set, because the literature says single metrics will mislead:**
   - primary: 15–40 Hz relative RMSE, R-amplitude relative error, ST absolute error (the clinical
     grain);
   - secondary: per-band relative RMSE for all four bands, Pearson r, QRS/non-QRS RMSE;
   - **expect rel RMSE and 40–125 Hz to move non-monotonically** — DAC's no-GAN row, DASB's negative
     SI-SNRs, Fourier-is-Frontier's SI-SDR reversal and LifWavNet's MRE row all show the
     time-domain aggregate metric moving against the spectral one. Do not let a flat rel RMSE kill
     an arm that improves 15–40 Hz and R-amp.
   - frozen-code probe (the existing harness): 77-label macro AUROC (baseline 0.86), localised
     battery, LVEF≤40 AUROC (baseline 0.83), AFib AUROC (0.68), SHD AUROC (0.69) — all 2 dp with
     95 % CIs;
   - and the mandatory Stage-3 + judged-subset gate, per the depth-2 lesson.
3. **Run this zero-cost diagnostic FIRST, before the retrain** — it is the cheapest thing in this
   report and the one ECG loss-component ablation says it may matter more than the loss itself
   (AnyECG: w/o codebook loss ΔAUROC −0.06, vs −0.012 for the waveform term). Log **per-codebook
   entropy and DAC-style bit-rate efficiency** (Σ per-codebook entropy ÷ total bits) on the current
   `x1_split` checkpoint. Three outcomes, three different next moves:
   - **efficiency ≪ 99 %** → the codebook, not the objective, is the first-order problem. Fix it with
     DAC's recipe (factorized low-dim lookup + L2-normalized codes, or SimVQ) before anything else;
     it is cheaper than either candidate arm and it is what AnyECG says dominates.
   - **efficiency ≈ 99 %** → codebook is healthy, the objective arm is correctly nominated, and the
     time-major arm's redundancy risk (§1.3a — 82 near-duplicate beat slices) is *real*, so design it
     with wider codebooks from the start.
   - Either way this is the pre-registered prediction that discriminates the two axes, and the number
     is also required to interpret the axis arm later.
   Reference point from the group's own adjacent work (Banerjee/Delfrate/Avram, QINCo adaptive
   residual VQ on MIMIC-IV, NeurIPS 2025 openreview `MJCDK4mnAa` / LMRL@ICLR 2025 `MTKjPLBWQZ`):
   **96.28 % codebook utilization at test MSE 0.028** — so healthy utilization is achievable on this
   data, and if `x1_split` is far below that, the gap is actionable.

**Next — Arm A, in the bake-off, at matched bit-rate.**
Enter time-major as `GOAL.md` already schedules it, with three design constraints derived above:
(i) **restore the bits** — 8 × 2048 or 8 × 4096, or extra levels, so the axis is not confounded with
−36 % bit-rate (and keep the codebook *lookup* dimension small and L2-normalized, per DAC, so wide
codebooks stay usable); (ii) **residual structure is required**, not optional — the project's own
gate shows single-level k-means at 512 loses 0.04 macro AUROC while residual-2 recovers to 98 %;
(iii) **keep a lead axis** — make it a (time patch × lead) grid in the ST-MEM / NeuroRVQ style
rather than 82 whole-heart slices, or the arm trades temporal addressability for the loss of the
axis that actually localises findings.

**A better bake-off arm than pure time-major, suggested by §1.3.** Because the project's 128 conv
channels are *learned latent features* (the encoder already mixes all 12 leads), the CVQ/DVQ/GRVQ
family is the correct analogue for the quantizer and it favours feature-axis structure, while the
DiagECG / multi-channel-transducer family is the correct analogue for the encoder and favours
lead-independent encoding with cross-lead pooling at each time step. Those are compatible: **split the
latent feature dimension into groups (GRVQ/CVQ-style, for codebook health) while making token
positions time-major (for cross-lead pooling)**, ideally with per-lead encoders as in DiagECG /
NeuroRVQ. That combination is unpublished on any biosignal and dominates pure time-major on the
available evidence.

**Do not** run them jointly as a single arm. **Do** consider carrying the winning spectral loss into
the bake-off as the fixed objective for all arms — which is another reason to settle the objective
first: it becomes the shared baseline the bake-off is measured on, and every arm gets the benefit.

---

## 6. Corrections, negatives and things that could not be verified

Worth carrying into any write-up, because several are assumptions that appear in the project's notes
or in the brief.

- **`+0.011` is an ETG next-token-accuracy effect, not a judge effect.** The judge-level number for
  the accepted Step-3.2 change is +0.0245 example-weighted / +0.042 macro, for the *pair* (axis +
  continuous content). `R1_RESULT.md` already records this correction.
- **LaBraM has no raw-vs-Fourier *tokenizer-target* table.** Its Fourier target is confirmed (Eq. 9),
  but the rejection of the raw target rests on a prose non-convergence claim (§2.2). Cite **CodeBrain
  Appendix F** for the reproduced numbers (*"loss plateaued between 0.128 and 0.131, showing no
  convergence"*). LaBraM Table 7 ablates the *pre-training* objective, not the tokenizer target.
- **DiagECG and HeartLLM are one paper** (arXiv 2508.15338, retitled between versions).
- **Q-Heart is not a discrete tokenizer** (continuous C-MELTv2 + ET-Mapper prefix). Neither are
  ECG-Chat, MEIT, PULSE (image-based), EEGPT or BrainBERT. **ECG-Byte has no VQ and no reconstruction
  loss at all** — scalar 26-level binning + frequency-BPE, gradient-free. **Chronos** uses uniform
  binning with **B = 4094** bins (not 4096), no VQ, compression 1×.
- **Two different papers are called EEGPT**: the NeurIPS 2024 one (no arXiv) and arXiv 2410.19779
  (also indexed as BrainGPT). Pin by venue.
- **HiFi-Codec reports PESQ/STOI only** — no subjective evaluation, contrary to how it is sometimes
  cited. **TOTEM reports no classification results** (§4.4 excludes them as non-standardised/leaky) —
  any TOTEM classification number would be fabricated. **CATS (2405.16877) contains no channel-token
  vs time-token comparison.**
- **Not recoverable (do not quote values):** MaeFE Table III (AMI-vs-IMI, rasterised — the single most
  on-point citation for the localised thesis, worth 20 min on IEEE Xplore); LAMAE Tables 1/3–4
  (rasterised; it is the only MIL-over-leads model benchmarked against independent-lead masked
  modelling and reports anterior-STEMI I21.0 AUROC 0.97); DiagECG's `w/o DISC` magnitudes and T′
  (figure-only / unreported); NeuroLM's loss ablation (figure-only); AnyECG's codebook size;
  ECG2TOK's patch length; TOTEM's codebook sweep and Chronos's vocab sweep (figure-only).
  **Abstract-only, not verified:** TimeVQVAE (2303.04743), HDT (2502.08302), UniTok (2606.09861),
  WaveToken (2412.05244), MambaVideo/EG-GRVQ/Q2D2 details.
- **No paper reports 95 % CIs** for any of the layout or loss comparisons quoted here; every `±` is a
  standard deviation over 3–5 seeds. Do not render them as CIs. (Sole exception: P2E-VQ, arXiv
  2608.14656, which does report bootstrap 95 % CIs.)
- **PTBXL-Form is a fragile endpoint**: 7,197 train / 880 test, and a *randomly initialised* ResNet-18
  scores 73.00 macro AUC on it at 100 % labels — beating ST-MEM's 66.07 in MERL's benchmark. If Form
  is used as the localised proxy, pair it with a second one (CPSC2018 per-class STD/STE, or PTB-XL
  subdiagnostic AMI/IMI/LMI/PMI) and give CIs.
- **The group's own adjacent work surfaced in the sweep and should not be double-counted as external
  evidence:** *Adaptive Discrete Tokenization of Electrocardiograms for Clinical Applications*
  (LMRL @ ICLR 2025, openreview `MTKjPLBWQZ`) and *Towards Clinically Faithful ECG Reports via
  Quantization-Based Tokenization* (NeurIPS 2025, openreview `MJCDK4mnAa`), Banerjee / Delfrate /
  Avram — QINCo adaptive residual VQ on MIMIC-IV, test MSE 0.028, **96.28 % codebook utilization**,
  micro AUROC 0.96 / 0.89 / 0.89 / 0.71 / 0.83 / 0.93 across six conditions.

---

## Appendix — evidence index

| ID | Paper | Used for | Verified from |
|---|---|---|---|
| 2107.03312 | SoundStream | multi-scale spectral loss form, α_s weighting, capacity-vs-objective calibration | full text |
| 2210.13438 | EnCodec | mel L1+L2 loss, MS-STFT discriminator ablation (Table 2), balancer, 75 Hz/32×10 | full text |
| 2306.06546 | DAC / Improved RVQGAN | loss ablation Table 2, low-hop mel = HF/transients, bit-rate efficiency, factorized+L2 codes | full text |
| 2308.16692 | SpeechTokenizer | loss recipe, semantic distillation, RVQ-1 PNMI 0.71 vs EnCodec 0.28 | full text |
| 2410.00037 | Mimi / Moshi | adversarial-only MUSHRA 81.0 vs 58.8, metric decorrelation, 12.5 Hz/88 bits, distillation↔quality conflict | full text |
| 2408.16532 | WavTokenizer | single-quantizer 40/75 tokens, codebook-size ablation, MSTFTD → HF, TTS CMOS | full text |
| 2409.04016 | Codecs for SLM generation (Microsoft) | "better reconstruction ≠ better generation", DAC SIM-O 0.54 vs 0.59–0.61 | full text |
| 2506.10274 | Discrete Audio Tokens: More Than a Survey (DASB) | codebooks↑ reconstruction↑ downstream↓; negative SI-SNR for spectral-only codecs | full text |
| 2608.01898 | FAME — low-frequency bias in EEG foundation models | **Parseval power-weighting mechanism**; bias survives scale/capacity and grows with capacity; band-normalized fix; 27/42 and 24/41 | full text |
| 2510.13068 | NeuroRVQ | biosignal RVQ, Fourier-spectrum target, phase-aware loss = largest gain, ECG patching 200 ms, PTB-XL 43-class | full text |
| 2510.27692 | LifWavNet | **ECG-domain MR-STFT loss ablation Table VI** with exact numbers | full text |
| 2605.26089 | Channel-wise VQ (CVQ) | **direct axis ablation**, rFID 4.84→0.88, matched-budget 4.97→2.63, redundancy→collapse mechanism | full text |
| 2004.05462 | Depthwise Discrete Representation Learning | feature-axis vs spatial-axis codebook split, CIFAR bits/dim 4.67 / 3.15 / 5.85 | full text |
| 2505.07235 | MUFFIN / MBS-RVQ | quantizer-structure vs spectral fidelity at matched bit-rate (Table 7) | full text |
| 2607.16657 | HARP | RVQ "spectral entanglement"; frequency hierarchy imposed by **loss only** | full text |
| 2608.19843 | Fourier is Frontier | matched-budget representation-axis study; HF loss in a quantizer-free VAE; SI-SDR/STFT metric reversal | full text |
| 1806.08734 / 1901.06523 / 2510.25800 | Spectral bias, F-Principle, FreIE | low-frequency-first learning, incl. time-series-specific | abstracts + FAME's citing text |
| **2510.09095** | **BioCodec** | **the reference biosignal-codec loss recipe**: Huber + multi-scale STFT (log-mag/cos/sin, L1+L2), **no GAN**, RVQ 6×256, ~1 kbit/s/ch | full text |
| **2508.08924** | **EGGCodec** | **biosignal spectral-vs-time loss ablation** (Table I): spectral-only collapses 0.834→0.002 PPMCC; GAN nearly free to drop | full text |
| **doi:10.24963/ijcai.2025/1110** | **ECG2TOK** (IJCAI 2025) | raw-waveform recon 72.98 vs discrete labels 81.18 macro AUC; codebook-size sweep | full text |
| **2502.10707** | **HeartLang** (ICLR 2025) | MSE-recon vs discrete codes per PTB-XL category (Form +16.98); **rejects the spectral target on high-SNR grounds** | full text |
| **2411.17711** | **AnyECG** | the only ECG loss-**component** ablation (Table VII): codebook loss ΔAUROC −0.06 ≫ waveform −0.012, wavelet −0.003 | full text |
| **2405.18765 + 2506.09110** | **LaBraM** (ICLR 2024) + **CodeBrain** | Fourier tokenizer target; Table 7 TUAB/TUEV double dissociation; CodeBrain App. F reproduces the raw-target non-convergence | full text |
| **2602.16951 / 2502.16060 / 2302.14367 / 2605.24921** | BrainRVQ, TFM-Tokenizer, BrainBERT, **BandVQ** | RVQ depth −17.3 % κ; input-representation ablation; plain STFT > superlet; **amplitude tokens worth 2.7–12.7 acc pts** | full text |
| **2508.15338** | **DiagECG / HeartLLM** (AAAI 2026) | closest ECG→LLM analogue: lead-wise encoders → time-major FSQ, plain MSE; encoder-layout up to +5.0 EM; `w/o DISC` worse than discrete | full text |
| **2402.09450 / 10.1109/TIM.2022.3228267** | **ST-MEM** (ICLR 2024) / **MaeFE** | MTAE-vs-MLAE-vs-grid Tables 1/4/5/17/21; MaeFE's explicit localised/global dissociation | full text (MaeFE Table III rasterised) |
| **2608.30367** | **Beat-Synchronous Tokenization** | temporal granularity monotone; **token count is not the mechanism — intra-token morphology is** | full text |
| **2502.17900 / 2403.06659 / 2506.21803 / 2602.21154 / 2410.08559 / 2211.12777 / 2608.05893** | K-MERL, MERL, MELP, CG-DMER, ECG-JEPA, DLTM-ECG, ECG-LENS | the five counter-evidence papers, CroPA +0.076, DLTM +0.010 at matched token count, ECG-LENS report-gen ablation | full text |
| **2408.02945** | Multi-channel neural transducer | **the only axis ablation on a physical-multi-channel signal**: channel-wise VQ loses 13 pts | full text (via sweep) |
| **2305.02765 / 2402.16412 / 2406.07550** | HiFi-Codec GRVQ, TOTEM, TiTok | feature-group split halves quantizer count; TOTEM settles the axis by argument; 1D non-grid tokens 3× better rFID | full text (via sweep) |
| **2310.06625 / 2211.14730** | iTransformer / PatchTST | variate-vs-time tokens, and the **disanalogy** (phase offset + heterogeneous units) | full text (via sweep) |
| **2608.12695** | SSL ECG front-end study | discrete-vs-continuous penalty AUROC 0.98 vs 0.94 (frozen offline k-means caveat) | full text (via sweep) |
| 2507.04559 / 2603.01476 / 2512.01537 / 2303.04743 | MambaVideo channel-split, EG-GRVQ, Q2D2, TimeVQVAE | further channel-axis and time-frequency-axis precedents | abstracts (UNVERIFIED in detail) |
| internal | `FIDUCIAL_FIDELITY.md`, `R1_RESULT.md`, `GOAL.md`, `time_slice_quantization_gate.json`, `axis_probe_X1_SPLIT*.json`, `codebook_depth_probe.json`, `train_tokenizer_aux.py:257`, `tokenizer_runner.py:491` | all project numbers and seams quoted | read from disk |
