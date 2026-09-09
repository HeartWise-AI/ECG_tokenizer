# Internal evidence audit — time-major tokenizer (A) vs multi-scale spectral loss (B)

Repo `/volume/ECG_tokenizer`, branch `bridge/time-axis-and-fusion`, audited 2026-09-09 (read-only; no
files modified, no GPU jobs launched by this audit). wandb MCP server failed to connect
(CONNECT_TIMEOUT), so every wandb number below comes from the local `wandb/run-*/files/`
(`config.yaml`, `wandb-summary.json`, `output.log`, `wandb-metadata.json`).

## 0. Two things the caller must know first

1. **Arm (B) is already being implemented and smoke-tested in this session.** While the audit ran,
   `scripts/train_tokenizer_aux.py` changed on disk (git: ` M`, +26/−6) and a new untracked
   `scripts/spectral_loss.py` (Sep 9 11:39) appeared. A single-GPU smoke test is live
   (pid 266236, `timeout 900`, `--spec_weight 0.1 --max_steps 300 --epochs 1 --endp_weight 1.0
   --sem_codebooks 2 --enc_width 64`, out `scratchpad/smoke_spec`). Section (b) below therefore
   describes and reviews the code *as it now exists* rather than proposing insertion points from
   scratch.
2. **The three "exact x1_split recipe" elimination runs were NOT the exact recipe.** The saved
   `args` in every elimination checkpoint record `endp_weight: 0.0`; the production
   `checkpoints/x1_split/tokenizer_aux_final.pt` records `endp_weight: 1.0` (and its launch argv,
   `wandb/run-20260802_165930-rp8n2zqy/files/wandb-metadata.json`, contains `--endp_weight 1.0`).
   `FIDUCIAL_FIDELITY.md:96-97` ("Both 3 epochs, exact x1_split recipe otherwise") is therefore
   inaccurate for `swdi3mrg`, `7ztxt6ev` and `hbjg5oen`. This does not overturn the elimination
   (the endpoint heads read only codebooks 0–1 and the w128 arm's fidelity landed on the baseline),
   but the spectral arm must pick its comparator deliberately (see (d)).

---

## (a) Internal evidence table — quantizer axis vs. objective

### (i) Does the quantizer axis affect reconstruction fidelity or downstream quality?

| # | Measurement | Where | Numbers | Bearing on axis |
|---|---|---|---|---|
| 1 | Quantization at full depth costs ≈ nothing on fidelity; the deficit is already present *before* the quantizer | `FIDUCIAL_FIDELITY.md:20-34`; `analysis/tokenizer_axis_probe/fiducial_fidelity.json` | dec(h) no-quant rel RMSE **0.718**, R-amp err **0.492**, 15–40 Hz 0.771, 40–125 Hz 1.984; dec(z8) **0.682** / **0.573** / 0.800 / 1.552 | **Strong negative for (A) on fidelity.** Whatever the RVQ quantizes — channel profiles or time slices — it sits downstream of a stage that has already lost ~49 % of R-amplitude. An axis change cannot recover what is absent from `h` (the only indirect channel is commit-loss gradients into the encoder). |
| 2 | Depth helps fidelity monotonically | same, rows z1→z8 | rel RMSE 0.939→0.876→0.759→0.682; R-amp 0.973→0.909→0.742→0.573 | Neutral for axis; says bitrate matters. A time-major layout at 82 tokens × 8 × 9 bits = **5,904 bits/ECG vs 9,216** today (`TOKENIZER_TIME_AXIS.md:102-108`) — a 36 % bitrate cut, in the direction this row says hurts. |
| 3 | R1 2×2 (bridge, Stage-1 ETG next-acc, 10 matched epochs) — axis effect replicates, content does not | `R1_RESULT.md:16-36` | axis@discrete **+0.0133** (95 % CI +0.0060, +0.0206; p 0.0025); axis@continuous **+0.0084** (+0.0038, +0.0130; p 0.0024); content@time **+0.0015** (−0.0048, +0.0077; p 0.61) | The only internal measurement in which the *token axis* moved a downstream metric — and it was done **in the bridge**, on the existing channel-major codes, by transposing (arm A = learned per-code embeddings transposed to time). The bridge already harvests the axis gain with no tokenizer change. |
| 4 | Pre-registered reading of R1 for the rebuild decision | `TOKENIZER_TIME_AXIS.md:136-143` | "If the axis carries the gain → we already capture most of the benefit in the bridge for free, and a tokenizer retrain buys much less." | R1 found exactly that (axis carries it, content null). **`R1_RESULT.md:75-79` then concludes the opposite ("A time-major tokenizer is now justified — on the axis result").** These two documents contradict each other; the pre-registered §5 logic says the rebuild buys little. |
| 5 | Stage-1 ETG next-acc is no longer a reliable judge predictor | `DEPTH2_RESULT.md:3-28` | depth-2 won Stage-1 10/10 epochs (+0.0073, p 0.0043) and lost the judge (example-wt −0.0087, 95 % CI −0.0172, −0.0001; json_interp 0.533 vs 0.560) | The R1 axis effect (row 3) is a Stage-1-only number and now carries this caveat explicitly (`DEPTH2_RESULT.md:25-28`). |
| 6 | Depth sweep at inference (R0c) — codebook 0 does 89 % of signal-attributable work | `DIAGNOSTICS_R0a_R0c.md:23-33, 110-125` | depth1−ablate +0.222; depth8−depth1 **+0.028** (CI +0.019, +0.038); json_interp depth8−depth1 **−0.033** (CI −0.063, −0.005) | Originally offered as axis evidence, then **retracted** (`TOKENIZER_TIME_AXIS.md:51-76`): codebook-0 dominance is a universal RVQ property in time-major systems too. Not evidence for (A). |
| 7 | Axis probe on continuous z (Step 3.1) | `REPRODUCE.md:187-197`; `axis_probe_X1_SPLIT.json` | time-token MIL **0.86** (localised 0.82) vs channel-token **0.58–0.60** (localised 0.54); plain mean-over-time ties MIL | Shows the *view* matters for a linear probe; explicitly caveated that the defect is "channel-token attention can't form cross-channel contrasts, not temporal selection per se". The bridge fix (row 3) already consumes the winning view. |
| 8 | Discrete-bottleneck depth sweep of the MIL probe | `codebook_depth_probe.json`; `run_axis_depth_sweep.sh` | cumulative depth 1→8: macro 0.8541→0.8653, localised 0.8138→0.8267 | Reconstructing from **channel-major** codes retains ~98 % (d1) → ~100 % (d8) of the time-token probe information. The existing discrete interface does *not* destroy temporal localisation — the channel-major layout is acquitted on this argument (`run_axis_depth_sweep.sh:3-6` states the pre-registered inference). |

### (ii) Is the objective the cause of the fine-grain deficit?

| # | Measurement | Where | Numbers | Bearing on objective |
|---|---|---|---|---|
| 9 | Resolution ×2, pool-only (`swdi3mrg`) | `FIDUCIAL_FIDELITY.md:75-81`; `fiducial_fidelity_res164.json` | dec(z8) rel RMSE 0.738, R-amp **0.683**, 15–40 Hz 0.835, 40–125 Hz **1.063**, ST err **0.030** | Null/worse on headline; grid density alone fixes ST (−35 %) and the >40 Hz hallucination. |
| 10 | Resolution ×2, native stride (`7ztxt6ev`) | same; `fiducial_fidelity_res164n.json` | 0.801 / **0.747** / 0.867 / 1.035; dec(h) 0.870 | Worse on every headline metric, including unquantized. |
| 11 | Encoder capacity ×4 (`hbjg5oen`, 23.8 M) | `FIDUCIAL_FIDELITY.md:104-111`; `fiducial_fidelity_w128.json` | dec(z8) 0.660 / **0.565** / 0.792 / 1.557; dec(h) R-amp 0.443 | Null (~3 % RMSE, R-amp −0.008). |
| 12 | Decoder capacity ×25 on frozen codes (`big_decoder_x1split.pt`, 1,030,476 params vs 41,836; 420 steps) | `fiducial_fidelity_bigdec.json`; `logs/big_decoder.log` | bigdec_z8 R-amp **0.551**, 15–40 Hz 0.802, 40–125 Hz 1.003; bigdec_h R-amp 0.459 | Null. Even with a 25× decoder and *no* quantizer, an L1-trained system leaves ~46 % R-amplitude error. |
| 13 | Representation check | `FIDUCIAL_FIDELITY.md:113-118`; `fiducial_fidelity_manifest.json` | mV manifest rows: rel RMSE 0.673, R-amp **0.565**, 15–40 Hz **0.813** (psa: 0.682 / 0.573 / 0.800) | The deficit is not a PSA-vs-mV artefact. **Caveat:** the doc calls the manifest tail rows "held-out", but `train_tokenizer_aux.py:212` uses `DistributedSampler(shuffle=True)` over the whole manifest for 3 epochs, so those rows were trained on; the psa rows (`pav.QA_TEST`) are the true held-out eval. The two agree, so no overfit signal, but the wording is wrong. |
| 14 | Aux losses previously *improved* reconstruction | `REPRODUCE.md:38-40` | recon-only → +aux: MAE 0.19 → 0.046 | Direct internal precedent that changing the objective composition moves reconstruction by a large factor. |
| 15 | What the objective actually is | `scripts/train_tokenizer_aux.py:257,266` | `rec = (recon - sig).abs().mean()`; `loss = rec + spec_weight·spec + 1.0·cmt + 0.3·(diag + phys + endp)` | It is **L1/MAE, not MSE** — `FIDUCIAL_FIDELITY.md:120-122` says "plain MSE". L1 is *more* median-seeking than MSE (robust to the rare large-amplitude R-peak samples), which strengthens, not weakens, the transient-averaging mechanism. Fix the doc wording. |

**Verdict on (ii):** the objective is the cause **by elimination only**. There is no positive internal
measurement yet (no arm trained with a different objective). The strongest positive hints are rows
12 (capacity everywhere, still 46 % R-amp error under L1) and 14 (objective change moved recon
before). The running smoke test is the first positive test.

### (iii) Was the offline discrete time-slice test (TOKENIZER_TIME_AXIS.md §5) run?

**Yes — Sep 5–6, CPU, and it PASSED its pre-registered gate.**
`scripts/probe_time_slice_quantization.py` (committed in `02cef7b`), output
`analysis/tokenizer_axis_probe/time_slice_quantization_gate.json`, logs `logs/time_slice_gate.log`
and `logs/time_slice_gate_residual.log` (the residual arm crashed once with glibc heap corruption and
was re-run with `OMP_NUM_THREADS=1`). n = 10,000, codebooks fit on TRAIN patients only, same
GroupShuffleSplit seed as the axis probe. Pre-registered rule (`GOAL.md:106-108`): discrete time
slices holding MIL macro ≥ ~0.83 vs continuous 0.86 ⇒ arm enters the bake-off.

| arm (transposed z, 128-d slices) | mil_time_lse macro | mil_time_max | marg_chan (mean over time) | recon MSE | retention vs continuous |
|---|---|---|---|---|---|
| continuous | **0.8636** | 0.8605 | 0.865 | — | 100 % |
| k-means k=512 | 0.819 | 0.802 | 0.824 | 0.0169 | 94.8 % |
| k-means k=1024 | 0.822 | 0.812 | 0.828 | 0.0155 | 95.2 % |
| k-means k=4096 | 0.8345 | 0.819 | 0.835 | 0.0128 | 96.6 % |
| **2-level residual k=512** | **0.8463** | 0.8345 | 0.848 | 0.01115 | **98.0 %** |

Localised subset for residual2_k512: 0.7924 (continuous localised ≈ 0.82). Clinical endpoints under
residual2_k512: LVEF≤40 AUROC 0.80, SHD 0.71, AFib-5y 0.75, ACS 0.82 (`time_slice_quantization_gate.json`).
`GOAL.md:10-12` records: "PASSED — residual 2×512 retains 98.0 % … the time-major bake-off arm is
alive with a residual-structure design constraint." Single-level k-means at 512 (0.819) is *below*
the 0.83 bar; only residual structure clears it.

Two things the gate does **not** measure: (1) reconstruction fidelity of a time-major tokenizer
(the MSE column is latent-space MSE, not waveform), and (2) anything at Stage-3/judge. It shows a
time-major discrete interface would not *destroy* probe information; it does not show it would
*add* any, and rows 1–4 above say the bridge already extracts the axis benefit.

### Bottom line of (a)

- **Axis:** every internal measurement that bears on it says the axis is either already harvested in
  the bridge (R1: +0.008 to +0.013 Stage-1, unvalidated at Stage-3) or irrelevant to the fidelity
  deficit (quantizer acquitted three times; deficit exists pre-quantization). The one "go" signal
  (time-slice gate) is a non-collapse test, and the doc that pre-registered the decision logic
  (`TOKENIZER_TIME_AXIS.md §5`) reads R1's outcome as "buys much less".
- **Objective:** the only surviving lever after a five-arm elimination; no positive test yet; the
  first one (spectral L1) is mid-smoke-test right now.

---

## (b) Spectral-loss arm — current implementation (review of what is on disk)

### Trainer facts (`scripts/train_tokenizer_aux.py`, modified state)

| item | value | line |
|---|---|---|
| data | `output/mhi_mv_manifest.parquet`, `--path_col npy_path`, `--scale 0.00488` → **millivolts**, 669,697 ECGs; labels joined from `output/combined_train_qa_m5000k_h5000k_weighted.REGEN.parquet`; phys targets from `output/tokenizer_aux_targets_train.parquet` | 32-33, 74-87, `[data]` line in every log |
| signal tensor | `(B, 12, 2500)` float32 @ 250 Hz (fs is implicit: 2500 samples = 10 s; `probe_fiducial_fidelity.py:39` `FS = 250.0`) | 86 |
| encoder | `ScalableEncoder(width=64, out_len=82)` → `(B,128,82)`, 5,977,408 params | 91-123, 218-219 |
| quantizer | `ECG_Tokenizer_Quantizer(num_quantizers=8, codebook_size=512, latent_dim=out_len=82)` = `ResidualVQ(dim=82, implicit_neural_codebook=True, commitment_weight=0.25)` (`models/ecg_tokenizer_wrapper.py:778-830`) | 220-222 |
| decoder | `Conv_Decoder(in_len=82)`, 41,836 params (`models/ecg_tokenizer_wrapper.py:832-870`) | 223 |
| loss | `rec(L1) + spec_weight·spec + 1.0·commit + 0.3·(1.0·diag_BCE + 1.0·phys_Huber + endp_weight·endp_BCE)`; heads read `all_codes[:2].sum(0)` (split codebooks) | 251-267 |
| optimiser / schedule | AdamW lr 3e-4 wd 1e-4, OneCycleLR pct_start 0.1 over `len(dl)·epochs`, grad-clip 1.0, **no AMP**, no validation loop, no EMA | 230-232, 271-274 |
| batch / epochs / GPUs | batch 32 per rank; production and all elimination runs: **2 ranks** (31,392 steps = 669,697/(32·2)·3 — `wandb-metadata.json` reports `gpu_count: 3` = host GPUs, not ranks) ; 3 epochs | logs |
| checkpoints | every 2,000 steps + `tokenizer_aux_final.pt`, `args` saved (drives `probe_tokenizer.load_models` and `adapt_tokenizer_ckpt.py`) | 291-303 |
| wandb | project `ECG_Tokenizer_Reconstruction`, entity `mhi_ai`; new `--run_name` (was always `tokenizer_aux_w0.3`) | 189, 238-240 |

### Production x1_split launch (verified argv, `wandb/run-20260802_165930-rp8n2zqy`)

```
torchrun --nproc_per_node=2 scripts/train_tokenizer_aux.py \
  --manifest /volume/ECG_tokenizer/output/mhi_mv_manifest.parquet --path_col npy_path --scale 0.00488 \
  --labels_from /volume/ECG_tokenizer/output/combined_train_qa_m5000k_h5000k_weighted.REGEN.parquet \
  --aux_weight 0.3 --endp_weight 1.0 --enc_width 64 --epochs 3 --num_workers 6 --wandb \
  --sem_codebooks 2 --batch_size 32 --out /volume/ECG_tokenizer/checkpoints/x1_split
```
(defaults: lr 3e-4, num_quantizers 8, codebook_size 512; `REPRODUCE.md:74-91` matches.)

### Timing and final rec_loss (local wandb files; `train/rec_loss` is the single-batch value at step 31,300, no val set)

| run | arm | GPUs (ranks) | steps | wall | min/epoch | final rec_loss | out |
|---|---|---|---|---|---|---|---|
| `rp8n2zqy` (Aug 2) | **x1_split production** | 2×H200 | 31,392 | **207.9 min** | **69.3** | 0.0535 | `checkpoints/x1_split` |
| `hbjg5oen` (Sep 9) | enc width 128 | 2 | 31,392 | 209.6 min | 69.9 | 0.0497 | `checkpoints/x1_w128` |
| `swdi3mrg` (Sep 8) | out_len 164 pool-only | 2 | 31,392 | 491.1 min | 163.7 | 0.0533 | `checkpoints/NULL_poolonly_x1_res164` |
| `7ztxt6ev` (Sep 8-9) | out_len 164 native | 2 | 31,392 | 489.0 min | 163.0 | 0.0584 | `checkpoints/x1_res164n` |

Both 164 arms ran ~2.35× slower than the 82 arms (ran sequentially, so not contention with each
other; likely the dim-164 implicit-neural-codebook MLPs and 164-wide k-NN). Expect a spectral arm at
out_len 82 to cost ~70 min/epoch on 2 GPUs plus the STFT overhead (5 scales × 384 signals — small).

### What the diff added (all in place; nothing else to insert)

- `scripts/spectral_loss.py` (new, 64 lines): `multiscale_spectral_loss(recon, target, scales=(16,32,64,128,256), log_weight=1.0, lin_weight=1.0, eps=1e-3)`; per scale `lin = |‖S(x)|−|S(x̂)‖|₁ / (mean|S(x)|+eps)` and `log = ‖log(|S(x)|+eps) − log(|S(x̂)|+eps)‖₁`, Hann window, hop n_fft/4, `center=True`, computed in fp32 via `torch.stft(return_complex=True)`; averaged over scales. Plus `band_energy_ratio()` diagnostic (recon/target energy per 0.5–4 / 4–15 / 15–40 / 40–125 Hz band).
- Trainer: import (`:27-28`), args `--spec_weight 0.0`, `--spec_scales "16,32,64,128,256"`, `--spec_log_weight 1.0`, `--spec_lin_weight 1.0`, `--spec_eps 1e-3`, `--run_name` (`:182-189`); loss term (`:258-260, 266`); console + wandb keys `train/spec_loss`, `train/band_ratio_{0.5_4,4_15,15_40,40_125}` (`:278-289`). `--spec_weight 0` reproduces the legacy recipe bit-for-bit (graph-connected zero, DDP-safe).
- Environment: torch **2.6.0+cu124**, `torch.stft` available; **torchaudio is NOT installed** in `.venv` (not needed — the module uses `torch.stft` only).

### Review notes on the implementation (for the caller; nothing changed by me)

1. Window choice is right for 250 Hz: n_fft 16/32 = 64/128 ms (QRS-scale, 15.6/7.8 Hz bins), 64 = 256 ms, 128 = 512 ms, 256 = 1.02 s (~1 Hz bins for P/T/ST). Matches SoundStream's 2⁶…2¹¹ span scaled to fs.
2. `eps=1e-3` in mV-STFT units: the docstring says eps=1e-5 made the log term ~10× the linear term "measured" — that measurement is not in any doc or JSON; treat as unrecorded. Log the two parts separately (`return_parts=True` exists but the trainer logs only the sum) before choosing `spec_weight`.
3. Weighting: rec (L1, mV) ≈ 0.05–0.09 at convergence; the linear term is energy-normalised (~0.7 from the band table) and the log term is O(0.5–1). With `spec_weight 0.1` the spectral term contributes ≈ 0.1–0.2, i.e. 1–3× rec. That is a reasonable first arm; if the band ratios overshoot (>1.0 in 40–125 Hz) drop `spec_log_weight` before dropping `spec_weight` — the log term is what pushes noise-floor bins.
4. No explicit high-band weighting is implemented (Addendum-2 "± high-band weighting"). If arm 1 fixes 4–15 Hz but not 15–40 Hz, the next arm is a per-bin weight `w(f)=1+β·1[f≥15 Hz]` inside `_stft_mag` consumers — ~6 lines.
5. The docstring claim "~19 % of original energy in 15–40 Hz, ~48 % in 4–15 Hz (n=256, mV)" is new and undocumented anywhere else; the committed table reports *relative RMSE* (0.800 / 0.663), not energy ratios. The new `band_ratio` logging keys will make this reproducible — cite those, not the docstring, in the write-up.
6. `phys_stats.json` and `args` are saved unchanged, so `probe_tokenizer.load_models`, `adapt_tokenizer_ckpt.py`, the bridge configs and every eval loader are drop-in: zero downstream code change (geometry (128,82) untouched).

**Lines of code:** ~90 (64 new + 26 changed). **Risk:** low — off by default, geometry-preserving, DDP-safe.

---

## (c) Time-major tokenizer arm — concrete plan and cost

Semantics: feed `h.permute(0,2,1)` = `(B,82,128)` to `ResidualVQ(dim=128)`; ids become `(B,82,8)`
(verified offline, `TOKENIZER_TIME_AXIS.md:94-100`). Bitrate 9,216 → 5,904 bits/ECG unless
codebooks/levels are added.

### Required changes (exact sites)

| file : lines | change | LOC |
|---|---|---|
| `scripts/train_tokenizer_aux.py:220-223` | build `ECG_Tokenizer_Quantizer(latent_dim=128)` and keep `Conv_Decoder(in_len=82)` when `--token_axis time` | 4 |
| `:251-256` | `feats.permute(0,2,1)` before the quantizer; `q.permute(0,2,1)` before the decoder; `all_codes[:2].sum(0)` is then `(B,82,128)` | 6 |
| `:126-139` `AuxHeads.forward` | `z = q.mean(dim=-1)` pools the wrong axis under time-major; must become `q.mean(dim=1)` (time) to keep a 128-d head input — or the heads see an 82-d vector and silently mismatch `nn.Linear(128,128)` | 4 |
| new `--token_axis {channel,time}` saved into `args` | 3 |
| `models/ecg_tokenizer_wrapper.py:778-830` `ECG_Tokenizer_Quantizer` | accept `token_axis`; transpose in/out in `forward` (or in the wrapper at `:1798-1803` and `:1957-1958` — both call sites) | 10 |
| `models/ecg_tokenizer_wrapper.py:1036` | `quantized_feature_shape = (128, 82)` is **hard-coded** and is what `models/decoder/medgemma_decoder.py:421,458` uses for the bridge's `num_steps` → must become `(82,128)` for time-major | 3 |
| `models/decoder/medgemma_decoder.py:412-470` | `codebook_dim` is **not passed** to the bridge at either construction site (grep: no `codebook_dim` in that file) → bridge silently keeps default 82 (`bridge.py:548`). Must plumb `codebook_dim=128`. **So "the bridge already supports it by config alone" (`TOKENIZER_TIME_AXIS.md:110-112`) holds only at the `ECGQFormerBridge` class API (`bridge.py:537-548`), not at the production config path.** | 8 |
| config dataclass for the wrapper (`tokenizer_token_axis`, `bridge_codebook_dim`) + threading through all eval loaders (hazard R6: `bridge_mix_strategy` needed three separate loader patches) | 15-25 |
| `models/bridge/bridge.py:560-628` | naming hazard is real: with time-major ids the correct bridge setting is `token_axis: channel` (no transpose) + `kv_source: discrete` + `codebook_dim 128` + `num_steps 82`; `token_axis: time` would transpose back to 128 feature "positions". Rename or add a hard guard (`TOKENIZER_TIME_AXIS.md:114-118`, `R1_RESULT.md:80-81`) | 10 |
| `scripts/adapt_tokenizer_ckpt.py:37-48` | carry `token_axis`/`latent_dim` into the prod-format checkpoint | 5 |
| `scripts/probe_tokenizer.py:48-79` | `load_models` rebuilds the quantizer only when `out_len != 82`; pooling modes `tok_mean`/`feat_mean` assume `(B,128,82)` | 10 |
| `scripts/probe_axis_views.py:196` | `assert Z.shape[1:] == (128, 82)` | 5 |
| `scripts/probe_fiducial_fidelity.py:158-168` | transpose around `q(h)` / `get_output_from_indices` | 4 |
| tests: `tests/models/test_qformer_token_axis.py`, `test_qformer_kv_source.py` | add time-major geometry cases | 20 |

**Total: ~110–130 LOC across 8+ files, touching the production wrapper and every eval loader.**

### Cost chain (nothing reusable — `TOKENIZER_TIME_AXIS.md:120-132`)

1. Tokenizer retrain: ~3.5 h on 2 GPUs at out_len 82 (RVQ dim 128 with INC MLPs may be slower — the dim-164 arms were 2.35×).
2. Stage-1 bridge retrain (num_steps 82, codebook_dim 128): ~2.4 h/epoch × 10 (`direction1_encoders_projector.md:704`).
3. Stage-3 MedGemma retrain: ~39.5 h (`DEPTH2_RESULT.md:5`, `u9ihbna3`) + s3000 generation + 8-shard judge.
4. RVQ cannot warm-start (different vector space; INC levels are MLP-conditioned).

**Risk: medium-high** — new geometry through the production wrapper, a documented naming trap, an
un-plumbed `codebook_dim`, and the R6 loader-drop hazard; plus the design constraint from the gate
(needs ≥2-level residual structure to hold 98 %; single-level 512 falls to 94.8 %). And per row 1 of
(a), it cannot address the fidelity deficit that motivated the current decision.

**Spectral arm by comparison:** ~90 LOC in 2 script files, geometry unchanged, drop-in for every
downstream consumer, ~3.5 h tokenizer retrain, then the same Stage-1/Stage-3 gate if fidelity moves.

---

## (d) Launch command — 3-GPU tokenizer retrain, x1_split recipe + spectral loss

All three H200s are idle (4 MiB each) apart from the single-process smoke test. **Caveat first:**
x1_split and all four comparators trained on **2 ranks (effective batch 64)**; 3 ranks give effective
batch 96 and a different OneCycle horizon (20,928 steps). R1 voided a run for exactly this
(`R1_RESULT.md:101-105`, effective batch 120 vs 240 moved epoch-1 by 0.0067). Two options:

**Option 1 — exact recipe match (2 ranks, ~3.5 h), recommended for a paired fidelity comparison:**
```bash
cd /volume/ECG_tokenizer
MAN=/volume/ECG_tokenizer/output/mhi_mv_manifest.parquet
LBL=/volume/ECG_tokenizer/output/combined_train_qa_m5000k_h5000k_weighted.REGEN.parquet
CUDA_VISIBLE_DEVICES=0,1 PYTHONPATH=/volume/ECG_tokenizer nohup .venv/bin/torchrun --nproc_per_node=2 --master_port=29731 \
  scripts/train_tokenizer_aux.py \
  --manifest $MAN --path_col npy_path --scale 0.00488 --labels_from $LBL \
  --aux_weight 0.3 --endp_weight 1.0 --sem_codebooks 2 --enc_width 64 --out_len 82 \
  --num_quantizers 8 --codebook_size 512 --epochs 3 --batch_size 32 --lr 3e-4 --num_workers 6 \
  --spec_weight 0.1 --spec_scales 16,32,64,128,256 --spec_lin_weight 1.0 --spec_log_weight 1.0 --spec_eps 1e-3 \
  --wandb --run_name tokenizer_aux_x1_spec01 \
  --out /volume/ECG_tokenizer/checkpoints/x1_spec01 > logs/tokenizer_spec01.log 2>&1 &
```

**Option 2 — 3 GPUs as asked (~2.4 h), effective batch 96; use `--batch_size 21` (eff. 63) if you want to stay near the recipe's 64:**
```bash
CUDA_VISIBLE_DEVICES=0,1,2 PYTHONPATH=/volume/ECG_tokenizer nohup .venv/bin/torchrun --nproc_per_node=3 --master_port=29731 \
  scripts/train_tokenizer_aux.py \
  --manifest $MAN --path_col npy_path --scale 0.00488 --labels_from $LBL \
  --aux_weight 0.3 --endp_weight 1.0 --sem_codebooks 2 --enc_width 64 --out_len 82 \
  --num_quantizers 8 --codebook_size 512 --epochs 3 --batch_size 32 --lr 3e-4 --num_workers 6 \
  --spec_weight 0.1 --spec_scales 16,32,64,128,256 --spec_lin_weight 1.0 --spec_log_weight 1.0 --spec_eps 1e-3 \
  --wandb --run_name tokenizer_aux_x1_spec01_3gpu \
  --out /volume/ECG_tokenizer/checkpoints/x1_spec01 > logs/tokenizer_spec01.log 2>&1 &
```

Notes: `--endp_weight 1.0` matches production x1_split (the three elimination arms ran 0.0 — see
§0.2); the archived arms' argv (`wandb-metadata.json`) is otherwise identical. Do not reuse a
`--out` directory that already holds `tokenizer_aux_final.pt` (the script overwrites). The
`.venv/bin/torchrun` shim exists (Mar 10 2026).

---

## (e) Fiducial-fidelity probe on a new checkpoint

Comparator table used psa (`QA_TEST` rows, truly held out); the representation check used the mV
manifest tail. Run both, ~1 min each on one GPU (`logs/fiducial_fidelity.log`: "done in 1.1 min"):

```bash
cd /volume/ECG_tokenizer
# same representation as every row in FIDUCIAL_FIDELITY.md (psa, QA_TEST first 1000)
PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_fiducial_fidelity.py \
  --ckpt checkpoints/x1_spec01/tokenizer_aux_final.pt --n 1000 --bs 32 --device 0 --representation psa \
  --out analysis/tokenizer_axis_probe/fiducial_fidelity_spec01.json > logs/fiducial_spec01.log 2>&1

# exact trainer representation (mV manifest tail; note: in-sample per DistributedSampler shuffle)
PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_fiducial_fidelity.py \
  --ckpt checkpoints/x1_spec01/tokenizer_aux_final.pt --n 1000 --bs 32 --device 0 --representation manifest \
  --out analysis/tokenizer_axis_probe/fiducial_fidelity_spec01_manifest.json >> logs/fiducial_spec01.log 2>&1
```
Do **not** use `--representation mv` (blanket 0.00488 on `waveform_path_original`; `fiducial_fidelity_mv.json` = R-amp 0.756, QRS RMSE 1.6 — documented as wrong, `FIDUCIAL_FIDELITY.md:117-118`).
The probe reads `out_len` from the checkpoint `args` and rebuilds `Conv_Decoder(in_len)` accordingly, so a spectral-arm checkpoint loads unchanged. Success criterion to beat (dec_z8, psa): rel RMSE 0.682, R-amp err 0.573, 15–40 Hz 0.800, 40–125 Hz 1.552 (< 1.0 = hallucination gone), ST 0.047; then gate through the `REPRODUCE.md:98-102` probe (`--tag X1_SPEC01_PT --pool tok_mean --group_col new_PatientID --n 10000`) to check the aux-loss endpoints did not regress (x1_split: LVEF≤40 0.85, AFib-5y 0.78, SHD 0.69, ACS 0.83), and only then Stage-1 + short Stage-3 + judged subset (the depth-2 lesson).

---

## Files and checkpoints referenced

- Production baseline: `/volume/ECG_tokenizer/checkpoints/x1_split/tokenizer_aux_final.pt` (step 31,392, Aug 2 20:27; `args.endp_weight 1.0`, `sem_codebooks 2`, `enc_width 64`, `out_len None` = 82; quantizer `layers.0._codebook.embed (1,512,82)`); adapted drop-in `checkpoints/x1_split_adapted/tokenizer_prod_format.pt` (used by every Stage-1/Stage-3 config).
- Elimination series: `checkpoints/x1_w128/` (`hbjg5oen`), `checkpoints/x1_res164n/` (`7ztxt6ev`), `checkpoints/NULL_poolonly_x1_res164/` (`swdi3mrg`; `checkpoints/x1_res164` no longer exists — archived under the NULL_ name), `checkpoints/big_decoder_x1split.pt`.
- Fidelity JSONs in `/volume/ECG_tokenizer/analysis/tokenizer_axis_probe/`: `fiducial_fidelity.json` (baseline, psa), `_manifest.json` (mV), `_mv.json` (invalid), `_res164.json`, `_res164n.json`, `_w128.json`, `_bigdec.json`; time-slice gate `time_slice_quantization_gate.json`; depth probe `codebook_depth_probe.json`.
- Docs: `/volume/ECG_tokenizer/docs/tokenizer_aux_loss/{FIDUCIAL_FIDELITY,TOKENIZER_TIME_AXIS,R1_RESULT,DEPTH2_RESULT,NEXT_STEPS,REPRODUCE}.md`, `/volume/ECG_tokenizer/GOAL.md`, `/volume/ECG_tokenizer/analysis/x1split_judge/DIAGNOSTICS_R0a_R0c.md`.
- Code: `/volume/ECG_tokenizer/scripts/{train_tokenizer_aux,spectral_loss,probe_fiducial_fidelity,probe_time_slice_quantization,probe_tokenizer,adapt_tokenizer_ckpt}.py`, `/volume/ECG_tokenizer/models/{ecg_tokenizer_wrapper,local_residual_vq,scalable_encoder}.py`, `/volume/ECG_tokenizer/models/bridge/bridge.py`, `/volume/ECG_tokenizer/models/decoder/medgemma_decoder.py`.
