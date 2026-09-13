# Audit 2 — experiment record of the tokenizer-objective program (Sep 8–13 2026)

Read-only audit of `/volume/ECG_tokenizer` (branch `bridge/time-axis-and-fusion`, HEAD `2788334`), 2026-09-13.
Sources: the docs named in the brief, every `checkpoints/*/tokenizer_aux_final.pt` `args` dict (torch.load on
CPU), `wandb/run-*/files/wandb-metadata.json`, the wandb API history for the two Stage-1 runs, every JSON in
`analysis/tokenizer_axis_probe/` and `analysis/tokenizer_probe/`, `logs/tokenizer_*.log`, `logs/stage1_*.log`,
`logs/medgemma_spec01v2.log`, the Notion page `3ba0855e-87b6-81ca-ad72-dd0faf7398f0` (NEXT STEPS, last edited
Sep 12 17:24 UTC), and `git log`. No file was modified, no GPU job launched.

**Headline.** The 2×2 fidelity numbers, the λ sweep, the two seed replicates, the cross-dataset table and the
Stage-1 comparison all reproduce from artifacts to the printed precision. Three things do not survive the audit:

1. **Every "frozen-code endpoint probe" in this program (and in `REPRODUCE.md`) is evaluated on ECGs the
   tokenizer was trained on, with their endpoint labels.** `output/mhi_mv_manifest.parquet` has 664,697
   `split=='train'` + 5,000 `split=='test'` rows; `scripts/train_tokenizer_aux.py:44-51` reads the whole file
   with no split filter (log: `[data] 669,697 ECGs`), and the manifest carries the endpoint labels
   (`deepecho_Visually_Estimated_EF` non-null on 2,656 test rows, `echonext_shd_binary` 3,039, `afib_label_5y`
   3,121). Those 5,000 test-split ECGs are exactly the MHI half of `probe_tokenizer.py`'s 10,000-ECG sample, and
   **100 % of the endpoint-probe test rows are MHI** (LVEF n=840, SHD 943, AFib 981, ACS 317 — all `dataset=='mhi'`).
   Every tokenizer with `endp_weight 1.0` (x1_split, x2_depth16, x3, e2, and all seven 2×2/λ/seed arms) had its
   LVEF/AFib/SHD heads supervised on the labels of the ECGs its probe AUROC is quoted on. (Diag labels and phys
   targets are NOT affected: 0 of the 5,000 test names are in the train label parquet or in
   `tokenizer_aux_targets_train.parquet`.) The same 5,000 ECGs are the MHI half of the s3000 / full-test LLM
   evaluations.
2. **The "additive attribution" in §6 is the same arithmetic tautology that `R1_RESULT.md` retracted on Sep 5.**
   `(x1_l1_v2 − x1_split) + (x1_spec03_v2 − x1_l1_v2) ≡ x1_spec03_v2 − x1_split` for any three numbers. The real
   interaction estimate from the four cells is +0.044 windowed R-amp (sub-additive).
3. **Every claim in the record is n = 1 seed for the baseline and n ≤ 2 for the arms, with no random seed set
   anywhere** (`train_tokenizer_aux.py` has no `manual_seed`; the single-rank arms use `DataLoader(shuffle=True)`
   with no generator), so no run in this program can be reproduced bit-for-bit.

---

## (a) Arm inventory — from the saved `args` dicts, not the docs

All checkpoints hold keys `['encoder','quantizer','decoder','heads','step','args','phys_stats']`. Common args
unless noted: `aux_weight 0.3, diag_weight 1.0, phys_weight 1.0, num_quantizers 8, codebook_size 512, epochs 3,
lr 3e-4, manifest output/mhi_mv_manifest.parquet, path_col npy_path, scale 0.00488, labels_from …REGEN.parquet`.
Ranks = `torchrun --nproc_per_node` from the argv in `wandb-metadata.json` / the launch line in the log
(`wandb-metadata.json` `gpu_count: 3` is host GPUs, not ranks).

| arm (checkpoint dir) | wandb | trained | `enc_width` | `out_len` | `sem_cb` | `endp_w` | `dec_tail` | `spec_w` | batch × ranks (eff.) | steps | wall | fidelity JSONs (`analysis/tokenizer_axis_probe/`) | probe JSON (`analysis/tokenizer_probe/`) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `x1_split` (production) | `rp8n2zqy` | Aug 2 | 64 | (82) | 2 | **1.0** | (legacy) | (0) | 32 × 2 = 64 | 31,392 | 207.9 min | `fiducial_fidelity.json` (psa), `_manifest.json`, `_mv.json` (invalid), `_x1_split_newmetrics_{psa,manifest}.json` | `probe_X1_SPLIT_PT.json` (Aug 3) |
| `NULL_poolonly_x1_res164` | `swdi3mrg` | Sep 8 | 64 | **164** | 2 | **0.0** | (164-tail) | (0) | 32 × 2 = 64 | 31,392 | 491.1 min | `fiducial_fidelity_res164.json` (psa) | none |
| `x1_res164n` | `7ztxt6ev` | Sep 8–9 | 64 | **164** (native) | 2 | **0.0** | (164-tail) | (0) | 32 × 2 = 64 | 31,392 | 489.0 min | `fiducial_fidelity_res164n.json` (psa) | none |
| `x1_w128` | `hbjg5oen` | Sep 9 | **128** | 82 | 2 | **0.0** | (legacy) | (0) | 32 × 2 = 64 | 31,392 | 209.6 min | `fiducial_fidelity_w128.json` (psa) | none |
| `x1_spec03_v2` | `wsf9b4u2` | Sep 9 12:10 | 64 | 82 | 2 | 1.0 | **v2** | **0.3** | **64 × 1 = 64** | 31,392 | 414.4 min | `_x1_spec03_v2.json` (psa), `_x1_spec03_v2_manifest.json` | `probe_X1_SPEC03_V2_PT.json` |
| `x1_l1_v2` | `q4xxhnkr` | Sep 9 12:10 | 64 | 82 | 2 | 1.0 | **v2** | 0.0 | 64 × 1 = 64 | 31,392 | 408.9 min | `_x1_l1_v2.json` (psa), `_x1_l1_v2_manifest.json` | `probe_X1_L1_V2_PT.json` |
| `x1_spec03_legacy` | `so6dzlyn` | Sep 9 12:10 | 64 | 82 | 2 | 1.0 | legacy | 0.3 | 64 × 1 = 64 | 31,392 | 413.8 min | `_x1_spec03_legacy.json` (psa), `_x1_spec03_legacy_manifest.json` | `probe_X1_SPEC03_LEGACY_PT.json` |
| `x1_spec01_v2` | `dy2i3u3j` | Sep 9 19:21 | 64 | 82 | 2 | 1.0 | v2 | **0.1** | 64 × 1 = 64 | 31,392 | 415.0 min | `_x1_spec01_v2_{psa,manifest}.json` | `probe_X1_SPEC01_V2_PT.json` |
| `x1_spec01_v2_s2` | `1mod7j9d` | Sep 10 02:39 | 64 | 82 | 2 | 1.0 | v2 | 0.1 | 64 × 1 = 64 | 31,392 | 415.0 min | `_x1_spec01_v2_s2_{psa,manifest}.json` | `probe_X1_SPEC01_V2_S2_PT.json` |
| `x1_l1_v2_s2` | `1uw4qzsz` | Sep 10 09:45 | 64 | 82 | 2 | 1.0 | v2 | 0.0 | 64 × 1 = 64 | 31,392 | 410.3 min | `_x1_l1_v2_s2_{psa,manifest}.json` | `probe_X1_L1_V2_S2_PT.json` |
| `x2_depth16` (cited in §1 row 5) | — (Aug 2–3) | Aug 3 | 64 | (82) | **0** | 1.0 | (legacy) | (0) | 32 × 1 = **32** | **62,784** | — | none in repo (only scratchpad `depth16_probe.log`, n=400) | `probe_X2_DEPTH16_PT.json` |

Spectral-arm constants saved in all six Sep-9/10 arms: `spec_scales "32,64,128,256,512,1024", spec_lin_weight 1.0,
spec_log_weight 1.0, spec_phase_weight 0.2, spec_hf_weight 0.25, spec_eps 0.001` — matches `SPECTRAL_LOSS_ARM.md:37-46`.
(`dec_tail`/`spec_*`/`out_len` keys are absent from the older checkpoints; their defaults are legacy/0/82.)

Downstream runs in this program (from configs + logs): Stage-1 `mu61kahl` (spec03_v2, stopped at ≈1.2 epochs),
Stage-1 `k5osz5he` (spec01_v2, 10/10 epochs, GPUs 0,1, accum 1 — config identical to the champion's
`winner_cb8_fullETG_timeaxis.yaml` except the tokenizer path and wandb project), Stage-1 `akqmggzi` (x1_l1_v2,
1 GPU, accum 2, step schedules doubled, at epoch 6 as of Sep 13 13:43), Stage-3 `mrizl8a0`
(`spec01v2_cb8_timeaxis_retrain.yaml`, 2 GPUs, accum 24, 32 % of 227,324 micro-batches after 19 h 09 min).

### Args-vs-docs disagreements found

| # | doc says | saved args say | severity |
|---|---|---|---|
| A1 | `FIDUCIAL_FIDELITY.md:95-96` "Both 3 epochs, exact x1_split recipe otherwise" (res-164 arms); Addendum 2 table implies same for `hbjg5oen` | `endp_weight 0.0` in all three; production 1.0 | already recorded (Addendum 3 item 7, `SPECTRAL_LOSS_ARM.md:23`) |
| A2 | `REPRODUCE.md:93` x2_depth16 launched with `--endp_weight 1.0 --sem_codebooks 2 --num_quantizers 16` | `sem_codebooks: 0`, batch 32 on **1** GPU (eff. batch 32, 62,784 steps) | **wrong in REPRODUCE.md**; `SPECTRAL_LOSS_ARM.md:22` calls it "same L1 recipe" — it is a two-variable change (no split codebooks, half the effective batch) as the adversarial review already noted (`04_adversarial_review_fable.md:140`) |
| A3 | `REPRODUCE.md:76-95` `COMMON … --batch_size 32` with `torchrun --nproc_per_node=2` for every run | `tok_mv_ctrl`, `e1_enc13M`, `e3_auxw002` saved `batch_size: 64`; `e3_auxw002` also `endp_weight 0.0` (REPRODUCE lists no endp flag for it, so consistent), rank count unverified | minor, historical |
| A4 | `SPECTRAL_LOSS_ARM.md:61-63` "One rank at batch 64 instead of two ranks at batch 32: identical effective batch (64), identical 31,392 steps" | confirmed (argv `--batch_size 64`, no torchrun; 669,697//64·3 = 31,392) — but the two-rank baseline used `DistributedSampler` (deterministic default seed 0 shuffle) and the arms use `DataLoader(shuffle=True)` (unseeded), and there is **no `--seed` argument at all** | the "identical schedule" claim is right; "seed replicate" means "unseeded re-run" |
| A5 | `SPECTRAL_LOSS_ARM.md:229` "`x1_spec01_v2_s2` (identical recipe, different shuffle/init)" | identical argv; nothing in the code seeds init or shuffle, so both differ by uncontrolled RNG | true but unreproducible |
| A6 | Notion Sep 9 note: "Launched 12:35 UTC" | wandb `startedAt` 12:10:23–12:10:26 UTC; doc §3 says ≈12:10 | Notion stale |

---

## (b) Claim-to-evidence trace

Verdicts: **VERIFIED** = number reproduces from a repo artifact; **UNVERIFIED** = no repo artifact (scratchpad-only
or none); **CONTRADICTED** = artifact disagrees or the inference is invalid. Baseline "manifest" rows =
`mhi_mv_manifest.tail(1000)` = the 1,000 last `split=='test'` rows (`probe_fiducial_fidelity.py:150-152`); "psa"
rows = first 1,000 unique `QA_TEST` waveforms = **1,000 MIMIC ECGs**, none in the manifest.

### §6 — 2×2 read-out (`SPECTRAL_LOSS_ARM.md:123-182`)

| claim | artifact | verdict / note |
|---|---|---|
| Table rows x1_split / x1_l1_v2 / x1_spec03_v2 / x1_spec03_legacy / spec03_v2 dec_h (lines 130-136) | `fiducial_fidelity_x1_split_newmetrics_manifest.json`, `_x1_l1_v2_manifest.json`, `_x1_spec03_v2_manifest.json`, `_x1_spec03_legacy_manifest.json` `arms.dec_z8` / `dec_h` | **VERIFIED** to every printed digit (e.g. spec03_v2 dec_z8 rel_rmse 0.612, r_amp_win 0.285, bias −0.143, e15-40 0.770, e40-125 0.281, ST 0.069; dec_h bias −0.039, e15-40 0.936) |
| "psa rows … agree within ±0.02" (line 126-127) | `_x1_spec03_legacy.json` (psa) vs `_manifest.json` | **CONTRADICTED**: legacy-tail 40–125 Hz energy ratio **2.708 (psa) vs 1.060 (manifest)**, 40–125 rel err 1.912 vs 1.429; 15–40 energy ratio differs by 0.034 (l1_v2 0.482 vs 0.448), 0.024 (spec01_v2), 0.021 (x1_split); spec01_v2 ST 0.054 vs 0.064. The two comparators also differ in **source** (MIMIC vs MHI) and **exposure** (unseen vs trained-on), not only representation |
| Attribution: tail −0.08 / +0.25; loss on v2 −0.12 / +0.32; loss through legacy −0.165 / +0.33 (lines 138-143) | same JSONs: 0.486→0.406→0.285; 0.199→0.448→0.770; legacy 0.321 / 0.533 | **VERIFIED** arithmetic |
| "Effects are additive (−0.08 −0.12 = −0.20 = measured −0.20)" (line 144) | — | **CONTRADICTED (logic)**: identity, not a finding — exactly the error `R1_RESULT.md:165-179` retracted. Real interaction from the 2×2: tail effect at L1 = −0.080, tail effect at spec = 0.321→0.285 = −0.036 ⇒ **+0.044 sub-additive** (loss effect at legacy −0.165 vs at v2 −0.121 gives the same +0.044) |
| "the codes, not the objective, are the residual limit" (lines 145-147) | spec03_v2 dec_h vs dec_z8 | **VERIFIED as stated for λ=0.3, n=1** — but for the arm carried forward (λ=0.1) dec_h bias is **−0.161** (not "full height") and the quantization cost is 0.08 bias / 0.22 energy (0.830→0.613), and its seed replicate moves dec_z8 energy by 0.11 (0.613 vs 0.722). The generalisation to "the codes are now the limit" rests on one seed of a cell that is not deployed |
| "Windowed R-amp 0.285 sits on the ≈0.30 readout ceiling … threshold 0.25 not reached" (148-151) | JSON 0.285; ceiling 0.30/0.31 and floor 0.17 from `04_adversarial_review_fable.md:50-59` | number VERIFIED; ceiling **UNVERIFIED** (scratchpad `cpu_probe2.py`, n=355 ECGs, no repo output) |
| Guardrails: low band 0.618/0.661→0.571/0.607; ST 0.057→0.069, tail alone 0.063 | JSONs | **VERIFIED** |
| Probe table (lines 160-167): macro 0.87/0.88/0.86/0.86; LVEF 0.85/0.85/0.85/0.86; AFib 0.78/0.77/0.76/0.76; SHD 0.69/0.71/0.69/0.71; ACS 0.83/0.84/0.82/0.80; T-inv/ST-dep/LAE rows | `probe_X1_SPLIT_PT.json` 0.8653 / 0.8474 (0.813–0.878) / 0.7766 / 0.6941 / 0.8289; `probe_X1_L1_V2_PT.json` 0.8787 / 0.846 / 0.7686 / 0.7099 / 0.8448; `probe_X1_SPEC03_V2_PT.json` 0.8589 / 0.8472 / 0.760 / 0.6945 / 0.8226; `probe_X1_SPEC03_LEGACY_PT.json` 0.8585 / 0.8634 / 0.7565 / 0.7138 / 0.8029; per-label 0.725/0.793/0.767, 0.746/0.789/0.780, 0.709/0.760/0.752, 0.698/0.758/0.734 | **VERIFIED as printed — but see (c)/(d): all endpoint test rows are trained-on MHI ECGs with labels seen by the endpoint heads; per-label rows have no CI; "77-label" is 62 labels** |
| "Every endpoint is within its CI of baseline" (169) | CIs in the JSONs | VERIFIED (widest gap: legacy ACS 0.8029 vs 0.8289, CI 0.741–0.852) |
| "n = 1,000 held-out (manifest rows)" (Notion Sep 9 note; doc line 125 "manifest rows (trainer representation)") | manifest split + trainer | **CONTRADICTED**: the rows are `split=='test'` but were trained on (reconstruction; endpoint labels too) |

### §7 λ sweep, §7.2 seed correction, §7.3 tail-only lead

| claim | artifact | verdict |
|---|---|---|
| λ=0.1 row: 0.598 / 0.295 / −0.241 / 0.613 / 0.566-0.588 / 0.064; macro 0.87; LVEF 0.87 (0.85–0.90); AFib 0.77; SHD 0.71; ACS 0.82; 0.72/0.77/0.77 (lines 186-192) | `_x1_spec01_v2_manifest.json` dec_z8; `probe_X1_SPEC01_V2_PT.json` 0.8667 / 0.8748 (0.8453–0.9034) / 0.7736 / 0.7064 / 0.8242; 0.722/0.771/0.770 | **VERIFIED** |
| "LVEF 0.87 was seed noise" (line 198-199, 239-241) | `probe_X1_SPEC01_V2_S2_PT.json` lvef 0.8455 (0.8128–0.8778) | **VERIFIED** — correction is right. (Note the two seeds' CIs barely overlap; "noise floor ±0.01–0.03" is an n=2 estimate.) |
| Seed-spread row (line 233-236): 0.609/0.300/−0.17/0.72/0.066; macro 0.867/0.869; endpoints 0.85/0.77/0.70/0.84 | `_x1_spec01_v2_s2_manifest.json` dec_z8 0.609/0.300/−0.165/0.722/0.066; probe 0.8688 / 0.8455 / 0.7664 / 0.6978 / 0.8392 | **VERIFIED** |
| §7.3 table: macro 0.879/0.880 vs 0.867/0.869 vs 0.859, baseline 0.865; reg-irregular 0.71 → 0.81/0.82; ST-dep lat; LAE (lines 251-256) | `probe_X1_L1_V2_S2_PT.json` 0.8796; "Regularly irregular" 0.713 / 0.808 / 0.816 / 0.787 / 0.788 / 0.720; ST-dep lateral 0.793 / 0.789 / 0.802 / 0.771 / 0.782 / 0.760; LAE 0.767 / 0.780 / 0.773 / 0.770 / 0.770 / 0.752 | **VERIFIED numbers**; the inference "ordering is real because macro seed noise is ±0.001" is **n = 2 seeds per arm, n = 1 for baseline and λ=0.3, no bootstrap CI on the macro**, and "Regularly irregular" has 307 positives in 10k (≈92 in the 30 % test fold) — its ±0.005 "seed noise" is far below its sampling error |
| "fidelity reproduces (windowed 0.401 vs 0.406, bias −0.35, energy 0.44 vs 0.45)" (248-249) | `_x1_l1_v2_s2_manifest.json` 0.401 / −0.349 / 0.442 | VERIFIED |

### §7.1 cross-dataset table (lines 210-225)

| claim | artifact | verdict |
|---|---|---|
| All 20 cells (4 arms × 5 sources) | `generalization_check_arms.json` — e.g. Emory spec03 0.3235 / −0.242 / 0.725 / 0.0595; MGH x1_split 0.616 / −0.604 / 0.189 / 0.0449 | **VERIFIED** (rounding; Emory x1_split 0.5748 printed as 0.58) |
| "The ordering baseline → tail-only → λ=0.1 → λ=0.3 holds on every source" | same | **CONTRADICTED in one cell**: PTB-XL windowed R-amp λ=0.1 **0.287 < λ=0.3 0.295**; rel RMSE is better for λ=0.1 on every source (0.598 vs 0.627 CLSA) |
| "ST cost uniform (+0.01 mV on every source)" | same (λ=0.3 vs baseline): +0.013 / +0.012 / +0.016 / +0.012 / +0.012 | VERIFIED |
| Provenance | script exists **only** in the session scratchpad (`gen_check_arms.py`, `gen_check.py`), n=300 per source, single draw (`random_state=0`), no CI; MHI rows = `manifest.tail(300)` = trained-on test-split rows; PTB-XL file provenance undocumented (doc admits, line 96-98) | **UNVERIFIED-reproducible** — not runnable from the repo |
| §4 x1_split generalisation table (lines 84-91) | `generalization_check_x1split.json` (median R 0.586/0.646/0.619/0.658/0.694/0.693; powers; STFT p5; R-amp) | **VERIFIED** (Emory row truncated in my dump but the file holds it) |

### §8 Stage-1 (lines 268-290)

| claim | artifact | verdict |
|---|---|---|
| Epoch 9/10 rows: next-acc 0.896/0.900, 0.901/0.898; R@5 0.775/0.756, 0.758/0.737; tail@5 0.098/0.100, 0.072/0.073; ETM 0.764/0.768, 0.805/0.809; loss 3.237/3.263, 3.216/3.232 | wandb API history `k5osz5he` / `6aeuhpxo` (`val_epoch/etg_next_acc` 0.8960/0.9000, 0.9011/0.8980; `siglip_recall_at_5` 0.7746/0.7557, 0.7580/0.7367; `siglip_tail_recall_at_5` 0.0983/0.0997, 0.0716/0.0732; `etm_acc` 0.7641/0.7679, 0.8046/0.8087; `loss` 3.2372/3.2630, 3.2158/3.2317) | **VERIFIED** (R@1 column not fetched; `siglip_random_r1` = 0.0078 is the random baseline, not R@1). Full series: spectral leads at 5 of 10 epochs, mean paired Δ = **+0.0001** — the doc's "tie" is exact; add the 10-epoch series to the record instead of the last two rows |
| Stage-1 recipe "identical to `6aeuhpxo`" | `diff winner_cb8_fullETG_timeaxis.yaml spec01v2_cb8_fullETG_timeaxis.yaml` → only header, `wandb_project`, `pretrained_encoder_checkpoint` | VERIFIED |
| Stage-3 "effective batch 768 matched; optimizer trajectory matched" | config diff (3 lines: tokenizer path, stage1 ckpt, accum 16→24); `utils/schedulers.py:118` `t_total = len(dl)*epochs // accum` → champion 151,550//16 = 9,471, spectral 227,324//24 = 9,471; `llm_finetuning_runner.py:1259` increments `global_step` only on `did_step`; warmup is `num_warmup_percent` | **VERIFIED** (one residual difference: 2 vs 3 ranks change per-rank DDP bucket order only) |
| "≈57 h, finish ≈ Sep 15 02:00" | log: 71,999/227,324 after 19:08:56 at 1.13 it/s → ≈56 h total | VERIFIED |

### §1 "verified on the production checkpoint" (lines 14-24)

| claim | artifact | verdict |
|---|---|---|
| Row 1: pair identity `max|r[4k+2]−r[4k+4]|=0`, 1,268 free values, floor 15–40 0.36 / R-amp 0.17 / 40–125 1.40 | scratchpad `cpu_probe.py`/`cpu_probe2.py` only; no output in `analysis/` | **UNVERIFIED** from repo artifacts (the review text is the only record) |
| Row 1: "decoder-only spectral refit … R-amp 0.58 vs 0.55 … 40–125 Hz energy ratio rose to 3.0" | `fiducial_fidelity_decobj_spec.json` dec_z8 r_amp 0.576; `_decobj_l1.json` 0.549 | R-amp **VERIFIED**; "3.0" **UNVERIFIED** — those JSONs predate the energy-ratio metric (40–125 *rel err* actually fell 1.271→1.190). Also both refits: `n_train 60000, epochs 2` — short |
| Row 2: 2.2 % power, 60 Hz worst bin, LP-40 improves 0.670→0.660 | `generalization_check_x1split.json` `pow_40_125` 0.0224 confirms 2.2 %; the rest scratchpad-only | partly VERIFIED |
| Row 3: bias −0.55, ridge readout 0.31, constant 0.40, floor 0.17 | scratchpad only (lead II, 355 ECGs) | **UNVERIFIED** |
| Row 5: depth-16 "worse on every column incl. dec(h) (R-amp 0.649 vs 0.583)"; "97.9 % bit-rate efficiency" | scratchpad `depth16_probe.log` (n=400 cached mV rows): x2 dec(h) 0.605 / dec(z16) 0.649 vs x1 0.490 / 0.583 — matches; `cb_entropy.py` has no saved output | R-amp **VERIFIED from a scratchpad log only**; codebook-usage figure **UNVERIFIED**; and "same L1 recipe" is **CONTRADICTED** by args (`sem_codebooks 0`, eff. batch 32, 62,784 steps) |
| Row 7: big-decoder void (MSE, 3,750 steps, worse broadband) | `fiducial_fidelity_bigdec.json` bigdec_z8 rel_rmse 0.698 vs 0.682 | VERIFIED |
| §3 calibration "L1 = 0.060; 19 % of 15–40 Hz energy, 48 % 4–15, 64 % 0.5–4 (n=256)" | scratchpad `spec_calib.py`; `generalization_check_x1split.json` `x1split_e15_40` 0.189 on n=300 corroborates the 19 % | partly VERIFIED |

### §9 bridge probe (added Sep 13, commit `2788334`)

| claim | artifact | verdict |
|---|---|---|
| Champion bridge macro 0.879; LVEF 0.79 (0.74–0.83); AFib 0.73; SHD 0.66; ACS 0.84. Spectral bridge 0.887; 0.82 (0.78–0.86); 0.73; 0.66; 0.84 | `probe_BRIDGE_CHAMPION_TIMEAXIS.json` 0.8792 / 0.7881 (0.7441–0.8268) / 0.7321 / 0.6645 / 0.8433; `probe_BRIDGE_SPEC01V2_TIMEAXIS.json` 0.8868 / 0.8186 (0.7824–0.8558) / 0.7292 / 0.6591 / 0.8364; log confirms `token_axis=time kv_source=continuous`, `missing 0` | **VERIFIED**, produced after the `a5e5b6c` fix (log 13:48, JSON 13:42–13:48) |
| "bridge actively destroys ~0.05 AUROC of endpoint information the codes already carry" | codes 0.8474 → bridge 0.7881 (LVEF) | **arithmetic VERIFIED but the premise is contaminated**: the "codes" number is measured on ECGs whose EF labels the endpoint head was trained on; the bridge (trained on the train parquet, 0 test names) never saw those labels. The 0.85→0.79 drop is at least partly memorisation being stripped, not information being destroyed. Needs the MIMIC-only re-probe in (d) |
| "spectral advantage survives the bridge and grows (+0.008 macro, LVEF +0.03)" | 0.8868 vs 0.8792; 0.8186 vs 0.7881 | numbers VERIFIED; n = 1 bridge per tokenizer, LVEF CIs overlap (0.78–0.86 vs 0.74–0.83) |

### Notion NEXT STEPS page (`3ba0855e…`, edited Sep 12 17:24)

Chronological notes mirror the doc; specific stale/incorrect items: "Launched 12:35 UTC" (12:10); "n=1,000
held-out (manifest rows)" (trained-on test split); "Attribution is additive" (tautology); the Sep 10 02:30 note
still says "LVEF≤40 0.87 (95 % CI 0.85–0.90) — best of any tokenizer so far" (corrected only in the later note);
R4 "Raw codes cap at LVEF 0.85 / AFib 0.78" (contaminated numbers); §9's bridge-probe finding is not yet on the page.
`REPRODUCE.md:6` links the Aux-Loss Program page (`3af0855e…`) — its tables carry the same contaminated
endpoint AUROCs (x1_split 0.85 (0.81–0.88) / 0.78 (0.75–0.81); x2 0.85 / 0.79 / 0.73).

---

## (c) Un-replicated / confounded numbers still in the record

| # | number | where | risk |
|---|---|---|---|
| C1 | **All endpoint probe AUROCs** (LVEF 0.85, AFib 0.78, SHD 0.69 for x1_split; every arm in §6/§7; `REPRODUCE.md:19-34,146-151`; Notion tables; R4) | `probe_tokenizer.py:128-145` | **Test rows are 100 % MHI = the 5,000 manifest `split=='test'` ECGs the tokenizer trained on with `endp_weight 1.0` on their EF/SHD/AFib labels** (`train_tokenizer_aux.py:32,44-51,64-68`; no split filter). The E1→E2/x1_split jump (AFib 0.67→0.78 "unsupervised", `REPRODUCE.md:38-55`) is the comparison most exposed: E1 had no endpoint heads. ACS is not an endpoint-head target (only recon exposure). Relative comparisons *among* the seven endp=1.0 arms are equally contaminated, so the §6/§7 "within CI of baseline" statements survive; absolute values and the E1-vs-E2 story do not |
| C2 | Same 5,000 MHI ECGs = MHI half of the s3000 judge subset and of the 49,776-row full test | `combined_test_qa_m25k_h25k.REGEN.parquet` (5,000 MHI + 5,000 MIMIC unique waveforms) | Every x1_split-based Stage-3 model (champion `72g2pvq9`, kept8, concat_linear, and the running spectral one) consumes codes shaped by the test ECGs' own LVEF/AFib/SHD labels; production e4d's `tfq5q94l` (recon-only) does not. The cross-model endpoint deltas (AFib +0.10 etc.) are exposed on the MHI rows. R9's "true overlap verified: 0 patients" was checked between the train and test *QA parquets*, not against the tokenizer manifest |
| C3 | Baseline x1_split every column | one run (`rp8n2zqy`), no seed | n = 1; all deltas vs it inherit its noise. Seed spread of the arms says fidelity ±0.005–0.01 windowed R-amp, but ±0.06 on 15–40 energy and ±0.04 on bias |
| C4 | λ=0.3 cells (`x1_spec03_v2`, `x1_spec03_legacy`), the "codes are the residual limit" dec_h/dec_z8 gap, the +0.044 interaction | §6 | n = 1 each; the whole 2×2 interaction rests on single seeds |
| C5 | 62-label macro ordering 0.880 > 0.868 > 0.859 and per-label T-inv / reg-irregular rows | §7.3 | n = 2 / 2 / 1 / 1 seeds; no CI on macro; per-label rows have 92–360 test positives and no CI; the "±0.001 noise" is two draws |
| C6 | "manifest" (MHI test-split, trained-on) vs "psa" (MIMIC, unseen) comparators | §6 line 126, `FIDUCIAL_FIDELITY.md:113-118` "held-out manifest rows" | Different source **and** exposure; the amplitude representations are actually close (MHI psa absmean 0.0956 vs manifest×0.00488 0.0935 on 8 files), so the residual psa–manifest gaps (up to 0.034 on 15–40 energy; 2.7 vs 1.06 on legacy 40–125) are source/exposure effects, not scale |
| C7 | Effective batch: baseline 32 × 2 DDP ranks (per-rank BN 32, `DistributedSampler` seed-0 shuffle) vs arms 64 × 1 (BN 64, unseeded `shuffle=True`) | §3 line 61-63 | Acknowledged; the direction of any BN effect is unknown; tail-only control (same 64×1 regime) is the cleaner comparator for the spectral arms than x1_split is |
| C8 | Depth-16 "bitrate eliminated" | §1 row 5 | `sem_codebooks 0`, eff. batch 32, single seed, n=400 scratchpad eval — not the "same L1 recipe" |
| C9 | Decoder-only refits `decobj_l1` / `decobj_spec` | §1 row 1 | 60k train ECGs, 2 epochs, mV manifest tail eval; the spec refit used the *old* spectral scales (16…256) and `spec_weight 0.1`, not the deployed loss |
| C10 | Cross-dataset table | §7.1 | single 300-ECG draw per source, no CI, script outside the repo; MHI row trained-on |
| C11 | All §1 "verified on the production checkpoint" mechanics (pair identity, floor 1.40, ridge 0.31, 97.9 % usage, LP-40 improvement) | §1, Addendum 3 | scratchpad scripts in a session-scoped directory; no outputs in `analysis/` |
| C12 | Stage-1 tie (§8) | wandb | matched and verified, but Stage-1 is explicitly not a gate (depth-2 precedent); the tail-only Stage-1 (`akqmggzi`) is 1-GPU/accum-2 — matched by construction (the R1 fix), unverified until it finishes |
| C13 | Stage-3 wall-clock vs champion | §8 | optimizer trajectory verified matched (9,471 steps both); the only unmatched item is 2 vs 3 DDP ranks |

---

## (d) Measurement gaps, ranked by threat to the conclusion

1. **Endpoint-probe contamination (C1/C2) — threatens every endpoint number in the program and the
   tokenizer-program's headline.** Cheapest fix, CPU-feasible from cached features: re-score every
   `probe_*.json` endpoint on the **MIMIC-only** rows (5,000 unseen ECGs; requires MIMIC EF/SHD/AFib labels in
   QA_TEST — the probe currently finds labels only on MHI rows, so check label coverage first) and, separately,
   retrain nothing but re-probe x1_split with the 5,000 test rows excluded from a fresh manifest is *not*
   possible without retraining — so the decisive test is a **retrain of x1_split on `split=='train'` only**
   (one 2-GPU run, 3.5 h) and re-probe. Until then, quote endpoint AUROCs with the caveat and drop the "matched
   Jabbour AFib 0.78 unsupervised" framing.
2. **Judged Stage-3 (the pre-registered gate) — not yet measured.** Running (`mrizl8a0`, ≈32 %). Nothing in
   §6–§9 can be accepted before it; the doc says so.
3. **Per-label ST/Q-wave AUROC on the full test set** — the decision rule's *primary* metric alongside
   `json_interpretation` (`NEXT_STEPS.md:42-44`, Notion "Decision rule") — has not been produced for any model
   in this program, and the frozen-code per-label rows carry no CI and n_pos as low as 34 (Q-wave posterior)
   and 50 (ST-depression septal, which swings 0.777–0.882 across arms). Score it from the champion's existing
   full-test generations before the spectral Stage-3 lands so the comparator is ready.
4. **Bridge probe on the tail-only tokenizer** — §7.3 declares "two live candidates"; only the spectral and
   champion bridges have been probed (§9). `akqmggzi` epoch checkpoints exist; probe epoch-5/6 now, epoch-10 later.
5. **Interaction / seed structure of the 2×2** — the λ=0.3 cells are n=1 and the "codes are the residual limit"
   claim is made on the undeployed λ=0.3 cell. Either replicate `x1_spec03_v2` or re-state the claim on
   λ=0.1 (dec_h bias −0.161 / −0.111 across seeds — not "full height").
6. **40–125 Hz band after down-weighting ×0.25** — reported (energy ratio 0.28 spec03_v2, 0.16 spec01_v2, 1.06
   legacy, 0.01 tail-only) but never characterised: is the 0.16–0.28 residual hum/noise reproduction (60 Hz bin)
   or QRS imaging? A per-bin recon/orig spectrum for the v2-tail arms (CPU, from the fidelity probe) would
   settle whether the ×0.25 weight is doing anything harmful; the legacy-tail cell shows the loss *can* dump energy
   there.
7. **Aux-head behaviour under the spectral loss** — `train/diag_loss`, `train/phys_loss`, `train/cmt_loss` are in
   every `wandb-summary.json` but are not compared anywhere; whether the aux heads converged to the same loss under
   λ=0.1/0.3 (bit reallocation) is one number per arm away.
8. **Fiducial probe representation matrix** — every arm has psa+manifest; the elimination arms
   (`res164`, `res164n`, `w128`) have psa only and old metrics (no windowed R-amp / bias / energy ratio), so they
   cannot be placed on the §6 table. One CPU minute each.
9. **Reproducibility** — no seed argument, no committed generalisation script, §1 mechanics in an ephemeral
   scratchpad. Commit `gen_check*.py`, `cpu_probe*.py`, `depth16_probe.py`, `spec_calib.py` and their outputs
   under `analysis/`, and add `--seed` to the trainer before the next arm.
10. **Patient-level leakage inside the probe** is handled (`GroupShuffleSplit` on `new_PatientID`, 0 overlap
    printed); leakage *across* tokenizer-train/test was never checked for the manifest — this audit is the first
    check and it fails (item 1).

---

## (e) Corrections to make now

**`docs/tokenizer_aux_loss/SPECTRAL_LOSS_ARM.md`**
- Line 144: delete "Effects are additive (−0.08 −0.12 = −0.20 = measured −0.20)"; replace with the 2×2
  interaction: tail effect −0.080 at L1 vs −0.036 at spec (interaction +0.044, sub-additive, n=1 per cell).
- Line 126-127: replace "psa rows … agree within ±0.02" with the measured gaps (15–40 energy up to 0.034;
  legacy 40–125 energy 2.71 psa vs 1.06 manifest) and state that psa = 1,000 unseen MIMIC ECGs, manifest = 1,000
  MHI test-split ECGs that were in the tokenizer's training set.
- Lines 145-147 / Notion Sep 9: qualify "codes are the residual limit" as λ=0.3, single seed; for λ=0.1 the
  unquantized path still under-renders (bias −0.161 / −0.111).
- Line 158 and 70: "77-label" → 62 labels (JSON `diagnostic` has 62 keys; `probe_tokenizer.py` skips labels
  with <20/<10 positives).
- Lines 160-167, 188-192, 233-236, 251-256, §9 table: add a footnote that all endpoint test rows are MHI
  `split=='test'` ECGs present in the tokenizer manifest with endpoint labels (`endp_weight 1.0`), and that
  ACS is the only endpoint not supervised.
- Line 222: "holds on every source" → except PTB-XL windowed R-amp (λ=0.1 0.287 < λ=0.3 0.295).
- Line 22 / §1 row 5: x2_depth16 is `sem_codebooks 0`, effective batch 32, 62,784 steps — not "same L1
  recipe"; the 0.649/0.583 figures are from a 400-ECG scratchpad eval, not a repo JSON.
- Line 18: "40–125 Hz energy ratio rose to 3.0" has no artifact; the decobj JSONs show 40–125 rel err 1.27→1.19.
- §8: replace the two-epoch excerpt with the 10-epoch series (spectral ahead 5/10, mean Δ +0.0001); note R@1
  column source.
- §9: state that the codes-side LVEF 0.85 is label-contaminated and the "bridge destroys 0.05" reading is
  therefore an upper bound pending the MIMIC-only re-probe.
- §3 line 61-63 / §7.2 line 229: state that the trainer has no seed; "different shuffle/init" = uncontrolled RNG.

**`docs/tokenizer_aux_loss/FIDUCIAL_FIDELITY.md`**
- Line 2-4 "n = 1,000 test ECGs": psa rows are MIMIC; line 113-116 "held-out manifest rows": test-split rows
  the tokenizer trained on. Line 53 "Signals are PSA/FFT-normalized units": for these files PSA amplitude ≈ mV
  (absmean 0.096 vs 0.094) — the representation caveat is smaller than stated, the exposure caveat is larger.

**`docs/tokenizer_aux_loss/REPRODUCE.md`**
- Line 93: x2_depth16 launched with `--sem_codebooks 0` on 1 GPU (args), not `--sem_codebooks 2`.
- Lines 8-11, 31, 100-102: the probe reads `waveform_path_psa` from QA_TEST (`probe_tokenizer.py:139`) — it does
  not use the mV manifest; the sample is 5,000 MHI + 5,000 MIMIC, not "n≈10k MHI ECGs".
- Lines 19-34, 38-55, 146-151: add the endpoint-contamination caveat; the "unsupervised" LVEF/AFib gains and
  "matched Jabbour" claim need the split-clean retrain before they are quoted again.
- Lines 76-95: `tok_mv_ctrl`, `e1_enc13M`, `e3_auxw002` saved `batch_size 64`; verify ranks before citing them
  as the 2×32 recipe.

**`docs/tokenizer_aux_loss/NEXT_STEPS.md`** — add hazard **R12: the tokenizer manifest contains the 5,000 MHI
test ECGs with endpoint labels; any tokenizer trained with `endp_weight > 0` on `mhi_mv_manifest.parquet` has
seen test labels. Filter `split=='train'` in `AuxDataset`, and re-check R9 against the manifest, not only the QA
parquets.** Also R4's "raw codes cap at LVEF 0.85 / AFib 0.78" is contaminated.

**Notion `3ba0855e…`** — fix the launch time (12:10 UTC), "held-out", "additive", R4 numbers; add the §9 bridge
finding with the contamination caveat; add R12. **Notion `3af0855e…` (Aux-Loss Program)** — same endpoint caveat
on every table.

**Code (not doc)** — `scripts/train_tokenizer_aux.py:44-51`: filter `split=='train'` when the column exists; add
`--seed`. `scripts/probe_tokenizer.py`: record `representation`, `dataset mix`, `group_col`, `split seed` and
per-label CIs in the JSON. Commit the scratchpad scripts and their outputs under `analysis/`.
