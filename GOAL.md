# GOAL — Week-1 experiments on 3 GPUs (Sep 5 2026) — ✅ BOTH COMPLETE (Sep 7)

> **Outcomes:**
> - **Experiment 1 (depth-2 Stage-3 + judge): REJECTED** per the pre-registered rule —
>   json_interpretation 0.533 ≤ 0.560; overall down on both weightings (paired −0.0087,
>   95% CI −0.0172 to −0.0001). GT hash matched (2e1659ac549c). Do NOT deploy
>   `num_codebooks_kept: 2`. Also: Stage-1 ETG next-acc failed as a judge predictor for the
>   first time (won 10/10 Stage-1 epochs, lost the judge) — Stage-1-only comparisons now carry
>   that caveat. Full record: `docs/tokenizer_aux_loss/DEPTH2_RESULT.md`.
> - **Experiment 2 (time-slice quantization gate): PASSED** — residual 2×512 retains 98.0%
>   (0.8463 vs continuous 0.8636); the time-major bake-off arm is alive with a
>   residual-structure design constraint. `analysis/tokenizer_axis_probe/time_slice_quantization_gate.json`.
>
> The bake-off's split-RVQ arm lost its primary internal motivation (see Experiment 1 takeaway 1);
> time-major and FSQ arms unaffected. Open decision: bake-off next, or validate R1 at Stage-3
> first given the predictor break.

**The one-line goal:** close the depth-2 claim with a Stage-3 + judge run, and gate the
tokenizer bake-off's time-major arm with a zero-training probe. Everything else waits on these.

Evidence base: `docs/tokenizer_aux_loss/{R1_RESULT,DEPTH2_RESULT,TOKENIZER_TIME_AXIS,NEXT_STEPS}.md`
and `analysis/x1split_judge/DIAGNOSTICS_R0a_R0c.md`. Notion research hub:
https://app.notion.com/p/3c80855e87b6812ab504d5a33801f6b3

---

## Experiment 1 — Depth-2 Stage-3 + judge  (GPUs 0,1,2 · ~2 days + judge)

**Claim being closed:** training the bridge on 2 of 8 codebooks beat 8 at Stage-1
(+0.0073, 95% CI +0.0029–+0.0117, p = 0.0043, 10/10 epochs — `DEPTH2_RESULT.md`), and the
consumption mechanism predicts the gain lands in `json_interpretation` (champion 0.560 vs
production e4d 0.608). Stage-1 next-token accuracy cannot measure that; only the judge can.

### Start it

```bash
cd /volume/ECG_tokenizer
MASTER_PORT=29601 setsid nohup bash scripts/runner.sh \
  --base_config config/llm_finetuning/medgemma/depth2_stage3_retrain.yaml \
  --selected_gpus 0,1,2 --use_wandb true --run_mode train \
  > logs/stage3_depth2.log 2>&1 < /dev/null &
```

- ⚠️ Do **NOT** pass `--instruct_mode` — `runner.sh` rejects unknown flags and exits instantly
  (this killed the first launch attempt; the CLAUDE.md example with that flag is for the old
  llama runner).
- ⚠️ Do **NOT** chain `pkill` and the relaunch in one command — pkill's exit code aborts the
  chain before the launch runs. Kill, verify, then launch separately.
- Config = the champion Stage-3 recipe (`e4d_x1split_cb8_timeaxis_retrain.yaml`) with exactly
  two changes: `stage1_checkpoint_path` → the depth-2 bridge
  (`.../cb2_fulletg_timeaxis_depth2_1gpu/e2dotb7t_20260829-142642/checkpoints/stage1_last_epoch_010.pt`,
  verified present, 3.3 GB) and `num_codebooks_kept: 2`. Single-variable vs the champion.
- Sanity in the log within ~5 min: `num_codebooks_kept=2`, `bridge_token_axis='time'`,
  "quantizer attached", then `loss=` lines. Wandb project `ECG_tokenizer_MedGemma`.

### After Stage-3 finishes → judge

```bash
# generations on the s3000 subset (ABSOLUTE paths — the judge wrapper cd's away, hazard R8)
.venv/bin/python scripts/eval_judge_csv.py \
  --checkpoint <best_model.pt from the new run> \
  --subset_parquet /volume/ECG_tokenizer/analysis/x1split_judge/eval_subset_s3000.parquet \
  --output_csv /volume/ECG_tokenizer/analysis/x1split_judge/depth2_stage3_generations.csv \
  --device cuda:0 --batch_size 16 --max_new_tokens 96
# then the sharded judge
CSV=/volume/ECG_tokenizer/analysis/x1split_judge/depth2_stage3_generations.csv \
OUTPUT=/volume/ECG_tokenizer/analysis/x1split_judge/judge_depth2_stage3.json \
OUT_DIR=/volume/ECG_tokenizer/analysis/x1split_judge/depth2_stage3_shards \
SHARDS=8 MAX_PARALLEL=4 bash scripts/run_csv_llm_judge_sharded.sh
```

- **Hash-check `ground_truth`** against the champion's judged CSV before comparing (hazard R1b —
  a GT-version mismatch once produced a spurious +0.16).
- Compare vs champion `72g2pvq9`: 0.6598 example-weighted / 0.686 macro, **per category**.

### Decision rule (pre-registered — do not move it afterwards)

| outcome | verdict |
|---|---|
| `json_interpretation` > 0.560 AND overall not down on **both** weightings | **depth-2 confirmed** — new deployable config, no tokenizer retrain |
| `json_interpretation` ≤ 0.560 | consumption mechanism **rejected**, regardless of overall |
| overall up, `json_interpretation` flat | better config by accident — keep it, do **not** claim the mechanism |

Quote weightings as matched pairs (hazard R1c): macro floor 0.484 / headline 0.686 / span 0.202;
example-weighted 0.410 / 0.660 / 0.250.

---

## Experiment 2 — offline time-slice quantization probe  (CPU · hours)

**What it gates:** the time-major arm of the tokenizer bake-off. If discrete time-slices can't
carry the information, the arm is dead before we spend weeks training it.

**Method:** the z-cache from the axis probe already exists
(`analysis/tokenizer_axis_probe/z_cache_X1_SPLIT_n10000.npy`, (10000,128,82)). Transpose to
time-major slices (10000, 82, 128) → 820k vectors of dim 128. Quantize with MiniBatchKMeans at
k ∈ {512, 1024, 4096} (optionally 2-level residual k-means at 512) — **fit the codebook on TRAIN
patients only** (same GroupShuffleSplit seed 42 as `scripts/probe_axis_views.py`; fitting on test
leaks). Replace each slice with its centroid, then run the same MIL time-token probes
(`mil_time_lse/max`, plus `marg_chan`) on the quantized tensor. Reuse `_std_gpu`, `_fit`,
`PROBES`, the label battery and `QA_TEST` by importing from `scripts/probe_axis_views.py`.

Script to write: `scripts/probe_time_slice_quantization.py` (was in progress when the session
was interrupted; nothing committed yet). Run with `--device -1` (CPU) so it cannot OOM Stage-3.

**Decision rule:** discrete time-slices holding macro ≥ ~0.83 vs continuous 0.86 ⇒ time-major
arm enters the bake-off. Collapse below that ⇒ the arm is dead at the discrete interface; the
bake-off runs split-RVQ + FSQ only.

---

## What comes after (gated, do not start early)

1. **Combined tokenizer bake-off** (~25–40 GPU-days): split-RVQ (Mimi-style, semantic stream to
   the LLM) + FSQ arm (first VQ-vs-FSQ on any biosignal) + time-major **iff** Experiment 2
   passes; MUSE ~1.7M ECGs folded in as the data-scale rider. ONE bake-off, not three
   sequential retrains.
2. **SHD de-binarize** (Step E) — after architecture freeze only.
3. **27B re-test** — parked behind everything, and only with a paired ECG-zeroed ablation arm
   (measured last time: −0.034 at ~20 GPU-days; architecture gave +0.041 at ~12).

## Standing rules for whoever picks this up

- All deltas compete for the signal span (see matched pairs above), not the headline — 62–71%
  of the judged score is MedGemma's language prior with the ECG zeroed (R0a).
- Single-epoch comparisons lie: epoch-to-epoch SD ≈ 0.0065. Use across-epoch tests
  (q64 produced three "significant" per-epoch results that all reversed).
- `analysis/` is **gitignored** — result docs there exist only on disk and Notion.
- AUROC formatting: 2 dp, labelled "AUROC", with 95% CI.
