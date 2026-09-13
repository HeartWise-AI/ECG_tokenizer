# Audit 3 — Process guardrails: why the same hazards keep firing, and what would stop them

Repo: `/volume/ECG_tokenizer`, branch `bridge/time-axis-and-fusion` @ `a5e5b6c` (2026-09-13). Read-only audit.

## 0. The finding that reframes everything

**The enforcement code for most of these hazards already exists — on `origin/main`, in a commit this branch has never received.**

- `7abe4a1` (2026-08-25, `origin/main`, "fix: harden PR 135 bridge and evaluation workflows") added
  `utils/checkpoint_structure.py` (91 LOC, fail-closed bridge structural-tensor validator, called from
  `ECG_Tokenizer_Wrapper._load_state_dict` at main's `models/ecg_tokenizer_wrapper.py:1330`),
  `utils/patient_identity.py` (72 LOC, R9), `utils/endpoint_labels.py` + `require_binary_class_support` (R10),
  `utils/artifact_provenance.py` (345 LOC, R1b/R8), `scripts/eval_workflow_utils.py` (1,955 LOC: judge-shard
  sealing, merge dedupe, `_ordered_input_hash`), a rewritten `scripts/run_csv_llm_judge_sharded.sh` with
  `require_absolute` (lines 19-34) and `require_immutable_identity` for `JUDGE_MODEL_ID/DEPLOYMENT/DECODING`
  (lines 39-57), and **1,900+ lines of tests**: `tests/test_bridge_checkpoint_option_propagation.py` (391 LOC —
  AST-checks 17 full-checkpoint loaders + 3 direct Stage-1 loaders *including `scripts/probe_bridge.py`*),
  `tests/test_checkpoint_structure.py`, `tests/test_patient_identity.py`, `tests/test_score_deterministic.py`,
  `tests/workflows/test_eval_workflows.py` (52 tests).
- This branch forked at `018ed1e` — **the commit immediately before `7abe4a1`** (`git merge-base HEAD origin/main`)
  — and has 25 commits since, with no merge from main. `git merge-base --is-ancestor 7abe4a1 HEAD` → NO.
  `utils/checkpoint_structure.py` and `scripts/eval_workflow_utils.py` do not exist on disk.
- Consequence: every R6 recurrence after Aug 25 — `65dd94f` (Sep 5, "Five eval-loader fixes threading the new
  bridge knobs") and `a5e5b6c` (today, `probe_bridge.py`) — was re-done by hand on a branch where the mechanism
  that makes it unnecessary is absent. The judge wrapper was also **written twice independently**
  (main `7abe4a1` Aug 25 vs branch `65dd94f` Sep 5; different content, branch version has no abs-path check).
- The prose travelled with the branch (`docs/tokenizer_aux_loss/NEXT_STEPS.md` §6 exists on both sides and
  conflicts on merge); the code did not. Prose "failed" because it was the only artefact that crossed the fork.
- Read-only `git merge-tree` preview: **13 conflict hunks in 20 files** (configs, docs, 9 inference loaders,
  `bridge.py`, `medgemma_decoder.py`, `ecg_tokenizer_wrapper.py`, `ecg_text_stage1_project.py`,
  `rl_finetuning_base.py`). Main's validator also predates `kv_source`/`codebook_dim` (added on this branch
  Sep 5), so a merge needs a ~5-line extension of `BRIDGE_STRUCTURE_OPTIONS` / `_BRIDGE_STRUCTURE_PARAMETER_MARKERS`.
- CI never sees this branch: `.github/workflows/python-tests.yml` triggers on `push`/`pull_request` to `main` only.
  No `.pre-commit-config.yaml`, no `.git/hooks/pre-commit`.

Secondary observation on naming: the task, and commit `a5e5b6c`, call silent weight-drop **R7**; `NEXT_STEPS.md`
§6 numbers it **R6** (R7 = unreviewed preprints). The hazard's own ID has drifted between the doc and the commits
that cite it — a small, direct demonstration that prose is not a stable reference. Below I use the doc's numbering
(R6 = weight-drop) and note the alias.

---

## (a) Hazard recurrence census

"Fired" counts are incidents with a dated trace (commit, memory note, or doc). Enforcement is assessed on **this
branch**; the main-only mechanism is noted separately.

| Hazard | Times fired (evidence) | Enforced on branch? | file:line of enforcement found | Main-only mechanism (7abe4a1) |
|---|---|---|---|---|
| **R1** judge versions | 1 — old e4d CSV spurious +0.16 (NEXT_STEPS §6) | **prose-only.** NEXT_STEPS §4 L149-151 tells you to pass `JUDGE_MODEL_ID/JUDGE_DEPLOYMENT_ID/JUDGE_DECODING_ID`; **no script on this branch reads them** (`grep -rn JUDGE_MODEL_ID scripts/ /volume/LLM_JUDGE` → 0 hits). The documented command is a placebo. | none | `run_csv_llm_judge_sharded.sh:9-11,39-57` `require_immutable_identity`; `tests/workflows/test_eval_workflows.py::test_sharded_judge_requires_explicit_external_identity` |
| **R1b** GT versions | 1 — Aug 15, 23.6% rows different key, json GT 96% changed (memory `judge_gt_contamination.md`) | **partial.** Hash check lives only in two one-off chain scripts; the wrapper and merge do nothing. Any ad-hoc judge run bypasses it. | `scripts/chain_judge_spec01.sh:36-40`; `scripts/run_depth2_judge_chain.sh:15-20` (md5 of sorted `ground_truth`) | `utils/artifact_provenance.py` + `eval_workflow_utils.validate_judge_bundle_binding` (L1188) |
| **R1c** macro vs example-weighted | 2 — inverted the concat_linear verdict (memory `bridge_fusion_fix_step1.md`, Aug 17-18); conflated pairs in R1 write-up, fixed `ad75eb3` Sep 5 | **prose-only.** `merge_sharded_judge.py:45-61` emits `per_category_scores` + fixed-weight `overall_score` only; example-weighted mean is never computed or printed, even though `per_example_verdicts` is saved. | none | none |
| **R2** probe ≠ generation | 2 — kept=2 probe led then collapsed; time-axis lost Stage-1 retrieval, won judge (NEXT_STEPS §6) | not code-enforceable (epistemic); pre-registered decision rule in NEXT_STEPS §2 | n/a | n/a |
| **R3** resolution hurts coarse tasks | 1 — res-164 arm (`a0c78df`, `ba4237d`) | **prose-only.** Probe harness happens to print AFib (`probe_tokenizer.py`/`probe_bridge.py` label sets) but nothing gates on it; `run_arm_eval.sh` has no rhythm/AFib check. | none | none |
| **R4** tokenizer = endpoint ceiling | 3 — endpoints ~0 across three bridges | not code-enforceable | n/a | n/a |
| **R5** small n | ≥1 — LVEF n=47 swung 0.83–0.94; chamber n=20 in judge sample | **partial.** Deterministic scorer bootstraps CIs; judge merge reports category means with no n or CI. | `scripts/score_deterministic.py:40-49` `boot_ci`; `scripts/probe_bridge.py` `auroc_ci` | `test_fulltest_rejects_one_class_binary_score_input` |
| **R6** silent weight-drop on eval paths (alias "R7" in `a5e5b6c` and the task) | **≥6 dated instances**: (0) LoRA 434 keys silently dropped → gibberish (MEMORY.md "LoRA Checkpoint Loading Bug"); (1) Aug 12-18 `rlvr_eval_subset.py` missing `bridge_mix_strategy` (memory `bridge_fusion_fix_step1.md`); (2) ~Aug 20 `binary_auroc_eval.py` "third eval script" (memory `acs_readout_defect.md:23`); (3) Aug 25 `01df6dc` "missing from three eval loaders"; (4) Sep 5 `65dd94f` "Five eval-loader fixes"; (5) Sep 13 `a5e5b6c` `probe_bridge.py`; plus near-miss: `probe_tokenizer.py:41-44` comment — an 82-built encoder silently loads a 164 checkpoint (Sep 8) | **partial, and the hard guard is on the wrong path.** The one hard-fail guard is only executed when `stage1_checkpoint_path` is set (`medgemma_decoder.py:613-615` condition); every inference/eval load of a *finished Stage-3* checkpoint bypasses it and goes through `ECG_Tokenizer_Wrapper._load_state_dict(strict=False)` which reports nothing. **19 of 23 wrapper-construction sites thread none of the three knobs; 17 of 23 load with `strict=False` and no missing-key check** (table in §b). Live unguarded sites today: 7 `inference/*.py`, 8 `scripts/*.py`, `inference/generate_stage1_val_reports.py:128-130` (only checks for `"queries"` in missing keys — a time-axis or concat_linear bridge loads silently), `projects/linear_probing_project.py:232`, `scripts/probe_siglip_bridge_27b.py:93,99,141`, and the production tokenizer seam itself `ecg_tokenizer_wrapper.py:_load_pretrained_weights` L1465-1516 (strict=False, prints "Key not found" and continues). | **Hard:** `models/decoder/medgemma_decoder.py:1053-1067` (mix_strategy/token_axis/kv_source mismatch → `ValueError`); `projects/ecg_text_stage1_project.py:451-456, 473-478`; `projects/siglip_phase1_project.py:1007-1012, 1035-1040`; `inference/generate_stage1_etg_preview.py:109-113, 162-164`; `scripts/rlvr_eval_subset.py:169` `strict=True`; `scripts/binary_auroc_eval.py:143`; `scripts/aux_head_auroc_eval.py:167`; `projects/llm_finetuning_project.py:1249` (inference path) `strict=True`; `scripts/probe_bridge.py:72-79` (since today); `scripts/adapt_tokenizer_ckpt.py:76-113` (key validation vs reference, exit 1). | `utils/checkpoint_structure.validate_bridge_structural_state_dict` called at `_load_state_dict` (main L1330) → covers all 17 full-checkpoint loaders with one line; `tests/test_bridge_checkpoint_option_propagation.py` (lists `scripts/probe_bridge.py` in `DIRECT_STAGE1_LOADERS` L58-61 — **would have failed on today's incident**) |
| **R7** unreviewed preprints | 0 known | prose-only (not code-enforceable) | n/a | n/a |
| **R8** judge wrapper abs paths / echo-success | 2 — relative paths → every shard FileNotFoundError (memory `axis_probe_time_vs_channel.md:34`); Aug 24 wrapper echoing success hid a total failure (NEXT_STEPS §6) | **partial.** No absolute-path assertion anywhere on the branch. Three chain scripts still print `JUDGE FAILED` **and exit 0** — the exact Aug-24 pattern: `chain_judge_spec01.sh:49`, `run_depth2_judge_chain.sh:30`, `run_tokenizer_diagnostics.sh:23`. | `run_csv_llm_judge_sharded.sh:2` `set -euo pipefail`, `:64-77` `judge_complete` row-count check, `:114-118` exit 1 on incomplete shard; `run_fulltest_judge_chain.sh:33-36` and `run_timeaxis_eval_chain.sh:30` check rc **and** `-s` | `require_absolute` L19-34; `validate-merged-judge` L83; `test_sharded_judge_rejects_a_partial_success_json` |
| **R9** patient-ID formats | 1 — vacuous leak check (memory `acs_readout_defect.md:32`) | **partial (single site).** One local helper; nothing shared; no test. | `scripts/calibrate_endpoints_on_train.py:68` `_norm_pid` = `pd.to_numeric(...).astype("Int64").astype(str)`, applied L70-75 | `utils/patient_identity.normalize_patient_ids` (fail-closed on fractional/nonnumeric) + `tests/test_patient_identity.py` |
| **R10** rare endpoints starve sampling | 1 — ACS 68 labels, fit silently skipped (memory `acs_readout_defect.md:31`) | **partial.** Stratified draw exists, but "insufficient labels" is still a `print` + skip, not a failure — the original failure mode (silent skip) survives one level down. | `scripts/calibrate_endpoints_on_train.py:79-81` (stratify), `:127` (`— skipped`) | `utils/endpoint_labels.require_binary_class_support` |
| **R11** `--resume` counts outputs; unwaitable PIDs | 2 — duplicated rows after skipped samples (NEXT_STEPS §6/§Appendix L283); `setsid` PID exits immediately (memory `axis_probe_time_vs_channel.md:37`) | **partial; root bug unfixed.** `inference/generate_all_qa_pairs.py:359-364` still sets `start_idx = len(results)`; help text L324-325 still advertises `--resume` as safe. Mitigations are downstream. | `scripts/run_fulltest_gen_resumable.sh` (shard-level, skips whole shards L11); `scripts/score_deterministic.py:59-61` `drop_duplicates`; `scripts/rlvr_eval_subset.py` resume validated + `tests/test_rlvr_eval_subset_resume.py::test_partial_resume_rejects_mismatched_row_identity`; chain scripts wait on artifact not PID (`run_fulltest_judge_chain.sh:6-8`) | `eval_workflow_utils.merge_generation_csvs` + tests L1036-1171 (rejects duplicate/overlapping partition rows) |

**Totals.** 11 hazards; 0 fully enforced on this branch; 6 partially (R1b, R5, R6, R8, R9, R10, R11); 4 prose-only where code *could* enforce (R1, R1c, R3-lite, R6-inference-path); 3 not code-enforceable (R2, R4, R7). Of the ≥16 dated incidents, **≥6 are the single class R6**, and 5 of those 6 post-date the first written warning.

---

## (b) Duplication census — is duplication the structural cause?

**Verdict: yes, but it is the second cause. The first is the branch/fork gap in §0.** Duplication explains why each
knob needs N patches; the fork explains why the N patches were done twice (main and branch) and why today's
incident happened after a test for it already existed.

### b.1 "Load the tokenizer (encoder+quantizer) from a checkpoint" — 12 independent implementations on this branch

| # | Location | Architecture source | Load mode | Missing-key behaviour |
|---|---|---|---|---|
| 1 | `models/ecg_tokenizer_wrapper.py:1465-1516` `_load_pretrained_weights` (**production seam**) | caller-supplied wrapper kwargs | prefix+shape filter, `strict=False` | `print("Key ... not found")`, continue |
| 2 | `projects/ecg_text_stage1_project.py:419-490` `_load_tokenizer_components` | ckpt `config` via `_resolve_config_value` | `strict=False` then raise on any missing/unexpected | hard |
| 3 | `projects/siglip_phase1_project.py:959-1050` `_load_tokenizer_components` | second copy of #2 | same | hard |
| 4 | `projects/linear_probing_project.py:217-232` | `pretrained_config` | `strict=False` | none |
| 5 | `projects/tokenizer_project.py:242` (resume) | — | default strict | n/a |
| 6 | `inference/generate_stage1_etg_preview.py:83-113` | ckpt cfg, YAML fallback, private `_cfg_get` | `strict=False` + raise | hard |
| 7 | `inference/generate_stage1_val_reports.py:60-83` | third copy of `_cfg_get` | same | hard (tokenizer) |
| 8 | `scripts/probe_tokenizer.py:30-71` `_build_encoder` + `load_models` | aux ckpt `args` (`enc_width`, `out_len`, `num_quantizers`); **`importlib`-loads `scripts/train_tokenizer_aux.py` (L34-37) to get `ScalableEncoder` instead of the registered `models/scalable_encoder.py`** | default strict for aux; `strict=False` with no check for `baseline` (L57-58) | mixed |
| 9 | `scripts/probe_bridge.py:37-45` `load_tokenizer` | ckpt `config` via registry | default strict | hard |
| 10 | `scripts/probe_siglip_bridge_27b.py:66-99` `build_model` | recon ckpt | `strict=False` | prints |
| 11 | `scripts/probe_phaseA_encoder.py:32-35` | `encoder_state_dict` | `strict=True` | hard |
| 12 | `scripts/adapt_tokenizer_ckpt.py:26-113` | converter aux→prod, validates keys vs `tfq5q94l` reference | n/a | exit 1 |

Dependents that call #8 and then **rebuild the decoder three separate ways**: `scripts/probe_fiducial_fidelity.py:137-141`
(reads `out_len` + `dec_tail`), `scripts/recon_plots.py:71-75` (same), `scripts/train_decoder_objective.py:66-70`
(**hardcodes `in_len=82`, no `tail`** — already diverged; will fail loudly on a v2-tail or 164 checkpoint only because
the strict default happens to catch the shape).

Two copies of the `ScalableEncoder` class body: `scripts/train_tokenizer_aux.py:92` and `models/scalable_encoder.py:15`,
kept "byte-identical" **by hand** (docstring `models/scalable_encoder.py:5-7`). `diff` today: identical. Nothing checks it.

### b.2 Full-model (`ECG_Tokenizer_Wrapper`) loaders — 23 construction sites, knob threading

`grep` census (this branch):

| File | mix | axis | kv | strict=True | strict=False |
|---|---|---|---|---|---|
| inference/evaluate_cf.py | 0 | 0 | 0 | 0 | 1 |
| inference/generate_all_qa_pairs.py | 0 | 0 | 0 | 0 | 1 |
| inference/generate_dpo_multi.py | 0 | 0 | 0 | 0 | 1 |
| inference/generate_ecg_answer.py | 0 | 0 | 0 | 0 | 1 |
| inference/run_cot_inference.py | 0 | 0 | 0 | 0 | 1 |
| inference/tests_multiple_ECG/run_combined_questions.py | 0 | 0 | 0 | 0 | 1 |
| inference/tests_multiple_ECG/run_custom_questions.py | 0 | 0 | 0 | 0 | 1 |
| inference/generate_gpt2_reports.py / generate_llama32_reports.py | 0 | 0 | 0 | 1 | 0 |
| scripts/compare_psa_vs_original.py, dpo_pref_eval.py, echonext_lvef_decoding_comparison.py, filter_dpo_pairs_by_baseline.py, generate_dpo_candidates.py, sample_and_generate_dpo.py, train_dpo_policy.py, verify_inference_reproducibility.py, smoke_p1_continuous.py | 0 | 0 | 0 | 0 | 1 each |
| scripts/aux_head_auroc_eval.py, binary_auroc_synonym_eval.py | 0 | 0 | 0 | 1 | 0 |
| **scripts/rlvr_eval_subset.py:98-172** (used by `eval_judge_csv.py` → all judge/full-test generation) | 1 | 1 | 1 | 2 | 0 |
| **scripts/binary_auroc_eval.py** | 1 | 1 | 1 | 2 | 0 |
| **projects/rl_finetuning_base.py:237-274** | 2 | 2 | 2 | 0 | 1 |
| projects/llm_finetuning_project.py | yes | yes | yes | 1 | 1 |

Because `medgemma_decoder.py:263` defaults `bridge_token_axis` to `"channel"` when absent, **any of the 19 unthreaded
sites loading a time-axis Stage-3 checkpoint builds a channel bridge, silently drops `time_proj.*`, randomly
initialises `mix_gate.*`, and runs.** The production generation path is safe only because it happens to route
through `rlvr_eval_subset.load_model` (`strict=True`, L169). The 9 `inference/*.py` loaders are the ones the
`7abe4a1` propagation test enumerates (`FULL_CHECKPOINT_LOADERS`, L15-32) — on main they are patched; on this branch they are not.

### b.3 Bare Stage-1 bridge loaders — 3 copies, 3 different key maps

`scripts/probe_bridge.py:48-80`, `inference/generate_stage1_etg_preview.py:134-164`, `inference/generate_stage1_val_reports.py:103-130`
each hand-map Stage-1 config keys to `ECGQFormerBridgeStage1.__init__` kwargs. Key-name drift across config
families (grep counts, `utils/config/ecg_text_stage1_config.py` vs `llm_finetuning_config.py`):
`bridge_num_layers` ↔ `bridge_qformer_layers`; `cross_every` ↔ `bridge_cross_every`; `bridge_hidden_size` ↔ `bridge_mid_dim`;
`codebook_dim` ↔ `bridge_codebook_dim` (only `probe_bridge.py` and `bridge.py` know the latter). Each loader
re-derives the constructor from a differently-named namespace with its own defaults — the exact shape of today's bug
(a default of `"channel"` filled in for a key the loader never asked for). The bridge `__init__`
(`models/bridge/bridge.py`, 4 structural kwargs `mix_strategy`, `token_axis`, `kv_source`, `codebook_dim` at
L27-30 of the class) is the only place that knows the full list; **nothing persists that list into the checkpoint.**

### b.4 Judge wrapper — 2 versions, written independently

`scripts/run_csv_llm_judge_sharded.sh`: branch version committed `65dd94f` (Sep 5, first commit of the file on this
branch); main version committed `7abe4a1` (Aug 25). Same name, same role, different content (main has
`require_absolute`, identity pins, `validate-merged-judge`; branch has none). The Aug-24 R8 incident happened while
the branch copy was an uncommitted working-tree file.

### b.5 Does the evidence support "duplication is the structural cause"?

- Each new structural knob has required **1 + N** edits: 1 in `bridge.py`, N in loaders. Measured N: mix_strategy
  → 3 loaders (Aug 12-25) then "three eval loaders" (`01df6dc`); token_axis → same three + `generate_stage1_*`;
  kv_source → "five eval-loader fixes" (`65dd94f`); today → `probe_bridge.py`. That is ≥12 loader patches across 4
  commits for 3 knobs, and the count of *still-unpatched* sites on this branch is 19+3.
- The recurrences are not random: they are exactly the loaders **outside** the one guarded path
  (`stage1_checkpoint_path` → `_validate_stage1_bridge_config`). Every fix so far has added a guard to one more
  script rather than moving the guard to the choke point (`_load_state_dict`) — which is what main did at L1330.
- So: duplication is a *sufficient* cause for "N patches per knob"; the fork gap is the cause of "patches done twice
  and a pre-existing test not catching today's incident". Both must be addressed; fixing only duplication on this
  branch would re-create a third parallel implementation of what main already has.

---

## (c) Enforcement proposals — smallest mechanism per hazard

LOC are estimates for this branch. "Would have caught" names the dated incident.

| # | Mechanism | File(s) | LOC | Would have caught | Risk |
|---|---|---|---|---|---|
| **P0** | **Merge `origin/main` (or cherry-pick `7abe4a1`'s `utils/`, `tests/`, wrapper hook) into this branch**, then extend `BRIDGE_STRUCTURE_OPTIONS` with `bridge_kv_source`, `bridge_codebook_dim` and add the kv_source parameter prefix to `_BRIDGE_STRUCTURE_PARAMETER_MARKERS` | whole tree; `utils/checkpoint_structure.py:11-22` (+5) | **0 new + ~5**; 13 conflict hunks / 20 files to resolve | Sep 5 `65dd94f` (validator compares structural tensors by name, knob-agnostic), Sep 13 `a5e5b6c` (`probe_bridge.py` is in the propagation test), R8 relative-path + Aug-24 echo-success, R9 vacuous leak check, R10 silent skip, R1 unpinned judge, R11 duplicate rows at merge, R5 one-class score | Conflicts in 9 inference loaders + `bridge.py` + `medgemma_decoder.py` + `ecg_tokenizer_wrapper.py`; main's version predates kv_source/codebook_dim/spectral-tail work; ~half a day of careful merging while 3 GPUs are training off this tree. Mitigation: merge into a fresh worktree, run both test suites, then fast-forward. |
| **P1** | Prefix-strict bridge load at the choke point: in `ECG_Tokenizer_Wrapper._load_state_dict` compute missing/unexpected restricted to keys starting `decoder.bridge.` (allowlist `pattern_classifier`, aux heads) and `raise`. Knob-agnostic: catches any future structural kwarg without a marker list. | `models/ecg_tokenizer_wrapper.py:1352` (+~10 before L1365) | 10 | Aug 12 (rlvr mix_strategy), ~Aug 20 (binary_auroc), Aug 25 ×3, Sep 5 ×5 — **every R6 instance that went through the wrapper** (5 of 6) | A checkpoint saved with a *legitimately* different head set (e.g. `pattern_loss_weight=0`) must be allowlisted — `rlvr_eval_subset.py:161-168` already shows the pattern. |
| **P2** | LoRA zero-match guard: after `matched_lora` count, `if has_lora_keys and matched_lora == 0: raise` | `models/ecg_tokenizer_wrapper.py:1401` | 2 | The 434-key LoRA gibberish incident (MEMORY.md) | none |
| **P3** | **Persist constructor kwargs in the checkpoint and rebuild from them.** Bridge stores `self.init_kwargs = {...}` in `__init__`; Stage-1/Stage-3 savers write `ckpt["bridge_init_kwargs"]`; one `load_bridge_from_checkpoint(path, quantizer=None)` in `models/bridge/` does `cls(**kw)`, `attach_quantizer` when `token_axis=="time" or kv_source=="continuous"`, `load_state_dict(strict=True)`. Replace the 3 hand key-maps (§b.3). | `models/bridge/bridge.py` (+3), `projects/ecg_text_stage1_project.py` save (+2), `runners/llm_finetuning_runner.py` save (+2), new helper (+25), 3 call-site swaps (−90/+9) | ~40 net | Sep 13 `a5e5b6c` (bare-bridge path bypasses the wrapper, so P1 does not cover it); the live `generate_stage1_val_reports.py:128-130` gap; the `bridge_num_layers`/`bridge_qformer_layers` key drift | Old checkpoints lack `bridge_init_kwargs` → helper falls back to the existing key map with a loud warning; must keep the fallback until champion ckpts are re-saved. |
| **P4** | One `load_tokenizer_from_checkpoint(path) -> (enc, q, dec, meta)` in `models/`, handling both the aux format (`{encoder,quantizer,decoder,args}`) and the prod format (`{model_state_dict,config}`), building `ScalableEncoder(width, out_len)`, `ECG_Tokenizer_Quantizer(latent_dim=out_len)`, `Conv_Decoder(in_len, tail)` from the recorded args, `strict=True`. Delete `probe_tokenizer._build_encoder`'s `importlib` hack (L34-37) and the duplicate `ScalableEncoder` in `train_tokenizer_aux.py:92` (import from `models.scalable_encoder`). Replace #8, #9, #10 and the 3 decoder rebuilds. | new `models/tokenizer_checkpoint.py` (+60); −~80 across 6 scripts | ~60 | Sep 8 out_len near-miss (`probe_tokenizer.py:41-44`); `train_decoder_objective.py:70` hardcoded `in_len=82`; Aug 3 "ScalableEncoder NOT registered" (memory `tokenizer_ckpt_integration_seam.md`); prevents a silent divergence of the two `ScalableEncoder` bodies | Touches scripts that are mid-use by running eval chains; do it per-script, keep function signatures. |
| **P5** | Round-trip test matrix in CI: for every cell of `mix_strategy × token_axis × kv_source` (12) build tiny bridge → save → `load_bridge_from_checkpoint` → assert `strict` clean and forward bit-equal; same for tokenizer aux ckpt with `enc_width∈{0,64}`, `out_len∈{82,164}`, `dec_tail∈{legacy,v2}`. | `tests/models/test_bridge_checkpoint_roundtrip.py` (+45), `tests/models/test_tokenizer_checkpoint_roundtrip.py` (+40) | ~85 | Any future knob that is added to `__init__` but not persisted — the *class* of Sep 5 / Sep 13 | Needs P3/P4 to exist; otherwise it tests nothing shared. |
| **P6** | CI on every branch: `on.push.branches: ['**']` | `.github/workflows/python-tests.yml:5-6` | 1 | Would have run main's propagation test on this branch's pushes (if merged) | none |
| **P7** | Judge wrapper hardening on the branch (if P0 not taken): (i) `require_absolute` for `CSV OUTPUT OUT_DIR` (+8); (ii) move the GT-hash python from `chain_judge_spec01.sh:36-40` into the wrapper behind `REF_CSV=` (+8); (iii) fail-closed exits in `chain_judge_spec01.sh:49`, `run_depth2_judge_chain.sh:30`, `run_tokenizer_diagnostics.sh:23` (`|| { echo FAILED; exit 1; }`) (+3); (iv) `merge_sharded_judge.py` print `example_weighted = mean(overall_score over per_example_verdicts)` next to macro (+4); (v) read and record `JUDGE_MODEL_ID` into the output JSON or refuse (+6) | `scripts/run_csv_llm_judge_sharded.sh`, 3 chain scripts, `scripts/merge_sharded_judge.py` | ~29 | R8 ×2 (relative paths; Aug-24 echo-success), R1b ×1, R1c ×2, R1 ×1 | none; (v) breaks runs that forget the env var — that is the point. |
| **P8** | R11 root fix: `generate_all_qa_pairs.py` — either persist the source row index and resume from `max(source_idx)+1` (+8) or `parser.error("--resume is unsafe (R11); use run_fulltest_gen_resumable.sh")` (+2) | `inference/generate_all_qa_pairs.py:324-325, 359-364` | 2–8 | R11 duplicate-rows incident | none |
| **P9** | R9/R10: port `utils/patient_identity.py` (72) + `tests/test_patient_identity.py`; make `calibrate_endpoints_on_train.py:127` raise instead of print-and-skip (+1) | as named | 73 (or 1 if P0) | R9 vacuous leak check; R10 silent ACS skip | none |

---

## (d) Tests: what exists on the reload path, and what is missing

**Exists on this branch** (29 pass, verified `pytest tests/models/test_qformer_{mix_strategy,token_axis,kv_source}.py`):

- `tests/models/test_qformer_mix_strategy.py::test_stage1_to_instruction_bridge_roundtrip` — Stage-1 → Instruction transfer of fusion params only; both sides built from the **same hand-written `common` dict**, so it cannot detect a loader that forgets a kwarg.
- `tests/models/test_qformer_mix_strategy.py::test_concat_linear_identity_init_equals_sum` — the only test on the branch that asserts on `missing_keys` (L69-71).
- `tests/models/test_qformer_token_axis.py::test_time_mode_params_and_frozen_rvq_out_of_state_dict` — key presence only.
- `tests/models/test_qformer_token_axis.py::test_get_output_from_indices_matches_real_quantizer_z` — `@slow`, loads the real x1_split checkpoint through `probe_tokenizer.load_models` (the only test that exercises any loader function); asserts z rebuild, not load integrity.
- `tests/test_rlvr_eval_subset_resume.py::test_partial_resume_rejects_mismatched_row_identity` — R11 for one script.
- `tests/projects/test_llm_finetuning_project.py` — **all 6 tests, including `test_load_checkpoint`, are `@pytest.mark.skip` stubs** (L12-41).

**Coverage of the reload path specifically:** zero tests for `ECG_Tokenizer_Wrapper._load_state_dict`, `_load_pretrained_weights`, `MedGemmaDecoder._validate_stage1_bridge_config` (the single hard guard has no test), `rlvr_eval_subset.load_model`, `probe_bridge.load_bridge`, `adapt_tokenizer_ckpt`, or any `inference/*` loader. Zero tests that save a checkpoint and rebuild from its own config.

**Missing (exact names):**

1. `tests/models/test_bridge_checkpoint_roundtrip.py::test_rebuild_from_saved_kwargs_is_strict_and_bit_equal[axis-source-mix]` (12 cells).
2. `tests/models/test_tokenizer_checkpoint_roundtrip.py::test_aux_checkpoint_rebuilds_encoder_quantizer_decoder_from_args[enc_width-out_len-dec_tail]`; `::test_adapt_tokenizer_ckpt_prod_format_loads_strict`.
3. `tests/test_bridge_checkpoint_option_propagation.py` — port from `7abe4a1`; extend `BRIDGE_STRUCTURE_OPTIONS` with `bridge_kv_source`, `bridge_codebook_dim`; add `scripts/rlvr_eval_subset.py`, `scripts/binary_auroc_eval.py`, `scripts/aux_head_auroc_eval.py`, `scripts/probe_siglip_bridge_27b.py` to the loader lists.
4. `tests/models/test_wrapper_load_guards.py::test_bridge_prefix_strict_rejects_token_axis_mismatch`; `::test_bridge_prefix_strict_rejects_mix_strategy_mismatch`; `::test_lora_checkpoint_with_zero_matched_keys_raises`; `::test_pretrained_weights_load_reports_zero_unmatched_encoder_keys`.
5. `tests/models/test_medgemma_stage1_guard.py::test_token_axis_mismatch_raises`; `::test_kv_source_mismatch_raises`; `::test_guard_runs_without_stage1_checkpoint_path` (currently would fail — documents the bypass).
6. `tests/test_checkpoint_structure.py`, `tests/test_patient_identity.py`, `tests/test_score_deterministic.py` — port from main.
7. `tests/workflows/test_judge_wrapper.py::test_relative_csv_is_rejected`; `::test_empty_output_json_is_nonzero_exit`; `::test_chain_scripts_exit_nonzero_on_judge_failure`; `::test_gt_hash_mismatch_aborts`; `::test_merge_emits_example_weighted_alongside_macro`; `::test_missing_judge_identity_is_rejected`.
8. `tests/test_generate_all_qa_pairs_resume.py::test_resume_after_skipped_row_does_not_duplicate` (fails today; that is the bug).
9. `tests/models/test_scalable_encoder_single_source.py::test_train_script_imports_registered_class` (guards the two-copies drift).
10. Delete or implement the six skip-stubs in `tests/projects/test_llm_finetuning_project.py`.

---

## (e) Ranked recommendation

Ranking by (past incidents prevented) / (new LOC):

| Rank | Proposal | Incidents | LOC | Ratio |
|---|---|---|---|---|
| 1 | **P0 merge/cherry-pick `7abe4a1`** | ~9 (Sep 5, Sep 13, R8×2, R9, R10, R1, R11-merge, R5) | ~5 new (+ conflict resolution) | highest — mechanism already written and tested |
| 2 | P2 LoRA zero-match guard | 1 | 2 | 0.50 |
| 3 | P8 `--resume` hard error | 1 | 2 | 0.50 |
| 4 | P7(iv) example-weighted in merge | 2 | 4 | 0.50 |
| 5 | P1 prefix-strict bridge load in `_load_state_dict` | 5 | 10 | 0.50 — **highest absolute count** |
| 6 | P7(iii) chain scripts exit 1 | 1 | 3 | 0.33 |
| 7 | P7(ii) GT hash in wrapper | 1 | 8 | 0.13 |
| 8 | P3 saved bridge init kwargs + `load_bridge_from_checkpoint` | 2 + class | 40 | 0.05 (but closes the bare-bridge path P1 cannot) |
| 9 | P7(i) `require_absolute` | 1 | 8 | 0.13 |
| 10 | P4 shared `load_tokenizer_from_checkpoint` | 3 | 60 | 0.05 |
| 11 | P5 round-trip test matrix | 0 past, all future | 85 | preventive |
| 12 | P6 CI on all branches | 0 direct | 1 | enabling |

**The ONE change that would have prevented the most past incidents:** move the silent-weight-drop check to the
single choke point every full-checkpoint loader already passes through — `ECG_Tokenizer_Wrapper._load_state_dict`
(`models/ecg_tokenizer_wrapper.py:1352`) — as a fail-closed comparison of `decoder.bridge.*` keys between checkpoint
and model (P1; main's `validate_bridge_structural_state_dict` at its L1330 is the same idea with a marker list).
It covers Aug 12, ~Aug 20, Aug 25 ×3 and Sep 5 ×5 — every R6 instance except today's, which used a bare-bridge
loader — and it is 10 lines. The cheapest way to get it, plus R8/R9/R10/R1 enforcement and a test that already
names `scripts/probe_bridge.py`, is to stop maintaining two parallel hardening efforts and merge `origin/main`
(`7abe4a1`) into this branch (P0), then add P3 so the bare-bridge path is covered by construction rather than by
another list of scripts to remember.

Everything else in NEXT_STEPS §6 that is code-enforceable (R1, R1b, R1c, R8, R9, R10, R11) is ≤30 LOC on top of that
(P7, P8, P9). R2, R4, R7 remain prose by nature and should be labelled as such in the doc so the list stops
implying that all eleven are the same kind of hazard.
