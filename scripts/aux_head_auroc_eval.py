#!/usr/bin/env python3
"""
Full-test AUROC evaluation for the auxiliary discrimination heads attached to the
Q-Former bridge (run ``hyou6iht``).

The aux heads live on ``model.decoder.bridge`` and read the instruction-aware
``pooled_queries`` vector:
  - bridge.pattern_classifier -> 77-dim multilabel logits
  - bridge.lvef_head          -> scalar EF regression logit (pred EF = logit*100)
  - bridge.shd_head           -> scalar structural-heart-disease binary logit
  - bridge.afib_head          -> scalar incident-AFib(5y) binary logit

This script rebuilds the wrapper/bridge from the checkpoint config (mirroring
scripts/binary_auroc_eval.load_model, plus the aux-head constructor kwargs so the
heads are created before the state-dict load), iterates the FULL test parquet via
the exact validation data pipeline (get_clinical_report_dataloader), runs a
forward pass per batch, and collects the head logits/targets emitted in the model
result dict. Metrics match runners/llm_finetuning_runner.py exactly:

  pattern_auc_micro = roc_auc_score(targets, sigmoid(logits), average='micro')
  pattern_auc_macro = mean per-column AUROC over columns with both classes
  lvef_head_auroc_le40 = roc_auc_score(EF<=40, -pred_ef)
  lvef_head_auroc_lt50 = roc_auc_score(EF< 50, -pred_ef)   # NOTE: strict < 50 (runner)
  lvef_head_mae        = mean|pred_ef - EF|
  shd_head_auroc  = roc_auc_score(shd >=0.5,  shd_logit)
  afib_head_auroc = roc_auc_score(afib>=0.5, afib_logit)

Each metric is reported with a 95% bootstrap CI (1000 row resamples).

Usage:
    PYTHONPATH=/volume/ECG_tokenizer python scripts/aux_head_auroc_eval.py \
        --checkpoint <ckpt.pt> --test_parquet <parquet> --device cuda:1 \
        --output_dir /volume/ECG_tokenizer/analysis/aux_heads_fulltest_auroc \
        [--max_ecgs 64]
"""

import os
import sys
import argparse
import json
import copy
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ---------------------------------------------------------------------------
# Transformers 5.x checkpoint-compat shims (copied from binary_auroc_eval.py)
# ---------------------------------------------------------------------------
import importlib, types

_gemma_mod = importlib.import_module("transformers.models.gemma")
if not hasattr(_gemma_mod, "tokenization_gemma_fast"):
    shim = types.ModuleType("transformers.models.gemma.tokenization_gemma_fast")
    from transformers import GemmaTokenizer
    shim.GemmaTokenizerFast = GemmaTokenizer
    sys.modules["transformers.models.gemma.tokenization_gemma_fast"] = shim
    _gemma_mod.tokenization_gemma_fast = shim

import transformers.tokenization_utils as _tok_utils
if not hasattr(_tok_utils, "Trie"):
    class _Trie:
        def __init__(self, *a, **kw): pass
        def __setstate__(self, state): pass
    _tok_utils.Trie = _Trie

_gemma_tok = importlib.import_module("transformers.models.gemma.tokenization_gemma")
if hasattr(_gemma_tok.GemmaTokenizer, "__setstate__"):
    def _patched_setstate(self, state):
        if "sp_model_kwargs" not in state:
            state["sp_model_kwargs"] = {}
        self.__dict__.update(state)
        import sentencepiece as spm
        self.sp_model = spm.SentencePieceProcessor(**state.get("sp_model_kwargs", {}))
        if "sp_model_proto" in state:
            self.sp_model.LoadFromSerializedProto(state["sp_model_proto"])
        elif hasattr(self, "vocab_file") and self.vocab_file:
            self.sp_model.Load(self.vocab_file)
    _gemma_tok.GemmaTokenizer.__setstate__ = _patched_setstate

from models.ecg_tokenizer_wrapper import ECG_Tokenizer_Wrapper
from data.ecg_clinical_report_dataset import get_clinical_report_dataloader


# ---------------------------------------------------------------------------
# Model loading (mirrors binary_auroc_eval.load_model + aux-head kwargs)
# ---------------------------------------------------------------------------

def load_model(checkpoint_path: str, device: str):
    from transformers import AutoTokenizer

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    hf_name = getattr(cfg, "huggingface_model_name", "google/medgemma-4b-it")
    tokenizer = AutoTokenizer.from_pretrained(hf_name)

    use_lora = any(
        "lora_A" in k or "lora_B" in k or "base_layer" in k
        for k in ckpt["model_state_dict"]
    )
    lora_config = None
    if use_lora:
        lora_config = {
            "r": getattr(cfg, "lora_r", 32),
            "lora_alpha": getattr(cfg, "lora_alpha", 64),
            "lora_dropout": getattr(cfg, "lora_dropout", 0.05),
            "target_modules": getattr(cfg, "lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
            "bias": getattr(cfg, "lora_bias", "none"),
            "top_k_layers": getattr(cfg, "lora_top_k_layers", None),
        }

    pattern_cols = getattr(cfg, "pattern_label_columns", None)
    pattern_label_count = len(pattern_cols) if pattern_cols else None

    model = ECG_Tokenizer_Wrapper(
        encoder_name=getattr(cfg, "encoder_name", "Residual_Conv_Encoder"),
        quantizer_name=getattr(cfg, "quantizer_name", "ECG_Tokenizer_Quantizer"),
        decoder_name=getattr(cfg, "decoder_name", "MedGemmaDecoder"),
        num_quantizers=getattr(cfg, "num_quantizers", 8),
        codebook_size=getattr(cfg, "codebook_size", 512),
        decoder_mode="llm",
        bridge_name=getattr(cfg, "bridge_name", "InstructionAwareECGQFormerBridge"),
        huggingface_model_name=hf_name,
        llm_input_embedding_size=getattr(cfg, "llm_input_embedding_size", 2560),
        tokenizer=tokenizer,
        num_visual_tokens=getattr(cfg, "num_query_tokens", 32),
        bridge_mid_dim=getattr(cfg, "bridge_mid_dim", 768),
        bridge_num_heads=getattr(cfg, "bridge_num_heads", 12),
        bridge_dropout=getattr(cfg, "bridge_dropout", 0.1),
        bridge_num_special_tokens=getattr(cfg, "bridge_num_special_tokens", 4),
        bridge_qformer_layers=getattr(cfg, "bridge_qformer_layers", 10),
        bridge_text_hidden_size=getattr(cfg, "bridge_text_hidden_size", 768),
        bridge_bias_last_codebook=getattr(cfg, "bridge_bias_last_codebook", 0.5),
        bridge_codebook_dropout=getattr(cfg, "bridge_codebook_dropout", 0.0),
        bridge_cross_every=getattr(cfg, "bridge_cross_every", 2),
        instruction_dropout=0.0,
        use_lora=use_lora,
        lora_config=lora_config,
        num_codebooks_kept=getattr(cfg, "num_codebooks_kept", 8),
        codebook_offset=getattr(cfg, "codebook_offset", -1),
        prefix_tuning=False,
        bridge_use_continuous_features=getattr(cfg, "bridge_use_continuous_features", False),
        continuous_num_tokens=getattr(cfg, "continuous_num_tokens", 32),
        continuous_num_heads=getattr(cfg, "continuous_num_heads", 8),
        bridge_continuous_only=getattr(cfg, "bridge_continuous_only", False),
        stage1_checkpoint_path=getattr(cfg, "stage1_checkpoint_path", None),
        # --- aux heads: build them so the state-dict load restores their weights ---
        pattern_loss_weight=getattr(cfg, "pattern_loss_weight", 0.3),
        pattern_label_count=pattern_label_count,
        pattern_bce_pos_weight=getattr(cfg, "pattern_bce_pos_weight", None),
        lvef_head_loss_weight=getattr(cfg, "lvef_head_loss_weight", 0.3),
        shd_head_loss_weight=getattr(cfg, "shd_head_loss_weight", 0.3),
        afib_head_loss_weight=getattr(cfg, "afib_head_loss_weight", 0.3),
    ).to(device)

    ckpt_sd = dict(ckpt["model_state_dict"])
    # Fill only genuinely-missing head keys from the eval init (defensive; should be none here)
    for k, v in model.state_dict().items():
        if ("pattern_classifier" in k or "_head" in k) and k not in ckpt_sd:
            print(f"[warn] head key missing from checkpoint, filling from init: {k}")
            ckpt_sd[k] = v
    model._load_state_dict(ckpt_sd, strict=True)
    if use_lora:
        model.set_lora_inference_mode(True)
    model.eval()

    return model, tokenizer, cfg


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------

def fast_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Rank-based AUROC (handles ties). Returns nan if only one class present."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n = y_true.shape[0]
    n_pos = float(y_true.sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(y_score)
    auc = (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def micro_auc(targets: np.ndarray, probs: np.ndarray) -> float:
    return fast_auc(targets.ravel(), probs.ravel())


def macro_auc(targets: np.ndarray, probs: np.ndarray):
    """Mean per-column AUROC over columns with both classes present. Returns (auc, n_cols)."""
    vals = []
    for j in range(targets.shape[1]):
        col = targets[:, j]
        if 0 < col.sum() < len(col):
            a = fast_auc(col, probs[:, j])
            if not np.isnan(a):
                vals.append(a)
    if not vals:
        return float("nan"), 0
    return float(np.mean(vals)), len(vals)


def bootstrap_ci(fn, n_rows: int, n_boot: int, seed: int = 42):
    """Bootstrap over row indices. fn(idx)->scalar. Returns (lo, hi) 95% percentile CI."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_rows, size=n_rows)
        v = fn(idx)
        if v is not None and not (isinstance(v, float) and np.isnan(v)):
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test_parquet", default="/volume/ECG_tokenizer/output/combined_test_qa_m25k_h25k.parquet")
    parser.add_argument("--output_dir", default="/volume/ECG_tokenizer/analysis/aux_heads_fulltest_auroc")
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--max_ecgs", type=int, default=None, help="Smoke-test: subset row count")
    parser.add_argument("--ablate", choices=["none", "zero", "shuffle"], default="none",
                        help="Signal-conditioning ablation: 'zero' feeds all-zero ECG, "
                             "'shuffle' rolls the ECG within each batch to break the "
                             "ECG<->label pairing. Heads should collapse toward chance "
                             "if they use the ECG signal.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    print(f"Loading model from {args.checkpoint} ...", flush=True)
    model, tokenizer, cfg = load_model(args.checkpoint, device)

    bridge = model.decoder.bridge
    print("Bridge aux heads present:",
          "pattern_classifier" if hasattr(bridge, "pattern_classifier") else "-",
          "lvef_head" if hasattr(bridge, "lvef_head") else "-",
          "shd_head" if hasattr(bridge, "shd_head") else "-",
          "afib_head" if hasattr(bridge, "afib_head") else "-", flush=True)

    # Build the exact validation dataloader by pointing the factory at the test parquet.
    cfg = copy.copy(cfg)
    cfg.train_dataset_path = args.test_parquet
    cfg.tokenizer = tokenizer
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    loader = get_clinical_report_dataloader(
        cfg,
        shuffle=False,
        pin_memory=True,
        subset_size=args.max_ecgs,
        balance_categories=False,
        sampling_seed=42,
        medgemma_prompt_style=getattr(cfg, "medgemma_prompt_style", True),
    )
    print(f"Dataloader ready: {len(loader.dataset)} rows, {len(loader)} batches", flush=True)

    pat_logits, pat_targets = [], []
    aux = {h: {"logits": [], "targets": []} for h in ("lvef", "shd", "afib")}

    for batch in tqdm(loader, desc="forward"):
        if batch is None:
            continue
        ecg_signal = batch["signal"].to(device)
        if args.ablate == "zero":
            ecg_signal = torch.zeros_like(ecg_signal)
        elif args.ablate == "shuffle" and ecg_signal.shape[0] > 1:
            # roll along batch dim so each row gets a different row's ECG,
            # breaking the ECG<->prompt/label pairing (marginal ECG dist preserved)
            ecg_signal = torch.roll(ecg_signal, shifts=1, dims=0)
        fwd = dict(
            ecg_signal=ecg_signal,
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
            labels=batch["labels"].to(device) if "labels" in batch else None,
            prompt_input_ids=batch["prompt_input_ids"].to(device) if "prompt_input_ids" in batch else None,
            prompt_attention_mask=batch["prompt_attention_mask"].to(device) if "prompt_attention_mask" in batch else None,
            pattern_targets=batch["pattern_targets"].to(device, dtype=torch.float32) if "pattern_targets" in batch else None,
        )
        if "ecg_counts" in batch:
            fwd["ecg_counts"] = batch["ecg_counts"].to(device)
        for k in ("aux_lvef_gt", "aux_shd_gt", "aux_afib_gt"):
            if k in batch:
                fwd[k] = batch[k].to(device, dtype=torch.float32)

        with torch.no_grad():
            out = model(**fwd)

        if "pattern_logits" in out and "pattern_targets" in out:
            pat_logits.append(out["pattern_logits"].detach().float().cpu())
            pat_targets.append(out["pattern_targets"].detach().float().cpu())
        for h in ("lvef", "shd", "afib"):
            lk, tk = f"{h}_head_logits", f"{h}_head_targets"
            if lk in out and tk in out:
                aux[h]["logits"].append(out[lk].detach().float().cpu())
                aux[h]["targets"].append(out[tk].detach().float().cpu())

    results = {"checkpoint": args.checkpoint, "test_parquet": args.test_parquet,
               "n_rows_total": len(loader.dataset), "n_boot": args.n_boot, "metrics": {}}

    # ---- Pattern head ----
    if pat_logits:
        logits = torch.cat(pat_logits).numpy()
        targets = torch.cat(pat_targets).numpy()
        probs = 1.0 / (1.0 + np.exp(-logits))
        n = targets.shape[0]

        micro = micro_auc(targets, probs)
        macro, n_cols = macro_auc(targets, probs)
        micro_ci = bootstrap_ci(lambda idx: micro_auc(targets[idx], probs[idx]), n, args.n_boot)
        macro_ci = bootstrap_ci(lambda idx: macro_auc(targets[idx], probs[idx])[0], n, args.n_boot)

        results["metrics"]["pattern_auc_micro"] = {"value": micro, "ci95": micro_ci, "n": int(n)}
        results["metrics"]["pattern_auc_macro"] = {"value": macro, "ci95": macro_ci,
                                                    "n": int(n), "n_cols": int(n_cols)}
        print(f"pattern micro={micro:.4f} {micro_ci}  macro={macro:.4f} {macro_ci} (cols={n_cols})", flush=True)

    # ---- LVEF head ----
    if aux["lvef"]["logits"]:
        lg = torch.cat(aux["lvef"]["logits"]).numpy()
        tg = torch.cat(aux["lvef"]["targets"]).numpy()
        fin = np.isfinite(tg)
        lg, tg = lg[fin], tg[fin]
        pred_ef = lg * 100.0
        n = lg.shape[0]

        for tag, rule in (("le40", tg <= 40), ("lt50", tg < 50)):
            y = rule.astype(int)
            if 0 < y.sum() < len(y):
                val = fast_auc(y, -pred_ef)
                ci = bootstrap_ci(lambda idx, y=y: fast_auc(y[idx], -pred_ef[idx]), n, args.n_boot)
                results["metrics"][f"lvef_head_auroc_{tag}"] = {"value": val, "ci95": ci,
                                                                "n": int(n), "n_pos": int(y.sum())}
                print(f"lvef {tag} auroc={val:.4f} {ci} n={n} pos={int(y.sum())}", flush=True)

        mae = float(np.mean(np.abs(pred_ef - tg)))
        mae_ci = bootstrap_ci(lambda idx: float(np.mean(np.abs(pred_ef[idx] - tg[idx]))), n, args.n_boot)
        results["metrics"]["lvef_head_mae"] = {"value": mae, "ci95": mae_ci, "n": int(n)}
        print(f"lvef mae={mae:.3f} {mae_ci} n={n}", flush=True)

    # ---- SHD / AFib heads ----
    for h in ("shd", "afib"):
        if not aux[h]["logits"]:
            continue
        lg = torch.cat(aux[h]["logits"]).numpy()
        tg = torch.cat(aux[h]["targets"]).numpy()
        fin = np.isfinite(tg)
        lg, tg = lg[fin], tg[fin]
        y = (tg >= 0.5).astype(int)
        n = lg.shape[0]
        if 0 < y.sum() < len(y):
            val = fast_auc(y, lg)
            ci = bootstrap_ci(lambda idx: fast_auc(y[idx], lg[idx]), n, args.n_boot)
            results["metrics"][f"{h}_head_auroc"] = {"value": val, "ci95": ci,
                                                     "n": int(n), "n_pos": int(y.sum())}
            print(f"{h} auroc={val:.4f} {ci} n={n} pos={int(y.sum())}", flush=True)

    # ---- Save ----
    results["ablate"] = args.ablate
    _suf = "" if args.ablate == "none" else f"_{args.ablate}"
    json_path = os.path.join(args.output_dir, f"aux_head_auroc_results{_suf}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    md_path = os.path.join(args.output_dir, f"aux_head_auroc_results{_suf}.md")
    with open(md_path, "w") as f:
        f.write("# Aux-head full-test AUROC (run hyou6iht)\n\n")
        f.write(f"- Checkpoint: `{args.checkpoint}`\n")
        f.write(f"- Test parquet: `{args.test_parquet}`\n")
        f.write(f"- Rows: {len(loader.dataset)} | Bootstrap resamples: {args.n_boot}\n\n")
        f.write("| Metric | Value | 95% CI | N | Notes |\n|---|---|---|---|---|\n")

        def row(name, key, notes=""):
            m = results["metrics"].get(key)
            if not m:
                return
            v = m["value"]; lo, hi = m["ci95"]
            fmt = "{:.2f}" if "mae" not in key else "{:.2f}"
            f.write(f"| {name} | {fmt.format(v)} | {lo:.2f}–{hi:.2f} | {m['n']} | {notes} |\n")

        row("Patterns AUROC (micro)", "pattern_auc_micro")
        m = results["metrics"].get("pattern_auc_macro")
        row("Patterns AUROC (macro)", "pattern_auc_macro",
            f"{m['n_cols']} cols" if m else "")
        row("LVEF AUROC (EF≤40)", "lvef_head_auroc_le40")
        row("LVEF AUROC (EF<50)", "lvef_head_auroc_lt50", "strict <50 (runner)")
        row("LVEF MAE (EF pts)", "lvef_head_mae")
        row("SHD AUROC", "shd_head_auroc")
        row("AFib AUROC", "afib_head_auroc")

    print(f"\nSaved:\n  {json_path}\n  {md_path}", flush=True)


if __name__ == "__main__":
    main()
