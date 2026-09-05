#!/usr/bin/env python3
"""P1 smoke test: build the wrapper with the continuous Perceiver path ON, load e4d
weights strict=False (new bridge stays fresh), run forward + generate on a few rows,
and assert shapes/loss are sane. Pure validation — trains nothing."""

import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import rlvr_eval_subset as R  # tokenizer shims + helpers
from transformers import AutoTokenizer
from models.ecg_tokenizer_wrapper import ECG_Tokenizer_Wrapper
from data.ecg_clinical_report_dataset import ECGClinicalReportDataset, custom_collate_fn

CKPT = "checkpoints/BEST_LLM/e4dw86nh_20251220-232839_BEST_QFORMER_8CB/best_model.pt"
SUBSET = "/tmp/smoke_subset.parquet"
DEVICE = "cuda:0"
CONT_TOKENS = 32


def build(cfg, tokenizer):
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    sd = ckpt["model_state_dict"]
    use_lora = any("lora_A" in k or "lora_B" in k or "base_layer" in k for k in sd)
    lora_config = {
        "r": getattr(cfg, "lora_r", 32), "lora_alpha": getattr(cfg, "lora_alpha", 64),
        "lora_dropout": getattr(cfg, "lora_dropout", 0.05),
        "target_modules": getattr(cfg, "lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"]),
        "bias": getattr(cfg, "lora_bias", "none"), "top_k_layers": getattr(cfg, "lora_top_k_layers", None),
    } if use_lora else None
    model = ECG_Tokenizer_Wrapper(
        encoder_name=getattr(cfg, "encoder_name", "Residual_Conv_Encoder"),
        quantizer_name=getattr(cfg, "quantizer_name", "ECG_Tokenizer_Quantizer"),
        decoder_name="MedGemma_Decoder",
        num_quantizers=getattr(cfg, "num_quantizers", 8), codebook_size=getattr(cfg, "codebook_size", 512),
        decoder_mode="llm", bridge_name=getattr(cfg, "bridge_name", "InstructionAwareECGQFormerBridge"),
        huggingface_model_name=getattr(cfg, "huggingface_model_name", "google/medgemma-4b-it"),
        llm_input_embedding_size=getattr(cfg, "llm_input_embedding_size", 2560),
        tokenizer=tokenizer, num_visual_tokens=getattr(cfg, "num_query_tokens", 32),
        bridge_mid_dim=getattr(cfg, "bridge_mid_dim", 768), bridge_num_heads=getattr(cfg, "bridge_num_heads", 12),
        bridge_dropout=getattr(cfg, "bridge_dropout", 0.1),
        bridge_num_special_tokens=getattr(cfg, "bridge_num_special_tokens", 4),
        bridge_qformer_layers=getattr(cfg, "bridge_qformer_layers", 10),
        bridge_text_hidden_size=getattr(cfg, "bridge_text_hidden_size", 768),
        bridge_bias_last_codebook=getattr(cfg, "bridge_bias_last_codebook", 0.5),
        bridge_codebook_dropout=getattr(cfg, "bridge_codebook_dropout", 0.0),
        bridge_cross_every=getattr(cfg, "bridge_cross_every", 2), instruction_dropout=0.0,
        bridge_use_continuous_features=True, continuous_num_tokens=CONT_TOKENS, continuous_num_heads=8,
        use_lora=use_lora, lora_config=lora_config,
        num_codebooks_kept=getattr(cfg, "num_codebooks_kept", 8),
        codebook_offset=getattr(cfg, "codebook_offset", -1), prefix_tuning=False,
        stage1_checkpoint_path=None,  # avoid NFS; weights come from strict=False load below
    ).to(DEVICE)
    # Use the wrapper's LoRA-aware loader (handles PEFT key remapping); strict=False so the
    # fresh continuous_bridge params survive.
    cont_keys_before = {k for k, _ in model.named_parameters() if "continuous_bridge" in k}
    model._load_state_dict(sd, strict=False)
    if use_lora:
        model.set_lora_inference_mode(True)
    print(f"[smoke] loaded e4d weights (strict=False); continuous_bridge has {len(cont_keys_before)} fresh params")
    assert len(cont_keys_before) > 0, "continuous_bridge params missing from model"
    model.eval()
    return model


def main():
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    del ckpt
    tok = AutoTokenizer.from_pretrained(getattr(cfg, "huggingface_model_name", "google/medgemma-4b-it"))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = build(cfg, tok)
    print(f"[smoke] decoder.num_ecg_tokens = {model.decoder.num_ecg_tokens} (expect 32+{CONT_TOKENS}={32+CONT_TOKENS})")
    assert model.decoder.num_ecg_tokens == 32 + CONT_TOKENS

    ds = ECGClinicalReportDataset(
        dataset_path=SUBSET, signal_path_column="waveform_path_psa",
        ecg_waveform_length=2500, ecg_num_leads=12, tokenizer=tok,
        max_length=int(getattr(cfg, "max_token_length", 640)), instruct_mode=True,
        num_ecg_tokens=0, prompt_column="prompt", answer_column="generated_answer",
        category_column="prompt_category", medgemma_prompt_style=True,
    )
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2, collate_fn=custom_collate_fn)
    batch = next(iter(loader))
    sig = batch["signal"].to(DEVICE, torch.float32)

    # 1) forward (loss path)
    out = model(
        ecg_signal=sig, input_ids=batch["input_ids"].to(DEVICE),
        attention_mask=batch["attention_mask"].to(DEVICE), labels=batch["labels"].to(DEVICE),
        prompt_input_ids=batch["prompt_input_ids"].to(DEVICE),
        prompt_attention_mask=batch["prompt_attention_mask"].to(DEVICE),
    )
    loss = out["loss"] if isinstance(out, dict) else out
    print(f"[smoke] forward loss = {float(loss):.4f}")
    assert torch.isfinite(loss), "loss is not finite"

    # 2) gradient flows into the fresh continuous bridge
    loss.backward()
    g = [p.grad for p in model.decoder.continuous_bridge.parameters() if p.grad is not None]
    gn = sum(float(x.norm()) for x in g)
    print(f"[smoke] continuous_bridge grad params={len(g)} total_norm={gn:.4f}")
    assert len(g) > 0 and gn > 0, "no gradient reached continuous_bridge"

    # 3) generate
    model.eval()
    with torch.no_grad():
        gen = model.generate_report_with_question(
            x=sig, prompt_input_ids=batch["prompt_input_ids"].to(DEVICE),
            prompt_attention_mask=batch["prompt_attention_mask"].to(DEVICE),
            max_token_length=640, max_new_tokens=48, do_sample=False,
        )
    print(f"[smoke] generate ok, shape={tuple(gen.shape)}")
    print("[smoke] sample:", tok.decode(gen[0], skip_special_tokens=True)[:120])
    print("[smoke] PASS")


if __name__ == "__main__":
    main()
