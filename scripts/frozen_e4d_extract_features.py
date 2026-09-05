#!/usr/bin/env python3
"""Extract FROZEN e4d bridge pooled_queries per ECG (+ aux GT labels) for probe training.

Runs ONLY the encoder -> quantizer -> Q-Former bridge (instruction-aware) path and
grabs bridge_outputs["pooled_queries"] -- the exact tap the aux heads read. Skips the
4B LLM decode entirely for speed. Saves features + labels to .npy.
"""
import os, sys, argparse, copy
from pathlib import Path
import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.aux_head_auroc_eval import load_model  # noqa: E402 (has all the shims)
from data.ecg_clinical_report_dataset import get_clinical_report_dataloader  # noqa: E402


@torch.no_grad()
def pooled_from_batch(model, batch, device):
    wrapper = model
    dec = model.decoder
    ecg_signal = batch["signal"].to(device, dtype=torch.float32)
    features = wrapper.encoder(ecg_signal)
    q_out = wrapper.quantizer(features, return_all_codes=False)
    quantized, indices, _ = q_out
    codes = wrapper._extract_primary_codes(indices, wrapper.num_codebooks_kept, wrapper.codebook_offset)
    prompt_ids = batch.get("prompt_input_ids")
    prompt_mask = batch.get("prompt_attention_mask")
    _, bridge_outputs = dec._compute_ecg_embeddings(
        quantized_features=quantized,
        quantized_codes=codes,
        prompt_input_ids=prompt_ids.to(device) if prompt_ids is not None else None,
        prompt_attention_mask=prompt_mask.to(device) if prompt_mask is not None else None,
    )
    return bridge_outputs["pooled_queries"].float().cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out_prefix", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=12)
    ap.add_argument("--max_rows", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out_prefix), exist_ok=True)
    model, tokenizer, cfg = load_model(args.checkpoint, args.device)
    model.eval()

    cfg = copy.copy(cfg)
    cfg.train_dataset_path = args.parquet
    cfg.tokenizer = tokenizer
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    loader = get_clinical_report_dataloader(
        cfg, shuffle=False, pin_memory=True, subset_size=args.max_rows,
        balance_categories=False, sampling_seed=42,
        medgemma_prompt_style=getattr(cfg, "medgemma_prompt_style", True),
    )
    print(f"rows={len(loader.dataset)} batches={len(loader)}", flush=True)

    feats, pat, lvef, shd, afib = [], [], [], [], []
    for batch in tqdm(loader, desc="extract"):
        if batch is None:
            continue
        pooled = pooled_from_batch(model, batch, args.device)
        n = pooled.shape[0]
        feats.append(pooled.numpy())
        if "pattern_targets" in batch:
            pat.append(batch["pattern_targets"].float().cpu().numpy())
        else:
            pat.append(np.full((n, 77), np.nan, np.float32))
        for name, buf in (("aux_lvef_gt", lvef), ("aux_shd_gt", shd), ("aux_afib_gt", afib)):
            if name in batch:
                buf.append(batch[name].float().cpu().numpy().reshape(-1))
            else:
                buf.append(np.full(n, np.nan, np.float32))

    F = np.concatenate(feats).astype(np.float32)
    np.save(args.out_prefix + "_feats.npy", F)
    np.save(args.out_prefix + "_pattern.npy", np.concatenate(pat).astype(np.float32))
    np.save(args.out_prefix + "_lvef.npy", np.concatenate(lvef).astype(np.float32))
    np.save(args.out_prefix + "_shd.npy", np.concatenate(shd).astype(np.float32))
    np.save(args.out_prefix + "_afib.npy", np.concatenate(afib).astype(np.float32))
    print(f"saved {F.shape} to {args.out_prefix}_*.npy", flush=True)


if __name__ == "__main__":
    main()
