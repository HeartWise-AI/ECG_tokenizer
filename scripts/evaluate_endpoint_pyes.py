#!/usr/bin/env python3
"""Endpoint P(Yes) AUROC eval — works for e4d OR P1 (continuous-bridge) checkpoints.

Extracts first-token P(Yes) on per-endpoint Yes/No questions and computes AUROC/AUPRC
with 95% bootstrap CIs vs the binary GT columns. For P1 it feeds the pre-quantization
continuous features through the dual-path bridge (mirrors training).

Usage:
  PYTHONPATH=/volume/ECG_tokenizer CUDA_VISIBLE_DEVICES=0 python scripts/evaluate_endpoint_pyes.py \
      --checkpoint <best_model.pt> --output_dir analysis/endpoint_pyes_p1 --device cuda:0
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from tqdm import tqdm

from scripts.binary_auroc_eval import load_ecg_signal, load_model

SYSTEM_MSG = ("You are an expert cardiologist. You interpret ECGs and answer "
             "in a concise, structured way.")
BOOTSTRAPS = 2000
SEED = 20260614

ENDPOINTS = {
    "lvef_lte_40": {"label": "LVEF <=40%", "question": "Is this patient's LVEF less than or equal to 40%? Answer Yes or No.",
                    "label_column": "deepecho_Visually_Estimated_EF", "label_fn": lambda s: (s <= 40).astype(float)},
    "lvef_lt_50": {"label": "LVEF <50%", "question": "Is this patient's LVEF less than 50%? Answer Yes or No.",
                   "label_column": "deepecho_Visually_Estimated_EF", "label_fn": lambda s: (s < 50).astype(float)},
    "incident_afib_5y": {"label": "AFIB 5 years", "question": "Is this patient at risk for incident atrial fibrillation within 5 years? Answer Yes or No.",
                         "label_column": "afib_label_5y", "label_fn": lambda s: s.astype(float)},
    "shd": {"label": "SHD", "question": "Does this patient have structural heart disease? Answer Yes or No.",
            "label_column": "echonext_shd_binary", "label_fn": lambda s: s.astype(float)},
}


def build_prompt_text(q: str) -> str:
    return (f"<start_of_turn>system\n{SYSTEM_MSG}<end_of_turn>\n<start_of_turn>user\n"
            f"<start_of_image>\n\nQuestion: {q}\n\nRespond concisely with the key finding or answer."
            f"<end_of_turn>\n<start_of_turn>model\n")


def pretokenize(tokenizer, questions: List[str]):
    encs = [tokenizer(build_prompt_text(q), add_special_tokens=True, return_tensors="pt") for q in questions]
    max_len = max(e.input_ids.size(1) for e in encs)
    pad_id = tokenizer.pad_token_id or 0
    ids, masks = [], []
    for e in encs:
        ci, cm = e.input_ids[0], e.attention_mask[0]
        pad = max_len - ci.size(0)
        ids.append(torch.cat([ci, torch.full((pad,), pad_id, dtype=torch.long)]))
        masks.append(torch.cat([cm, torch.zeros(pad, dtype=torch.long)]))
    return torch.stack(ids), torch.stack(masks)


@torch.no_grad()
def get_p_yes(model, ecg, prompt_ids, prompt_mask, yes_id, no_id, device, batch_size):
    ecg = ecg.to(device=device, dtype=torch.float32)
    features = model.encoder(ecg)                       # pre-quant [1,128,82]
    quantized, indices, _ = model.quantizer(features)
    codes = model._extract_primary_codes(indices, model.num_codebooks_kept, model.codebook_offset)
    use_cont = bool(getattr(model, "use_continuous_features", False))
    p_yes = np.zeros(prompt_ids.size(0), dtype=np.float32)
    dec = model.decoder
    for start in range(0, prompt_ids.size(0), batch_size):
        end = min(start + batch_size, prompt_ids.size(0)); bsz = end - start
        q_feat = quantized.expand(bsz, -1, -1)
        q_codes = codes.expand(bsz, -1) if codes.dim() == 2 else codes.expand(bsz, -1, -1)
        cont_b = features.expand(bsz, -1, -1) if use_cont else None
        b_ids = prompt_ids[start:end].to(device); b_mask = prompt_mask[start:end].to(device)
        inputs_embeds, attn_mask, _ = dec._prepare_inputs_for_generation(
            b_ids, b_mask, q_feat, q_codes, detach_soft_prompts=True, continuous_features=cont_b)
        md = dec.llm_model.get_input_embeddings().weight.dtype
        out = dec.llm_model(inputs_embeds=inputs_embeds.to(md), attention_mask=attn_mask, return_dict=True)
        for b in range(bsz):
            sl = int(attn_mask[b].sum().item())
            ll = out.logits[b, sl - 1, :].float()
            p_yes[start + b] = torch.softmax(torch.stack([ll[yes_id], ll[no_id]]), dim=0)[0].item()
    return p_yes


def point_metrics(y, s, thr=0.5):
    pred = s >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s)),
            "ppv": float(tp/(tp+fp)) if tp+fp else float("nan"), "npv": float(tn/(tn+fn)) if tn+fn else float("nan"),
            "sensitivity": float(tp/(tp+fn)) if tp+fn else float("nan"), "specificity": float(tn/(tn+fp)) if tn+fp else float("nan")}


def bootstrap_ci(y, s, rng):
    vals = {k: [] for k in ["auroc", "auprc"]}
    n = len(y)
    for _ in range(BOOTSTRAPS):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        m = point_metrics(y[idx], s[idx])
        for k in vals:
            if np.isfinite(m[k]):
                vals[k].append(m[k])
    return {k: ([float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [float("nan")]*2) for k, v in vals.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--test_parquet", default="output/combined_test_qa_m25k_h25k.parquet")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--tag", default="p1")
    args = ap.parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.test_parquet).drop_duplicates(subset="waveform_path_psa").reset_index(drop=True)
    names = [n for n in ENDPOINTS if ENDPOINTS[n]["label_column"] in df.columns]
    print(f"[endpoint] endpoints with GT present: {names}")
    lab = np.full((len(df), len(names)), np.nan, dtype=np.float32)
    for j, n in enumerate(names):
        sp = ENDPOINTS[n]; mask = df[sp["label_column"]].notna()
        lab[mask.to_numpy(), j] = sp["label_fn"](df.loc[mask, sp["label_column"]]).to_numpy()
    keep = np.isfinite(lab).any(axis=1)
    df = df.loc[keep].reset_index(drop=True); lab = lab[keep]
    print(f"[endpoint] {len(df)} unique ECGs to score")

    raw_path = out / "raw_predictions.npz"
    if raw_path.exists():
        raw = np.load(raw_path, allow_pickle=True); preds = raw["preds"]; lab = raw["labels"]; names = raw["endpoints"].tolist()
        print("[endpoint] loaded cached preds")
    else:
        model, tokenizer = load_model(args.checkpoint, args.device)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = tokenizer.encode("No", add_special_tokens=False)[0]
        pids, pmask = pretokenize(tokenizer, [ENDPOINTS[n]["question"] for n in names])
        preds = np.full_like(lab, np.nan, dtype=np.float32)
        for i, row in tqdm(df.iterrows(), total=len(df), desc="P(Yes)"):
            ecg = load_ecg_signal(row["waveform_path_psa"])
            preds[i] = get_p_yes(model, ecg, pids, pmask, yes_id, no_id, args.device, args.batch_size)
        np.savez_compressed(raw_path, preds=preds, labels=lab, endpoints=np.array(names, dtype=object),
                            waveform_paths=df["waveform_path_psa"].to_numpy(dtype=object))

    rng = np.random.default_rng(SEED)
    results = {"checkpoint": args.checkpoint, "endpoints": {}}
    lines = ["| Endpoint | n | Pos | Neg | AUROC (95% CI) | AUPRC (95% CI) |", "|---|---:|---:|---:|---|---|"]
    for j, n in enumerate(names):
        mask = np.isfinite(lab[:, j]); y = lab[mask, j].astype(int); s = preds[mask, j]
        m = point_metrics(y, s); m["ci_95"] = bootstrap_ci(y, s, rng)
        m["n"] = int(mask.sum()); m["n_positive"] = int(y.sum()); m["n_negative"] = int(len(y)-y.sum())
        m["label"] = ENDPOINTS[n]["label"]
        results["endpoints"][n] = m
        ci = m["ci_95"]
        lines.append(f"| {m['label']} | {m['n']} | {m['n_positive']} | {m['n_negative']} | "
                     f"{m['auroc']:.3f} ({ci['auroc'][0]:.3f}-{ci['auroc'][1]:.3f}) | "
                     f"{m['auprc']:.3f} ({ci['auprc'][0]:.3f}-{ci['auprc'][1]:.3f}) |")
    (out / f"endpoint_pyes_{args.tag}_metrics.json").write_text(json.dumps(results, indent=2))
    (out / f"endpoint_pyes_{args.tag}_metrics.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
