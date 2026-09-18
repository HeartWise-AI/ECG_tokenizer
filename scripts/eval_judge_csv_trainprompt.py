#!/usr/bin/env python3
"""Decoder-agnostic judge-CSV eval harness.

Generates open-ended answers for a fixed subset parquet using whatever decoder the
checkpoint was trained with (MedGemma OR Qwen) — prompting is built by the real
``ECGClinicalReportDataset`` so the chat template matches training exactly. Writes a
self-contained CSV that ``LLM_JUDGE/judge_eval.py --csv`` consumes directly.

Why not rlvr_eval_subset.py: that harness hard-codes the MedGemma ``<start_of_turn>`` /
``<start_of_image>`` prompt, which is wrong for the Qwen decoder (native chat template,
no image token, ECG injected as a continuous prefix). Driving the dataset avoids that.

Usage:
    PYTHONPATH=/volume/ECG_tokenizer python scripts/eval_judge_csv.py \
        --checkpoint .../best_model.pt \
        --subset_parquet analysis/rlvr_eval/eval_subset_50per_cat.parquet \
        --output_csv analysis/qwen_vs_medgemma/qwen_gen.csv \
        --device cuda:0 --batch_size 16 --max_new_tokens 96
"""

import argparse
import re
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _strip_think(text: str) -> str:
    """Remove Qwen3 empty/standalone reasoning blocks; harmless for MedGemma."""
    return _THINK_RE.sub("", text).strip()


def _build_generation_kwargs(cfg, tokenizer, max_new_tokens: int) -> dict:
    """Mirror runners/llm_finetuning_runner.py:_build_generation_kwargs so each model
    generates with the same config its own validation used (esp. repetition controls)."""
    gk = dict(getattr(cfg, "default_generation_kwargs", {}) or {})
    gk["max_new_tokens"] = max_new_tokens
    gk.setdefault("no_repeat_ngram_size", 5)
    gk.setdefault("repetition_penalty", 1.1)
    gk.setdefault("pad_token_id", tokenizer.pad_token_id)
    eos_ids = [tokenizer.eos_token_id]
    try:
        eot = tokenizer.convert_tokens_to_ids("<end_of_turn>")
        if isinstance(eot, int) and eot > 0:
            eos_ids.append(eot)
    except Exception:
        pass
    gk.setdefault("eos_token_id", eos_ids)
    return gk

# load_model carries the tokenizer shims + correct (Qwen-aware) wrapper reconstruction.
from rlvr_eval_subset import load_model  # type: ignore
from data.ecg_clinical_report_dataset import ECGClinicalReportDataset, custom_collate_fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--subset_parquet", required=True)
    ap.add_argument("--output_csv", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=96)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--force_json", action="store_true", help="enable the decoder's JsonMustCloseProcessor (EOS blocked while braces are unbalanced), min_tokens_guard 16 — the decoder's own json profile")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    del ckpt  # free; load_model re-reads the file

    medgemma_style = bool(getattr(cfg, "medgemma_prompt_style", True))
    prompt_col = getattr(cfg, "prompt_column", "prompt")
    answer_col = getattr(cfg, "answer_column", "generated_answer")
    category_col = getattr(cfg, "category_column", "prompt_category")
    signal_col = getattr(cfg, "signal_path_column", "waveform_path_psa")
    max_len = int(getattr(cfg, "max_token_length", 640))
    wav_len = int(getattr(cfg, "ecg_waveform_length", 2500))
    n_leads = int(getattr(cfg, "ecg_num_leads", 12))
    messages_col = getattr(cfg, "messages_column", None)

    print(f"[eval] decoder={getattr(cfg, 'decoder_name', '?')} "
          f"hf={getattr(cfg, 'huggingface_model_name', '?')} medgemma_style={medgemma_style}")

    model, tokenizer = load_model(args.checkpoint, args.device)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    gen_kwargs = _build_generation_kwargs(cfg, tokenizer, args.max_new_tokens)
    if args.force_json:
        gen_kwargs["force_json"] = True; gen_kwargs["min_tokens_guard"] = 16
    print(f"[eval] generation kwargs: {gen_kwargs}")

    dataset = ECGClinicalReportDataset(
        dataset_path=args.subset_parquet,
        signal_path_column=signal_col,
        ecg_waveform_length=wav_len,
        ecg_num_leads=n_leads,
        tokenizer=tokenizer,
        max_length=max_len,
        instruct_mode=bool(getattr(cfg, "instruct_mode", True)),
        num_ecg_tokens=int(getattr(cfg, "num_ecg_tokens", 0)),
        ecg_token_start_id=getattr(cfg, "ecg_token_start_id", None),
        prompt_column=prompt_col,
        answer_column=answer_col,
        category_column=category_col,
        prefix_tuning=False,
        medgemma_prompt_style=medgemma_style,
        messages_column=messages_col,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=custom_collate_fn,
        pin_memory=True,
    )

    rows = []
    n_done = 0
    for batch in loader:
        cats = batch.get("prompt_category")
        signal = batch["signal"].to(device=args.device, dtype=torch.float32)
        pids = batch["prompt_input_ids"].to(args.device)
        pmask = batch["prompt_attention_mask"].to(args.device)
        with torch.no_grad():
            gen_ids = model.generate_report_with_question(
                x=signal,
                prompt_input_ids=pids,
                prompt_attention_mask=pmask,
                max_token_length=max_len,
                **gen_kwargs,
            )
        for i in range(gen_ids.size(0)):
            gen = _strip_think(tokenizer.decode(gen_ids[i], skip_special_tokens=True))
            rows.append({
                "waveform_name": batch["waveform_name"][i],
                "waveform_path": "",
                "question": batch["prompt_text"][i],
                "generation": gen,
                "ground_truth": batch["answer_text"][i],
                "prompt_category": cats[i] if cats is not None else "unknown",
            })
        n_done += gen_ids.size(0)
        print(f"[eval] {n_done} rows", flush=True)

    out = Path(args.output_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[eval] wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
