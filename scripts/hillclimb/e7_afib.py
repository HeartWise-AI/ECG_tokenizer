"""Compare AFib answer vocabularies in one frozen CPU pass per validation question."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from scripts.hillclimb import e1_decoding_readout as e1
from scripts.hillclimb import e1_score as score
from scripts.hillclimb.locked_e4 import DIGEST, WEIGHTS
from utils.ecg_waveform import load_ecg_waveform

DATA = Path(score.DATA)
RUN = DATA / "runs/E7_afib"
WORDS = ("Low", "Moderate", "Yes", "No")


def margins(logits):
    low, moderate, yes, no = logits.T
    return {"control": yes - no, "matched_words": np.logaddexp(moderate, yes) - low}


def read(split):
    path = DATA / f"mhi_val_{split}_benchfmt_qa_v1.parquet"
    frame = pd.read_parquet(
        path,
        columns=["waveform_name", "waveform_path_psa", "prompt", "afib_label_5y"],
        filters=[("prompt_category", "==", "afib_risk")],
    )
    if not frame.waveform_name.is_unique or frame.isna().any().any():
        raise ValueError("Incomplete AFib split")
    return frame.reset_index(drop=True)


@torch.inference_mode()
def forward(model, tok, frame, smoke):
    ids = [tok.encode(w, add_special_tokens=False) for w in WORDS]
    if any(len(x) != 1 for x in ids):
        raise ValueError("Expected single-token answers")
    keep = [x[0] for x in ids]
    result = np.full((len(frame), len(keep)), np.nan)
    done = 0
    for prompt, group in frame.groupby("prompt"):
        tokens, mask = e1.pretokenize(tok, [prompt])
        for start in range(0, len(group), 8):
            batch = group.iloc[start : start + 8]
            n = len(batch)
            try:
                waves = np.stack(
                    [load_ecg_waveform(p) for p in batch.waveform_path_psa]
                )
            except (OSError, ValueError, RuntimeError):
                raise ValueError("Failed to load validation signals") from None
            x = torch.from_numpy(waves)
            z, indices, _ = model.quantizer(model.encoder(x))
            codes = model._extract_primary_codes(
                indices, model.num_codebooks_kept, model.codebook_offset
            )
            dec = model.decoder
            emb, attn, _ = dec._prepare_inputs_for_generation(
                tokens.repeat(n, 1),
                mask.repeat(n, 1),
                z,
                codes,
                detach_soft_prompts=True,
            )
            if not attn[:, -1].all():
                raise ValueError("Unexpected padded answer position")
            emb = emb.to(dec.llm_model.get_input_embeddings().weight.dtype)
            out = dec.llm_model(
                inputs_embeds=emb,
                attention_mask=attn,
                logits_to_keep=1,
                use_cache=False,
                return_dict=True,
            )
            values = out.logits[:, -1, keep].float().cpu()
            if not done:
                single = e1.answer_logits(
                    model, tok, x[:1], prompt, torch.empty(0, dtype=torch.long), "cpu"
                )
                gap = (values[0] - single[0, keep]).abs().max().item()
                print("First-batch max absolute logit difference", gap, flush=True)
                if gap > 0.25 or values[0].argmax() != single[0, keep].argmax():
                    raise ValueError("Batch parity failed")
                if smoke:
                    return values.numpy()
            result[batch.index] = values.numpy()
            done += n
            if done % 128 < n or done == len(frame):
                print(f"Processed {done}/{len(frame)}", flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Incomplete scores")
    return result


def written(name, frame, y):
    data = score.read_jsonl(DATA / "runs" / name / "gen_A1.jsonl")
    text = (
        data[data.prompt_category == "afib_risk"]
        .set_index("waveform_name")
        .text.reindex(frame.waveform_name)
    )
    if text.isna().any():
        raise ValueError("Missing written answers")
    return score.text_readout("afib_5y", text.values, y)


def evaluate(fit, val, logits):
    fy, y = [f.afib_label_5y.astype(str).eq("True").to_numpy(int) for f in (fit, val)]
    fm, vm = margins(logits[: len(fit)]), margins(logits[len(fit) :])
    arms = {
        "published": written("E1_e4dw86nh/eval", val, y),
        "cycle3": written("E4_chain/cycle3", val, y),
    }
    agreement = float(np.mean(logits[len(fit) :, :3].argmax(1) == arms["cycle3"][1]))
    if agreement < 0.95:
        raise ValueError("Reproduction below the preregistered threshold")
    result = {
        "n": len(y),
        "positives": int(y.sum()),
        "n_fit": len(fy),
        "agreement": agreement,
        "checkpoint_sha256": DIGEST,
        "calibration": {},
        "arms": {},
        "paired": {},
    }
    for name in fm:
        a, b, t = score.platt_youden(fm[name], fy)
        prob = expit(a * vm[name] + b)
        arms[name] = (prob >= t, prob)
        result["calibration"][name] = [a, b, t]
    for name, (pred, s) in arms.items():
        se, sp, ba = score.sens_spec(y, pred)
        result["arms"][name] = {
            "sensitivity": se,
            "specificity": sp,
            "balanced_accuracy": ba,
            "auroc": score.auroc(y, s),
        }
    for base in ("cycle3", "control", "published"):

        def delta(i, ref=base):
            return (
                score.sens_spec(y[i], arms["matched_words"][0][i])[2]
                - score.sens_spec(y[i], arms[ref][0][i])[2]
            )

        result["paired"][base] = [
            float(x) for x in score.boot(np.arange(len(y)), delta)
        ]
    d = result["paired"]
    passed = (
        all(d[k][0] >= 0.020 and d[k][1] > 0 for k in ("cycle3", "control"))
        and d["published"][0] >= 0
    )
    result["decision"] = "go" if passed else "stop" if d["cycle3"][0] <= 0 else "same"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    fit, val = read("fit"), read("eval")
    if (len(fit), len(val)) != (2482, 2498) or set(fit.waveform_name) & set(
        val.waveform_name
    ):
        raise ValueError("Unexpected validation split")
    if e1.sha256(WEIGHTS) != DIGEST:
        raise ValueError("Unexpected checkpoint")
    model, tok, _ = e1.load_model(WEIGHTS, torch.device("cpu"))
    logits = forward(model, tok, pd.concat([fit, val], ignore_index=True), args.smoke)
    if args.smoke:
        print("E7_SMOKE_DONE")
        return
    result = evaluate(fit, val, logits)
    with (RUN / "results.json").open("x") as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(json.dumps(result), flush=True)
    print("E7_DONE")


if __name__ == "__main__":
    main()
