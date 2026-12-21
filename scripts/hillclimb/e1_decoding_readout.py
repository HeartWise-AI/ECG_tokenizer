"""E1 runner: decoding arms and readout scores of a frozen DeepECG-Tok checkpoint on a benchmark-format
question-answer file (see experiments/hillclimb/prereg/2026-12-21_E1_decoding_readout.md).

It only writes raw outputs; scoring is a separate step (scripts/hillclimb/e1_score.py).

  gen_A0.jsonl   published decoding: the code path of inference/generate_all_qa_pairs.py (greedy, 96 new tokens,
                 repetition penalty 1.1, no repeated 5-grams)
  gen_A1.jsonl   no repetition penalty, no n-gram ban, 256 new tokens for the JSON question
  readout.jsonl  per outcome question, from teacher-forced passes of the same model:
                   lvef     digit probabilities at the tens and units position of the number in the A1 answer
                   margin   logit(Yes) - logit(No) for the Yes/No questions of utils/endpoint_contract.py
                            (lvef_lte_40, incident_afib_5y, acute_coronary_occlusion, shd), each paraphrase

Each file is appended row by row and the run resumes where it stopped. Long runs go in tmux with a log.

Usage:
  python scripts/hillclimb/e1_decoding_readout.py --qa QA.parquet --out-dir DIR --device 1 \
      [--arms A0,A1] [--readouts lvef,margin] [--only-outcomes] [--shard 0 --of 2] [--smoke 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from inference.generate_all_qa_pairs import generate_answer, load_ecg_waveform, load_model  # noqa: E402
from scripts.evaluate_endpoint_pyes_calibrated import build_prompt_text, get_margins, pretokenize  # noqa: E402
from utils.endpoint_contract import ENDPOINT_PROMPT_CONTRACT  # noqa: E402

CHECKPOINT = "/media/data1/models/ECG_Tokenizer/e4dw86nh_20251220-232839/best_model.pt"
REFERENCE_CSV = "/media/data1/models/ECG_Tokenizer/e4dw86nh_20251220-232839/inference_best_full.csv"
PUBLISHED = {"no_repeat_ngram_size": 5, "repetition_penalty": 1.1}
ARM_OVERRIDES = {"A1": {"no_repeat_ngram_size": 0, "repetition_penalty": 1.0}}
NEW_TOKENS, JSON_NEW_TOKENS = 96, 256
OUTCOME_CATEGORIES = ("lvef", "structural_heart_disease", "acs_severity", "afib_risk", "culprit_artery")
MARGIN_ENDPOINTS = {  # endpoint -> column that must be present for the ECG
    "lvef_lte_40": "deepecho_Visually_Estimated_EF",
    "incident_afib_5y": "afib_label_5y",
    "acute_coronary_occlusion": "acs_condition_severity",
    "shd": "echonext_shd",
}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def eos_ids(tokenizer) -> list[int]:
    ids = [tokenizer.eos_token_id]
    eot = tokenizer.convert_tokens_to_ids("<end_of_turn>")
    if isinstance(eot, int) and eot > 0:
        ids.append(eot)
    return ids


@torch.no_grad()
def generate(model, tokenizer, ecg, question, device, config, overrides, max_new_tokens):
    """Same call as inference.generate_all_qa_pairs.generate_answer, with explicit decoding settings.
    Returns (text, new token ids)."""
    enc = tokenizer(build_prompt_text(question), add_special_tokens=True, return_tensors="pt")
    kw = dict(getattr(config, "default_generation_kwargs", {}) or {})
    kw["max_new_tokens"] = max_new_tokens
    kw.update(overrides)
    kw["eos_token_id"] = eos_ids(tokenizer)
    kw["pad_token_id"] = tokenizer.pad_token_id
    ids = model.generate_report(
        x=ecg,
        prompt_input_ids=enc.input_ids.to(device),
        prompt_attention_mask=enc.attention_mask.to(device),
        max_token_length=int(getattr(config, "max_token_length", 640)),
        **kw,
    )[0]
    return tokenizer.decode(ids, skip_special_tokens=True), ids


@torch.no_grad()
def answer_logits(model, tokenizer, ecg, question, answer_ids, device):
    """Logits of every answer position given the prompt and the answer so far (teacher forcing).
    Row i is the distribution of answer token i; there are len(answer_ids) + 1 rows."""
    enc = tokenizer(build_prompt_text(question), add_special_tokens=True, return_tensors="pt")
    ecg = ecg.to(device=device, dtype=torch.float32)
    features = model.encoder(ecg)
    quantized, indices, _ = model.quantizer(features)
    codes = model._extract_primary_codes(indices, model.num_codebooks_kept, model.codebook_offset)
    dec = model.decoder
    extra = {"continuous_features": features} if getattr(model, "use_continuous_features", False) else {}
    emb, attn, _ = dec._prepare_inputs_for_generation(
        enc.input_ids.to(device), enc.attention_mask.to(device), quantized, codes, detach_soft_prompts=True, **extra
    )
    layer = dec.llm_model.get_input_embeddings()
    dtype = layer.weight.dtype
    n = int(answer_ids.numel())
    if n:
        ans = layer(answer_ids.view(1, -1).to(emb.device))
        emb = torch.cat([emb.to(dtype), ans.to(dtype)], dim=1)
        attn = torch.cat([attn, torch.ones((1, n), dtype=attn.dtype, device=attn.device)], dim=1)
    out = dec.llm_model(inputs_embeds=emb.to(dtype), attention_mask=attn, return_dict=True)
    start = emb.size(1) - n - 1
    return out.logits[0, start:, :].float()


def digit_token_ids(tokenizer) -> list[list[int]]:
    """Token ids that stand for each single digit 0-9 (with or without the leading-space marker)."""
    table = [[] for _ in range(10)]
    for tid, tok in enumerate(tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))):
        t = (tok or "").replace("\u2581", "").strip()
        if len(t) == 1 and t in "0123456789" and len(tok) <= 2:
            table[int(t)].append(tid)
    assert all(table), "a digit has no token"
    return table


def lvef_digits(tokenizer, digits, logits, ids):
    """Digit probabilities at the first number of the answer. Returns None when the answer has no digit."""
    flat = {tid: d for d, tids in enumerate(digits) for tid in tids}
    toks = [int(t) for t in ids.tolist()]
    pos = next((i for i, t in enumerate(toks) if t in flat), None)
    if pos is None:
        return None
    out = {"first_digit_pos": pos, "written": []}
    for k, name in ((pos, "p_first"), (pos + 1, "p_second")):
        if k >= len(toks) or toks[k] not in flat:
            break
        p = torch.softmax(logits[k], dim=-1)
        mass = [float(p[tids].sum()) for tids in digits]
        out[name] = [round(m / max(sum(mass), 1e-12), 6) for m in mass]
        out[name + "_digit_mass"] = round(sum(mass), 6)
        out["written"].append(flat[toks[k]])
    out["third_is_digit"] = bool(pos + 2 < len(toks) and toks[pos + 2] in flat)
    return out


def reference_check(model, tokenizer, config, device, csv_path: str, n: int) -> float:
    """Environment check: regenerate n stored answers of the checkpoint (MIMIC rows only, which are not part of
    DeepECG-Bench) with the published code path and return the share of identical texts."""
    ref = pd.read_csv(csv_path)
    ref = ref[ref.waveform_path.astype(str).str.contains("MIMIC", case=False)]
    ref = ref.groupby("prompt_category", group_keys=False).apply(lambda g: g.sample(min(len(g), 4), random_state=0))
    ref = ref.sample(min(n, len(ref)), random_state=0)
    same, by_cat = 0, {}
    for row in ref.itertuples(index=False):
        wave = load_ecg_waveform(row.waveform_path)
        ecg = torch.from_numpy(wave.astype(np.float32)).T.unsqueeze(0).to(device)
        text = generate_answer(model, tokenizer, ecg, row.question, device, config)
        ok = text.strip() == str(row.generation).strip()
        same += int(ok)
        hit = by_cat.setdefault(row.prompt_category, [0, 0])
        hit[0] += int(ok)
        hit[1] += 1
    share = same / max(len(ref), 1)
    print(f"[e1] reference check: {same}/{len(ref)} stored answers reproduced exactly ({share:.2f}); by question type "
          + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in sorted(by_cat.items())), flush=True)
    return share


class Sink:
    """Append-only JSON-lines file with the set of keys already written (for resuming)."""

    def __init__(self, path: str, key_fields: tuple[str, ...]):
        self.path, self.key_fields, self.done = path, key_fields, set()
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    self.done.add(tuple(r[k] for k in key_fields))
        self.f = open(path, "a")

    def has(self, *key) -> bool:
        return tuple(key) in self.done

    def write(self, record: dict) -> None:
        self.f.write(json.dumps(record) + "\n")
        self.f.flush()
        self.done.add(tuple(record[k] for k in self.key_fields))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--checkpoint", default=CHECKPOINT)
    ap.add_argument("--device", default="0", help="GPU index, or 'cpu'")
    ap.add_argument("--arms", default="A0,A1")
    ap.add_argument("--readouts", default="lvef,margin")
    ap.add_argument("--only-outcomes", action="store_true", help="generate only the outcome questions")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--smoke", type=int, default=0, help="run this many ECGs, check the A0 code path, write to out-dir/smoke")
    ap.add_argument("--token-cap", type=int, default=0, help="smoke only: cap on new tokens, to make a CPU run short")
    ap.add_argument("--reference-csv", default=REFERENCE_CSV, help="stored generations of the checkpoint (original environment)")
    ap.add_argument("--reference-n", type=int, default=0, help="smoke only: regenerate this many stored MIMIC answers and compare")
    ap.add_argument("--reference-min-match", type=float, default=0.9)
    a = ap.parse_args()

    arms = [x for x in a.arms.split(",") if x]
    readouts = [x for x in a.readouts.split(",") if x]
    out_dir = os.path.join(a.out_dir, "smoke") if a.smoke else a.out_dir
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cpu" if a.device == "cpu" else f"cuda:{a.device}")

    qa = pd.read_parquet(a.qa)
    names = sorted(qa.waveform_name.unique())
    names = [n for i, n in enumerate(names) if i % a.of == a.shard]
    if a.smoke:
        with_outcome = qa[qa.prompt_category.isin(("lvef", "acs_severity"))].waveform_name.unique()
        names = [n for n in names if n in set(with_outcome)][: a.smoke]
    qa = qa[qa.waveform_name.isin(set(names))]
    if a.only_outcomes:
        qa = qa[qa.prompt_category.isin(OUTCOME_CATEGORIES)]
    print(f"[e1] {len(names):,} ECGs, {len(qa):,} questions, arms {arms}, readouts {readouts}, device {device}", flush=True)

    meta = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "args": vars(a),
        "qa_sha256": sha256(a.qa),
        "checkpoint_sha256": sha256(a.checkpoint),
        "git_commit": subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "torch": torch.__version__,
        "published_decoding": {**PUBLISHED, "max_new_tokens": NEW_TOKENS},
        "arm_overrides": ARM_OVERRIDES,
        "json_new_tokens_A1": JSON_NEW_TOKENS,
    }
    with open(os.path.join(out_dir, f"run_meta_shard{a.shard}of{a.of}.json"), "w") as f:
        json.dump(meta, f, indent=1)

    model, tokenizer, config = load_model(a.checkpoint, device)
    digits = digit_token_ids(tokenizer)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    margin_prompts = {e: pretokenize(tokenizer, list(ENDPOINT_PROMPT_CONTRACT[e]["questions"])) for e in MARGIN_ENDPOINTS}

    ref_share = None
    if a.smoke and a.reference_n:
        ref_share = reference_check(model, tokenizer, config, device, a.reference_csv, a.reference_n)

    sinks = {arm: Sink(os.path.join(out_dir, f"gen_{arm}.jsonl"), ("waveform_name", "prompt_category")) for arm in arms}
    ro = Sink(os.path.join(out_dir, "readout.jsonl"), ("waveform_name", "kind", "name"))
    cap = (lambda n: min(n, a.token_cap)) if (a.smoke and a.token_cap) else (lambda n: n)

    t0, n_gen, mismatches, checked = time.time(), 0, 0, 0
    for i, (name, rows) in enumerate(qa.groupby("waveform_name", sort=True)):
        first = rows.iloc[0]
        wave = load_ecg_waveform(first.waveform_path_psa)
        if wave is None:
            print(f"[e1] waveform not loaded for ECG index {i}", flush=True)
            continue
        ecg = torch.from_numpy(wave.astype(np.float32)).T.unsqueeze(0).to(device)
        for row in rows.itertuples(index=False):
            cat, question = row.prompt_category, row.prompt
            is_json = cat == "json_interpretation"
            a1_ids = None
            for arm in arms:
                if sinks[arm].has(name, cat):
                    continue
                if arm == "A0":
                    if a.smoke and a.token_cap:
                        text, ids = generate(model, tokenizer, ecg, question, device, config, PUBLISHED, cap(NEW_TOKENS))
                    else:
                        text = generate_answer(model, tokenizer, ecg, question, device, config)
                        ids = None
                        if a.smoke:  # the explicit call must reproduce the published code path
                            mine, _ = generate(model, tokenizer, ecg, question, device, config, PUBLISHED, NEW_TOKENS)
                            checked += 1
                            mismatches += int(mine != text)
                else:
                    text, ids = generate(
                        model, tokenizer, ecg, question, device, config, ARM_OVERRIDES[arm],
                        cap(JSON_NEW_TOKENS if is_json else NEW_TOKENS),
                    )
                    if arm == "A1":
                        a1_ids = ids
                sinks[arm].write({"waveform_name": name, "prompt_category": cat, "text": text,
                                  "n_new_tokens": None if ids is None else int(ids.numel())})
                n_gen += 1
            if cat == "lvef" and "lvef" in readouts and not ro.has(name, "lvef", "digits"):
                if a1_ids is None:  # resumed run: regenerate the A1 answer to get its token ids
                    _, a1_ids = generate(model, tokenizer, ecg, question, device, config, ARM_OVERRIDES["A1"], cap(NEW_TOKENS))
                keep = a1_ids[~torch.isin(a1_ids.cpu(), torch.tensor(eos_ids(tokenizer) + [tokenizer.pad_token_id]))].cpu()
                logits = answer_logits(model, tokenizer, ecg, question, keep, device)
                rec = lvef_digits(tokenizer, digits, logits.cpu(), keep) or {"first_digit_pos": None}
                ro.write({"waveform_name": name, "kind": "lvef", "name": "digits", **rec})
        if "margin" in readouts:
            for endpoint, column in MARGIN_ENDPOINTS.items():
                if pd.isna(getattr(first, column, None)) or ro.has(name, "margin", endpoint):
                    continue
                p_ids, p_mask = margin_prompts[endpoint]
                m = get_margins(model, ecg, p_ids, p_mask, yes_id, no_id, device, batch_size=4)
                ro.write({"waveform_name": name, "kind": "margin", "name": endpoint, "margins": [round(float(x), 5) for x in m]})
        if (i + 1) % 25 == 0 or a.smoke:
            el = time.time() - t0
            print(f"[e1] {i + 1:,}/{len(names):,} ECGs, {n_gen:,} generations, {el / 60:.1f} min, "
                  f"{el / max(n_gen, 1):.2f} s per generation", flush=True)
    if a.smoke:
        ok = mismatches == 0 and (ref_share is None or ref_share >= a.reference_min_match)
        print(f"[e1] smoke: explicit A0 call equals the published code path in {checked - mismatches}/{checked} answers")
        print("E1_SMOKE_OK" if ok else "E1_SMOKE_FAILED", flush=True)
        return 0 if ok else 1
    print("E1_RUN_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
