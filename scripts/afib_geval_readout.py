#!/usr/bin/env python3
"""G-Eval-style AFib readout check (Sep 20 2026). Frozen model, no training.

The deployed P(Yes) readout scores logit(Yes) - logit(No) on eval paraphrases that end "Answer Yes or No."
But the afib_risk TRAINING answers are "Low ..." (label 0) / "Moderate ..." / "Yes ..." (label 1) — the model
never emits "No" for this question, and the training questions never say "Answer Yes or No". This script reads
the full next-token distribution at the answer position and compares:
  s_cur   = mean_p [ logit(Yes) - logit(No) ]                       on the 4 eval paraphrases  (current readout)
  s_trainYN = same margin on the 5 training questions
  s_lowmod = mean_p [ logP(Yes) - logsumexp(logP(Low), logP(Moderate)) ]  (vocabulary-matched 2-way)
  s_geval = mean_p  E[v] = sum_k p_k v_k,  v = {Low 0, No 0, Moderate 0.5, Yes 1},
            p_k = logsumexp over surface variants (Yes/ Yes/yes/YES ...), renormalised over the label set
AUROC + 2000-bootstrap CI, paired dAUROC vs s_cur. Diagnostics: label-set probability coverage, top-1 label.
"""
from __future__ import annotations
import argparse, json, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/volume/ECG_tokenizer")
from scripts.binary_auroc_eval import load_ecg_signal, load_model
from scripts.evaluate_endpoint_pyes_calibrated import pretokenize
from utils.endpoint_contract import ENDPOINT_PROMPT_CONTRACT

TRAIN_QS = ["What is the patient's risk of developing atrial fibrillation?",
            "Will this patient develop atrial fibrillation in the future?",
            "What is the likelihood of developing AFib in the next 2-5 years?",
            "What is the patient's future AFib risk?",
            "Is this patient at risk for incident AFib?"]
EVAL_QS = list(ENDPOINT_PROMPT_CONTRACT["incident_afib_5y"]["questions"])
LABELS = {"Yes": ["Yes", " Yes", "yes", "YES"], "No": ["No", " No", "no", "NO"],
          "Low": ["Low", " Low", "low", "LOW"], "Moderate": ["Moderate", " Moderate", "moderate", "MODERATE"],
          "High": ["High", " High", "high", "HIGH"]}
VALUE = {"Low": 0.0, "No": 0.0, "Moderate": 0.5, "Yes": 1.0, "High": 1.0}

@torch.no_grad()
def last_logits(model, ecg, prompt_ids, prompt_mask, device):
    ecg = ecg.to(device=device, dtype=torch.float32)
    features = model.encoder(ecg); quantized, indices, _ = model.quantizer(features)
    codes = model._extract_primary_codes(indices, model.num_codebooks_kept, model.codebook_offset)
    dec = model.decoder; bsz = prompt_ids.size(0)
    q_feat = quantized.expand(bsz, -1, -1)
    q_codes = codes.expand(bsz, -1) if codes.dim() == 2 else codes.expand(bsz, -1, -1)
    inputs_embeds, attn_mask, _ = dec._prepare_inputs_for_generation(
        prompt_ids.to(device), prompt_mask.to(device), q_feat, q_codes, detach_soft_prompts=True)
    md = dec.llm_model.get_input_embeddings().weight.dtype
    out = dec.llm_model(inputs_embeds=inputs_embeds.to(md), attention_mask=attn_mask, return_dict=True)
    res = []
    for b in range(bsz):
        sl = int(attn_mask[b].sum().item()); res.append(torch.log_softmax(out.logits[b, sl - 1, :].float(), -1).cpu())
    return torch.stack(res)  # [P, V] log-probs

def boot_auroc(y, s, rng, n=2000):
    idx = rng.integers(0, len(y), (n, len(y))); vals = []
    for i in idx:
        if y[i].min() == y[i].max(): continue
        vals.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

def paired_delta(y, a, b, rng, n=2000):
    idx = rng.integers(0, len(y), (n, len(y))); d = []
    for i in idx:
        if y[i].min() == y[i].max(): continue
        d.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--checkpoint", required=True); ap.add_argument("--device", default="cuda:2")
    ap.add_argument("--parquet", default="/volume/ECG_tokenizer/output/combined_test_qa_m25k_h25k.REGEN.parquet")
    ap.add_argument("--out", required=True); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    df = pd.read_parquet(a.parquet); df = df[df.prompt_category == "afib_risk"].drop_duplicates("waveform_path_psa").reset_index(drop=True)
    if a.limit: df = df.iloc[:a.limit]
    y = df.afib_label_5y.astype(bool).astype(int).values; print(f"[afib-geval] n={len(df)} pos={y.sum()}")
    model, tokenizer = load_model(a.checkpoint, a.device); model.eval()
    ids = {k: [tokenizer.encode(v, add_special_tokens=False) for v in vs] for k, vs in LABELS.items()}
    # multi-token surface forms (e.g. "MODERATE" -> 2 ids) cannot be read from one next-token distribution; drop them
    ids = {k: [t[0] for t in v if len(t) == 1] for k, v in ids.items()}
    for k, v in ids.items(): assert v, f"no single-token surface form for {k}"
    print("[afib-geval] label ids", ids)
    qs = TRAIN_QS + EVAL_QS; P = len(qs); pid, pmask = pretokenize(tokenizer, qs)
    keep = sorted({i for v in ids.values() for i in v}); col = {t: j for j, t in enumerate(keep)}
    LP = np.zeros((len(df), P, len(keep)), dtype=np.float32); CANON = np.zeros((len(df), P, 2), dtype=np.float32)
    for i, path in enumerate(df.waveform_path_psa.astype(str)):
        lp = last_logits(model, load_ecg_signal(path), pid, pmask, a.device)
        LP[i] = lp[:, keep].numpy()
        CANON[i, :, 0] = lp[:, ids["Yes"][0]].numpy(); CANON[i, :, 1] = lp[:, ids["No"][0]].numpy()
        if i % 200 == 0: print(f"  {i}/{len(df)}", flush=True)
    np.savez_compressed(a.out.replace(".json", "_logprobs.npz"), LP=LP, CANON=CANON, keep=np.array(keep), y=y, prompts=np.array(qs),
                        waveform_paths=df.waveform_path_psa.astype(str).values)
    tr, ev = slice(0, len(TRAIN_QS)), slice(len(TRAIN_QS), P)
    def lse(block, name):  # logsumexp over surface variants -> [N,P]
        cols = [col[t] for t in ids[name]]; return np.logaddexp.reduce(block[:, :, cols], axis=2)
    agg = {n: lse(LP, n) for n in LABELS}                       # [N,P] each
    s_cur = (CANON[:, ev, 0] - CANON[:, ev, 1]).mean(1)          # canonical Yes-No margin, eval paraphrases
    s_trainYN = (CANON[:, tr, 0] - CANON[:, tr, 1]).mean(1)
    s_lowmod = (agg["Yes"][:, tr] - np.logaddexp(agg["Low"][:, tr], agg["Moderate"][:, tr])).mean(1)
    s_lowmod_ev = (agg["Yes"][:, ev] - np.logaddexp(agg["Low"][:, ev], agg["Moderate"][:, ev])).mean(1)
    stack = np.stack([agg[n] for n in LABELS], -1)               # [N,P,K]
    cover = np.exp(np.logaddexp.reduce(stack, axis=2))           # prob mass on the label set
    p = np.exp(stack - np.logaddexp.reduce(stack, axis=2, keepdims=True)); vals = np.array([VALUE[n] for n in LABELS])
    geval = (p * vals).sum(-1)                                   # [N,P]
    s_geval, s_geval_ev = geval[:, tr].mean(1), geval[:, ev].mean(1)
    top1 = np.array(list(LABELS))[stack.argmax(-1)]
    rng = np.random.default_rng(0); res = {"n": int(len(y)), "pos": int(y.sum()), "checkpoint": a.checkpoint, "scores": {}}
    for name, s in [("current: Yes-No margin, eval 'Answer Yes or No' paraphrases", s_cur), ("Yes-No margin, training questions", s_trainYN),
                    ("Yes vs {Low,Moderate}, training questions", s_lowmod), ("Yes vs {Low,Moderate}, eval paraphrases", s_lowmod_ev),
                    ("G-Eval E[v] Low0/Mod.5/Yes1, training questions", s_geval), ("G-Eval E[v], eval paraphrases", s_geval_ev)]:
        au = roc_auc_score(y, s); lo, hi = boot_auroc(y, s, rng); d, dlo, dhi = paired_delta(y, s_cur, s, rng)
        res["scores"][name] = {"auroc": au, "ci": [lo, hi], "delta_vs_current": d, "delta_ci": [dlo, dhi]}
        print(f"{name:62s} AUROC {au:.2f} ({lo:.2f}-{hi:.2f})  d vs current {d:+.3f} ({dlo:+.3f},{dhi:+.3f})")
    res["diagnostics"] = {"label_set_coverage_train_q": float(cover[:, tr].mean()), "label_set_coverage_eval_q": float(cover[:, ev].mean()),
                          "top1_train_q": {k: int(v) for k, v in zip(*np.unique(top1[:, tr], return_counts=True))},
                          "top1_eval_q": {k: int(v) for k, v in zip(*np.unique(top1[:, ev], return_counts=True))},
                          "mean_p_yes_2way_eval": float(np.mean(1 / (1 + np.exp(-s_cur))))}
    print(json.dumps(res["diagnostics"], indent=1)); json.dump(res, open(a.out, "w"), indent=2); print("[afib-geval] saved", a.out)

if __name__ == "__main__": main()
