"""Linear-probe the SigLIP Phase-1 BRIDGE representation on ECG endpoints + 77 patterns.

The Phase-1 checkpoint trains ONLY the bridge + SigLIP projector on top of a FROZEN
reconstruction encoder/quantizer (pretrained_encoder_checkpoint). So we probe the
post-bridge representation, in two flavours:
  (a) pooled SigLIP ECG embedding   [B, H]           (L2-normalized to_txt output)
  (b) post-bridge token_embeddings  [B, Q, H] -> mean‖std pooled  [B, 2H]

Protocol mirrors scripts/probe_bridge_bottleneck.py and scripts/probe_phaseA_encoder.py:
  - train: output/combined_train_qa_m5000k_h5000k_weighted.parquet, cap 30000, dedup, seed 42
  - test:  output/combined_test_qa_m25k_h25k.parquet, dedup
  - StandardScaler -> LogisticRegression(liblinear, class_weight=balanced), AUROC on test
  - patterns: per-pattern AUROC (skip <20 pos in test), macro, per-category micro
  - endpoint AUROCs get a 95% bootstrap CI (2000 resamples)

Compares 27B-aligned bridge (primary) vs reconstruction-encoder baseline (Phase 0)
and, if present, a 4B-aligned SigLIP bridge sibling.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/volume/ECG_tokenizer")
import models  # noqa: F401  populate ModelRegistry
from utils.registry import ModelRegistry  # type: ignore
from utils.constants import ECG_PATTERNS, DEEPECG_CATEGORIES  # type: ignore
from scripts.binary_auroc_eval import load_ecg_signal  # type: ignore
from projects.siglip_phase1_project import SiglipBridgeWrapper  # type: ignore

SIGNAL_COL = "waveform_path_psa"
MIN_POS = 20
TRAIN_PARQUET = "output/combined_train_qa_m5000k_h5000k_weighted.parquet"
TEST_PARQUET = "output/combined_test_qa_m25k_h25k.parquet"

ENDPOINTS = {
    "lvef_lte_40":            ("deepecho_Visually_Estimated_EF", lambda v: (v <= 40).astype(int)),
    "lvef_lt_50":             ("deepecho_Visually_Estimated_EF", lambda v: (v < 50).astype(int)),
    "incident_afib_5y":       ("afib_label_5y",                  lambda v: v.astype(float).round().astype(int)),
    "shd":                    ("echonext_shd_binary",            lambda v: v.astype(float).round().astype(int)),
    "acute_coronary_occlusion": ("acs_condition_is_acute",       lambda v: v.astype(float).round().astype(int)),
}

# Reconstruction-encoder probe ceiling (Phase 0) and generative P(Yes) readout (context).
RECON_REF = {"lvef_lte_40": "0.83", "lvef_lt_50": "0.81", "incident_afib_5y": "0.68",
             "shd": "0.69", "acute_coronary_occlusion": "-"}
GEN_REF = {"lvef_lte_40": "0.74", "lvef_lt_50": "0.72", "incident_afib_5y": "0.61",
           "shd": "0.72", "acute_coronary_occlusion": "-"}
RECON_CAT = {"RHYTHM": "0.86", "CONDUCTION": "0.91", "CHAMBER ENLARGEMENT": "0.88",
             "INFARCT, ISCHEMIA": "0.87", "OTHER": "0.85", "PERICARDITIS": "0.95"}
RECON_PAT_MACRO = "0.86"


# ---------------------------------------------------------------------------
# Model reconstruction
# ---------------------------------------------------------------------------
def build_model(ckpt_path: str, device: str):
    """Rebuild encoder+quantizer (from recon ckpt) and SigLIP bridge wrapper.

    Architecture is inferred from the saved state_dict so this works for both the
    27B (Q=32, 4 codebooks) and 4B (Q=128, 8 codebooks) variants.
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    g = (lambda k, d=None: cfg.get(k, d)) if isinstance(cfg, dict) else (lambda k, d=None: getattr(cfg, k, d))
    sd = ck["model_state_dict"]

    # --- encoder + quantizer from the frozen reconstruction checkpoint ---
    recon_path = g("pretrained_encoder_checkpoint")
    rck = torch.load(recon_path, map_location="cpu", weights_only=False)
    rsd = rck.get("model_state_dict") or rck.get("state_dict") or rck
    rcfg = rck.get("config")
    rg = lambda k, d=None: (rcfg.get(k, d) if isinstance(rcfg, dict) else getattr(rcfg, k, d))
    enc_name = g("encoder_name") or rg("encoder_name")
    quant_name = g("quantizer_name") or rg("quantizer_name")
    num_quant = int(g("num_quantizers") or rg("num_quantizers") or 8)
    codebook_size = int(g("codebook_size") or rg("codebook_size") or 512)

    def sub(state, key):
        tok = f"{key}."
        return {k.split(tok, 1)[1]: v for k, v in state.items() if tok in k}

    encoder = ModelRegistry.get(enc_name)().to(device).eval()
    m = encoder.load_state_dict(sub(rsd, "encoder"), strict=False)
    assert not m.missing_keys and not m.unexpected_keys, ("encoder", m)
    for p in encoder.parameters():
        p.requires_grad = False

    quantizer = ModelRegistry.get(quant_name)(num_quantizers=num_quant, codebook_size=codebook_size).to(device).eval()
    m = quantizer.load_state_dict(sub(rsd, "quantizer"), strict=False)
    assert not m.missing_keys and not m.unexpected_keys, ("quantizer", m)
    for p in quantizer.parameters():
        p.requires_grad = False

    # --- bridge architecture inferred from the SigLIP state_dict ---
    bsd = sub(sd, "bridge")
    num_query_tokens, d_mid = bsd["queries"].shape
    n_codebooks = sum(1 for k in bsd if k.startswith("embed_tables.") and k.endswith(".weight"))
    n_layers = 1 + max(int(k.split(".")[1]) for k in bsd if k.startswith("blocks."))
    total_vocab = bsd["embed_tables.0.weight"].shape[0]
    num_special = int(g("bridge_num_special_tokens", 0) or 0)
    vocab_size = total_vocab - max(1, num_special)
    d_llm = bsd["to_llm.weight"].shape[0]
    d_txt = bsd["to_txt.weight"].shape[0]
    num_steps = int(g("num_steps", 128) or 128)

    raw = ModelRegistry.get("ECGQFormerBridge")(
        vocab_size=int(vocab_size),
        num_codebooks=int(n_codebooks),
        d_mid=int(d_mid),
        d_llm=int(d_llm),
        d_txt=int(d_txt),
        num_steps=int(num_steps),
        num_query_tokens=int(num_query_tokens),
        num_layers=int(n_layers),
        num_heads=int(g("bridge_num_heads", 8) or 8),
        dropout=float(g("bridge_dropout", 0.1) or 0.1),
        num_special_tokens=num_special,
        bias_last_codebook=float(g("bridge_bias_last_codebook", 0.5) or 0.5),
        codebook_dropout=float(g("bridge_codebook_dropout", 0.0) or 0.0),
    ).to(device)

    wrapper = SiglipBridgeWrapper(
        bridge=raw,
        hidden_size=int(g("bridge_hidden_size", d_mid) or d_mid),
        temperature_init=float(g("temperature_init", 0.07) or 0.07),
    ).to(device)
    tgt_std = g("target_embedding_std")
    if tgt_std is not None:
        wrapper.target_embedding_std = float(tgt_std)

    missing, unexpected = wrapper.load_state_dict(sd, strict=False)
    missing = [k for k in missing]
    unexpected = [k for k in unexpected]
    wrapper.eval()
    for p in wrapper.parameters():
        p.requires_grad = False

    kept = int(g("num_codebooks_kept", n_codebooks) or n_codebooks)
    offset = int(g("codebook_offset", 0) or 0)

    info = {
        "num_query_tokens": int(num_query_tokens), "d_mid": int(d_mid),
        "num_codebooks": int(n_codebooks), "num_layers": int(n_layers),
        "bridge_hidden_size": int(d_llm), "num_codebooks_kept": kept,
        "codebook_offset": offset, "target_embedding_std": tgt_std,
        "text_encoder_model_name": g("text_encoder_model_name"),
        "epoch": ck.get("epoch"), "missing_keys": missing, "unexpected_keys": unexpected,
    }
    return encoder, quantizer, wrapper, kept, offset, info


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
@torch.no_grad()
def extract_indices(encoder, quantizer, paths, device, batch=48):
    out, ok = [], []
    for i in tqdm(range(0, len(paths), batch), desc="codes"):
        sigs, valid = [], []
        for p in paths[i:i + batch]:
            try:
                sigs.append(load_ecg_signal(p)); valid.append(True)
            except Exception:
                valid.append(False)
        ok.extend(valid)
        if not sigs:
            continue
        x = torch.cat(sigs, 0).to(device)
        feats = encoder(x)
        idx = quantizer(feats)[1]  # [B, steps, n_codebooks]
        out.append(idx.short().cpu().numpy())
    return np.concatenate(out, 0), np.array(ok)


@torch.no_grad()
def bridge_features(wrapper, indices, kept, offset, device, batch=48):
    """indices: [N, steps, C] int. Returns (X_pool [N,H], X_tok [N,2H])."""
    pools, toks = [], []
    end = offset + kept
    for i in tqdm(range(0, len(indices), batch), desc="bridge"):
        codes = torch.from_numpy(indices[i:i + batch, :, offset:end].astype(np.int64)).to(device)
        pooled, te = wrapper(codes=codes)  # [B,H], [B,Q,H]
        pools.append(pooled.float().cpu().numpy())
        toks.append(torch.cat([te.mean(1), te.std(1)], -1).float().cpu().numpy())
    return np.concatenate(pools, 0), np.concatenate(toks, 0)


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------
def frame(parquet, cap, cols):
    df = pd.read_parquet(parquet, columns=[SIGNAL_COL] + cols).dropna(subset=[SIGNAL_COL])
    df = df.drop_duplicates(subset=[SIGNAL_COL]).reset_index(drop=True)
    if cap and len(df) > cap:
        df = df.sample(n=cap, random_state=42).reset_index(drop=True)
    return df


def bootstrap_ci(y, p, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); p = np.asarray(p)
    idx_pos = np.where(y == 1)[0]; idx_neg = np.where(y == 0)[0]
    if len(idx_pos) == 0 or len(idx_neg) == 0:
        return (float("nan"), float("nan"))
    aucs = []
    N = len(y)
    for _ in range(n):
        s = rng.integers(0, N, N)
        ys = y[s]
        if ys.min() == ys.max():
            continue
        aucs.append(roc_auc_score(ys, p[s]))
    if not aucs:
        return (float("nan"), float("nan"))
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5)))


MAX_ITER = int(os.environ.get("PROBE_MAX_ITER", "200"))


def clf():
    # lbfgs (sklearn default). Fits run thread-parallel with BLAS pinned to 1 thread/fit
    # (see env in launch) so the ~160 independent fits/representation scale across cores.
    # max_iter=200: AUROC identical to 2 d.p. vs 1000 (discrimination stable well before
    # loss convergence); chosen for tractability on a shared, heavily-loaded host.
    return LogisticRegression(solver="lbfgs", class_weight="balanced", max_iter=MAX_ITER)


def _fit_predict(Xtr, ytr, Xte):
    """Single-thread LR fit -> test probabilities (called under a 1-thread BLAS limit)."""
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return clf().fit(Xtr, ytr).predict_proba(Xte)[:, 1]


def probe_representation(Xtr, Xte, tr, te, n_jobs=24):
    from joblib import Parallel, delayed
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    res = {"endpoints": {}, "patterns": {}}

    # ---- endpoints (parallel) ----
    ep_jobs, ep_meta = [], []
    for name, (col, fn) in ENDPOINTS.items():
        if col not in tr.columns or col not in te.columns:
            continue
        ytr = pd.to_numeric(tr[col], errors="coerce"); yte = pd.to_numeric(te[col], errors="coerce")
        mtr, mte = ytr.notna().values, yte.notna().values
        y_test = fn(yte[mte].values)
        if len(np.unique(y_test)) < 2:
            continue
        ep_jobs.append(delayed(_fit_predict)(Xtr[mtr], fn(ytr[mtr].values), Xte[mte]))
        ep_meta.append((name, y_test, int(mte.sum())))
    ep_preds = Parallel(n_jobs=n_jobs, prefer="threads")(ep_jobs) if ep_jobs else []
    for (name, y_test, n), p in zip(ep_meta, ep_preds):
        auc = float(roc_auc_score(y_test, p))
        lo, hi = bootstrap_ci(y_test, p)
        res["endpoints"][name] = {"auroc": auc, "ci_lo": lo, "ci_hi": hi,
                                  "n": n, "pos": int(y_test.sum())}

    # ---- patterns (parallel) ----
    Ytr = tr[list(ECG_PATTERNS)].values.astype(int); Yte = te[list(ECG_PATTERNS)].values.astype(int)
    pat_jobs, pat_idx = [], []
    for i, pat in enumerate(ECG_PATTERNS):
        if Ytr[:, i].sum() < MIN_POS or Yte[:, i].sum() < MIN_POS:
            continue
        pat_jobs.append(delayed(_fit_predict)(Xtr, Ytr[:, i], Xte))
        pat_idx.append((i, pat))
    pat_out = Parallel(n_jobs=n_jobs, prefer="threads")(pat_jobs) if pat_jobs else []
    pat_auc, preds = {}, {}
    for (i, pat), p in zip(pat_idx, pat_out):
        pat_auc[pat] = float(roc_auc_score(Yte[:, i], p)); preds[pat] = p
    macro = float(np.mean(list(pat_auc.values()))) if pat_auc else float("nan")
    cat_micro = {}
    for cat, pats in DEEPECG_CATEGORIES.items():
        ys, ss = [], []
        for p in pats:
            if p in preds:
                i = ECG_PATTERNS.index(p); ys.append(Yte[:, i]); ss.append(preds[p])
        if ys:
            y, s = np.concatenate(ys), np.concatenate(ss)
            if len(np.unique(y)) == 2:
                cat_micro[cat] = float(roc_auc_score(y, s))
    res["patterns"] = {"macro": macro, "n_scored": len(pat_auc),
                       "per_pattern": pat_auc, "category_micro": cat_micro}
    return res


# ---------------------------------------------------------------------------
def run_model(tag, ckpt, args, tr, te, idx_tr, idx_te, ok_tr, ok_te):
    print(f"\n=== {tag}: {ckpt} ===")
    encoder, quantizer, wrapper, kept, offset, info = build_model(ckpt, args.device)
    print(f"[{tag}] arch: {info}")
    del encoder, quantizer  # not needed; indices already cached
    torch.cuda.empty_cache()

    cache = f"{args.out}/feat_{tag}.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        Ptr, Ttr, Pte, Tte = z["Ptr"], z["Ttr"], z["Pte"], z["Tte"]
    else:
        Ptr, Ttr = bridge_features(wrapper, idx_tr, kept, offset, args.device)
        Pte, Tte = bridge_features(wrapper, idx_te, kept, offset, args.device)
        np.savez(cache, Ptr=Ptr, Ttr=Ttr, Pte=Pte, Tte=Tte)
    del wrapper
    torch.cuda.empty_cache()

    out = {"info": info}
    out["pooled"] = probe_representation(Ptr, Pte, tr, te)
    out["tokens"] = probe_representation(Ttr, Tte, tr, te)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="/volume/ECG_tokenizer/checkpoints/SigLIP_Phase1/siglip_phase1/fa8qu2uv_20260701-144324/checkpoints/siglip_phase1_best_epoch_5.pt")
    ap.add_argument("--compare_checkpoint", default="/volume/ECG_tokenizer/checkpoints/SigLIP_Phase1/siglip_phase1/vdyfz0mw_20251018-025356/checkpoints/siglip_phase1_best_epoch_5.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--train_n", type=int, default=30000)
    ap.add_argument("--out", default="analysis/probe_27b_bridge")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    label_cols = sorted({c for c, _ in ENDPOINTS.values()}) + list(ECG_PATTERNS)
    # keep only columns present
    import pyarrow.parquet as pq
    tr_cols = set(pq.ParquetFile(TRAIN_PARQUET).schema.names)
    te_cols = set(pq.ParquetFile(TEST_PARQUET).schema.names)
    common = [c for c in label_cols if c in tr_cols and c in te_cols]
    tr = frame(TRAIN_PARQUET, args.train_n, common)
    te = frame(TEST_PARQUET, None, common)
    print(f"train={len(tr)} test={len(te)}")

    # --- shared code indices (encoder+quantizer identical across bridges) ---
    enc, quant, _, _, _, _ = build_model(args.checkpoint, args.device)
    idx_cache = f"{args.out}/indices.npz"
    if os.path.exists(idx_cache):
        z = np.load(idx_cache)
        idx_tr, ok_tr, idx_te, ok_te = z["idx_tr"], z["ok_tr"], z["idx_te"], z["ok_te"]
    else:
        idx_tr, ok_tr = extract_indices(enc, quant, tr[SIGNAL_COL].tolist(), args.device)
        idx_te, ok_te = extract_indices(enc, quant, te[SIGNAL_COL].tolist(), args.device)
        np.savez(idx_cache, idx_tr=idx_tr, ok_tr=ok_tr, idx_te=idx_te, ok_te=ok_te)
    del enc, quant
    torch.cuda.empty_cache()
    tr = tr[ok_tr].reset_index(drop=True)
    te = te[ok_te].reset_index(drop=True)
    print(f"after load: train={len(tr)} test={len(te)}  idx_tr={idx_tr.shape} idx_te={idx_te.shape}")

    results = {"train_n": len(tr), "test_n": len(te)}
    results["m27b"] = run_model("m27b", args.checkpoint, args, tr, te, idx_tr, idx_te, ok_tr, ok_te)

    have_4b = args.compare_checkpoint and os.path.exists(args.compare_checkpoint)
    if have_4b:
        results["m4b"] = run_model("m4b", args.compare_checkpoint, args, tr, te, idx_tr, idx_te, ok_tr, ok_te)

    json.dump(results, open(f"{args.out}/bridge_probe_27b.json", "w"), indent=2)
    write_md(results, args.out, have_4b)
    print(f"\nWrote {args.out}/bridge_probe_27b.json and bridge_probe_27b.md")


def _fmt(ep):
    if ep is None:
        return "-"
    return f"{ep['auroc']:.2f} ({ep['ci_lo']:.2f}–{ep['ci_hi']:.2f})"


def write_md(results, out, have_4b):
    m27 = results["m27b"]
    m4 = results.get("m4b")
    L = ["# SigLIP Phase-1 bridge probe — 27B-aligned (fa8qu2uv, epoch 5)\n",
         f"Frozen reconstruction encoder (tfq5q94l) + trained bridge. "
         f"train={results['train_n']} test={results['test_n']} unique ECGs. "
         "AUROC with 95% bootstrap CI (2000 resamples).\n",
         f"27B arch: {m27['info']['num_query_tokens']} query tokens, "
         f"{m27['info']['num_codebooks']} codebooks (kept {m27['info']['num_codebooks_kept']}, "
         f"offset {m27['info']['codebook_offset']}), H={m27['info']['bridge_hidden_size']}. "
         f"load missing/unexpected keys: {len(m27['info']['missing_keys'])}/{len(m27['info']['unexpected_keys'])}.\n"]
    if have_4b:
        L.append(f"4B arch: {m4['info']['num_query_tokens']} query tokens, "
                 f"{m4['info']['num_codebooks']} codebooks (kept {m4['info']['num_codebooks_kept']}, "
                 f"offset {m4['info']['codebook_offset']}), H={m4['info']['bridge_hidden_size']} "
                 f"(older Oct-2025 run; recipe differs — informative not controlled).\n")

    # Endpoints table
    hdr = "| Endpoint | 27B pooled | 27B tokens (mean‖std) |"
    sep = "|---|---|---|"
    if have_4b:
        hdr += " 4B pooled | 4B tokens |"
        sep += "---|---|"
    hdr += " recon baseline | generative P(Yes) |"
    sep += "---|---|"
    L += ["## Endpoints (AUROC)", hdr, sep]
    for name in ENDPOINTS:
        e27p = m27["pooled"]["endpoints"].get(name)
        e27t = m27["tokens"]["endpoints"].get(name)
        row = f"| {name} | {_fmt(e27p)} | {_fmt(e27t)} |"
        if have_4b:
            row += f" {_fmt(m4['pooled']['endpoints'].get(name))} | {_fmt(m4['tokens']['endpoints'].get(name))} |"
        row += f" {RECON_REF.get(name,'-')} | {GEN_REF.get(name,'-')} |"
        L.append(row)

    # Patterns macro + category micro
    L += ["\n## Patterns (AUROC)"]
    mp = m27["pooled"]["patterns"]; mt = m27["tokens"]["patterns"]
    macro_line = (f"- macro over patterns: 27B pooled **{mp['macro']:.2f}** ({mp['n_scored']} patterns), "
                  f"27B tokens **{mt['macro']:.2f}**")
    if have_4b:
        macro_line += (f", 4B pooled {m4['pooled']['patterns']['macro']:.2f}, "
                       f"4B tokens {m4['tokens']['patterns']['macro']:.2f}")
    macro_line += f", recon baseline {RECON_PAT_MACRO}."
    L.append(macro_line)

    hdr = "| Category | 27B pooled | 27B tokens |"
    sep = "|---|---|---|"
    if have_4b:
        hdr += " 4B pooled | 4B tokens |"; sep += "---|---|"
    hdr += " recon |"; sep += "---|"
    L += ["", hdr, sep]
    for cat in DEEPECG_CATEGORIES:
        cp = m27["pooled"]["patterns"]["category_micro"].get(cat)
        ct = m27["tokens"]["patterns"]["category_micro"].get(cat)
        if cp is None and ct is None:
            continue
        row = f"| {cat} | {cp:.2f} | {ct:.2f} |" if cp is not None else f"| {cat} | - | {ct:.2f} |"
        if have_4b:
            c4p = m4["pooled"]["patterns"]["category_micro"].get(cat)
            c4t = m4["tokens"]["patterns"]["category_micro"].get(cat)
            row += f" {c4p:.2f} | {c4t:.2f} |" if c4p is not None else " - | - |"
        row += f" {RECON_CAT.get(cat,'-')} |"
        L.append(row)

    open(f"{out}/bridge_probe_27b.md", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
