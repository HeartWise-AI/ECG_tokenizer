#!/usr/bin/env python3
"""Train aux-head PROBES on FROZEN e4d bridge pooled_queries and evaluate on full test.

Probe architecture EXACTLY matches the joint aux heads:
    nn.Sequential(Linear(d, d_hid), GELU, Linear(d_hid, out))
where d_hid = max(64/128, d//2) as in the decoder.

Heads: pattern (77-dim multilabel BCE), lvef (1-dim SmoothL1 on EF/100),
shd (1-dim BCE), afib (1-dim BCE). Early stop on a small val split.

Metrics on FULL test match the joint runner (reuses helpers from aux_head_auroc_eval):
  pattern_auc_micro/macro, lvef_head_auroc_le40, lvef_head_auroc_lt50, lvef MAE,
  shd_head_auroc, afib_head_auroc -- each with 95% bootstrap CI (1000 resamples).
"""
import os, sys, json, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.aux_head_auroc_eval import fast_auc, micro_auc, macro_auc, bootstrap_ci  # noqa: E402


def load_split(prefix_list, name):
    feats = np.concatenate([np.load(f"{p}_feats.npy") for p in prefix_list])
    lab = np.concatenate([np.load(f"{p}_{name}.npy") for p in prefix_list])
    return feats, lab


def make_head(d, out):
    hid = max(128 if out > 1 else 64, d // 2)
    return nn.Sequential(nn.Linear(d, hid), nn.GELU(), nn.Linear(hid, out))


def train_head(X, Y, kind, d, out, device, seed=42, epochs=60, patience=8, bs=4096, lr=1e-3):
    """kind: 'multilabel'|'binary'|'regression'. Y may contain NaN (masked rows)."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    # keep rows with finite labels (for multilabel keep rows with any finite; NaNs->0 masked in loss)
    if kind == "multilabel":
        finite_mask = np.isfinite(Y).any(axis=1)
    else:
        finite_mask = np.isfinite(Y)
    Xf = X[finite_mask]
    Yf = Y[finite_mask]
    n = Xf.shape[0]
    idx = rng.permutation(n)
    n_val = max(1, int(0.05 * n))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    Xt = torch.tensor(Xf, dtype=torch.float32)
    if kind == "multilabel":
        Yt = torch.tensor(np.nan_to_num(Yf, nan=0.0), dtype=torch.float32)
        Mt = torch.tensor(np.isfinite(Yf).astype(np.float32), dtype=torch.float32)
    else:
        Yt = torch.tensor(Yf, dtype=torch.float32).reshape(-1, 1)
        Mt = torch.ones_like(Yt)

    head = make_head(d, out).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    if kind == "regression":
        loss_fn = nn.SmoothL1Loss(reduction="none")
    else:
        loss_fn = nn.BCEWithLogitsLoss(reduction="none")

    def batches(ids):
        for i in range(0, len(ids), bs):
            yield ids[i:i + bs]

    best_val = float("inf"); best_state = None; bad = 0
    for ep in range(epochs):
        head.train()
        perm = tr_idx[rng.permutation(len(tr_idx))]
        for b in batches(perm):
            bi = torch.tensor(b)
            xb = Xt[bi].to(device); yb = Yt[bi].to(device); mb = Mt[bi].to(device)
            logit = head(xb)
            if kind == "regression":
                tgt = yb / 100.0  # EF/100
                l = loss_fn(logit, tgt) * mb
            else:
                l = loss_fn(logit, yb) * mb
            loss = l.sum() / mb.sum().clamp_min(1.0)
            opt.zero_grad(); loss.backward(); opt.step()
        # val
        head.eval()
        with torch.no_grad():
            vb = torch.tensor(val_idx)
            xb = Xt[vb].to(device); yb = Yt[vb].to(device); mb = Mt[vb].to(device)
            logit = head(xb)
            if kind == "regression":
                vl = (loss_fn(logit, yb / 100.0) * mb).sum() / mb.sum().clamp_min(1.0)
            else:
                vl = (loss_fn(logit, yb) * mb).sum() / mb.sum().clamp_min(1.0)
            vl = float(vl.item())
        if vl < best_val - 1e-5:
            best_val = vl; best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}; bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        head.load_state_dict(best_state)
    head.eval()
    print(f"    trained {kind} head: n={n} epochs={ep+1} best_val={best_val:.4f}", flush=True)
    return head


@torch.no_grad()
def predict(head, X, device, bs=16384):
    out = []
    for i in range(0, X.shape[0], bs):
        xb = torch.tensor(X[i:i + bs], dtype=torch.float32, device=device)
        out.append(head(xb).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_dir", required=True)
    ap.add_argument("--train_prefixes", nargs="+", required=True)
    ap.add_argument("--test_prefix", required=True)
    ap.add_argument("--out_dir", default="/volume/ECG_tokenizer/analysis/frozen_e4d_probe")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    dev = args.device

    Xtr = np.concatenate([np.load(f"{p}_feats.npy") for p in args.train_prefixes])
    d = Xtr.shape[1]
    Xte = np.load(f"{args.test_prefix}_feats.npy")
    print(f"train feats {Xtr.shape}  test feats {Xte.shape}", flush=True)

    results = {"d": int(d), "n_train": int(Xtr.shape[0]), "n_test": int(Xte.shape[0]), "metrics": {}, "train_counts": {}}

    def tr_lab(name):
        return np.concatenate([np.load(f"{p}_{name}.npy") for p in args.train_prefixes])

    def te_lab(name):
        return np.load(f"{args.test_prefix}_{name}.npy")

    # ---- Pattern ----
    Ytr = tr_lab("pattern"); Yte = te_lab("pattern")
    results["train_counts"]["pattern"] = int(np.isfinite(Ytr).any(axis=1).sum())
    head = train_head(Xtr, Ytr, "multilabel", d, 77, dev)
    logits = predict(head, Xte, dev)
    finite = np.isfinite(Yte).all(axis=1)
    tg = Yte[finite]; probs = 1.0 / (1.0 + np.exp(-logits[finite]))
    n = tg.shape[0]
    micro = micro_auc(tg, probs); macro, ncols = macro_auc(tg, probs)
    results["metrics"]["pattern_auc_micro"] = {"value": micro,
        "ci95": bootstrap_ci(lambda ix: micro_auc(tg[ix], probs[ix]), n, args.n_boot), "n": int(n)}
    results["metrics"]["pattern_auc_macro"] = {"value": macro,
        "ci95": bootstrap_ci(lambda ix: macro_auc(tg[ix], probs[ix])[0], n, args.n_boot), "n": int(n), "n_cols": int(ncols)}
    print(f"pattern micro={micro:.4f} macro={macro:.4f} cols={ncols}", flush=True)

    # ---- LVEF ----
    Ytr = tr_lab("lvef"); Yte = te_lab("lvef")
    results["train_counts"]["lvef"] = int(np.isfinite(Ytr).sum())
    head = train_head(Xtr, Ytr, "regression", d, 1, dev)
    pred = predict(head, Xte, dev).reshape(-1) * 100.0
    fin = np.isfinite(Yte); pe = pred[fin]; tg = Yte[fin]; n = tg.shape[0]
    for tag, rule in (("le40", tg <= 40), ("lt50", tg < 50)):
        y = rule.astype(int)
        if 0 < y.sum() < len(y):
            val = fast_auc(y, -pe)
            results["metrics"][f"lvef_head_auroc_{tag}"] = {"value": val,
                "ci95": bootstrap_ci(lambda ix, y=y: fast_auc(y[ix], -pe[ix]), n, args.n_boot),
                "n": int(n), "n_pos": int(y.sum())}
            print(f"lvef {tag} auroc={val:.4f} n={n} pos={int(y.sum())}", flush=True)
    mae = float(np.mean(np.abs(pe - tg)))
    results["metrics"]["lvef_head_mae"] = {"value": mae,
        "ci95": bootstrap_ci(lambda ix: float(np.mean(np.abs(pe[ix] - tg[ix]))), n, args.n_boot), "n": int(n)}
    print(f"lvef mae={mae:.3f}", flush=True)

    # ---- SHD / AFib ----
    for name in ("shd", "afib"):
        Ytr = tr_lab(name); Yte = te_lab(name)
        results["train_counts"][name] = int(np.isfinite(Ytr).sum())
        head = train_head(Xtr, Ytr, "binary", d, 1, dev)
        lg = predict(head, Xte, dev).reshape(-1)
        fin = np.isfinite(Yte); lgf = lg[fin]; tg = Yte[fin]
        y = (tg >= 0.5).astype(int); n = tg.shape[0]
        if 0 < y.sum() < len(y):
            val = fast_auc(y, lgf)
            results["metrics"][f"{name}_head_auroc"] = {"value": val,
                "ci95": bootstrap_ci(lambda ix: fast_auc(y[ix], lgf[ix]), n, args.n_boot),
                "n": int(n), "n_pos": int(y.sum())}
            print(f"{name} auroc={val:.4f} n={n} pos={int(y.sum())}", flush=True)

    with open(os.path.join(args.out_dir, "frozen_probe_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("saved json", flush=True)

    # markdown comparison table vs jointly-trained heads
    joint = {"pattern_auc_micro": 0.96, "pattern_auc_macro": 0.90, "lvef_head_auroc_le40": 0.81,
             "lvef_head_auroc_lt50": 0.80, "shd_head_auroc": 0.70, "afib_head_auroc": 0.65}
    rows = [
        ("Patterns AUROC (micro)", "pattern_auc_micro"),
        ("Patterns AUROC (macro)", "pattern_auc_macro"),
        ("LVEF AUROC (EF<=40)", "lvef_head_auroc_le40"),
        ("LVEF AUROC (EF<50)", "lvef_head_auroc_lt50"),
        ("SHD AUROC", "shd_head_auroc"),
        ("AFib AUROC", "afib_head_auroc"),
    ]
    with open(os.path.join(args.out_dir, "frozen_probe_results.md"), "w") as f:
        f.write("# Frozen e4d bridge PROBE vs jointly-trained aux heads (full test)\n\n")
        f.write(f"- Train unique ECGs (feats): {results['n_train']} | Test rows: {results['n_test']}\n")
        f.write(f"- Feature: frozen e4d bridge `pooled_queries` (d={d}); probe = Linear-GELU-Linear\n\n")
        f.write("| Metric | Frozen probe | 95% CI | Joint heads | Verdict | Train ECGs |\n|---|---|---|---|---|---|\n")
        for label, key in rows:
            m = results["metrics"].get(key)
            if not m:
                continue
            v = m["value"]; lo, hi = m["ci95"]
            j = joint[key]
            if lo <= j <= hi:
                verdict = "MATCH"
            elif lo > j:
                verdict = "BEATS"
            else:
                verdict = "FALLS SHORT"
            tc_key = {"pattern_auc_micro": "pattern", "pattern_auc_macro": "pattern",
                      "lvef_head_auroc_le40": "lvef", "lvef_head_auroc_lt50": "lvef",
                      "shd_head_auroc": "shd", "afib_head_auroc": "afib"}[key]
            tc = results["train_counts"].get(tc_key, "")
            f.write(f"| {label} | {v:.2f} | {lo:.2f}-{hi:.2f} | {j:.2f} | {verdict} | {tc} |\n")
        mae = results["metrics"].get("lvef_head_mae")
        if mae:
            f.write(f"\nLVEF MAE (EF pts): {mae['value']:.2f} ({mae['ci95'][0]:.2f}-{mae['ci95'][1]:.2f})\n")
    print("saved md", flush=True)


if __name__ == "__main__":
    main()
