"""Kev P0, step 2: train the pointer head offline on frozen features, fit temperatures on the patient-disjoint calibration
split, evaluate on the test split, and compare against (a) per-question linear probes on the same <decide> features and
(b) the Sep 23 AFib label-set readout (paired, same ECGs).

    PYTHONPATH=. .venv/bin/python scripts/kev_p0_head.py --feats analysis/kev_p0 --device cuda:0
"""
import argparse, glob, json, sys
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, "/volume/ECG_tokenizer")
from models.decision_head import PointerHead, fit_temperature, pad_options, rps_loss, softmax_np  # noqa: E402

ENDPOINT_NOUL = ["lvef_le40", "lvef_lt50", "shd", "afib_5y", "acs_acute"]


def load(feats, split):
    HD, HO, meta = [], [], []
    for f in sorted(glob.glob(f"{feats}/feats/{split}_*.pt")):
        d = torch.load(f)
        HD.append(d["h_decide"]); off = d["opt_off"].tolist()
        HO += [d["h_opts"][off[i]: off[i + 1]] for i in range(len(off) - 1)]; meta += d["meta"]
    if not meta: raise FileNotFoundError(f"no features for split {split}")
    return torch.cat(HD), HO, meta


def family(qid): return "patterns" if qid.startswith("pat:") else qid


def canon_probs(p, perm):
    """Probabilities in canonical option order (perm[i] = canonical index of displayed option i)."""
    out = np.zeros_like(p); out[perm] = p; return out


def boot_auroc(y, s, n=1000, seed=0):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(y), (n, len(y))); v = []
    for i in idx:
        if y[i].min() != y[i].max(): v.append(roc_auc_score(y[i], s[i]))
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def paired_delta(y, a, b, n=1000, seed=0):
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(y), (n, len(y))); d = []
    for i in idx:
        if y[i].min() != y[i].max(): d.append(roc_auc_score(y[i], b[i]) - roc_auc_score(y[i], a[i]))
    return float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def binary_report(y, p):
    lo, hi = boot_auroc(y, p)
    return {"n": int(len(y)), "pos": int(y.sum()), "auroc": float(roc_auc_score(y, p)), "auroc_ci": [lo, hi],
            "auprc": float(average_precision_score(y, p)), "brier": float(np.mean((p - y) ** 2)), "ece": ece(p, y)}


def train_head(HD, HO, meta, d, device, epochs, lr, bs, rps_w, seed=0):
    torch.manual_seed(seed)
    head = PointerHead(d).to(device)
    sub = torch.randperm(len(meta))[:50000]
    head.set_input_stats(HD[sub], torch.cat([HO[i] for i in sub.tolist()]))
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01)
    y = torch.tensor([m["label"] for m in meta], device=device)
    is_score = torch.tensor([m["qtype"] == "score" for m in meta], device=device)
    n = len(meta)
    for ep in range(epochs):
        perm = torch.randperm(n); tot = 0.0
        for s in range(0, n, bs):
            idx = perm[s: s + bs]
            hd = HD[idx].to(device).float(); ho, m = pad_options([HO[i].to(device).float() for i in idx.tolist()])
            z = head(hd, ho, m); loss = F.cross_entropy(z, y[idx], reduction="none")
            if rps_w and is_score[idx].any():
                loss = loss + rps_w * rps_loss(z, y[idx], m) * is_score[idx].float()
            loss = loss.mean(); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); tot += loss.item() * len(idx)
        print(f"[kev-p0-head] epoch {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)
    return head.eval()


@torch.no_grad()
def logits_of(head, HD, HO, device, bs=4096):
    out = []
    for s in range(0, len(HO), bs):
        hd = HD[s: s + bs].to(device).float(); ho, m = pad_options([x.to(device).float() for x in HO[s: s + bs]])
        z = head(hd, ho, m).cpu().numpy(); out += [z[i, : int(m[i].sum())] for i in range(len(z))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="/volume/ECG_tokenizer/analysis/kev_p0"); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--bs", type=int, default=1024)
    ap.add_argument("--rps_w", type=float, default=0.5); ap.add_argument("--probe_C", type=float, default=0.05)
    ap.add_argument("--afib_readout", default="/volume/ECG_tokenizer/analysis/afib_geval_readout/afib_geval_champion_logprobs.npz")
    a = ap.parse_args()
    tr, ca, te_e, te_p = (load(a.feats, s) for s in ["train", "calib", "test_endpoints", "test_patterns"])
    d = tr[0].size(1)
    head = train_head(*tr, d, a.device, a.epochs, a.lr, a.bs, a.rps_w)
    torch.save(head.state_dict(), f"{a.feats}/pointer_head.pt")

    # temperatures per family on the calibration split (fixed wording, canonical order, patient-disjoint)
    zc = logits_of(head, ca[0], ca[1], a.device); fam = defaultdict(lambda: ([], []))
    for z, m in zip(zc, ca[2]): fam[family(m["qid"])][0].append(z); fam[family(m["qid"])][1].append(m["label"])
    T = {f: fit_temperature(zs, ys) for f, (zs, ys) in fam.items()}
    print("[kev-p0-head] temperatures", {k: round(v, 2) for k, v in T.items()}, flush=True)

    res = {"temperatures": T, "endpoints": {}, "derived": {}, "patterns": {}, "probe": {}, "paired": {}}
    # --- endpoints (test)
    ze = logits_of(head, te_e[0], te_e[1], a.device)
    P = defaultdict(dict)   # qid -> path -> canonical probs
    for z, m in zip(ze, te_e[2]):
        P[m["qid"]][m["path"]] = (canon_probs(softmax_np(z, T.get(family(m["qid"]), 1.0)), m["perm"]), m["perm"][m["label"]])
    for q in ENDPOINT_NOUL:
        if q not in P: continue
        y = np.array([v[1] for v in P[q].values()]); p = np.array([v[0][1] for v in P[q].values()])
        if y.min() != y.max(): res["endpoints"][q] = binary_report(y, p)
    # derived binary readouts from Score / Choice questions, scored against the matching Noul label on the same ECGs
    for q_src, q_ref, levels in [("lvef_bins", "lvef_le40", [0, 1]), ("afib_horizon", "afib_5y", [1, 2]), ("acs_severity", "acs_acute", [5, 6])]:
        common = [k for k in P[q_src] if k in P[q_ref]]
        if common:
            y = np.array([P[q_ref][k][1] for k in common]); p = np.array([P[q_src][k][0][levels].sum() for k in common])
            if y.min() != y.max(): res["derived"][f"{q_src}->{q_ref}"] = binary_report(y, p)
    for q in ["lvef_bins", "afib_horizon", "acs_severity"]:
        if q in P:
            y = np.array([v[1] for v in P[q].values()]); pr = np.stack([v[0] for v in P[q].values()])
            res["derived"][f"{q}_accuracy"] = float((pr.argmax(1) == y).mean())
            if q != "acs_severity": res["derived"][f"{q}_mean_abs_level_error"] = float(np.abs(pr @ np.arange(pr.shape[1]) - y).mean())
    # --- patterns (test): all 77 on 2,000 ECGs
    zp = logits_of(head, te_p[0], te_p[1], a.device); by = defaultdict(lambda: ([], []))
    for z, m in zip(zp, te_p[2]):
        p = canon_probs(softmax_np(z, T.get("patterns", 1.0)), m["perm"])[1]; by[m["qid"]][0].append(m["perm"][m["label"]]); by[m["qid"]][1].append(p)
    per = {}
    for q, (y, p) in by.items():
        y, p = np.array(y), np.array(p)
        if y.sum() >= 10 and (1 - y).sum() >= 10: per[q[4:]] = {"n_pos": int(y.sum()), "auroc": float(roc_auc_score(y, p)), "ece": ece(p, y)}
    res["patterns"] = {"n_labels_scored": len(per), "macro_auroc": float(np.mean([v["auroc"] for v in per.values()])) if per else float("nan"),
                       "macro_ece": float(np.mean([v["ece"] for v in per.values()])) if per else float("nan"), "per_label": per}

    # --- baseline: per-question logistic probe on the SAME <decide> features (train split), no pointer, no options
    mu, sd = tr[0].float().mean(0), tr[0].float().std(0).clamp_min(1e-3)
    std = lambda X: ((X.float() - mu) / sd).numpy()
    Xtr = std(tr[0]); qid_tr = np.array([m["qid"] for m in tr[2]]); ytr = np.array([m["perm"][m["label"]] for m in tr[2]])
    def probe(q, X, keys):
        msk = qid_tr == q
        if msk.sum() < 50 or len(set(ytr[msk])) < 2: return None
        clf = LogisticRegression(C=a.probe_C, max_iter=2000).fit(Xtr[msk], ytr[msk]); return clf.predict_proba(X)[:, 1]
    for q in ENDPOINT_NOUL:
        rows = [i for i, m in enumerate(te_e[2]) if m["qid"] == q]
        if not rows: continue
        p = probe(q, std(te_e[0][rows]), None)
        if p is not None:
            y = np.array([te_e[2][i]["perm"][te_e[2][i]["label"]] for i in rows])
            if y.min() != y.max(): res["probe"][q] = binary_report(y, p)
    pa = []
    for q in by:
        rows = [i for i, m in enumerate(te_p[2]) if m["qid"] == q]
        y = np.array([te_p[2][i]["perm"][te_p[2][i]["label"]] for i in rows])
        if y.sum() >= 10 and (1 - y).sum() >= 10:
            p = probe(q, std(te_p[0][rows]), None)
            if p is not None: pa.append(roc_auc_score(y, p))
    res["probe"]["patterns_macro_auroc"] = float(np.mean(pa)) if pa else float("nan"); res["probe"]["patterns_n"] = len(pa)

    # --- paired vs the Sep 23 AFib label-set readout (Yes vs {Low,Moderate}, training questions) on the same ECGs
    try:
        z = np.load(a.afib_readout, allow_pickle=True); keep = list(z["keep"]); LP = z["LP"]
        from transformers import AutoTokenizer
        tk = AutoTokenizer.from_pretrained("google/medgemma-4b-it")
        def col(words): return [keep.index(t) for w in words for t in [tk.encode(w, add_special_tokens=False)] if len(t) == 1 and t[0] in keep]
        yes, low, mod = col(["Yes", " Yes", "yes", "YES"]), col(["Low", " Low", "low", "LOW"]), col(["Moderate", " Moderate", "moderate"])
        lse = lambda c: np.logaddexp.reduce(LP[:, :5, :][:, :, c], axis=2)
        s_read = (lse(yes) - np.logaddexp(lse(low), lse(mod))).mean(1)
        ro = dict(zip([str(p) for p in z["waveform_paths"]], s_read))
        common = [k for k in P["afib_5y"] if k in ro]
        y = np.array([P["afib_5y"][k][1] for k in common]); pk = np.array([P["afib_5y"][k][0][1] for k in common]); pr = np.array([ro[k] for k in common])
        dm, dlo, dhi = paired_delta(y, pr, pk)
        res["paired"]["afib_5y: kev_p0 - labelset_readout"] = {"n": len(common), "readout_auroc": float(roc_auc_score(y, pr)),
                                                              "kev_auroc": float(roc_auc_score(y, pk)), "delta": dm, "ci": [dlo, dhi]}
    except Exception as e:  # noqa: BLE001
        res["paired"]["error"] = repr(e)
    json.dump(res, open(f"{a.feats}/p0_results.json", "w"), indent=1)

    f2 = lambda r: f"{r['auroc']:.2f} (95% CI {r['auroc_ci'][0]:.2f}–{r['auroc_ci'][1]:.2f})"
    print("\n== Kev P0 (frozen champion, pointer head only) — test ==")
    for q, r in res["endpoints"].items():
        pr = res["probe"].get(q)
        print(f"{q:12s} n={r['n']:5d} pos={r['pos']:5d}  AUROC {f2(r)}  AUPRC {r['auprc']:.2f}  Brier {r['brier']:.3f}  ECE {r['ece']:.3f}"
              + (f"   | linear probe AUROC {f2(pr)}" if pr else ""))
    for k, r in res["derived"].items():
        print(f"derived {k:28s} " + (f"AUROC {f2(r)}  ECE {r['ece']:.3f}" if isinstance(r, dict) else f"{r:.3f}"))
    print(f"patterns: {res['patterns']['n_labels_scored']} labels, macro AUROC {res['patterns']['macro_auroc']:.2f}, macro ECE {res['patterns']['macro_ece']:.3f}"
          f"   | linear probe macro AUROC {res['probe']['patterns_macro_auroc']:.2f} ({res['probe']['patterns_n']} labels)")
    print("paired:", json.dumps(res["paired"]))


if __name__ == "__main__":
    main()
