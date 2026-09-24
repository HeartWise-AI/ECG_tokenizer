"""Kev sprint, Days 0-1 and 6: offline decision heads on frozen features, selected on DEV only.

    PYTHONPATH=. .venv/bin/python scripts/kev_heads.py --stage gate0      # P0 head re-scored on dev (sanity)
    PYTHONPATH=. .venv/bin/python scripts/kev_heads.py --stage sweep      # head sweep on P0 final-layer features
    PYTHONPATH=. .venv/bin/python scripts/kev_heads.py --stage layers     # layer sweep + pooled-ECG probes
    PYTHONPATH=. .venv/bin/python scripts/kev_heads.py --stage robust --head <path>

The test split is never loaded here (sprint rule 1). Results append to analysis/kev/results/<stage>.json.
"""
import argparse, glob, json, os, sys, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "/volume/ECG_tokenizer")
from models.decision_head import PointerHead, fit_temperature, rps_loss, softmax_np  # noqa: E402

ROOT = "/volume/ECG_tokenizer/analysis/kev"
P0 = "/volume/ECG_tokenizer/analysis/kev_p0"
ENDPOINTS = ["lvef_le40", "lvef_lt50", "shd", "afib_5y", "acs_acute"]
DEV = torch.device("cuda:0")


# ---------------------------------------------------------------- data
class Rows:
    """Rows of one split at one layer, grouped by option count K: hd [n,d], ho [n,K,d] (bf16, CPU), y [n] displayed label,
    perm [n,K], qid list; plus pooled ECG features per row (if available)."""
    def __init__(self, files, layer_pos=None, pool_pos=None):
        HD, HO, POOL, meta = [], [], [], []
        for f in files:
            d = torch.load(f)
            hd = d["h_decide"]; ho_flat = d["h_opts"]; off = d["opt_off"].tolist()
            if hd.dim() == 3:
                if layer_pos is None: layer_pos = 0
                hd, ho_flat = hd[:, layer_pos], ho_flat[:, layer_pos]
                if "pool" in d: POOL.append(d["pool"][:, layer_pos if pool_pos is None else pool_pos][[m["rec_local"] for m in d["meta"]]].to(torch.bfloat16))
            HD.append(hd.to(torch.bfloat16)); HO += [ho_flat[off[i]: off[i + 1]].to(torch.bfloat16) for i in range(len(off) - 1)]
            meta += d["meta"]
        self.hd = torch.cat(HD); self.meta = meta; self.pool = torch.cat(POOL) if POOL else None
        self.qid = np.array([m["qid"] for m in meta]); self.path = np.array([m["path"] for m in meta])
        self.y = np.array([m["label"] for m in meta]); self.perm = [m["perm"] for m in meta]
        self.canon = np.array([m["perm"][m["label"]] for m in meta])
        self.K = np.array([m["K"] for m in meta]); self.is_score = np.array([m["qtype"] == "score" for m in meta])
        self.groups = {}
        for k in np.unique(self.K):
            idx = np.flatnonzero(self.K == k)
            self.groups[int(k)] = (idx, torch.stack([HO[i] for i in idx]))
        self.d = self.hd.size(1)


def files(tag, split):
    fs = sorted(glob.glob(f"{P0}/feats/{split}_*.pt")) if tag == "p0" else sorted(glob.glob(f"{ROOT}/{tag}/{split}_s*_*.pt"))
    if not fs: raise FileNotFoundError(f"{tag}/{split}")
    return fs


# ---------------------------------------------------------------- heads
class MLPPointer(nn.Module):
    """Pointer with 2-layer MLP projections (capacity knob); same standardisation buffers as PointerHead."""
    def __init__(self, d, dp=256, hidden=1024, n_qid=0, use_pool=False):
        super().__init__()
        mk = lambda din: nn.Sequential(nn.Linear(din, hidden), nn.GELU(), nn.Linear(hidden, dp))
        self.use_pool = use_pool
        self.q, self.k = mk(2 * d if use_pool else d), mk(d); self.scale = dp ** -0.5
        self.register_buffer("mu_p", torch.zeros(d)); self.register_buffer("sd_p", torch.ones(d))
        self.qid_bias = nn.Embedding(n_qid + 1, dp) if n_qid else None   # index 0 = unknown question -> zero
        if self.qid_bias is not None: nn.init.zeros_(self.qid_bias.weight)
        for n in ("mu_d", "sd_d", "mu_o", "sd_o"):
            self.register_buffer(n, torch.zeros(d) if n.startswith("mu") else torch.ones(d))
    set_input_stats = PointerHead.set_input_stats

    def set_pool_stats(self, pool):
        pool = pool.float(); self.mu_p.copy_(pool.mean(0).to(self.mu_p.device)); self.sd_p.copy_(pool.std(0).clamp_min(1e-3).to(self.sd_p.device))

    def forward(self, hd, ho, qidx=None, pool=None):
        x = (hd - self.mu_d) / self.sd_d
        if self.use_pool: x = torch.cat([x, (pool - self.mu_p) / self.sd_p], -1)
        q = self.q(x)
        if self.qid_bias is not None and qidx is not None: q = q + self.qid_bias(qidx)
        return torch.einsum("bd,bkd->bk", q, self.k((ho - self.mu_o) / self.sd_o)) * self.scale


class LinPointer(PointerHead):
    def __init__(self, d, dp=256, n_qid=0):
        super().__init__(d, dp)
        self.qid_bias = nn.Embedding(n_qid + 1, dp) if n_qid else None
        if self.qid_bias is not None: nn.init.zeros_(self.qid_bias.weight)

    def forward(self, hd, ho, qidx=None, pool=None):
        q = self.q((hd - self.mu_d) / self.sd_d)
        if self.qid_bias is not None and qidx is not None: q = q + self.qid_bias(qidx)
        return torch.einsum("bd,bkd->bk", q, self.k((ho - self.mu_o) / self.sd_o)) * self.scale


def make_head(cfg, d, qvocab):
    n_qid = len(qvocab) if cfg.get("qid_bias") else 0
    if cfg.get("mlp"): return MLPPointer(d, cfg.get("dp", 256), cfg.get("hidden", 1024), n_qid, cfg.get("use_pool", False))
    return LinPointer(d, cfg.get("dp", 256), n_qid)


def qindex(qids, qvocab): return torch.tensor([qvocab.get(q, 0) for q in qids])


def train_head(tr: Rows, cfg, seed=0, log=True):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    qvocab = {q: i + 1 for i, q in enumerate(sorted(set(tr.qid)))}
    head = make_head(cfg, tr.d, qvocab).to(DEV)
    sub = rng.choice(len(tr.y), min(50000, len(tr.y)), replace=False)
    ho_s = torch.cat([tr.groups[int(tr.K[i])][1][np.searchsorted(tr.groups[int(tr.K[i])][0], i)] for i in sub[:5000]])
    head.set_input_stats(tr.hd[sub], ho_s)
    if cfg.get("use_pool"): head.set_pool_stats(tr.pool[sub])
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.get("lr", 3e-4), weight_decay=cfg.get("wd", 0.01))
    fam_w = {q: (cfg.get("endpoint_w", 1.0) if not q.startswith("pat:") else 1.0) for q in qvocab}
    bs, epochs = cfg.get("bs", 1024), cfg.get("epochs", 4)
    steps = epochs * sum(int(np.ceil(len(i) / bs)) for i, _ in tr.groups.values())
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 3e-4), total_steps=steps, pct_start=0.05)
    y_all = torch.tensor(tr.y); qi_all = qindex(tr.qid, qvocab); w_all = torch.tensor([fam_w[q] for q in tr.qid], dtype=torch.float32)
    sc_all = torch.tensor(tr.is_score)
    for ep in range(epochs):
        batches = []
        for k, (idx, HOk) in tr.groups.items():
            p = rng.permutation(len(idx))
            batches += [(k, p[s: s + bs]) for s in range(0, len(idx), bs)]
        rng.shuffle(batches); tot = n = 0
        for k, loc in batches:
            idx, HOk = tr.groups[k]; gi = idx[loc]
            hd = tr.hd[gi].to(DEV).float(); ho = HOk[loc].to(DEV).float()
            pl = tr.pool[gi].to(DEV).float() if cfg.get("use_pool") else None
            z = head(hd, ho, qi_all[gi].to(DEV), pl); y = y_all[gi].to(DEV)
            loss = F.cross_entropy(z, y, reduction="none", label_smoothing=cfg.get("ls", 0.0))
            if cfg.get("rps_w", 0.5) and sc_all[gi].any():
                loss = loss + cfg.get("rps_w", 0.5) * rps_loss(z, y, torch.ones_like(z, dtype=torch.bool)) * sc_all[gi].to(DEV).float()
            loss = (loss * w_all[gi].to(DEV)).sum() / w_all[gi].sum().to(DEV)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(head.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item() * len(gi); n += len(gi)
        if log: print(f"   epoch {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)
    head.qvocab = qvocab
    return head.eval()


@torch.no_grad()
def logits(head, R: Rows):
    out = [None] * len(R.y); qi = qindex(R.qid, head.qvocab)
    for k, (idx, HOk) in R.groups.items():
        for s in range(0, len(idx), 4096):
            gi = idx[s: s + 4096]
            pl = R.pool[gi].to(DEV).float() if getattr(head, "use_pool", False) else None
            z = head(R.hd[gi].to(DEV).float(), HOk[s: s + 4096].to(DEV).float(), qi[gi].to(DEV), pl).cpu().numpy()
            for j, g in enumerate(gi): out[g] = z[j]
    return out


# ---------------------------------------------------------------- metrics
def boot_ci(y, s, n=500, seed=0):
    rng = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max(): v.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def ece(p, y, bins=10):
    e = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (p >= lo) & (p < lo + 1 / bins + (1e-9 if lo + 1 / bins >= 1 else 0))
        if m.any(): e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def p_yes(z, perm, T=1.0):
    p = softmax_np(z, T); c = np.zeros_like(p); c[perm] = p; return c


def evaluate(head, R: Rows, T=None, ci=False):
    """Dev metrics: 5 endpoint AUROCs (+ECE), pattern macro AUROC over labels with >= 10 pos and neg."""
    Z = logits(head, R); T = T or {}
    fam = lambda q: "patterns" if q.startswith("pat:") else q
    res = {"endpoints": {}, "patterns": {}}
    by = defaultdict(lambda: ([], []))
    for z, q, perm, c in zip(Z, R.qid, R.perm, R.canon):
        if len(perm) == 2: by[q][0].append(c); by[q][1].append(p_yes(z, perm, T.get(fam(q), 1.0))[1])
    for q in ENDPOINTS:
        if q in by:
            y, p = np.array(by[q][0]), np.array(by[q][1])
            r = {"n": len(y), "pos": int(y.sum()), "auroc": float(roc_auc_score(y, p)), "ece": ece(p, y)}
            if ci: r["ci"] = boot_ci(y, p)
            res["endpoints"][q] = r
    au = {q: roc_auc_score(np.array(v[0]), np.array(v[1])) for q, v in by.items()
          if q.startswith("pat:") and sum(v[0]) >= 10 and len(v[0]) - sum(v[0]) >= 10}
    res["patterns"] = {"n_labels": len(au), "macro_auroc": float(np.mean(list(au.values()))) if au else float("nan"), "per_label": au}
    res["score"] = float(np.mean([res["endpoints"][q]["auroc"] for q in ENDPOINTS if q in res["endpoints"]] + [res["patterns"]["macro_auroc"]]))
    return res, Z


def fit_T(head, R: Rows):
    Z = logits(head, R); fam = defaultdict(lambda: ([], []))
    for z, q, y in zip(Z, R.qid, R.y):
        f = "patterns" if q.startswith("pat:") else q; fam[f][0].append(z); fam[f][1].append(y)
    return {f: fit_temperature(zs, ys) for f, (zs, ys) in fam.items()}


def summarize(tag, r):
    e = r["endpoints"]
    return (f"{tag:42s} score {r['score']:.4f} | " + " ".join(f"{q} {e[q]['auroc']:.3f}" for q in ENDPOINTS if q in e)
            + f" | patterns {r['patterns']['macro_auroc']:.3f} ({r['patterns']['n_labels']})")


def save(stage, rec):
    os.makedirs(f"{ROOT}/results", exist_ok=True); p = f"{ROOT}/results/{stage}.json"
    allr = json.load(open(p)) if os.path.exists(p) else []
    allr.append(rec); json.dump(allr, open(p, "w"), indent=1)


def probe_eval(tr_X, tr: Rows, dv_X, dv: Rows, C=0.05):
    """Per-question logistic probes (canonical Yes label) on arbitrary row features; dev AUROC per endpoint + pattern macro."""
    mu, sd = tr_X.float().mean(0), tr_X.float().std(0).clamp_min(1e-3)
    Xt, Xd = ((tr_X.float() - mu) / sd).numpy(), ((dv_X.float() - mu) / sd).numpy()
    res, pats = {}, []
    for q in sorted(set(dv.qid)):
        mt, md = (tr.qid == q) & (tr.K == 2), (dv.qid == q) & (dv.K == 2)
        yt, yd = tr.canon[mt], dv.canon[md]
        if mt.sum() < 50 or len(set(yt)) < 2 or yd.sum() < 10 or (1 - yd).sum() < 10: continue
        p = LogisticRegression(C=C, max_iter=3000).fit(Xt[mt], yt).predict_proba(Xd[md])[:, 1]
        a = roc_auc_score(yd, p)
        if q in ENDPOINTS: res[q] = float(a)
        elif q.startswith("pat:"): pats.append(a)
    res["patterns_macro"] = float(np.mean(pats)) if pats else float("nan"); res["patterns_n"] = len(pats)
    return res


# ---------------------------------------------------------------- stages
SWEEP = [
    {"name": "p0 (lin dp256, 4ep, lr3e-4)"},
    {"name": "lin dp1024", "dp": 1024},
    {"name": "lin + qid bias", "qid_bias": True},
    {"name": "lin 12ep", "epochs": 12},
    {"name": "lin lr1e-3", "lr": 1e-3},
    {"name": "lin endpoint_w3", "endpoint_w": 3.0},
    {"name": "mlp h1024 dp256", "mlp": True},
    {"name": "mlp h1024 dp256 + qid", "mlp": True, "qid_bias": True},
    {"name": "mlp h2048 dp512 12ep", "mlp": True, "hidden": 2048, "dp": 512, "epochs": 12},
    {"name": "mlp + qid 12ep lr1e-3", "mlp": True, "qid_bias": True, "epochs": 12, "lr": 1e-3},
    {"name": "mlp + qid 12ep ls0.05", "mlp": True, "qid_bias": True, "epochs": 12, "ls": 0.05},
    {"name": "mlp + qid 12ep endpoint_w3", "mlp": True, "qid_bias": True, "epochs": 12, "endpoint_w": 3.0},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True); ap.add_argument("--configs", default="")
    ap.add_argument("--head", default=""); ap.add_argument("--cfg", default="")
    a = ap.parse_args()
    t0 = time.time()
    if a.stage in ("gate0", "sweep"):
        tr, dv = Rows(files("p0", "train")), Rows(files("p0", "calib"))
        print(f"[kev-heads] loaded train {len(tr.y)} dev {len(dv.y)} rows in {time.time()-t0:.0f}s", flush=True)
        cfgs = SWEEP[:1] if a.stage == "gate0" else [c for i, c in enumerate(SWEEP) if not a.configs or str(i) in a.configs.split(",")]
        for cfg in cfgs:
            head = train_head(tr, cfg, log=False)
            r, _ = evaluate(head, dv, ci=(a.stage == "gate0"))
            print(summarize(cfg["name"], r), flush=True)
            save(a.stage, {"cfg": cfg, "dev": {k: v for k, v in r.items() if k != "patterns"} | {"patterns_macro": r["patterns"]["macro_auroc"]}})
            if a.stage == "gate0":
                torch.save({"state": head.state_dict(), "cfg": cfg, "decide_layer": tl[li or 0] if tag != "p0" else -1, "pool_layer": pl, "qvocab": head.qvocab}, f"{ROOT}/results/gate0_head.pt")
                print(json.dumps(r["endpoints"], indent=1))
        if a.stage == "sweep":   # per-label probe ceiling on the same features
            pr = probe_eval(tr.hd, tr, dv.hd, dv)
            print("probe (per-question logistic, <decide> feats):", json.dumps(pr), flush=True); save(a.stage, {"cfg": {"name": "probe"}, "dev": pr})
    elif a.stage == "layers":
        cfg = json.loads(a.cfg) if a.cfg else {"mlp": True, "qid_bias": True, "epochs": 12}
        f0 = torch.load(files("layers", "dev")[0]); layers = f0["layers"]; del f0
        pp = cfg.pop("pool_pos", None); only = cfg.pop("only_layers", None)
        for li, L in enumerate(layers):
            if only is not None and L not in only: continue
            tr, dv = Rows(files("layers", "layer_train"), li, pp), Rows(files("layers", "dev"), li, pp)
            head = train_head(tr, cfg, log=False); r, _ = evaluate(head, dv)
            print(summarize(f"layer {L} pointer", r), flush=True)
            pr = probe_eval(tr.pool, tr, dv.pool, dv)
            print(f"   layer {L} pooled-ECG probe:", json.dumps({k: round(v, 3) for k, v in pr.items()}), flush=True)
            save("layers", {"layer": L, "cfg": cfg, "dev": {"score": r["score"], "endpoints": r["endpoints"], "patterns_macro": r["patterns"]["macro_auroc"]}, "pool_probe": pr})
    elif a.stage == "save":   # train one config on (tag, split[, layer]) and save it, with dev metrics
        cfg = json.loads(a.cfg); tag = cfg.pop("tag", "p0"); tr_split = cfg.pop("train_split", "train"); li = cfg.pop("layer_pos", None); pl = cfg.pop("pool_layer", None)
        dev_tag, dev_split = ("p0", "calib") if tag == "p0" else ("layers", "dev")
        tfs = files(tag, tr_split) if tag != "full" else files("full", "full_endpoints") + files("full", "full_patterns")
        tl = torch.load(tfs[0])["layers"] if tag != "p0" else [-1]
        tr = Rows(tfs, li, tl.index(pl) if pl is not None else None)
        dli = None
        if dev_tag == "layers":   # map the train layer (by value) to its position in the 5-layer dev files
            tr_layers = torch.load(files(tag, tr_split if tag != "full" else "full_endpoints")[0])["layers"]
            dv_layers = torch.load(files("layers", "dev")[0])["layers"]; dli = dv_layers.index(tr_layers[li or 0])
        dv = Rows(files(dev_tag, dev_split), dli, dv_layers.index(pl) if (pl is not None and dev_tag == "layers") else None)
        head = train_head(tr, cfg); r, _ = evaluate(head, dv); T = fit_T(head, dv)
        print(summarize(a.head or "saved", r), flush=True)
        torch.save({"state": head.state_dict(), "cfg": cfg, "decide_layer": tl[li or 0] if tag != "p0" else -1, "pool_layer": pl, "qvocab": head.qvocab, "T": T, "dev": r["endpoints"], "patterns": r["patterns"]["macro_auroc"]}, a.head)
        save("save", {"cfg": cfg, "tag": tag, "layer_pos": li, "path": a.head, "dev": {"score": r["score"], "endpoints": r["endpoints"], "patterns_macro": r["patterns"]["macro_auroc"]}})
    elif a.stage == "robust":
        ck = torch.load(a.head, weights_only=False); cfg = ck["cfg"]
        tr = Rows(files("p0", "train")); head = train_head(tr, cfg, log=False) if not ck.get("state") else None
        if head is None:
            head = make_head(cfg, tr.d, ck["qvocab"]).to(DEV); head.load_state_dict(ck["state"]); head.qvocab = ck["qvocab"]; head.eval()
        dv, rb = Rows(files("p0", "calib")), Rows(files("final", "dev_robust"))
        _, Zd = evaluate(head, dv); _, Zr = evaluate(head, rb)
        base = {(p, q): p_yes(z, perm)[1] for z, p, q, perm in zip(Zd, dv.path, dv.qid, dv.perm) if len(perm) == 2}
        views = defaultdict(list)
        for i, (z, p, q, perm) in enumerate(zip(Zr, rb.path, rb.qid, rb.perm)):
            if len(perm) == 2 and (p, q) in base: views[q].append((base[(p, q)], p_yes(z, perm)[1], rb.canon[i]))
        out = {}
        for q, v in views.items():
            b, s, y = map(np.array, zip(*v))
            out[q] = {"flip_rate": float(np.mean((b >= 0.5) != (s >= 0.5))), "mean_abs_dp": float(np.mean(np.abs(b - s))),
                      "auroc_variants": float(roc_auc_score(y, s)), "auroc_ensemble_hint": None}
        print(json.dumps(out, indent=1)); save("robust", {"head": a.head, "robust": out})
    print(f"[kev-heads] {a.stage} done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
