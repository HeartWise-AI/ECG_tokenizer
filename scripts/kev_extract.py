"""Kev sprint extractor (docs/readout/KEV_AUROC_SPRINT_PLAN.md): frozen-champion features for any split in a splits pickle,
at several layers, with a pooled ECG-token embedding per record, sharded across GPUs.

    # build the sprint splits once (dev = P0 calib; dev_robust; layer_train; full_endpoints; full_patterns)
    PYTHONPATH=. .venv/bin/python scripts/kev_extract.py --build_splits
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python scripts/kev_extract.py --split dev --layers 12,18,24,30,-1 --tag layers
    CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python scripts/kev_extract.py --split full_endpoints --layers -1 --shard 1/2

Chunks: <out>/<tag>/<split>_s<shard>_<chunk>.pt = {h_decide [R,nL,d], h_opts [sumK,nL,d], opt_off [R+1],
pool [n_rec,nL,d], meta [dict per row, incl. rec_local], layers}. bf16 (mid-layer residual norms reach ~5e4, past fp16 range). Resumable.
"""
import argparse, os, pickle, random, sys, time
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/volume/ECG_tokenizer")
from data.decision_dataset import build_full_splits, build_robust_split  # noqa: E402
from models.decision_head import extract_rows_multi, row_ids  # noqa: E402
from scripts.binary_auroc_eval import load_ecg_signal, load_model  # noqa: E402

ROOT = "/volume/ECG_tokenizer/analysis/kev"
P0_SPLITS = "/volume/ECG_tokenizer/analysis/kev_p0/splits.pkl"
CHAMPION = "/volume/ECG_tokenizer/checkpoints/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma/72g2pvq9_20260822-174049/best_model.pt"


class Recs(Dataset):
    def __init__(self, recs): self.recs = recs
    def __len__(self): return len(self.recs)
    def __getitem__(self, i): return i, load_ecg_signal(self.recs[i]["path"])[0]


def build_splits():
    p0 = pickle.load(open(P0_SPLITS, "rb"))
    dev = p0["calib"]                                   # patient-disjoint, fixed wording, canonical order (P0)
    rnd = random.Random(0)
    layer_train = rnd.sample(p0["train"], 10000)
    dev_pids = {r["pid"] for r in dev}
    t = time.time(); full = build_full_splits(dev_pids)
    s = {"dev": dev, "dev_robust": build_robust_split(dev), "layer_train": layer_train, **full}
    pickle.dump(s, open(f"{ROOT}/splits_v2.pkl", "wb"))
    print(f"[kev-extract] splits built in {time.time()-t:.0f}s:", {k: (len(v), sum(len(r['questions']) for r in v)) for k, v in s.items()}, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build_splits", action="store_true"); ap.add_argument("--split"); ap.add_argument("--layers", default="-1")
    ap.add_argument("--tag", default="final"); ap.add_argument("--shard", default="0/1"); ap.add_argument("--checkpoint", default=CHAMPION)
    ap.add_argument("--ecgs_per_chunk", type=int, default=2000); ap.add_argument("--ecg_batch", type=int, default=8)
    ap.add_argument("--max_rows", type=int, default=256); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(ROOT, exist_ok=True)
    if a.build_splits:
        build_splits(); return
    layers = [int(x) for x in a.layers.split(",")]
    si, sn = (int(x) for x in a.shard.split("/"))
    recs_all = pickle.load(open(f"{ROOT}/splits_v2.pkl", "rb"))[a.split]
    recs = recs_all[si::sn]
    if a.limit: recs = recs[: a.limit]
    out = f"{ROOT}/{a.tag}"; os.makedirs(out, exist_ok=True)
    model, tok = load_model(a.checkpoint, "cuda:0"); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    for c0 in range(0, len(recs), a.ecgs_per_chunk):
        f = f"{out}/{a.split}_s{si}_{c0 // a.ecgs_per_chunk:04d}.pt"
        if os.path.exists(f): continue
        chunk = recs[c0: c0 + a.ecgs_per_chunk]
        HD, HO, POOL, meta = [], [], [None] * len(chunk), []
        t = time.time()
        for batch in DataLoader(Recs(chunk), batch_size=a.ecg_batch, num_workers=a.workers, collate_fn=lambda b: b):
            ecgs = torch.stack([x for _, x in batch]); rows, rmeta, first_row = [], [], {}
            for e, (ri, _) in enumerate(batch):
                r = chunk[ri]
                for q in r["questions"]:
                    ids, oi, di = row_ids(tok, q.instr, q.options)
                    first_row.setdefault(ri, len(rows)); rows.append((e, ids, oi, di))
                    rmeta.append({"rec_local": ri, "path": r["path"], "pid": str(r["pid"]), "qid": q.qid, "qtype": q.qtype,
                                  "label": q.label, "perm": q.perm, "K": len(q.options)})
            pools = []
            for s in range(0, len(rows), a.max_rows):
                hd, ho, pool = extract_rows_multi(model, tok, ecgs, rows[s: s + a.max_rows], "cuda:0", layers, check=(s == 0))
                HD.append(hd.to(torch.bfloat16).cpu()); HO += [x.to(torch.bfloat16).cpu() for x in ho]; pools.append(pool.to(torch.bfloat16).cpu())
            pools = torch.cat(pools)
            for ri, j in first_row.items(): POOL[ri] = pools[j]
            meta += rmeta
        off = [0]
        for x in HO: off.append(off[-1] + x.size(0))
        d = POOL[next(i for i, x in enumerate(POOL) if x is not None)].shape
        POOL = torch.stack([x if x is not None else torch.zeros(d, dtype=torch.bfloat16) for x in POOL])
        torch.save({"h_decide": torch.cat(HD), "h_opts": torch.cat(HO), "opt_off": torch.tensor(off), "pool": POOL,
                    "meta": meta, "layers": layers}, f + ".tmp")
        os.replace(f + ".tmp", f)
        print(f"[kev-extract] {a.split} s{si} chunk {c0 // a.ecgs_per_chunk}: {len(chunk)} ECGs, {len(meta)} rows, {time.time()-t:.0f}s", flush=True)
    print(f"[kev-extract] {a.split} shard {a.shard} done", flush=True)


if __name__ == "__main__":
    main()
