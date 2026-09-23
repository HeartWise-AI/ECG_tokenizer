"""Kev P0, step 1: extract frozen-champion features for every (ECG, question) row.

    CUDA_VISIBLE_DEVICES=2 PYTHONPATH=. .venv/bin/python scripts/kev_p0_extract.py --out analysis/kev_p0 [--limit 50]

Writes <out>/splits.pkl (the question records, built once, seeded) and resumable chunks
<out>/feats/<split>_<chunk>.pt = {h_decide [R,d] fp16, h_opts [sumK,d] fp16, opt_off [R+1], meta [list of dict]}.
The backbone (tokenizer + bridge + MedGemma + LoRA of 72g2pvq9) is frozen; the pointer head is trained offline
(scripts/kev_p0_head.py).
"""
import argparse, os, pickle, sys, time
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/volume/ECG_tokenizer")
from data.decision_dataset import build_p0_splits, make_question  # noqa: E402
from models.decision_head import extract_rows, row_ids  # noqa: E402
from scripts.binary_auroc_eval import load_ecg_signal, load_model  # noqa: E402

CHAMPION = "/volume/ECG_tokenizer/checkpoints/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma/72g2pvq9_20260822-174049/best_model.pt"


class Recs(Dataset):
    def __init__(self, recs): self.recs = recs
    def __len__(self): return len(self.recs)
    def __getitem__(self, i): return i, load_ecg_signal(self.recs[i]["path"])[0]


def canonicalize(recs):
    """Calibration rows use the fixed evaluation wording and canonical option order, like the test rows."""
    for r in recs:
        r["questions"] = [make_question(q.qid, q.perm[q.label], None) for q in r["questions"]]
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/volume/ECG_tokenizer/analysis/kev_p0"); ap.add_argument("--checkpoint", default=CHAMPION)
    ap.add_argument("--splits", default="train,calib,test_endpoints,test_patterns"); ap.add_argument("--ecgs_per_chunk", type=int, default=2000)
    ap.add_argument("--ecg_batch", type=int, default=8); ap.add_argument("--max_rows", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0, help="smoke: only the first N records per split"); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    os.makedirs(f"{a.out}/feats", exist_ok=True)
    sp = f"{a.out}/splits.pkl"
    if not os.path.exists(sp):
        t = time.time(); s = build_p0_splits(); s["calib"] = canonicalize(s["calib"])
        pickle.dump(s, open(sp, "wb")); print(f"[kev-p0] built splits in {time.time()-t:.0f}s:", {k: (len(v), sum(len(r['questions']) for r in v)) for k, v in s.items()}, flush=True)
    splits = pickle.load(open(sp, "rb"))
    model, tok = load_model(a.checkpoint, "cuda:0"); model.eval()
    for p in model.parameters(): p.requires_grad_(False)
    for name in a.splits.split(","):
        recs = splits[name][: a.limit] if a.limit else splits[name]
        for c0 in range(0, len(recs), a.ecgs_per_chunk):
            f = f"{a.out}/feats/{name}_{c0 // a.ecgs_per_chunk:04d}.pt"
            if os.path.exists(f): continue
            chunk = recs[c0: c0 + a.ecgs_per_chunk]
            HD, HO, off, meta = [], [], [0], []
            dl = DataLoader(Recs(chunk), batch_size=a.ecg_batch, num_workers=a.workers, collate_fn=lambda b: b)
            t = time.time()
            for batch in dl:
                ecgs = torch.stack([x for _, x in batch]); rows, rmeta = [], []
                for e, (ri, _) in enumerate(batch):
                    r = chunk[ri]
                    for q in r["questions"]:
                        ids, oi, di = row_ids(tok, q.instr, q.options)
                        rows.append((e, ids, oi, di))
                        rmeta.append({"rec": c0 + ri, "path": r["path"], "pid": str(r["pid"]), "qid": q.qid, "qtype": q.qtype,
                                      "label": q.label, "perm": q.perm, "K": len(q.options)})
                for s in range(0, len(rows), a.max_rows):
                    hd, ho = extract_rows(model, tok, ecgs, rows[s: s + a.max_rows], "cuda:0", check=(s == 0))
                    HD.append(hd.half().cpu()); HO += [x.half().cpu() for x in ho]
                meta += rmeta
            for x in HO: off.append(off[-1] + x.size(0))
            torch.save({"h_decide": torch.cat(HD), "h_opts": torch.cat(HO), "opt_off": torch.tensor(off), "meta": meta}, f + ".tmp")
            os.replace(f + ".tmp", f)
            print(f"[kev-p0] {name} chunk {c0 // a.ecgs_per_chunk}: {len(chunk)} ECGs, {len(meta)} rows, {time.time()-t:.0f}s", flush=True)
    print("[kev-p0] extraction done", flush=True)


if __name__ == "__main__":
    main()
