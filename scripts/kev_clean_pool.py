"""Leak check for the pooled ECG-token feature: recompute the layer-L ECG-token pool with ONE fixed, label-independent
row per ECG (same dummy question, identical lengths), so numerics cannot depend on which questions an ECG has."""
import pickle, sys, torch
from torch.utils.data import DataLoader
sys.path.insert(0, "/volume/ECG_tokenizer")
from scripts.kev_extract import Recs, CHAMPION
from scripts.binary_auroc_eval import load_model
from models.decision_head import extract_rows_multi, row_ids
split, layer = sys.argv[1], int(sys.argv[2])
S = pickle.load(open("/volume/ECG_tokenizer/analysis/kev/splits_v2.pkl", "rb")); recs = S[split]
m, tok = load_model(CHAMPION, "cuda:0"); m.eval()
ids, oi, di = row_ids(tok, "Does this ECG show Afib?", ["No", "Yes"])
out = {}
for batch in DataLoader(Recs(recs), batch_size=16, num_workers=8, collate_fn=lambda b: b):
    ecgs = torch.stack([x for _, x in batch]); rows = [(e, ids, oi, di) for e in range(len(batch))]
    _, _, pool = extract_rows_multi(m, tok, ecgs, rows, "cuda:0", [layer], check=False)
    for (ri, _), p in zip(batch, pool[:, 0]): out[recs[ri]["path"]] = p.to(torch.bfloat16).cpu()
torch.save(out, f"/volume/ECG_tokenizer/analysis/kev/clean_pool_{split}_L{layer}.pt"); print("done", split, len(out))
