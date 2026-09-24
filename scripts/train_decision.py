"""Kev sprint P1/P2: train a decision LoRA (+ pointer head, optionally the bridge) end-to-end in the row form.

    torchrun --nproc_per_node=2 scripts/train_decision.py --out analysis/kev/p1 --init_head analysis/kev/results/best_head.pt
    ... --train_bridge --bridge_lr 1e-5 --out analysis/kev/p2 --init_from analysis/kev/p1/last.pt       # P2

Base = champion 72g2pvq9 with its generation LoRA MERGED; a fresh "decision" LoRA (r=16) is added on top, so the
generation model is recovered exactly by disabling the decision adapter (P1; in P2 the bridge also changes).
Hazard R16 (Sep 24): hidden-state numerics depend on batch shape; if batch composition depends on which labels an ECG
has, features can leak label availability (the pooled-ECG SHD "gain" 0.756 -> 0.822 was exactly this). So: rows are
padded to a fixed length, training asks exactly max_q questions per ECG, and evaluation batches by QUESTION at a fixed
batch size -- composition is label-independent everywhere.
DDP rules (Sep-23 lesson): every rank runs the same collectives in the same order -- training steps are
lock-step, evaluation is rank-split with all_gather_object, no rank-conditional communication.
"""
import argparse, datetime, json, math, os, pickle, random, sys, time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, "/volume/ECG_tokenizer")
from data.decision_dataset import make_question  # noqa: E402
from models.decision_head import row_ids, rps_loss, softmax_np  # noqa: E402
from scripts.binary_auroc_eval import load_ecg_signal, load_model  # noqa: E402
from scripts.kev_heads import ENDPOINTS, LinPointer, MLPPointer, make_head  # noqa: E402

CHAMPION = "/volume/ECG_tokenizer/checkpoints/ECG_Tokenizer_LLM_Finetuning/ECG_tokenizer_MedGemma/72g2pvq9_20260822-174049/best_model.pt"
SPLITS = "/volume/ECG_tokenizer/analysis/kev/splits_v2.pkl"
PAT = {}      # path -> row of the 77-pattern label matrix (filled in main)
L_FIX = 128   # every row padded to this length (longest question row = 124 tokens) -- hazard R16, see docstring


class RecDS(Dataset):
    def __init__(self, recs): self.recs = recs
    def __len__(self): return len(self.recs)
    def __getitem__(self, i): return i, load_ecg_signal(self.recs[i]["path"])[0]


class DecisionModel(nn.Module):
    """ECG wrapper (encoder/quantizer/bridge) + merged-champion LLM with a decision LoRA + pointer head."""
    def __init__(self, wrapper, tok, head, train_bridge=False, decide_layer=-1, pool_layer=18):
        super().__init__()
        self.w, self.tok, self.head, self.train_bridge = wrapper, tok, head, train_bridge
        self.decide_layer, self.pool_layer = decide_layer, pool_layer
        self.img_id = tok.convert_tokens_to_ids("<start_of_image>")

    def forward(self, ecgs, rows):
        w = self.w; dec = w.decoder; dev = ecgs.device
        with torch.set_grad_enabled(self.train_bridge):
            quantized, indices, _ = w.quantizer(w.encoder(ecgs))
            codes = w._extract_primary_codes(indices, w.num_codebooks_kept, w.codebook_offset)
        e_idx = torch.tensor([r[0] for r in rows], device=dev)
        L = max(L_FIX, max(len(r[1]) for r in rows)); pad = self.tok.pad_token_id or 0
        ids = torch.full((len(rows), L), pad, dtype=torch.long, device=dev); mask = torch.zeros_like(ids)
        for i, r in enumerate(rows):
            ids[i, : len(r[1])] = torch.tensor(r[1], device=dev); mask[i, : len(r[1])] = 1
        with torch.set_grad_enabled(self.train_bridge):
            embeds, attn, prefix = dec._prepare_inputs_for_generation(ids, mask, quantized[e_idx], codes[e_idx],
                                                                     detach_soft_prompts=not self.train_bridge)
        assert prefix == 0
        n_ecg = embeds.size(1) - L
        hs = dec.llm_model(inputs_embeds=embeds, attention_mask=attn, token_type_ids=torch.zeros_like(attn), output_hidden_states=True,
                           logits_to_keep=1, return_dict=True).hidden_states
        h = hs[self.decide_layer].float(); hp = hs[self.pool_layer]
        sh = lambda i, p: p + n_ecg if p > r_img[i] else p
        r_img = [r[1].index(self.img_id) for r in rows]
        hd = torch.stack([h[i, sh(i, r[3])] for i, r in enumerate(rows)])
        K = max(len(r[2]) for r in rows)
        ho = torch.zeros(len(rows), K, h.size(-1), device=dev); om = torch.zeros(len(rows), K, dtype=torch.bool, device=dev)
        for i, r in enumerate(rows):
            ho[i, : len(r[2])] = h[i, [sh(i, p) for p in r[2]]]; om[i, : len(r[2])] = True
        pool = torch.stack([hp[i, r_img[i] + 1: r_img[i] + 1 + n_ecg].float().mean(0) for i in range(len(rows))])
        return hd, ho, om, pool


def pointer_logits(head, hd, ho, om, qidx, pool=None):
    z = head(hd, ho, qidx, pool if getattr(head, "use_pool", False) else None)
    return z.masked_fill(~om, -1e4)


def build_rows(tok, batch, recs, rng, max_q, train=True):
    rows, meta = [], []
    for e, (ri, _) in enumerate(batch):
        r = recs[ri]; qs = r["questions"]
        if train:   # exactly max_q questions per ECG: its endpoint questions (shuffled) + pattern questions to fill
            ep = [q for q in qs if not q.qid.startswith("pat:")]; ep = [ep[j] for j in rng.permutation(len(ep))][:max_q]
            pt = [q for q in qs if q.qid.startswith("pat:")]
            if len(pt) < max_q - len(ep):   # records carry few pattern questions: draw more from the ECG's pattern labels
                have = {q.qid for q in pt}
                row = PAT["idx"][r["path"]]
                extra = [make_question("pat:" + PAT["names"][j], int(PAT["M"][row, j] > 0), rng)
                         for j in rng.permutation(len(PAT["names"])) if "pat:" + PAT["names"][j] not in have]
                pt = pt + extra
            pt = [pt[j] for j in rng.permutation(len(pt))][: max_q - len(ep)]; qs = ep + pt
        for q in qs:
            if train: q = make_question(q.qid, q.perm[q.label], rng)   # fresh wording + option order every time
            ids, oi, di = row_ids(tok, q.instr, q.options)
            rows.append((e, ids, oi, di)); meta.append((q.qid, q.qtype, q.label, q.perm))
    return rows, meta


class ItemDS(Dataset):
    """One (ECG, question) item per sample -- evaluation batches rows of the SAME question (hazard R16)."""
    def __init__(self, items): self.items = items
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return i, load_ecg_signal(self.items[i][0])[0]


def eval_items(recs):
    items = [(r["path"], q) for r in recs for q in r["questions"]]
    return sorted(items, key=lambda it: (it[1].qid, it[0]))


@torch.no_grad()
def evaluate(model, head, tok, recs, rank, world, dev, bs=32, return_rows=False):
    """Rank-split dev evaluation; every rank calls all_gather_object exactly once (lock-step)."""
    model.eval(); head.eval(); items = eval_items(recs)[rank::world]; out = []
    for batch in DataLoader(ItemDS(items), batch_size=bs, num_workers=8, collate_fn=lambda b: b):
        ecgs = torch.stack([x for _, x in batch]).to(dev); rows, meta = [], []
        for e, (ii, _) in enumerate(batch):
            path, q = items[ii]; ids, oi, di = row_ids(tok, q.instr, q.options)
            rows.append((e, ids, oi, di)); meta.append((q.qid, q.perm, q.perm[q.label], path))
        hd, ho, om, pool = model(ecgs, rows)
        qi = torch.tensor([head.qvocab.get(m[0], 0) for m in meta], device=dev)
        z = pointer_logits(head, hd, ho, om, qi, pool).cpu().numpy()
        for j, m in enumerate(meta): out.append((m[0], m[1], m[2], z[j][: len(m[1])], m[3]))
    allout = [None] * world; dist.all_gather_object(allout, out)
    model.train(); head.train()
    rows = [x for o in allout for x in o]
    if return_rows: return rows
    from sklearn.metrics import roc_auc_score
    by = {}
    for q, perm, canon, z, _ in rows:
        if len(perm) != 2: continue
        p = softmax_np(z); c = np.zeros_like(p); c[perm] = p
        by.setdefault(q, ([], []))[0].append(canon); by[q][1].append(c[1])
    res = {q: float(roc_auc_score(*map(np.array, by[q]))) for q in ENDPOINTS if q in by}
    pats = [roc_auc_score(np.array(v[0]), np.array(v[1])) for q, v in by.items()
            if q.startswith("pat:") and sum(v[0]) >= 10 and len(v[0]) - sum(v[0]) >= 10]
    res["patterns_macro"] = float(np.mean(pats)) if pats else float("nan")
    res["score"] = float(np.mean([res[q] for q in ENDPOINTS if q in res] + [res["patterns_macro"]]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True); ap.add_argument("--init_head", required=True); ap.add_argument("--init_from", default="")
    ap.add_argument("--lora_r", type=int, default=16); ap.add_argument("--lr", type=float, default=5e-5); ap.add_argument("--head_lr", type=float, default=1e-4)
    ap.add_argument("--train_bridge", action="store_true"); ap.add_argument("--bridge_lr", type=float, default=1e-5)
    ap.add_argument("--ecg_batch", type=int, default=8); ap.add_argument("--max_q", type=int, default=8); ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--epochs", type=float, default=1.0); ap.add_argument("--eval_every", type=int, default=4000); ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--train_splits", default="full_endpoints,full_patterns"); ap.add_argument("--sex_state", action="store_true")
    ap.add_argument("--dev_limit", type=int, default=0)
    ap.add_argument("--truncate_layers", type=int, default=0); ap.add_argument("--decide_layer", type=int, default=-1); ap.add_argument("--pool_layer", type=int, default=18)
    a = ap.parse_args()
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=2))
    rank, world = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(rank % torch.cuda.device_count())
    dev = torch.device("cuda", rank % torch.cuda.device_count()); os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(1000 + rank); random.seed(rank)
    from data.decision_dataset import TRAIN_PARQUET, load_ecg_table, pattern_labels
    names = pattern_labels(); tbl = load_ecg_table(TRAIN_PARQUET, names)
    PAT.update(names=names, M=tbl[names].to_numpy(dtype=np.float32), idx={p: i for i, p in enumerate(tbl["waveform_path_psa"])}); del tbl
    S = pickle.load(open(SPLITS, "rb")); recs = [r for s in a.train_splits.split(",") for r in S[s]]; dev_recs = S["dev"]
    if a.dev_limit: dev_recs = dev_recs[: a.dev_limit]
    order = np.random.default_rng(0).permutation(len(recs)).tolist(); mine = [recs[i] for i in order[rank::world]]

    wrapper, tok = load_model(CHAMPION, str(dev))
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
    dec = wrapper.decoder
    dec.llm_model = dec.llm_model.merge_and_unload()           # champion generation LoRA -> base weights
    for p in wrapper.parameters(): p.requires_grad_(False)
    dec.llm_model = get_peft_model(dec.llm_model, LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.05, bias="none",
                                   target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    if a.truncate_layers:   # decision-only: run just the blocks the readout needs (hs[L] = output of the first L blocks, un-normed)
        body = next(m for m in dec.llm_model.modules() if isinstance(getattr(m, "layers", None), nn.ModuleList) and hasattr(m, "config")
                    and getattr(m.config, "num_hidden_layers", 0) == len(m.layers))
        body.layers = body.layers[: a.truncate_layers]; body.config.num_hidden_layers = a.truncate_layers
        if getattr(body.config, "layer_types", None): body.config.layer_types = body.config.layer_types[: a.truncate_layers]
        assert max(a.decide_layer, a.pool_layer) < a.truncate_layers, "readout layer must be below the truncation (last hs is normed)"
        if rank == 0: print(f"[train-decision] truncated LLM to {a.truncate_layers} blocks", flush=True)
    dec.llm_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    dec.llm_model.enable_input_require_grads()
    bridge_params = []
    if a.train_bridge:
        for p in dec.bridge.parameters(): p.requires_grad_(True); bridge_params.append(p)
    ck = torch.load(a.init_head, map_location="cpu", weights_only=False)
    head = make_head(ck["cfg"], 2560, ck["qvocab"]); head.load_state_dict(ck["state"]); head.qvocab = ck["qvocab"]; head.to(dev)
    if a.init_from:
        st = torch.load(a.init_from, map_location="cpu", weights_only=False); set_peft_model_state_dict(dec.llm_model, st["lora"]); head.load_state_dict(st["head"])
        if st.get("bridge") and a.train_bridge: dec.bridge.load_state_dict(st["bridge"])
    wrapper.to(dev)
    model = DecisionModel(wrapper, tok, head, a.train_bridge, a.decide_layer, a.pool_layer)
    lora_params = [p for n, p in dec.llm_model.named_parameters() if p.requires_grad and "lora_" in n]
    groups = [{"params": lora_params, "lr": a.lr}, {"params": list(head.parameters()), "lr": a.head_lr}]
    if bridge_params: groups.append({"params": bridge_params, "lr": a.bridge_lr})
    trainable = nn.ModuleDict({"head": head})
    ddp_params = lora_params + list(head.parameters()) + bridge_params
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(mine) / a.ecg_batch / a.accum)
    total = a.max_steps or int(steps_per_epoch * a.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    qvocab = head.qvocab

    def sync_grads():   # lock-step: identical all_reduce list on every rank, every optimizer step
        for p in ddp_params:
            if p.grad is None: p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

    log = open(f"{a.out}/train_log.jsonl", "a") if rank == 0 else None
    if rank == 0: print(f"[train-decision] world {world}, {len(recs)} records, {total} optimizer steps, trainable lora {sum(p.numel() for p in lora_params)/1e6:.1f}M"
                        f"{' + bridge ' + str(round(sum(p.numel() for p in bridge_params)/1e6, 1)) + 'M' if bridge_params else ''}", flush=True)
    res0 = evaluate(model, head, tok, dev_recs, rank, world, dev)
    if rank == 0: print("[train-decision] dev @0", json.dumps({k: round(v, 4) for k, v in res0.items()}), flush=True); log.write(json.dumps({"step": 0, "dev": res0}) + "\n"); log.flush()
    best = res0["score"]; step = 0; t0 = time.time(); model.train(); head.train()
    dl = DataLoader(RecDS(mine), batch_size=a.ecg_batch, shuffle=True, num_workers=8, collate_fn=lambda b: b, drop_last=True,
                    generator=torch.Generator().manual_seed(rank), persistent_workers=True)
    it = iter(dl); micro = 0; run_loss = 0.0; run_n = 0
    while step < total:
        try: batch = next(it)
        except StopIteration: it = iter(dl); batch = next(it)
        ecgs = torch.stack([x for _, x in batch]).to(dev)
        rows, meta = build_rows(tok, batch, mine, rng, a.max_q)
        hd, ho, om, pool = model(ecgs, rows)
        qi = torch.tensor([qvocab.get(m[0], 0) for m in meta], device=dev)
        z = pointer_logits(head, hd, ho, om, qi, pool); y = torch.tensor([m[2] for m in meta], device=dev)
        loss = F.cross_entropy(z, y, reduction="none")
        sc = torch.tensor([m[1] == "score" for m in meta], device=dev)
        if sc.any(): loss = loss + 0.5 * rps_loss(z, y, om) * sc.float()
        loss = loss.mean() / a.accum; loss.backward(); run_loss += loss.item() * a.accum; run_n += 1; micro += 1
        if micro % a.accum: continue
        sync_grads(); nn.utils.clip_grad_norm_(ddp_params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
        if rank == 0 and step % 50 == 0:
            el = time.time() - t0
            print(f"[train-decision] step {step}/{total} loss {run_loss / run_n:.4f} {el / step:.2f}s/step eta {(total - step) * el / step / 3600:.1f}h", flush=True)
            log.write(json.dumps({"step": step, "loss": run_loss / run_n}) + "\n"); log.flush(); run_loss = run_n = 0
        if step % a.eval_every == 0 or step == total:
            res = evaluate(model, head, tok, dev_recs, rank, world, dev)
            if rank == 0:
                print(f"[train-decision] dev @{step}", json.dumps({k: round(v, 4) for k, v in res.items()}), flush=True)
                log.write(json.dumps({"step": step, "dev": res}) + "\n"); log.flush()
                st = {"lora": get_peft_model_state_dict(dec.llm_model), "head": head.state_dict(), "qvocab": qvocab, "cfg": ck["cfg"],
                      "lora_r": a.lora_r, "step": step, "dev": res, "bridge": dec.bridge.state_dict() if a.train_bridge else None}
                torch.save(st, f"{a.out}/last.pt")
                if res["score"] > best: best = res["score"]; torch.save(st, f"{a.out}/best.pt"); print(f"[train-decision] new best {best:.4f}", flush=True)
            dist.barrier()
    if rank == 0: print("[train-decision] done", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
