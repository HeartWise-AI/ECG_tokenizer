"""Kev sprint Days 6-7: score a decision candidate on dev / dev_robust / TEST under the clean protocol (hazard R16:
fixed padding, question-batched rows). Writes per-row probabilities so candidates can be ensembled and compared paired.

    CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 scripts/kev_final_eval.py --name p1 --ckpt analysis/kev/p1/best.pt --split dev
    ... --name b1 --head analysis/kev/results/B1_L18.pt --split test          # frozen champion + offline head

Output: analysis/kev/eval/<name>_<split>.pkl = list of (qid, perm, canonical_label, logits, path).
"""
import argparse, datetime, os, pickle, sys
import torch
import torch.distributed as dist
import torch.nn as nn

sys.path.insert(0, "/volume/ECG_tokenizer")
from scripts.binary_auroc_eval import load_model  # noqa: E402
from scripts.kev_heads import make_head  # noqa: E402
from scripts.train_decision import CHAMPION, DecisionModel, evaluate  # noqa: E402

SPLIT_SRC = {"dev": ("/volume/ECG_tokenizer/analysis/kev/splits_v2.pkl", "dev"),
             "dev_robust": ("/volume/ECG_tokenizer/analysis/kev/splits_v2.pkl", "dev_robust"),
             "test_endpoints": ("/volume/ECG_tokenizer/analysis/kev_p0/splits.pkl", "test_endpoints"),
             "test_patterns": ("/volume/ECG_tokenizer/analysis/kev_p0/splits.pkl", "test_patterns")}


def build(ckpt, head_path, dev, decide_layer=18, truncate=19):
    from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
    wrapper, tok = load_model(CHAMPION, str(dev)); dec = wrapper.decoder
    dec.llm_model = dec.llm_model.merge_and_unload()
    st = torch.load(ckpt, map_location="cpu", weights_only=False) if ckpt else None
    if st is not None:
        dec.llm_model = get_peft_model(dec.llm_model, LoraConfig(r=st["lora_r"], lora_alpha=2 * st["lora_r"], lora_dropout=0.0, bias="none",
                                       target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    body = next(m for m in dec.llm_model.modules() if isinstance(getattr(m, "layers", None), nn.ModuleList) and hasattr(m, "config")
                and getattr(m.config, "num_hidden_layers", 0) == len(m.layers))
    body.layers = body.layers[:truncate]; body.config.num_hidden_layers = truncate
    if getattr(body.config, "layer_types", None): body.config.layer_types = body.config.layer_types[:truncate]
    if st is not None:
        set_peft_model_state_dict(dec.llm_model, st["lora"])
        if st.get("bridge"): dec.bridge.load_state_dict(st["bridge"])
        head = make_head(st["cfg"], 2560, st["qvocab"]); head.load_state_dict(st["head"]); head.qvocab = st["qvocab"]
    else:
        ck = torch.load(head_path, map_location="cpu", weights_only=False)
        head = make_head(ck["cfg"], 2560, ck["qvocab"]); head.load_state_dict(ck["state"]); head.qvocab = ck["qvocab"]
    wrapper.to(dev); head.to(dev)
    return DecisionModel(wrapper, tok, head, False, decide_layer, decide_layer), head, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--ckpt", default=""); ap.add_argument("--head", default="")
    ap.add_argument("--split", required=True, help="dev | dev_robust | test (= test_endpoints + test_patterns)")
    ap.add_argument("--limit", type=int, default=0, help="smoke only: first N records per split")
    a = ap.parse_args()
    dist.init_process_group("nccl", timeout=datetime.timedelta(hours=3))
    rank, world = dist.get_rank(), dist.get_world_size(); torch.cuda.set_device(rank); dev = torch.device("cuda", rank)
    model, head, tok = build(a.ckpt, a.head, dev)
    splits = ["test_endpoints", "test_patterns"] if a.split == "test" else [a.split]
    rows = []
    for sp in splits:
        path, key = SPLIT_SRC[sp]; recs = pickle.load(open(path, "rb"))[key]
        if a.limit: recs = recs[: a.limit]
        rows += evaluate(model, head, tok, recs, rank, world, dev, return_rows=True)
    if rank == 0:
        os.makedirs("/volume/ECG_tokenizer/analysis/kev/eval", exist_ok=True)
        pickle.dump(rows, open(f"/volume/ECG_tokenizer/analysis/kev/eval/{a.name}{'_SMOKE' if a.limit else ''}_{a.split}.pkl", "wb"))
        print(f"[kev-final-eval] {a.name} {a.split}: {len(rows)} rows saved", flush=True)
    dist.barrier(); dist.destroy_process_group()


if __name__ == "__main__":
    main()
