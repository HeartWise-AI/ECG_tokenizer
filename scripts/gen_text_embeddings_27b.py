"""Pre-generate the MedGemma-27B text-bank embedding cache for SigLIP Phase-1.

Mirrors SiglipPhase1Project._prepare_text_embeddings EXACTLY:
  - AutoModel in fp32, input-embedding table only
  - tokenize with add_special_tokens=False, truncation max_length=256
  - mean-pool over non-pad tokens (fp32), then L2-normalize
  - store target_std = std of the input-embedding weight matrix

Output dim must be 5376 (MedGemma-27B text_config.hidden_size).
"""
import os
import torch
import torch.nn.functional as F
import pandas as pd
from transformers import AutoModel, AutoTokenizer

MODEL = "google/medgemma-27b-it"
TEXT_BANK = "/volume/ECG_tokenizer/output/siglip_alignment_translated/text_bank.csv"
OUT = "/volume/ECG_tokenizer/output/siglip_alignment_translated/text_embeddings_medgemma27b.pt"

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def pool(input_ids, attention_mask, embedding_layer):
    mask = attention_mask.unsqueeze(-1).to(dtype=torch.float32)
    tok = embedding_layer(input_ids)
    summed = (tok.float() * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1.0)
    return F.normalize(summed / counts, dim=-1)


def main():
    df = pd.read_csv(TEXT_BANK)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token or tok.bos_token

    print(f"Loading {MODEL} in fp32 on CPU (one-time)...")
    model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float32, trust_remote_code=True)
    model.eval().to("cpu")
    emb = model.get_input_embeddings()
    target_std = float(emb.weight.float().std().item())
    print(f"input-embedding dim={emb.weight.shape[1]}  target_std={target_std:.6f}")

    texts = df["text"].tolist()
    text_ids = df["text_id"].tolist()
    chunks = []
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            batch = texts[start:start + 64]
            inp = tok(batch, return_tensors="pt", padding=True, truncation=True,
                      max_length=256, add_special_tokens=False)
            chunks.append(pool(inp["input_ids"], inp["attention_mask"], emb).cpu())
    embeddings = F.normalize(torch.cat(chunks, dim=0).float(), dim=-1)
    text_id_to_idx = {tid: i for i, tid in enumerate(text_ids)}

    assert embeddings.shape == (len(text_ids), 5376), embeddings.shape
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    torch.save({"embeddings": embeddings, "text_id_to_idx": text_id_to_idx,
                "target_std": target_std}, OUT)
    print(f"Saved {tuple(embeddings.shape)} -> {OUT}")


if __name__ == "__main__":
    main()
