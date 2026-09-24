"""Kev-style decision mode on the ECG->MedGemma model (docs/readout/KEV_DECISION_MODEL_PLAN.md).

Row form (Kev `rows_of`): each (ECG, question) is one causal row in the model's TRAINING chat template
(ECGClinicalReportDataset, medgemma style), with the options listed as lettered lines -- the format the model already
saw in its multiple-choice training rows -- so a frozen backbone stays in distribution:

    <bos><start_of_turn>system\n{SYS}<end_of_turn>\n<start_of_turn>user\n<start_of_image>[32 ECG tokens]\n\n
    Question: {instr}\n\nOptions:\nA. {opt_1}\nB. {opt_2}\n...\nSelect the single best option.<end_of_turn>\n
    <start_of_turn>model\n                                              <- last token = the <decide> position

Pointer readout (Kev `PointerHead`): z_k = <W_q h(decide), W_k h(end of option k)> / sqrt(dp); softmax over options.
The end of option k is the last token of the line "X. {opt_k}". Questions never see each other (separate rows).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SYSTEM_MSG = "You are an expert cardiologist. You interpret ECGs and answer in a concise, structured way."
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


class PointerHead(nn.Module):
    def __init__(self, d: int, dp: int = 256):
        super().__init__()
        self.q, self.k = nn.Linear(d, dp), nn.Linear(d, dp)
        self.scale = 1 / math.sqrt(dp)
        # Gemma-3 final hidden states carry a few massive-activation dims (|h| ~ 130 on one dim, norm ~ 200); inputs are
        # standardised per dim with train-set statistics (set_input_stats), kept as buffers so they ship with the head.
        for name in ("mu_d", "sd_d", "mu_o", "sd_o"):
            self.register_buffer(name, torch.zeros(d) if name.startswith("mu") else torch.ones(d))

    def set_input_stats(self, h_decide: torch.Tensor, h_opts: torch.Tensor) -> None:
        for (mu, sd), x in (((self.mu_d, self.sd_d), h_decide), ((self.mu_o, self.sd_o), h_opts)):
            x = x.float(); mu.copy_(x.mean(0).to(mu.device)); sd.copy_(x.std(0).clamp_min(1e-3).to(sd.device))

    def forward(self, h_decide: torch.Tensor, h_opts: torch.Tensor, opt_mask: torch.Tensor | None = None) -> torch.Tensor:
        """h_decide [B,d], h_opts [B,K,d], opt_mask [B,K] (True = real option) -> logits [B,K]."""
        h_decide = (h_decide - self.mu_d) / self.sd_d
        h_opts = (h_opts - self.mu_o) / self.sd_o
        z = torch.einsum("bd,bkd->bk", self.q(h_decide), self.k(h_opts)) * self.scale
        return z if opt_mask is None else z.masked_fill(~opt_mask, torch.finfo(z.dtype).min)


def row_ids(tok, instr: str, options: list[str]) -> tuple[list[int], list[int], int]:
    """Token ids of one row (before ECG injection), the index of the last token of each option line, and the index of
    the final (decide) token. Built piecewise so the boundaries are exact."""
    def enc(text, special=False):
        return tok(text, add_special_tokens=special).input_ids
    ids = enc(f"<start_of_turn>system\n{SYSTEM_MSG}<end_of_turn>\n<start_of_turn>user\n<start_of_image>\n\n"
              f"Question: {instr}\n\nOptions:\n", special=True)
    opt_idx = []
    for letter, opt in zip(LETTERS, options):
        ids += enc(f"{letter}. {opt}")
        opt_idx.append(len(ids) - 1)
        ids += enc("\n")
    ids += enc("Select the single best option.<end_of_turn>\n<start_of_turn>model\n")
    return ids, opt_idx, len(ids) - 1


@torch.no_grad()
def extract_rows(model, tok, ecgs: torch.Tensor, rows: list[tuple[int, list[int], list[int], int]], device: str,
                 check: bool = True) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Frozen-backbone features for a batch of rows.
    ecgs [E,12,2500]; rows = [(ecg_index, ids, opt_idx, decide_idx)]. Returns h_decide [R,d] and per-row h_opts [K_r,d]
    (final-layer hidden states, fp32)."""
    ecgs = ecgs.to(device=device, dtype=torch.float32)
    feats = model.encoder(ecgs)
    quantized, indices, _ = model.quantizer(feats)
    codes = model._extract_primary_codes(indices, model.num_codebooks_kept, model.codebook_offset)
    dec = model.decoder
    e_idx = torch.tensor([r[0] for r in rows], device=device)
    L = max(len(r[1]) for r in rows)
    pad = tok.pad_token_id or 0
    ids = torch.full((len(rows), L), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), L), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r[1])] = torch.tensor(r[1]); mask[i, : len(r[1])] = 1
    embeds, attn, prefix = dec._prepare_inputs_for_generation(ids.to(device), mask.to(device), quantized[e_idx],
                                                             codes[e_idx], detach_soft_prompts=True)
    assert prefix == 0, "ECG injection fell back to a soft prefix; <start_of_image> missing"
    n_ecg = embeds.size(1) - L   # every row gets the same number of ECG tokens, inserted after <start_of_image>
    img_id = tok.convert_tokens_to_ids("<start_of_image>")
    img_pos = [r[1].index(img_id) for r in rows]
    shift = lambda i, p: p + n_ecg if p > img_pos[i] else p
    out = dec.llm_model(inputs_embeds=embeds, attention_mask=attn, output_hidden_states=True, logits_to_keep=1, return_dict=True)
    h = out.hidden_states[-1].float()
    if check:   # the mapped positions must hold exactly the embeddings of the tokens we think they hold
        emb = dec.llm_model.get_input_embeddings()
        for i, r in enumerate(rows[:4]):
            for p in r[2] + [r[3]]:
                ref = emb(torch.tensor([r[1][p]], device=device))[0].to(embeds.dtype)
                assert torch.equal(embeds[i, shift(i, p)], ref), f"position map broken at row {i} token {p}"
    hd = torch.stack([h[i, shift(i, r[3])] for i, r in enumerate(rows)])
    ho = [h[i, [shift(i, p) for p in r[2]]] for i, r in enumerate(rows)]
    return hd, ho


@torch.no_grad()
def extract_rows_multi(model, tok, ecgs: torch.Tensor, rows, device: str, layers=(-1,), check: bool = True):
    """Like extract_rows, for several layers at once, plus the mean of the ECG-token hidden states at each layer
    (question-independent: ECG tokens precede the question in a causal model). hidden_states[i] is the residual stream
    after block i (0 = embeddings); -1 is the final, normed layer.
    Returns hd [R,nL,d], ho list of [K_r,nL,d], pool [R,nL,d] (fp32)."""
    ecgs = ecgs.to(device=device, dtype=torch.float32)
    quantized, indices, _ = model.quantizer(model.encoder(ecgs))
    codes = model._extract_primary_codes(indices, model.num_codebooks_kept, model.codebook_offset)
    dec = model.decoder
    e_idx = torch.tensor([r[0] for r in rows], device=device)
    L = max(len(r[1]) for r in rows); pad = tok.pad_token_id or 0
    ids = torch.full((len(rows), L), pad, dtype=torch.long); mask = torch.zeros((len(rows), L), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r[1])] = torch.tensor(r[1]); mask[i, : len(r[1])] = 1
    embeds, attn, prefix = dec._prepare_inputs_for_generation(ids.to(device), mask.to(device), quantized[e_idx], codes[e_idx], detach_soft_prompts=True)
    assert prefix == 0, "ECG injection fell back to a soft prefix"
    n_ecg = embeds.size(1) - L
    img_id = tok.convert_tokens_to_ids("<start_of_image>")
    img_pos = [r[1].index(img_id) for r in rows]
    shift = lambda i, p: p + n_ecg if p > img_pos[i] else p
    if check:
        emb = dec.llm_model.get_input_embeddings()
        for i, r in enumerate(rows[:4]):
            for p in r[2] + [r[3]]:
                assert torch.equal(embeds[i, shift(i, p)], emb(torch.tensor([r[1][p]], device=device))[0].to(embeds.dtype)), "position map broken"
    hs = dec.llm_model(inputs_embeds=embeds, attention_mask=attn, output_hidden_states=True, logits_to_keep=1, return_dict=True).hidden_states
    H = torch.stack([hs[l] for l in layers], 2).float()          # [R, T, nL, d]
    hd = torch.stack([H[i, shift(i, r[3])] for i, r in enumerate(rows)])
    ho = [H[i, [shift(i, p) for p in r[2]]] for i, r in enumerate(rows)]
    pool = torch.stack([H[i, img_pos[i] + 1: img_pos[i] + 1 + n_ecg].mean(0) for i in range(len(rows))])
    return hd, ho, pool


def pad_options(h_opts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    K = max(x.size(0) for x in h_opts)
    out = torch.zeros(len(h_opts), K, h_opts[0].size(-1), dtype=h_opts[0].dtype, device=h_opts[0].device)
    m = torch.zeros(len(h_opts), K, dtype=torch.bool, device=h_opts[0].device)
    for i, x in enumerate(h_opts):
        out[i, : x.size(0)] = x; m[i, : x.size(0)] = True
    return out, m


def fit_temperature(logits: list[np.ndarray], labels: list[int], grid=np.exp(np.linspace(np.log(0.25), np.log(8), 121))) -> float:
    """Single temperature minimising NLL (Kev: argmax unchanged by construction)."""
    def nll(T):
        s = 0.0
        for z, y in zip(logits, labels):
            z = z / T; z = z - z.max(); s -= z[y] - np.log(np.exp(z).sum())
        return s
    return float(min(grid, key=nll))


def softmax_np(z: np.ndarray, T: float = 1.0) -> np.ndarray:
    z = z / T; z = z - z.max(); e = np.exp(z); return e / e.sum()


def rps_loss(logits: torch.Tensor, label: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Ranked probability score for ordinal (Score) questions; logits [B,K] masked, label [B]."""
    p = F.softmax(logits, -1) * mask
    cdf = p.cumsum(-1)[:, :-1]
    tgt = (torch.arange(p.size(1) - 1, device=p.device)[None] >= label[:, None]).float()
    valid = mask[:, 1:].float()
    return (((cdf - tgt) ** 2) * valid).sum(-1) / valid.sum(-1).clamp_min(1)
