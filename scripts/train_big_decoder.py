#!/usr/bin/env python3
"""Decoder-capacity test: is the fine grain in the codes, and merely undecodable?

Three encoder retrains (resolution x2, capacity 4x) moved fiducial fidelity by ~nothing —
and every arm shared one component: the 41,836-parameter Conv_Decoder. This trains a ~1M-param
decoder on the FROZEN production encoder+quantizer (x1_split) with plain reconstruction loss.

Discrimination:
  - big decoder recovers R-amplitude / 15-40 Hz  =>  the information IS in the codes; Step-0's
    "encoder loses the fine grain" was an instrument artifact of decoder capacity, and the
    tokenizer is acquitted on fidelity grounds too. json_interpretation's deficit is downstream.
  - big decoder does NOT recover it              =>  the loss is genuinely upstream (encoder),
    and encoder capacity/resolution at larger multiples (or different objectives) is the lever.
"""
import argparse
import sys
import time

sys.path.insert(0, "/volume/ECG_tokenizer")
sys.path.insert(0, "/volume/ECG_tokenizer/scripts")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import probe_tokenizer


class BigDecoder(nn.Module):
    """Same output geometry as Conv_Decoder(in_len=82) (82 -> 2500), ~24x the parameters,
    plus two refinement convs at full temporal resolution so sharp deflections are renderable."""

    def __init__(self):
        super().__init__()
        self.up = nn.Sequential(
            nn.ConvTranspose1d(128, 512, kernel_size=4, stride=2, padding=2),   # 82 -> 162
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),                        # 324
            nn.ConvTranspose1d(512, 256, kernel_size=4, stride=2, padding=8),   # 634
            nn.GELU(),
            nn.Upsample(scale_factor=2, mode="nearest"),                        # 1268
            nn.ConvTranspose1d(256, 128, kernel_size=2, stride=2, padding=18),  # 2500
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.Conv1d(128, 128, kernel_size=7, padding=3), nn.GELU(),
            nn.Conv1d(128, 64, kernel_size=7, padding=3), nn.GELU(),
            nn.Conv1d(64, 12, kernel_size=7, padding=3),
        )

    def forward(self, z):
        return self.refine(self.up(z))


def load_batch(paths, length=2500):
    sigs = []
    for p in paths:
        try:
            s = np.load(p)
        except Exception:
            s = np.zeros((length, 12), np.float32)
        if s.ndim == 3:
            s = s.squeeze(-1)
        if s.shape[0] > length:
            s = s[::max(1, s.shape[0] // length), :]
        if s.shape[0] < length:
            s = np.pad(s, ((0, length - s.shape[0]), (0, 0)))
        sigs.append(np.transpose(s[:length], (1, 0)))
    return torch.from_numpy(np.stack(sigs).astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/x1_split/tokenizer_aux_final.pt")
    ap.add_argument("--n_train", type=int, default=80000)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", default="/volume/ECG_tokenizer/checkpoints/big_decoder_x1split.pt")
    a = ap.parse_args()
    dev = torch.device("cuda", a.device)

    enc, q = probe_tokenizer.load_models(a.ckpt, dev)
    for m in (enc, q):
        for p in m.parameters():
            p.requires_grad_(False)
    dec = BigDecoder().to(dev)
    print(f"[bigdec] params {sum(p.numel() for p in dec.parameters()):,} "
          f"(old Conv_Decoder: 41,836)", flush=True)

    # TRAIN paths from the training manifest (mV scale not needed here: same representation as
    # the tokenizer saw is what matters — use the same PSA test-parquet distribution family the
    # fiducial probe evaluates on, but disjoint rows: manifest train pool).
    man = pd.read_parquet("/volume/ECG_tokenizer/output/mhi_mv_manifest.parquet",
                          columns=["npy_path"]).head(a.n_train)
    # NOTE: the tokenizer's eval representation in the fiducial probe is waveform_path_psa; the
    # frozen encoder was trained on mV (scale 0.00488). Keep training in the SAME representation
    # the eval uses so decoder train/eval match: use QA train-side PSA paths instead.
    qa = pd.read_parquet(probe_tokenizer.QA_TEST, columns=["waveform_name", "waveform_path_psa"]) \
        .drop_duplicates("waveform_name")
    eval_names = set(qa.head(1000)["waveform_name"])           # fiducial probe rows — EXCLUDE
    pool = qa[~qa.waveform_name.isin(eval_names)].head(a.n_train)
    paths = pool["waveform_path_psa"].tolist()
    print(f"[bigdec] training on {len(paths):,} PSA ECGs (eval rows excluded)", flush=True)

    opt = torch.optim.AdamW(dec.parameters(), lr=a.lr, weight_decay=1e-4)
    steps_total = (len(paths) // a.bs) * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps_total,
                                                pct_start=0.1)
    step = 0
    t0 = time.time()
    for ep in range(a.epochs):
        order = np.random.default_rng(ep).permutation(len(paths))
        for i in range(0, len(paths) - a.bs + 1, a.bs):
            x = load_batch([paths[j] for j in order[i:i + a.bs]]).to(dev)
            with torch.no_grad():
                z, _, _ = q(enc(x))
            loss = nn.functional.mse_loss(dec(z), x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(dec.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                print(f"[ep{ep} step {step}/{steps_total}] mse {loss.item():.4f} "
                      f"{(time.time()-t0)/60:.1f}m", flush=True)
    torch.save({"decoder": dec.state_dict()}, a.out)
    print(f"[done] {step} steps -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
