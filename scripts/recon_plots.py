#!/usr/bin/env python3
"""Reconstruction panels for wandb — original vs reconstructed waveform on a FIXED set of held-out
ECGs so panels are comparable across steps and across runs (Robert, Sep 9 2026: "always plot the
reconstructions on wandb so I can see — before we had varying baseline lines").

Library use (trainer):   fig = recon_figure(sig, recon, title=...)      # sig/recon (N,12,2500) mV
CLI (finished ckpt):     python scripts/recon_plots.py --ckpt checkpoints/x1_spec03_v2/tokenizer_aux_final.pt \
                             --out analysis/recon_panels/x1_spec03_v2.png [--wandb_id wsf9b4u2]
"""
import argparse, os, sys
sys.path.insert(0, "/volume/ECG_tokenizer"); sys.path.insert(0, "/volume/ECG_tokenizer/scripts")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS = 250.0
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
DEFAULT_LEADS = (0, 1, 7, 10)           # I, II, V2, V5
MAN = "/volume/ECG_tokenizer/output/mhi_mv_manifest.parquet"


def fixed_panel_ecgs(n=4, scale=0.00488, length=2500):
    """The same n held-out ECGs every time (manifest tail rows, mV). (n, 12, 2500) float32."""
    import pandas as pd
    paths = pd.read_parquet(MAN, columns=["npy_path"])["npy_path"].tail(1000).iloc[::250][:n].tolist()
    out = []
    for p in paths:
        s = np.load(p).astype(np.float32) * scale
        if s.ndim == 3: s = s.squeeze(-1)
        if s.shape[0] > length: s = s[::max(1, s.shape[0] // length), :]
        if s.shape[0] < length: s = np.pad(s, ((0, length - s.shape[0]), (0, 0)))
        out.append(s[:length].T)
    return np.stack(out)


def recon_figure(sig, recon, title="", leads=DEFAULT_LEADS, seconds=(0.0, 5.0), residual=True):
    """sig, recon: (N, 12, T) numpy in mV. One row per ECG, one column per lead; original (black),
    reconstruction (red), residual (grey, offset) — same y-scale within a row so amplitude loss and
    baseline offsets are visible at a glance."""
    sig = np.asarray(sig); recon = np.asarray(recon)
    N = sig.shape[0]; a, b = int(seconds[0] * FS), int(seconds[1] * FS)
    t = np.arange(a, b) / FS
    fig, axes = plt.subplots(N, len(leads), figsize=(4.2 * len(leads), 2.3 * N), squeeze=False, sharex=True)
    for i in range(N):
        ymax = max(1e-3, float(np.abs(sig[i, list(leads), a:b]).max()) * 1.15)
        for j, L in enumerate(leads):
            ax = axes[i, j]
            o, r = sig[i, L, a:b], recon[i, L, a:b]
            ax.plot(t, o, color="black", lw=0.9, label="original")
            ax.plot(t, r, color="crimson", lw=0.9, alpha=0.85, label="recon")
            if residual:
                ax.plot(t, (o - r) - ymax * 0.85, color="grey", lw=0.6, alpha=0.8, label="residual (offset)")
            ax.axhline(0, color="k", lw=0.3, alpha=0.4)
            ax.set_ylim(-ymax * 1.25, ymax)
            ax.set_xlim(t[0], t[-1])
            if i == 0: ax.set_title(f"lead {LEAD_NAMES[L]}", fontsize=10)
            if j == 0: ax.set_ylabel(f"ECG {i}  [mV]", fontsize=9)
            ax.tick_params(labelsize=7)
            ax.grid(True, lw=0.3, alpha=0.4)
    axes[0, 0].legend(fontsize=7, loc="upper right", frameon=False)
    if title: fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def _reconstruct(ckpt, x, device=0):
    import torch, probe_tokenizer
    from utils.registry import ModelRegistry
    dev = torch.device("cuda", device) if device >= 0 and torch.cuda.is_available() else torch.device("cpu")
    enc, q = probe_tokenizer.load_models(ckpt, dev)
    sd = torch.load(ckpt, map_location="cpu", weights_only=False); args = sd.get("args") or {}
    dec = ModelRegistry.get("Conv_Decoder")(in_len=int(args.get("out_len", 82) or 82),
                                            tail=str(args.get("dec_tail", "legacy") or "legacy"))
    dec.load_state_dict(sd["decoder"]); dec = dec.to(dev).eval()
    with torch.no_grad():
        xt = torch.from_numpy(x).to(dev); z, _, _ = q(enc(xt)); r = dec(z)
    return r.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="PNG path")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--title", default=None)
    ap.add_argument("--wandb_id", default=None, help="log the panel into this existing wandb run (resume)")
    ap.add_argument("--wandb_project", default="ECG_Tokenizer_Reconstruction")
    a = ap.parse_args()
    x = fixed_panel_ecgs(a.n)
    r = _reconstruct(a.ckpt, x, a.device)
    title = a.title or os.path.basename(os.path.dirname(a.ckpt))
    fig = recon_figure(x, r, title=title)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=110); print(f"[recon] saved {a.out}")
    if a.wandb_id:
        import wandb
        run = wandb.init(project=a.wandb_project, entity="mhi_ai", id=a.wandb_id, resume="allow")
        run.log({"recon/panel_final": wandb.Image(fig)}); run.finish()
        print(f"[recon] logged to wandb run {a.wandb_id}")
    plt.close(fig)


if __name__ == "__main__":
    main()
