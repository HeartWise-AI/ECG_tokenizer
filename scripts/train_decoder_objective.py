#!/usr/bin/env python3
"""Objective test on FROZEN codes: does a spectral loss recover the fine grain the L1 decoder drops?

Separates two readings of Step-0 (FIDUCIAL_FIDELITY.md) that the elimination series could not:
  (a) the fine grain is IN the codes and the L1 objective merely refuses to render it, or
  (b) the encoder never stored it (so only an encoder retrain under the new objective can help).

Design: freeze the production encoder + RVQ (x1_split), warm-start the production Conv_Decoder,
and re-train the DECODER ONLY under --loss {l1 | spec} on the trainer's own representation
(mV manifest head rows). Score with the fiducial-fidelity metrics on held-out manifest tail rows
(the same 1,000 rows FIDUCIAL_FIDELITY.md addendum 2 reports: R-amp 0.565 / 15-40 Hz 0.813).

  l1 arm  = control (a decoder re-fit under the legacy objective should reproduce the baseline)
  spec arm = if R-amp / 15-40 Hz improve materially -> (a); if they do not -> (b), run the full
             tokenizer retrain with --spec_weight (scripts/train_tokenizer_aux.py).

Note: the earlier "decoder x50" arm (train_big_decoder.py) used MSE on 9,000 PSA ECGs for 420
steps against an mV-trained encoder — it tested capacity, not the objective, and only weakly.
"""
import argparse, json, sys, time
sys.path.insert(0, "/volume/ECG_tokenizer"); sys.path.insert(0, "/volume/ECG_tokenizer/scripts")
import numpy as np, pandas as pd, torch, torch.nn as nn
import probe_tokenizer
import probe_fiducial_fidelity as pff
from spectral_loss import multiscale_spectral_loss, band_energy_ratio
from utils.registry import ModelRegistry

MAN = "/volume/ECG_tokenizer/output/mhi_mv_manifest.parquet"
SCALE = 0.00488


def load_batch(paths, length=2500):
    out = []
    for p in paths:
        try:
            s = np.load(p).astype(np.float32)
        except Exception:
            s = np.zeros((length, 12), np.float32)
        if s.ndim == 3: s = s.squeeze(-1)
        if s.shape[0] > length: s = s[::max(1, s.shape[0] // length), :]
        if s.shape[0] < length: s = np.pad(s, ((0, length - s.shape[0]), (0, 0)))
        out.append(np.transpose(s[:length], (1, 0)))
    return torch.from_numpy(np.stack(out) * SCALE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/x1_split/tokenizer_aux_final.pt")
    ap.add_argument("--loss", choices=["l1", "spec"], required=True)
    ap.add_argument("--spec_weight", type=float, default=0.1)
    ap.add_argument("--spec_scales", default="16,32,64,128,256")
    ap.add_argument("--spec_eps", type=float, default=1e-3)
    ap.add_argument("--n_train", type=int, default=60000)
    ap.add_argument("--n_eval", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out_dir", default="/volume/ECG_tokenizer/analysis/tokenizer_axis_probe")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or f"decobj_{a.loss}"
    dev = torch.device("cuda", a.device)
    scales = tuple(int(v) for v in a.spec_scales.split(","))

    enc, q = probe_tokenizer.load_models(a.ckpt, dev)
    for m in (enc, q):
        for p in m.parameters(): p.requires_grad_(False)
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    dec = ModelRegistry.get("Conv_Decoder")(in_len=82); dec.load_state_dict(sd["decoder"]); dec = dec.to(dev)

    man = pd.read_parquet(MAN, columns=["npy_path"])["npy_path"]
    train_paths = man.head(a.n_train).tolist()          # trainer-exposed rows
    eval_paths = man.tail(a.n_eval).tolist()             # held-out tail (as FIDUCIAL addendum 2)
    assert not set(train_paths) & set(eval_paths)
    print(f"[{tag}] train {len(train_paths):,} / eval {len(eval_paths):,} mV manifest rows", flush=True)

    opt = torch.optim.AdamW(dec.parameters(), lr=a.lr, weight_decay=1e-4)
    total = (len(train_paths) // a.bs) * a.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=total, pct_start=0.1)
    step, t0 = 0, time.time()
    dec.train()
    for ep in range(a.epochs):
        order = np.random.default_rng(ep).permutation(len(train_paths))
        for i in range(0, len(train_paths) - a.bs + 1, a.bs):
            x = load_batch([train_paths[j] for j in order[i:i + a.bs]]).to(dev)
            with torch.no_grad():
                z, _, _ = q(enc(x))
            r = dec(z)
            l1 = (r - x).abs().mean()
            spec = multiscale_spectral_loss(r, x, scales=scales, eps=a.spec_eps) if a.loss == "spec" else torch.zeros((), device=dev)
            loss = l1 + (a.spec_weight * spec if a.loss == "spec" else 0.0)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(dec.parameters(), 1.0); opt.step(); sched.step(); step += 1
            if step % 100 == 0:
                b = band_energy_ratio(r.detach(), x)
                print(f"[{tag} ep{ep} step {step}/{total}] l1 {l1.item():.4f} spec {spec.item():.4f} "
                      f"band_ratio " + "/".join(f"{v:.2f}" for v in b.values()) + f" {(time.time()-t0)/60:.1f}m", flush=True)
    torch.save({"decoder": dec.state_dict(), "args": vars(a)}, f"/volume/ECG_tokenizer/checkpoints/{tag}_decoder.pt")

    # ---- eval: identical metrics/rows to probe_fiducial_fidelity --representation manifest ----
    dec.eval(); rvq = getattr(q, "quantizer", q)
    origs, rec_h, rec_z = [], [], []
    with torch.no_grad():
        for i in range(0, len(eval_paths), 32):
            x = load_batch(eval_paths[i:i + 32]).to(dev)
            h = enc(x); z, _, _ = q(h)
            origs.append(x.cpu().numpy()); rec_h.append(dec(h).cpu().numpy()); rec_z.append(dec(z).cpu().numpy())
    O = np.concatenate(origs)
    res = {"n": len(eval_paths), "ckpt": a.ckpt, "tag": tag, "args": vars(a),
           "arms": {"dec_h": pff.metrics(O, np.concatenate(rec_h)), "dec_z8": pff.metrics(O, np.concatenate(rec_z))}}
    hdr = ["rel_rmse", "pearson_r"] + [f"band_{lo:g}_{hi:g}_rel_rmse" for lo, hi in pff.BANDS] + \
          ["r_amp_relerr", "qrs_rmse", "rest_rmse", "st_abs_err"]
    print(f"{'arm':8s}" + "".join(f"{h[:14]:>15s}" for h in hdr))
    for k in res["arms"]:
        print(f"{k:8s}" + "".join(f"{res['arms'][k][h]:15.4f}" for h in hdr))
    out = f"{a.out_dir}/fiducial_fidelity_{tag}.json"
    json.dump(res, open(out, "w"), indent=2); print(f"[saved] {out}", flush=True)


if __name__ == "__main__":
    main()
