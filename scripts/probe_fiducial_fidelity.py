#!/usr/bin/env python3
"""STEP 0 — measure exactly what the tokenizer loses, and at which stage (GOAL: fine-grain).

Reconstructs waveforms through the pipeline and scores fidelity per band and per fiducial
region, split by stage so blame lands correctly:

  dec(h)   encoder -> decoder, NO quantization  = what pooling to 82 steps + decoding costs
  dec(z_k) encoder -> first k codebooks -> decoder, k in {1,2,4,8} = what quantization adds

Metrics vs the original signal (12 leads x 2500 @ 250 Hz), per lead, mean over ECGs:
  band_rel_rmse   relative RMSE inside FFT bands 0.5-4 / 4-15 / 15-40 / 40-125 Hz.
                  Fine morphology (QRS notching, ST edges) lives in the upper bands.
  r_amp_relerr    R-peak amplitude relative error (peaks detected on the ORIGINAL, lead II)
  qrs_rmse / rest_rmse   RMSE inside +/-60 ms of R peaks vs outside — is the loss
                  concentrated on the beats?
  st_abs_err      mean |orig-recon| in the ST window (R+100..R+140 ms), in original units
  rel_rmse, pearson_r   global

The encoder pools 2500 samples to 82 steps (~122 ms/step, below QRS width), so the working
hypothesis is that dec(h) already carries most of the high-band loss — i.e. the fine grain
dies in the ENCODER, not the codes. This script measures that instead of assuming it.
"""
import argparse
import json
import sys
import time

sys.path.insert(0, "/volume/ECG_tokenizer")
sys.path.insert(0, "/volume/ECG_tokenizer/scripts")

import numpy as np
import torch
from scipy.signal import find_peaks

import probe_tokenizer
import probe_axis_views as pav
from utils.registry import ModelRegistry

FS = 250.0
BANDS = [(0.5, 4.0), (4.0, 15.0), (15.0, 40.0), (40.0, 125.0)]


def band_filter(x, lo, hi):
    """x: (B, 12, T) numpy. Zero-phase FFT band mask."""
    T = x.shape[-1]
    F = np.fft.rfft(x, axis=-1)
    f = np.fft.rfftfreq(T, d=1.0 / FS)
    mask = (f >= lo) & (f < hi)
    return np.fft.irfft(F * mask, n=T, axis=-1)


def metrics(orig, rec):
    """orig, rec: (B, 12, 2500). Returns dict of scalars (mean over batch+leads)."""
    out = {}
    denom = np.sqrt((orig ** 2).mean()) + 1e-9
    out["rel_rmse"] = float(np.sqrt(((orig - rec) ** 2).mean()) / denom)
    o = orig.reshape(-1, orig.shape[-1]); r = rec.reshape(-1, rec.shape[-1])
    oc = o - o.mean(-1, keepdims=True); rc = r - r.mean(-1, keepdims=True)
    out["pearson_r"] = float((
        (oc * rc).sum(-1) / (np.linalg.norm(oc, axis=-1) * np.linalg.norm(rc, axis=-1) + 1e-9)
    ).mean())
    for lo, hi in BANDS:
        ob, rb = band_filter(orig, lo, hi), band_filter(rec, lo, hi)
        out[f"band_{lo:g}_{hi:g}_rel_rmse"] = float(
            np.sqrt(((ob - rb) ** 2).mean()) / (np.sqrt((ob ** 2).mean()) + 1e-9))
    # fiducials from ORIGINAL lead II (index 1)
    r_amp_err, qrs_e, rest_e, st_e, n_used = [], [], [], [], 0
    w = int(0.060 * FS)                      # +/-60 ms QRS window
    st_a, st_b = int(0.100 * FS), int(0.140 * FS)
    # Sep 9 2026 (adversarial review): the single-sample R-amp metric conflates shrinkage bias,
    # timing offset and missing amplitude. Add a timing-tolerant (+/-20 ms window) amplitude
    # error, the SIGNED bias, the peak offset, and per-band recon/orig energy ratios.
    r_amp_win_err, r_amp_bias, pk_offset = [], [], []
    tol = int(0.020 * FS)
    for b in range(orig.shape[0]):
        sig = orig[b, 1]
        prom = max(1e-6, 2.5 * np.std(sig))
        pk, _ = find_peaks(np.abs(sig), distance=int(0.30 * FS), prominence=prom)
        pk = pk[(pk > w) & (pk < len(sig) - st_b - 1)]
        if len(pk) < 3:
            continue
        n_used += 1
        r_amp_err.append(np.mean(np.abs(rec[b, 1][pk] - sig[pk])) /
                         (np.mean(np.abs(sig[pk])) + 1e-9))
        rr = rec[b, 1]
        win_vals, offs = [], []
        for p in pk:
            seg = rr[p - tol:p + tol + 1]
            j = int(np.argmax(np.abs(seg)))
            win_vals.append(seg[j] * np.sign(sig[p]) if sig[p] != 0 else seg[j]); offs.append(abs(j - tol))
        win_vals = np.array(win_vals); tru = np.abs(sig[pk])
        r_amp_win_err.append(np.mean(np.abs(np.abs(win_vals) - tru)) / (tru.mean() + 1e-9))
        r_amp_bias.append((np.abs(win_vals) - tru).mean() / (tru.mean() + 1e-9))
        pk_offset.append(np.mean(offs) / FS * 1000.0)
        m = np.zeros(len(sig), bool)
        for p in pk:
            m[p - w:p + w] = True
        d2 = (orig[b] - rec[b]) ** 2
        qrs_e.append(np.sqrt(d2[:, m].mean()))
        rest_e.append(np.sqrt(d2[:, ~m].mean()))
        st = [np.abs(orig[b, :, p + st_a:p + st_b].mean(-1)
                     - rec[b, :, p + st_a:p + st_b].mean(-1)).mean() for p in pk]
        st_e.append(np.mean(st))
    out["r_amp_relerr"] = float(np.mean(r_amp_err))
    out["r_amp_win_relerr"] = float(np.mean(r_amp_win_err)) if r_amp_win_err else float("nan")
    out["r_amp_signed_bias"] = float(np.mean(r_amp_bias)) if r_amp_bias else float("nan")
    out["r_peak_offset_ms"] = float(np.mean(pk_offset)) if pk_offset else float("nan")
    Fo = np.abs(np.fft.rfft(orig, axis=-1)) ** 2; Fr = np.abs(np.fft.rfft(rec, axis=-1)) ** 2
    fq = np.fft.rfftfreq(orig.shape[-1], d=1.0 / FS)
    for lo, hi in BANDS:
        mm = (fq >= lo) & (fq < hi)
        out[f"band_{lo:g}_{hi:g}_energy_ratio"] = float(Fr[..., mm].sum() / (Fo[..., mm].sum() + 1e-12))
    out["qrs_rmse"] = float(np.mean(qrs_e))
    out["rest_rmse"] = float(np.mean(rest_e))
    out["st_abs_err"] = float(np.mean(st_e))
    out["n_fiducial"] = n_used
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/x1_split/tokenizer_aux_final.pt")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--out", default="/volume/ECG_tokenizer/analysis/tokenizer_axis_probe/"
                                     "fiducial_fidelity.json")
    ap.add_argument("--representation", choices=["psa", "mv", "manifest"], default="psa",
                    help="mv = waveform_path_original downsampled to 2500 and scaled by 0.00488 "
                         "— the representation x1_split was TRAINED on. psa kept for the legacy "
                         "runs; feeding psa to an mV-trained encoder is a ~2x amplitude "
                         "mismatch and inflates every amplitude metric.")
    a = ap.parse_args()
    dev = torch.device("cuda", a.device) if a.device >= 0 else torch.device("cpu")

    enc, q = probe_tokenizer.load_models(a.ckpt, dev)
    sd = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    dec = ModelRegistry.get("Conv_Decoder")(
        in_len=int((sd.get("args") or {}).get("out_len", 82) or 82),
        tail=str((sd.get("args") or {}).get("dec_tail", "legacy") or "legacy"))
    dec.load_state_dict(sd["decoder"]); dec = dec.to(dev).eval()
    rvq = getattr(q, "quantizer", q)

    import pandas as pd
    if a.representation == "manifest":
        # EXACTLY the trainer's input path: same manifest, same column, same MHI scale.
        # Tail rows = held out relative to the head-biased training shuffle exposure; this is
        # the only representation-faithful fidelity eval (QA_TEST psa is a different transform;
        # QA_TEST original needs per-source scales we cannot apply blanket).
        man = pd.read_parquet("/volume/ECG_tokenizer/output/mhi_mv_manifest.parquet",
                              columns=["npy_path"])
        paths = man["npy_path"].tail(a.n).tolist()
        scale = 0.00488
    else:
        path_col = "waveform_path_psa" if a.representation == "psa" else "waveform_path_original"
        qa = pd.read_parquet(pav.QA_TEST, columns=["waveform_name", path_col]) \
            .drop_duplicates("waveform_name").head(a.n).reset_index(drop=True)
        paths = qa[path_col].tolist()
        scale = 1.0 if a.representation == "psa" else 0.00488
    print(f"[fid] {len(paths)} ECGs, ckpt={a.ckpt}", flush=True)

    arms = ["dec_h", "dec_z1", "dec_z2", "dec_z4", "dec_z8"]
    sums = {k: [] for k in arms}
    origs = {k: [] for k in arms}
    t0 = time.time()
    for i in range(0, len(paths), a.bs):
        sigs = []
        for p in paths[i:i + a.bs]:
            try:
                s = np.load(p)
            except Exception:
                s = np.zeros((2500, 12), np.float32)
            if s.ndim == 3:
                s = s.squeeze(-1)
            if s.shape[0] > 2500:
                s = s[::max(1, s.shape[0] // 2500), :]
            if s.shape[0] < 2500:
                s = np.pad(s, ((0, 2500 - s.shape[0]), (0, 0)))
            sigs.append(np.transpose(s[:2500], (1, 0)))
        x = torch.from_numpy(np.stack(sigs).astype(np.float32) * scale).to(dev)
        with torch.no_grad():
            h = enc(x)                                     # (B, 128, 82)
            _, ids, _ = q(h)
            recs = {"dec_h": dec(h)}
            saved = rvq.quantize_dropout
            rvq.quantize_dropout = True
            try:
                for k in (1, 2, 4, 8):
                    idk = ids.clone(); idk[..., k:] = -1
                    zk = rvq.get_output_from_indices(idk)
                    recs[f"dec_z{k}"] = dec(zk)
            finally:
                rvq.quantize_dropout = saved
        xo = x.cpu().numpy()
        for k, r in recs.items():
            rn = r.cpu().numpy()
            assert rn.shape == xo.shape, (k, rn.shape, xo.shape)
            sums[k].append(rn); origs[k].append(xo)
        if i % (a.bs * 8) == 0:
            print(f"  {i}/{len(paths)}", flush=True)

    res = {"n": len(paths), "ckpt": a.ckpt, "arms": {}}
    for k in arms:
        res["arms"][k] = metrics(np.concatenate(origs[k]), np.concatenate(sums[k]))
    print(f"\n[fid] done in {(time.time()-t0)/60:.1f} min")
    hdr = ["rel_rmse", "pearson_r"] + [f"band_{lo:g}_{hi:g}_rel_rmse" for lo, hi in BANDS] + \
          ["r_amp_relerr", "r_amp_win_relerr", "r_amp_signed_bias", "r_peak_offset_ms",
           "qrs_rmse", "rest_rmse", "st_abs_err", "band_15_40_energy_ratio", "band_40_125_energy_ratio"]
    print(f"{'arm':8s}" + "".join(f"{h[:14]:>15s}" for h in hdr))
    for k in arms:
        print(f"{k:8s}" + "".join(f"{res['arms'][k][h]:15.4f}" for h in hdr))
    json.dump(res, open(a.out, "w"), indent=2)
    print(f"[saved] {a.out}", flush=True)


if __name__ == "__main__":
    main()
