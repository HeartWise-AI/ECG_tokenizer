"""Multi-scale spectral (STFT) reconstruction loss for 250 Hz ECG.

Recipe (evidence review Sep 9 2026 — SoundStream/EnCodec/DAC, Yamamoto 2020, DEMUCS, LifWavNet,
NeuroRVQ, BioCodec, Braun & Tashev 2020, FAME):
  * keep the waveform L1 at full weight (phase constraint; magnitude-only objectives destroy
    waveform fidelity — Wang 2021 SI-SDR −9 dB);
  * multi-resolution (≥4 scales; single-scale is WORSE than none — Yamamoto Tab 2, LifWavNet Tab VI);
  * linear-frequency (no mel), per lead;
  * per scale: L_sc = ‖|X|−|X̂|‖_F / ‖|X|‖_F (relative LINEAR magnitude — the term that beats
    log-only in the one controlled sweep) + L_mag = mean|log(|X|+eps) − log(|X̂|+eps)| + a
    magnitude-weighted sin/cos phase term (BioCodec [1.0, 0.2, 0.2]);
  * frequency weighting: 1.0 below 40 Hz, `hf_weight` (default 0.25) for 40–125 Hz — that band
    holds ~2 % of ECG power and is mostly noise floor, 60 Hz hum and decoder imaging
    (adversarial review), so it must not drive the objective;
  * eps in mV-STFT units: measured 5th-percentile |X| on real ECGs is 1e-3 (n_fft 32) .. 1e-2
    (n_fft 1024); eps=1e-3 keeps the log term from being a noise-floor detector.

Scales are in SAMPLES @250 Hz. Default (32, 64, 128, 256, 512, 1024) = 128 ms .. 4.1 s windows:
32/64 resolve the QRS transient (DAC: lowest hop is critical for fast transients), 256 ≈ one RR,
512/1024 mirror LifWavNet's validated ECG set (200/400/800 @200 Hz). hop = n_fft // 4, Hann.
"""
from __future__ import annotations

import torch

FS = 250.0


def _stft(x: torch.Tensor, n_fft: int, window: torch.Tensor) -> torch.Tensor:
    """x: (B, C, T) -> complex STFT (B*C, F, frames), computed in fp32."""
    B, C, T = x.shape
    return torch.stft(x.reshape(B * C, T).float(), n_fft=n_fft, hop_length=max(1, n_fft // 4),
                      win_length=n_fft, window=window, center=True, return_complex=True)


def _freq_weight(n_fft: int, device, hf_cut: float, hf_weight: float) -> torch.Tensor:
    f = torch.fft.rfftfreq(n_fft, 1.0 / FS).to(device)
    return torch.where(f < hf_cut, torch.ones_like(f), torch.full_like(f, hf_weight)).view(1, -1, 1)


def multiscale_spectral_loss(recon: torch.Tensor, target: torch.Tensor,
                             scales=(32, 64, 128, 256, 512, 1024),
                             lin_weight: float = 1.0, log_weight: float = 1.0,
                             phase_weight: float = 0.2, eps: float = 1e-3,
                             hf_cut: float = 40.0, hf_weight: float = 0.25,
                             return_parts: bool = False):
    """recon, target: (B, C, T) in mV. Returns scalar loss (and per-scale parts if requested)."""
    total = recon.new_zeros((), dtype=torch.float32)
    parts = {}
    for n in scales:
        win = torch.hann_window(n, device=target.device, dtype=torch.float32)
        Sx = _stft(target, n, win)
        Sy = _stft(recon, n, win)
        w = _freq_weight(n, target.device, hf_cut, hf_weight)
        mx, my = Sx.abs(), Sy.abs()
        # relative linear magnitude (spectral convergence), frequency-weighted
        lin = torch.sqrt(((w * (mx - my)) ** 2).sum()) / (torch.sqrt(((w * mx) ** 2).sum()) + eps)
        # log magnitude
        log = (w * (torch.log(mx + eps) - torch.log(my + eps)).abs()).mean() / w.mean()
        # phase: sin/cos of the angle, weighted by target magnitude so noise-floor bins don't count
        pw = w * mx / (mx.mean() + eps)
        cx, sx = Sx.real / (mx + eps), Sx.imag / (mx + eps)
        cy, sy = Sy.real / (my + eps), Sy.imag / (my + eps)
        phase = (pw * ((cx - cy).abs() + (sx - sy).abs())).mean() / (pw.mean() + eps)
        parts[n] = (float(lin), float(log), float(phase))
        total = total + lin_weight * lin + log_weight * log + phase_weight * phase
    total = total / len(scales)
    return (total, parts) if return_parts else total


def band_energy_ratio(recon: torch.Tensor, target: torch.Tensor, fs: float = FS,
                      bands=((0.5, 4.0), (4.0, 15.0), (15.0, 40.0), (40.0, 125.0))):
    """Diagnostic: recon/target energy ratio per FFT band (1.0 = matched power). No grad."""
    with torch.no_grad():
        F = torch.fft.rfft(target.float(), dim=-1).abs() ** 2
        R = torch.fft.rfft(recon.float(), dim=-1).abs() ** 2
        f = torch.fft.rfftfreq(target.shape[-1], 1.0 / fs).to(target.device)
        out = {}
        for lo, hi in bands:
            m = (f >= lo) & (f < hi)
            out[f"{lo:g}_{hi:g}"] = float(R[..., m].sum() / (F[..., m].sum() + 1e-12))
    return out
