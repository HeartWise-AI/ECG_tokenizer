#!/usr/bin/env python3
"""
Preprocess the 395 Brugada / Right-superior-axis raw MHI ECGs into PSA-adjusted
signals (matching the e4d eval pipeline: scale x0.00495 + powerline flatten), and
build a QA parquet for e4d inference.

Out:
  output/brugada_rsa_psa/<name>.npy        preprocessed 2500x12 float32 signals
  output/brugada_rsa_qa_v1.parquet         waveform_path_psa, prompt, generated_answer, ...
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.preprocessing.ecg_signal_processor import ECGSignalProcessor

SUBSET = "output/brugada_rsa_subset_v1.parquet"
PSA_DIR = "output/brugada_rsa_psa"
OUT_PARQUET = "output/brugada_rsa_qa_v1.parquet"
MHI_PSA_AMPLITUDE_SCALE = 0.00495
FIXED_FLATTEN_RANGES = [(59.5, 60.5), (69.5, 70.5)]
PROMPT = "What is your analysis of this ECG?"


def preprocess_raw_pr112(raw_npy_path, processor):
    signal = np.load(raw_npy_path)
    if signal.ndim == 3 and signal.shape[-1] == 1:
        signal = signal.squeeze(-1)
    if signal.shape[0] == 12 and signal.shape[1] != 12:
        signal = signal.T
    target, n_leads, cur = 2500, signal.shape[1], signal.shape[0]
    if cur != target:
        ox = np.linspace(0.0, 1.0, cur, dtype=np.float64)
        nx = np.linspace(0.0, 1.0, target, dtype=np.float64)
        rs = np.empty((target, n_leads), dtype=np.float32)
        for l in range(n_leads):
            rs[:, l] = np.interp(nx, ox, signal[:, l]).astype(np.float32)
        signal = rs
    else:
        signal = signal.astype(np.float32)
    signal = signal * np.float32(MHI_PSA_AMPLITUDE_SCALE)
    for l in range(n_leads):
        signal[:, l] = processor.flatten_fft_peak(signal[:, l], flatten_ranges=FIXED_FLATTEN_RANGES).astype(np.float32)
    return signal


def main():
    os.makedirs(PSA_DIR, exist_ok=True)
    proc = ECGSignalProcessor(fs=500)
    df = pd.read_parquet(SUBSET)
    rows = []
    fail = 0
    for i, r in df.iterrows():
        raw = str(r["npy_path"])
        name = os.path.splitext(os.path.basename(raw))[0]
        psa_path = os.path.join(PSA_DIR, f"{name}.npy")
        try:
            if not os.path.exists(psa_path):
                sig = preprocess_raw_pr112(raw, proc)
                np.save(psa_path, sig)
        except Exception as e:  # noqa: BLE001
            print(f"[FAIL] {name}: {e}")
            fail += 1
            continue
        rows.append({
            "waveform_path_psa": os.path.abspath(psa_path),
            "prompt": PROMPT,
            "generated_answer": "",
            "waveform_name": f"{name}.npy",
            "prompt_category": "interpretation",
            "Brugada": int(r["Brugada"] > 0),
            "Right superior axis": int(r["Right superior axis"] > 0),
            "npy_path": raw,
        })
        if (i + 1) % 100 == 0:
            print(f"  preprocessed {i+1}/{len(df)}")
    out = pd.DataFrame(rows)
    out.to_parquet(OUT_PARQUET, index=False)
    print(f"\nwrote {OUT_PARQUET}: {len(out)} rows ({fail} failed)")
    print("Brugada+:", int(out["Brugada"].sum()), "RSA+:", int(out["Right superior axis"].sum()))


if __name__ == "__main__":
    main()
