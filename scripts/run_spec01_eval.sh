#!/usr/bin/env bash
# waits for the lambda=0.1 arm, then runs the same probes as run_spectral_arm_eval.sh (GPU 2)
cd /volume/ECG_tokenizer; a=x1_spec01_v2
while [ ! -f checkpoints/$a/tokenizer_aux_final.pt ]; do sleep 120; done
for rep in psa manifest; do
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_fiducial_fidelity.py --ckpt checkpoints/$a/tokenizer_aux_final.pt \
    --n 1000 --bs 32 --device 2 --representation $rep --out analysis/tokenizer_axis_probe/fiducial_fidelity_${a}_$rep.json 2>&1 | grep -E "^arm|^dec_h|^dec_z8"
done
PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_tokenizer.py --ckpt checkpoints/$a/tokenizer_aux_final.pt \
  --tag ${a^^}_PT --pool tok_mean --group_col new_PatientID --device 2 --n 10000 2>&1 | grep -vE "Warning|/10000" | tail -9
echo "[spec01-eval] done"
