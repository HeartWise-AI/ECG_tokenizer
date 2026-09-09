#!/usr/bin/env bash
# Post-training eval chain for the Sep-9 objective arms. Waits on the ARTIFACT (hazard R11),
# then runs the fiducial-fidelity probe (psa = comparator rows of FIDUCIAL_FIDELITY.md; manifest
# = trainer representation) and the frozen-code endpoint probe for each arm.
set -u
cd /volume/ECG_tokenizer
ARMS="x1_spec03_v2 x1_l1_v2 x1_spec03_legacy"
for a in $ARMS; do
  while [ ! -f checkpoints/$a/tokenizer_aux_final.pt ]; do
    if grep -qE "Traceback|CUDA out of memory" logs/tokenizer_$a.log && ! pgrep -f "run_name $a" >/dev/null; then echo "[$a] CRASHED"; break; fi
    sleep 120
  done
done
for a in $ARMS; do
  [ -f checkpoints/$a/tokenizer_aux_final.pt ] || continue
  echo "== $a fiducial (psa)"
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_fiducial_fidelity.py --ckpt checkpoints/$a/tokenizer_aux_final.pt \
    --n 1000 --bs 32 --device 0 --representation psa --out analysis/tokenizer_axis_probe/fiducial_fidelity_$a.json 2>&1 | grep -v Warning | tail -8
  echo "== $a fiducial (manifest)"
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_fiducial_fidelity.py --ckpt checkpoints/$a/tokenizer_aux_final.pt \
    --n 1000 --bs 32 --device 0 --representation manifest --out analysis/tokenizer_axis_probe/fiducial_fidelity_${a}_manifest.json 2>&1 | grep -v Warning | tail -8
done
for a in $ARMS; do
  [ -f checkpoints/$a/tokenizer_aux_final.pt ] || continue
  echo "== $a endpoint probe"
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_tokenizer.py --ckpt checkpoints/$a/tokenizer_aux_final.pt \
    --tag ${a^^}_PT --pool tok_mean --group_col new_PatientID --device 0 --n 10000 2>&1 | grep -v Warning | tail -15
done
echo "[eval-chain] done"
