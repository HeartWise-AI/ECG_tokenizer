#!/usr/bin/env bash
# Generic post-training eval for one tokenizer arm: waits on the artifact, then fiducial probe
# (psa + manifest), endpoint probe, and the wandb reconstruction panel.  Usage: run_arm_eval.sh <arm> <gpu>
set -u; cd /volume/ECG_tokenizer; a=$1; g=${2:-0}
while [ ! -f checkpoints/$a/tokenizer_aux_final.pt ]; do sleep 120; done
for rep in psa manifest; do
  PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_fiducial_fidelity.py --ckpt checkpoints/$a/tokenizer_aux_final.pt \
    --n 1000 --bs 32 --device $g --representation $rep --out analysis/tokenizer_axis_probe/fiducial_fidelity_${a}_$rep.json 2>&1 | grep -E "^arm|^dec_h|^dec_z8"
done
PYTHONPATH=/volume/ECG_tokenizer .venv/bin/python scripts/probe_tokenizer.py --ckpt checkpoints/$a/tokenizer_aux_final.pt \
  --tag ${a^^}_PT --pool tok_mean --group_col new_PatientID --device $g --n 10000 2>&1 | grep -vE "Warning|/10000" | tail -9
ID=$(grep -o "runs/[a-z0-9]*" logs/tokenizer_$a.log | head -1 | cut -d/ -f2)
CUDA_VISIBLE_DEVICES=$g .venv/bin/python scripts/recon_plots.py --ckpt checkpoints/$a/tokenizer_aux_final.pt --out analysis/recon_panels/$a.png --title "$a (wandb $ID)" --wandb_id $ID --device 0 2>&1 | grep "\[recon\]"
echo "[arm-eval $a] done"
