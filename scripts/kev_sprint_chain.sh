#!/usr/bin/env bash
# Kev sprint Days 5-7, unattended (GPUs 0,1). Pre-registered selection rule (written Sep 24, before any P1/P2 result):
#   candidates = B1 (frozen champion + full-data head), P1 best, P2 best, ENSEMBLE(top-2 by dev score)
#   dev score = mean AUROC over {lvef_le40, lvef_lt50, shd, afib_5y, acs_acute, patterns_macro}; highest dev score wins,
#   the test split is read ONCE for B1 (reference) + the top-2 dev candidates, and their ensemble.
set -u; cd /volume/ECG_tokenizer
L=logs/kev_p1.log; log() { echo "[sprint-chain] $* ($(date -u))"; }
TR="PYTHONPATH=. .venv/bin/torchrun --nproc_per_node=2"
until grep -q "\[train-decision\] done" $L; do
  grep -qE "Traceback|Watchdog|out of memory" $L && { log "P1 crashed -- stop"; exit 1; }; sleep 120; done
log "P1 done"
if [ -f analysis/kev/p1/best.pt ]; then P2INIT="--init_from analysis/kev/p1/best.pt"; P1OK=1
else P2INIT=""; P1OK=0; log "P1 never beat its B1 start on dev -> P2 starts from B1, P1 is not a candidate"; fi
# ---- Day 5: P2 = P1 + unfrozen bridge (half epoch)
CUDA_VISIBLE_DEVICES=0,1 eval $TR --master_port=29617 scripts/train_decision.py --out analysis/kev/p2 --init_head analysis/kev/results/B1_L18.pt \
  $P2INIT --train_bridge --bridge_lr 1e-5 --decide_layer 18 --pool_layer 18 --truncate_layers 19 \
  --epochs 0.5 --eval_every 2000 > logs/kev_p2.log 2>&1 || log "P2 failed (continuing with B1/P1)"
log "P2 finished"
# ---- Day 6: dev + robustness rows for every candidate (clean protocol)
ev() { CUDA_VISIBLE_DEVICES=0,1 eval $TR --master_port=29618 scripts/kev_final_eval.py "$@" >> logs/kev_final_eval.log 2>&1; }
ev --name b1 --head analysis/kev/results/B1_L18.pt --split dev; ev --name b1 --head analysis/kev/results/B1_L18.pt --split dev_robust
C="b1"
if [ $P1OK = 1 ]; then ev --name p1 --ckpt analysis/kev/p1/best.pt --split dev; ev --name p1 --ckpt analysis/kev/p1/best.pt --split dev_robust; C="$C,p1"; fi
if [ -f analysis/kev/p2/best.pt ]; then ev --name p2 --ckpt analysis/kev/p2/best.pt --split dev; ev --name p2 --ckpt analysis/kev/p2/best.pt --split dev_robust; C="$C,p2"; fi
PYTHONPATH=. .venv/bin/python scripts/kev_report.py --split dev --cands $C --out analysis/kev/eval/dev_report.json > logs/kev_dev_report.txt 2>&1
TOP=$(.venv/bin/python -c "
import json; r=json.load(open('analysis/kev/eval/dev_report.json')); r.pop('ENSEMBLE', None)
print(','.join(sorted(r, key=lambda n: -r[n]['score'])[:2]))")
[ -n "$TOP" ] || TOP=b1
log "dev ranking top-2: $TOP"; cat logs/kev_dev_report.txt
# ---- Day 7: ONE test read: B1 (reference) + top-2 (+ their ensemble)
for n in $(echo "b1,$TOP" | tr ',' '\n' | sort -u); do
  if [ "$n" = b1 ]; then ev --name b1 --head analysis/kev/results/B1_L18.pt --split test; else ev --name $n --ckpt analysis/kev/$n/best.pt --split test; fi
done
PYTHONPATH=. .venv/bin/python scripts/kev_report.py --split test --cands $TOP --ref b1 --temps_from dev --out analysis/kev/eval/test_report.json > logs/kev_test_report.txt 2>&1
cat logs/kev_test_report.txt; log "SPRINT COMPLETE"
