#!/usr/bin/env bash
# Sprint Day 2 / Gate B: heads trained on the FULL extracted train features (layers [18,24,-1]), scored on dev.
cd /volume/ECG_tokenizer
until grep -q "full_patterns shard 0/2 done" logs/kev_extract_full_s0.log && grep -q "full_patterns shard 1/2 done" logs/kev_extract_full_s1.log; do
  sleep 120; grep -q Traceback logs/kev_extract_full_s0.log logs/kev_extract_full_s1.log && { echo "[gateB] extraction crashed"; exit 1; }
done
echo "[gateB] extraction complete $(date -u)"
H=analysis/kev/results
run() { CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python scripts/kev_heads.py --stage save --cfg "$1" --head "$2" 2>&1 | grep -E "score|Error|Traceback"; }
run '{"mlp": true, "tag": "full", "layer_pos": 0}'                                         $H/B1_L18.pt
run '{"mlp": true, "use_pool": true, "tag": "full", "layer_pos": 0, "pool_layer": 18}'       $H/B2_L18_pool18.pt
run '{"mlp": true, "use_pool": true, "hidden": 2048, "dp": 512, "epochs": 12, "tag": "full", "layer_pos": 0, "pool_layer": 18}' $H/B3_L18_pool18_wide12.pt
run '{"mlp": true, "use_pool": true, "tag": "full", "layer_pos": 2, "pool_layer": 18}'       $H/B4_Lfinal_pool18.pt
echo "[gateB] done $(date -u)"
