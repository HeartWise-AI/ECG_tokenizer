#!/usr/bin/env python
"""Create a single-checkpoint LoRA gain variant.

This is a weight-space diagnostic: it loads one checkpoint, multiplies selected
LoRA tensors by a scalar, and saves one standalone checkpoint. It does not
average checkpoints and it does not change inference-time decoding.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Source checkpoint path")
    parser.add_argument("--output", required=True, help="Output checkpoint path")
    parser.add_argument("--scale", type=float, required=True,
                        help="Multiplicative gain for selected LoRA tensors")
    parser.add_argument("--part", choices=["A", "B", "both"], default="B",
                        help="Which LoRA matrices to scale")
    parser.add_argument("--module_filter", default="",
                        help="Optional comma-separated substring filter")
    args = parser.parse_args()

    src = Path(args.input)
    dst = Path(args.output)
    dst.parent.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"]
    filters = {item.strip() for item in args.module_filter.split(",") if item.strip()}

    scaled_keys = []
    for name, tensor in state.items():
        is_selected_part = (
            args.part == "both"
            or (args.part == "A" and "lora_A" in name)
            or (args.part == "B" and "lora_B" in name)
        )
        if not is_selected_part:
            continue
        if filters and not any(item in name for item in filters):
            continue
        if not torch.is_floating_point(tensor):
            continue
        state[name] = tensor * args.scale
        scaled_keys.append(name)

    ckpt["weight_transform"] = {
        "type": "single_checkpoint_lora_gain",
        "source_checkpoint": str(src),
        "scale": args.scale,
        "part": args.part,
        "module_filter": sorted(filters),
        "scaled_key_count": len(scaled_keys),
    }
    torch.save(ckpt, dst)
    print(f"saved {dst}")
    print(f"scaled_key_count={len(scaled_keys)}")


if __name__ == "__main__":
    main()
