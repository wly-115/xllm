# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trace the largest pilot discrepancy in one unsharded checkpoint tower."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
import torch_npu
from safetensors import safe_open
from transformers import AutoImageProcessor

from tools.vision_parallel.benchmark import _CASES, _inputs, _Shard
from xllm.python.model_loader import ScopedWeightLoader
from xllm.python.models.qwen3_vl_vision import (
    Qwen3VLVisionConfig,
    Qwen3VLVisionTransformer,
    load_qwen3_vl_vision_weights,
)


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    cfg = Qwen3VLVisionConfig.from_dict(json.loads((args.model / "config.json").read_text())["vision_config"])
    model = Qwen3VLVisionTransformer(cfg, torch.bfloat16, device).eval()
    files = json.loads((args.model / "model.safetensors.index.json").read_text())["weight_map"]
    with ExitStack() as stack:
        states = [
            _Shard(stack.enter_context(safe_open(args.model / path, framework="pt")))
            for path in sorted({src for name, src in files.items() if name.startswith("model.visual.")})
        ]
        load_qwen3_vl_vision_weights(
            model,
            ScopedWeightLoader(states, src_prefixes=("model.visual.",)),
            depth=cfg.depth,
            deepstack_levels=len(cfg.deepstack_visual_indexes),
        )
    processor = AutoImageProcessor.from_pretrained(args.model, local_files_only=True)
    pixels, grid, _, _ = _inputs(processor, _CASES["small16"], device)
    n = int(grid[0].prod().item())
    patches = pixels.split(n)
    target = 6
    stages = {}
    refs = {}
    result = {}

    for label, ids in (
        ("packed", list(range(16))),
        ("repeat", list(range(16))),
        ("perturb", list(range(16))),
        ("reversed", list(reversed(range(16)))),
        ("evens", list(range(0, 16, 2))),
        ("alone", [target]),
    ):
        start = ids.index(target) * n
        view = slice(start, start + n)

        def capture(name: str, rows: slice) -> Callable:
            def hook(module: torch.nn.Module, inputs: tuple, out: torch.Tensor) -> None:
                stages[name] = out[rows].flatten(1).cpu().float()

            return hook

        with ExitStack() as hooks:
            for name, layer in [
                ("patch", model.patch_embed),
                ("block0_attn", model.blocks[0].attn),
                *[(f"block{i}", layer) for i, layer in enumerate(model.blocks)],
            ]:
                hooks.enter_context(layer.register_forward_hook(capture(name, view)))
            local = torch.cat([patches[i] for i in ids])
            if label == "perturb":
                local[:start].zero_()
                local[start + n :].zero_()
            output = model(local, grid[ids])
            merged = output[start // 4 : (start + n) // 4].cpu().float()
            for i, stream in enumerate(merged.split(cfg.out_hidden_size, dim=1)):
                stages[f"output{i}"] = stream
        if not refs:
            refs = dict(stages)
        result[label] = {
            key: {
                "max_abs": (x - refs[key]).abs().max().item(),
                "rel_l2": ((x - refs[key]).norm() / refs[key].norm()).item(),
                "min_row_cos": F.cosine_similarity(x, refs[key], dim=1).min().item(),
            }
            for key, x in stages.items()
        }
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    _main()
