# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark fixed encoder workloads, loading one weight layout at a time."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch_npu
from PIL import Image
from transformers import AutoImageProcessor

from tools.vision_parallel.benchmark import _CASES, _SCALE_CASES, _init_distributed, _inputs, _load_towers
from xllm.python.distributed.collectives import tp_group_scope
from xllm.python.models.qwen3_vl_vision import Qwen3VLVisionTransformer
from xllm.python.models.qwen3_vl_vision_parallel import encode_data_shards

_DEFAULT = [
    "large",
    "uniform4",
    "mixed_requests",
    "small16",
    "small16_requests",
    "skew16",
    "small",
    "medium",
    "hold_large",
    "xlarge",
]


class _GroupedVisionTower(torch.nn.Module):
    """Assign whole images to groups and run one SP tower within each group."""

    def __init__(self, tower: Qwen3VLVisionTransformer, sp_group: str = "tp") -> None:
        super().__init__()
        self.sp_group = sp_group
        self.tower = tower
        self.dp_rank = dist.get_rank() // tower.parallel_size
        self.dp_size = dist.get_world_size() // tower.parallel_size

    def _encode(self, pixels: torch.Tensor, grids: list[list[int]]) -> torch.Tensor:
        with tp_group_scope(self.sp_group):
            return self.tower._encode(pixels, grids, self.tower.parallel_size)

    def forward(
        self, pixels: torch.Tensor, grid: torch.Tensor, *, request_sizes: list[int] | None = None
    ) -> torch.Tensor:
        with tp_group_scope("vision_image_dp"):
            return encode_data_shards(
                self._encode,
                pixels,
                grid.tolist(),
                self.dp_size,
                self.dp_rank,
                self.tower.spatial_merge_size**2,
                self.tower.out_hidden_size,
                request_sizes,
            )


def prepare_inputs(model, cases, images):
    processor = AutoImageProcessor.from_pretrained(model, local_files_only=True)
    templates = {**_CASES, **_SCALE_CASES}
    inputs = {k: _inputs(processor, templates[k], torch.device("cpu")) for k in cases}
    photos = []
    for path in images:
        with Image.open(path) as image:
            photos.append(image.convert("RGB"))
    if photos:
        groups = {f"photo_{i}": [p] for i, p in enumerate(photos)}
        groups["photo_batch"] = photos
        for k, group in groups.items():
            output = processor(images=group, return_tensors="pt")
            pixels = output.pixel_values.to(torch.bfloat16)
            grid = output.image_grid_thw.to(torch.int32)
            digest = hashlib.sha256(pixels.view(torch.uint8).numpy().tobytes()).hexdigest()
            inputs[k] = (pixels, grid, [1] * len(group), digest)
    return inputs


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--cases", nargs="+", choices=[*_CASES, *_SCALE_CASES], default=_DEFAULT)
    ap.add_argument("--images", nargs="+", type=Path, default=[])
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--samples-per-block", type=int, default=12)
    ap.add_argument(
        "--modes", nargs="+", choices=["replicated", "image_dp", "request_dp", "sp", "tp", "adaptive", "hybrid"]
    )
    args = ap.parse_args()
    if min(args.warmup, args.blocks, args.samples_per_block) < 1:
        ap.error("all iteration counts must be positive")
    world = int(os.environ["WORLD_SIZE"])
    hybrid = args.modes is not None and "hybrid" in args.modes
    if hybrid and (world != 8 or args.modes != ["hybrid"]):
        ap.error("hybrid requires a dedicated eight-rank run with --modes hybrid")
    if world == 1:
        device = torch.device("npu", 0)
        torch.npu.set_device(device)
        dist.init_process_group("gloo")
        rank, control = 0, dist.group.WORLD
    else:
        rank, device, control = _init_distributed(4 if hybrid else None)
    inputs = prepare_inputs(args.model, args.cases, args.images)
    cfg = json.loads((args.model / "config.json").read_text())["vision_config"]
    patch = cfg["patch_size"]
    result = dict(
        model=str(args.model),
        dtype="bfloat16",
        physical_ids=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        world=world,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        warmup=args.warmup,
        blocks=args.blocks,
        samples_per_block=args.samples_per_block,
        images=list(map(str, args.images)),
        mode_order=[],
        cases={},
    )
    for name, (_, gr, requests, digest) in inputs.items():
        result["cases"][name] = dict(
            hw=[[h * patch, w * patch] for _, h, w in gr.tolist()],
            request_images=requests,
            pixels_sha256=digest,
            modes={},
        )
    modes = args.modes or (["replicated"] if world == 1 else ["image_dp", "request_dp", "sp", "tp"])
    rng = random.Random(12813)
    for block in range(args.blocks):
        names = list(modes)
        rng.shuffle(names)
        result["mode_order"].append(names)
        for mode in names:
            layout = "dp" if mode in ("image_dp", "request_dp") else mode
            if hybrid:
                tower = _GroupedVisionTower(_load_towers(args.model, device, modes=("sp",), parallel_size=4)["sp"])
            else:
                tower = _load_towers(args.model, device, modes=(layout,))[layout]
            cases = list(inputs)
            rng.shuffle(cases)
            for sequence, name in enumerate(cases):
                px, gr, req, _ = inputs[name]
                pixels, grid = px.to(device), gr.to(device)
                sizes = req if mode == "request_dp" else None
                torch.npu.empty_cache()
                for _ in range(args.warmup):
                    out = tower(pixels, grid, request_sizes=sizes)
                    if hybrid and tuple(out.shape) != (
                        pixels.size(0) // tower.tower.spatial_merge_size**2,
                        tower.tower.out_hidden_size,
                    ):
                        raise RuntimeError(f"incomplete grouped encoder output: {tuple(out.shape)}")
                    del out
                torch.npu.synchronize()
                torch.npu.reset_peak_memory_stats(device)
                samples = []
                for _ in range(args.samples_per_block):
                    dist.barrier(group=control)
                    start = time.perf_counter()
                    out = tower(pixels, grid, request_sizes=sizes)
                    torch.npu.synchronize()
                    samples.append((time.perf_counter() - start) * 1000)
                    del out
                local = dict(
                    ms=samples,
                    peak_allocated_bytes=torch.npu.max_memory_allocated(device),
                    peak_reserved_bytes=torch.npu.max_memory_reserved(device),
                )
                group = [None] * world
                dist.all_gather_object(group, local, group=control)
                result["cases"][name]["modes"].setdefault(mode, []).append(
                    dict(block=block, order=sequence, ranks=group)
                )
                del pixels, grid
                if rank == 0:
                    args.output.write_text(json.dumps(result))
            del tower
            gc.collect()
            torch.npu.empty_cache()
            if rank == 0:
                print(f"block={block} degree={world} mode={mode} cases={len(cases)}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
