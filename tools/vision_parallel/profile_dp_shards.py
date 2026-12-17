# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Time actual image-DP rank workloads sequentially on a single Ascend chip."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from itertools import accumulate
from pathlib import Path
from statistics import median

import torch
import torch.distributed as dist
from transformers import AutoImageProcessor

from tools.vision_parallel.benchmark import _CASES, _SCALE_CASES, _inputs, _load_towers
from xllm.python.models.vision_parallel import lpt_item_assignment


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--degrees", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--samples", type=int, default=20)
    args = parser.parse_args()
    if min(args.degrees) < 1 or len(set(args.degrees)) != len(args.degrees) or min(args.warmup, args.samples) < 1:
        parser.error("degrees must be unique and all options must be positive")
    if int(os.environ["WORLD_SIZE"]) != 1:
        parser.error("launch one process; measured times exclude all multi-rank communication")

    device = torch.device("npu", 0)
    torch.npu.set_device(device)
    dist.init_process_group(backend="gloo")
    tower = _load_towers(args.model, device, modes=("replicated",))["replicated"]
    processor = AutoImageProcessor.from_pretrained(args.model, local_files_only=True)
    cases = {**_CASES, **_SCALE_CASES}
    rng = random.Random(12105)
    result = dict(
        model=str(args.model),
        devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        physical_world=1,
        dtype="bfloat16",
        warmup=args.warmup,
        samples=args.samples,
        torch=torch.__version__,
        cases={},
    )
    for name in ("large", "uniform4", "mixed_requests", "uniform8", "small16_requests", "skew16"):
        pixels, grid, _, digest = _inputs(processor, cases[name], device)
        patches = grid.prod(1).tolist()
        chunks = pixels.split(patches)
        case = dict(grid=grid.tolist(), pixels_sha256=digest, degrees={})
        result["cases"][name] = case
        # Repeated identical assignments (e.g. one big image) share the same
        # samples. An empty assignment has no local encoder invocation.
        batches = {}
        times = {}
        for degree in args.degrees:
            order, counts, loads = lpt_item_assignment(patches, degree)
            bounds = list(accumulate(counts, initial=0))
            groups = [tuple(sorted(order[a:b])) for a, b in zip(bounds, bounds[1:])]
            for ids in groups:
                if ids and ids not in batches:
                    batches[ids] = (torch.cat([chunks[i] for i in ids]), grid[list(ids)])
                    times[ids] = []
            merge = tower.spatial_merge_size**2
            case["degrees"][degree] = dict(
                assigned_images=groups,
                rank_patches=loads,
                rank_attention_sum_squares=[sum(patches[i] ** 2 for i in group) for group in groups],
                gathered_tensor_bytes=degree * max(loads) // merge * tower.out_hidden_size * pixels.element_size(),
            )
        order = list(batches)
        for iteration in range(args.warmup + args.samples):
            rng.shuffle(order)
            for ids in order:
                torch.npu.synchronize()
                start = time.perf_counter()
                output = tower(*batches[ids])
                torch.npu.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                del output
                if iteration >= args.warmup:
                    times[ids].append(elapsed)
        for row in case["degrees"].values():
            row["rank_median_ms"] = [median(times[ids]) if ids else 0.0 for ids in row["assigned_images"]]
            row["max_rank_median_ms"] = max(row["rank_median_ms"])
        case["measurements"] = [dict(images=ids, ms=samples) for ids, samples in times.items()]
        args.output.write_text(json.dumps(result, indent=2))
        print(name, {p: round(r["max_rank_median_ms"], 2) for p, r in case["degrees"].items()}, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
