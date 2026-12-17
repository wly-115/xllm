# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional per-rank timing hooks for the xLLM HTTP serving benchmark."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch


def record_encoder_calls(tower: torch.nn.Module, directory: str) -> None:
    """Attach only in an instrumented service, after constructing the visual tower."""
    path = Path(directory) / f"encoder-rank{tower.parallel_rank}.jsonl"
    start = 0
    metadata = {}
    with path.open("a") as stream:
        stream.write(
            json.dumps(
                dict(
                    event="init",
                    pid=os.getpid(),
                    mode=tower.parallel_mode,
                    degree=tower.parallel_size,
                    rank=tower.parallel_rank,
                    cpus=sorted(os.sched_getaffinity(0)),
                    omp=os.getenv("OMP_NUM_THREADS"),
                )
            )
            + "\n"
        )

    def before(module, args):
        nonlocal start
        pixels, grid = args
        metadata["hw"] = [[h * module.patch_size, w * module.patch_size] for t, h, w in grid.tolist() for _ in range(t)]
        torch.npu.synchronize(pixels.device)
        start = time.perf_counter_ns()

    def after(module, args, output):
        torch.npu.synchronize(args[0].device)
        end = time.perf_counter_ns()
        with path.open("a") as stream:
            row = dict(
                event="forward",
                start_ns=start,
                end_ns=end,
                ms=(end - start) * 1e-6,
                output=list(output.shape),
                **metadata,
            )
            stream.write(json.dumps(row) + "\n")

    if os.environ.get("XLLM_VISION_TIME_DP_SHARDS") == "1":
        if tower.parallel_mode != "dp":
            raise ValueError("local shard timing requires image DP")
        encode = tower._encode

        def reset_shard(module: torch.nn.Module, args: tuple) -> None:
            metadata.update(local_hw=[], local_ms=0.0)

        def encode_local(pixels: torch.Tensor, grids: list[list[int]]) -> torch.Tensor:
            torch.npu.synchronize(pixels.device)
            local_start = time.perf_counter_ns()
            features = encode(pixels, grids)
            torch.npu.synchronize(pixels.device)
            metadata["local_ms"] = (time.perf_counter_ns() - local_start) * 1e-6
            metadata["local_hw"] = [
                [h * tower.patch_size, w * tower.patch_size] for t, h, w in grids for _ in range(t)
            ]
            return features

        tower._encode = encode_local
        tower.register_forward_pre_hook(reset_shard)

    tower.register_forward_pre_hook(before)
    tower.register_forward_hook(after)
