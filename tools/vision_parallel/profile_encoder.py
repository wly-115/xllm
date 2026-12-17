# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Profile encoder collectives with stream events and a separate rank-arrival probe."""

from __future__ import annotations

import argparse
import gc
import json
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_npu
from torch_npu import profiler

from tools.vision_parallel.benchmark import _init_distributed, _load_towers
from tools.vision_parallel.performance import prepare_inputs
from xllm.python import distributed


def _timed_collective(name, original, probe, ready, events):
    def call(*values, **kwargs):
        # Instrumented probe drains prior compute before the first
        # recurring collective and before the final feature gather.
        if probe and name not in ready:
            torch.npu.synchronize()
            ready[name] = time.monotonic_ns()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        value = original(*values, **kwargs)
        end.record()
        events.append((name, start, end))
        return value

    return call


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--trace-dir", type=Path, help="Export one native CPU/NPU trace per case on rank zero.")
    args = ap.parse_args()
    rank, device, control = _init_distributed()
    world = dist.get_world_size()
    inputs = prepare_inputs(args.model, ["small", "small16_requests", "mixed_requests"], [])
    result = {}
    for mode in ("image_dp", "sp", "tp"):
        layout = "dp" if mode == "image_dp" else mode
        tower = _load_towers(args.model, device, modes=(layout,))[layout]
        for case, (px, gr, _, _) in inputs.items():
            pixels, grid = px.to(device), gr.to(device)
            for _ in range(4):
                tower(pixels, grid)
            torch.npu.synchronize()
            local = []
            for rep in range(args.repeats + 1):
                probe = rep == args.repeats
                events = []
                ready = {}

                dist.barrier(group=control)
                with ExitStack() as stack:
                    for op in ("tp_all_gather", "all_to_all", "tp_all_reduce"):
                        stack.enter_context(
                            patch.object(
                                distributed, op, _timed_collective(op, getattr(distributed, op), probe, ready, events)
                            )
                        )
                    first = torch.npu.Event(enable_timing=True)
                    last = torch.npu.Event(enable_timing=True)
                    first.record()
                    out = tower(pixels, grid)
                    last.record()
                    torch.npu.synchronize()
                    del out
                totals = {}
                for key, left, right in events:
                    totals[key] = totals.get(key, 0.0) + left.elapsed_time(right)
                local.append(
                    dict(
                        probe=probe,
                        stream_ms=first.elapsed_time(last),
                        collective_ms=totals,
                        collective_calls=len(events),
                        ready_ns=ready,
                    )
                )
            group = [None] * world
            dist.all_gather_object(group, local, group=control)
            if rank == 0:
                result.setdefault(case, {})[mode] = group
                args.output.write_text(json.dumps(result))
            if args.trace_dir:
                args.trace_dir.mkdir(parents=True, exist_ok=True)
                # Profile both ranks to avoid changing just one participant's dispatch.
                with profiler.profile(
                    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU]
                ) as prof:
                    tower(pixels, grid)
                    torch.npu.synchronize()
                if rank == 0:
                    prof.export_chrome_trace(str(args.trace_dir / f"{case}-{mode}.json"))
                dist.barrier(group=control)
            if rank == 0:
                print(case, mode, flush=True)
        del tower
        gc.collect()
        torch.npu.empty_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
