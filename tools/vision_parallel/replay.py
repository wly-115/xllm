# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay identical open-loop requests against a real, token-capped FIFO encoder."""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from transformers import AutoImageProcessor

from scripts.logger import logger
from tools.vision_parallel.benchmark import _CASES, _MODES, _SCALE_CASES, _init_distributed, _inputs, _load_towers, _run
from tools.vision_parallel.performance import _GroupedVisionTower


@torch.inference_mode()
def _main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--rates", nargs="+", type=float, default=[25, 65])
    ap.add_argument("--requests", type=int, default=160)
    ap.add_argument("--seed", type=int, default=91023)
    ap.add_argument(
        "--modes",
        nargs="+",
        choices=[*_MODES, "replicated", "single_sp", "hybrid", "group_adaptive", "pair_sp"],
        default=[*_MODES, "replicated"],
    )
    ap.add_argument(
        "--seeds", nargs="+", type=int, help="Run several held-out traces in one process group; use {seed} in --output."
    )
    ap.add_argument(
        "--share-replicated-weights",
        action="store_true",
        help="Reuse one full vision tower for DP, SP and adaptive benchmark calls",
    )
    ap.add_argument("--traffic", choices=["original", "large_pairs"], default="original")
    args = ap.parse_args()
    if args.seeds and "{seed}" not in str(args.output):
        ap.error("multiple seeds require {seed} in --output")
    if args.share_replicated_weights and "single_sp" in args.modes:
        ap.error("the historical single-image ablation uses a separate tower")
    if args.requests < 1 or min(args.rates) <= 0:
        ap.error("rates and request count must be positive")
    grouped = bool({"hybrid", "group_adaptive", "pair_sp"}.intersection(args.modes))
    if grouped and (int(os.environ["WORLD_SIZE"]) != 8 or not args.share_replicated_weights):
        ap.error("grouped replay requires eight ranks and --share-replicated-weights")
    rank, device, control = _init_distributed(4 if grouped else None, keep_full_group=grouped)
    if args.share_replicated_weights:
        # Calls are serialized. One module owns each distinct weight layout.
        layouts = ("replicated", "tp") if "tp" in args.modes else ("replicated",)
        towers = _load_towers(args.model, device, modes=layouts)
        for name in ("sp", "adaptive", "image_dp", "request_dp"):
            towers[name] = towers["replicated"]
    else:
        towers = _load_towers(args.model, device, include_single_policy="single_sp" in args.modes)
    if grouped:
        # A shallow module view owns only subgroup coordinates. All layers,
        # buffers and parameters are shared with the full-world tower.
        subgroup = copy.copy(towers["replicated"])
        subgroup.parallel_size = 4
        subgroup.parallel_rank = rank % 4
        towers["hybrid"] = _GroupedVisionTower(subgroup, sp_group="vision_sp")
        towers["group_adaptive"] = towers["pair_sp"] = towers["adaptive"]
        full_sp = copy.copy(towers["replicated"])
        full_sp.parallel_mode = "sp"
        towers["sp_on_pair"] = full_sp
    proc = AutoImageProcessor.from_pretrained(args.model, local_files_only=True)
    kinds = ["small", "medium", "hold_large", "mixed"]
    if args.traffic == "large_pairs":
        kinds = ["small", "large", "mixed", "large2"]
    templates = {**_CASES, **_SCALE_CASES}
    singles = {k: _inputs(proc, templates[k], device) for k in kinds}
    for seed in args.seeds or [args.seed]:
        output = Path(str(args.output).replace("{seed}", str(seed)))
        _replay(args, seed, output, rank, control, towers, kinds, singles)
    dist.destroy_process_group()


def _replay(args, seed, output, rank, control, towers, kinds, singles):
    def select_layout(mode):
        if args.share_replicated_weights and mode not in ("tp", "hybrid"):
            layout = "dp" if mode in ("image_dp", "request_dp") else mode
            towers[mode].parallel_mode = "adaptive" if mode in ("group_adaptive", "pair_sp") else layout

    patches = {k: v[0].size(0) for k, v in singles.items()}
    grids = {k: data[1].tolist() for k, data in singles.items()}

    def select_branch(mode, members):
        if mode not in ("group_adaptive", "pair_sp"):
            return mode
        # Frozen after the fixed two- and four-large-image comparisons. The
        # threshold is per image (1024 x 1024 at this model's resolution).
        areas = [h * w for k in members for _, h, w in grids[k]]
        if len(areas) >= 2 and min(areas) >= 4096 and 4 * max(areas) <= 5 * min(areas):
            return "hybrid" if mode == "group_adaptive" else "sp_on_pair"
        return mode

    rng = random.Random(seed)
    weights = [30, 25, 20, 25] if args.traffic == "large_pairs" else [55, 20, 15, 10]
    stream = rng.choices(kinds, weights=weights, k=args.requests)
    gaps = [0.0] + [rng.expovariate(1.0) for _ in stream[1:]]
    log = dict(
        seed=seed,
        traffic=args.traffic,
        cpu_affinity=sorted(os.sched_getaffinity(0)),
        physical_ids=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        world=dist.get_world_size(),
        inputs_sha256={k: v[3] for k, v in singles.items()},
        request_cases=stream,
        patches=patches,
        max_batch_requests=8,
        max_batch_patches=8192,
        rates={},
    )
    for mode in args.modes:
        select_layout(mode)
        for _ in range(2):
            for k in kinds:
                branch = select_branch(mode, [k])
                _run(branch, towers, singles[k])
    for rate in args.rates:
        at = []
        elapsed = 0.0
        for gap in gaps:
            elapsed += gap / rate
            at.append(elapsed)
        phases = {}
        log["rates"][rate] = dict(arrival_ms=[a * 1000 for a in at], modes=phases)
        modes = list(args.modes)
        rng.shuffle(modes)
        for mode in modes:
            select_layout(mode)
            torch.npu.synchronize()
            dist.barrier(group=control)
            epoch = time.monotonic()
            first = 0
            rows = []
            phases[mode] = rows
            local_encoder_ms = []
            while first < args.requests:
                message = [None]
                if rank == 0:
                    delay = epoch + at[first] - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                    now = time.monotonic() - epoch
                    end = first + 1
                    cost = patches[stream[first]]
                    while end < args.requests and end - first < 8 and at[end] <= now:
                        next_cost = patches[stream[end]]
                        if cost + next_cost > 8192:
                            break
                        cost += next_cost
                        end += 1
                    message[0] = end
                dist.broadcast_object_list(message, src=0, group=control)
                end = message[0]
                start_ms = (time.monotonic() - epoch) * 1000
                inputs = [singles[k] for k in stream[first:end]]
                batch = (
                    torch.cat([x[0] for x in inputs]),
                    torch.cat([x[1] for x in inputs]),
                    [x[1].shape[0] for x in inputs],
                    "",
                )
                encoder_start = time.perf_counter()
                branch = select_branch(mode, stream[first:end])
                out = _run(branch, towers, batch)
                torch.npu.synchronize()
                local_encoder_ms.append((time.perf_counter() - encoder_start) * 1000)
                dist.barrier(group=control)
                done_ms = (time.monotonic() - epoch) * 1000
                del out
                if rank == 0:
                    rows.append(dict(first=first, end=end, start_ms=start_ms, finish_ms=done_ms, branch=branch))
                first = end
            rank_times = [None] * dist.get_world_size()
            dist.all_gather_object(rank_times, local_encoder_ms, group=control)
            if rank == 0:
                for row, durations in zip(rows, zip(*rank_times)):
                    row["encoder_rank_ms"] = durations
                logger.info(
                    "rate %.0f, %s: %d batches, %.2f req/s",
                    rate,
                    mode,
                    len(rows),
                    1000 * args.requests / rows[-1]["finish_ms"],
                )
                output.write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    _main()
