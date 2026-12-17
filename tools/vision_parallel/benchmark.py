# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run with python -m torch.distributed.run --module tools.vision_parallel.benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu
from PIL import Image
from safetensors import safe_open
from transformers import AutoImageProcessor

from scripts.logger import logger
from xllm.python import distributed
from xllm.python.model_loader import ScopedWeightLoader
from xllm.python.models.qwen3_vl_vision import (
    Qwen3VLVisionConfig,
    Qwen3VLVisionTransformer,
    load_qwen3_vl_vision_weights,
)

# Image dimensions (pixels) per request. The three 4096-patch shapes have
# different attention FLOPs. Every mode within a shape processes identical work.
_CASES = {
    "small": [[(256, 256)]],
    "large": [[(1024, 1024)]],
    "small16": [[(256, 256)] * 16],
    "small16_requests": [[(256, 256)]] * 16,
    "mixed": [[(320, 256), (896, 896), (320, 256), (320, 256)]],
    "mixed_requests": [[(320, 256)], [(896, 896)], [(320, 256)], [(320, 256)]],
    "odd": [[(256, 256), (288, 288)], [(256, 256)]],
    "medium": [[(640, 640)]],
    "hold_small": [[(320, 320)]] * 8,
    "hold_large": [[(1280, 1280)]],
    "hold_mix": [[(384, 384)], [(704, 704)], [(320, 320)]],
    "xlarge": [[(1536, 1536)]],
}
# Additional strong- and weak-scaling shapes. Leave the original default
# suite unchanged so the existing shuffled fixed/burst runs remain reproducible.
_SCALE_CASES = {
    "uniform4": [[(512, 512)]] * 4,
    "uniform8": [[(512, 256)]] * 8,
    "skew16": [[(896, 896)]] + [[(128, 128)]] * 15,
    "large2": [[(1024, 1024)]] * 2,
    "large4": [[(1024, 1024)]] * 4,
    "large8": [[(1024, 1024)]] * 8,
}
_IMAGES = (
    "assets/xllm_arch.png",
    "docs/src/content/docs/assets/async_schedule_architecture.jpg",
    "assets/logo_with_llm.png",
    "docs/src/content/docs/assets/pd_architecture.jpg",
    "docs/src/content/docs/assets/generative_recommendation_model_onetrans.png",
    "docs/src/content/docs/assets/globalkvcache_architecture.png",
    "docs/src/content/docs/assets/moe_eplevel1.jpg",
    "docs/src/content/docs/assets/moe_eplevel2.jpg",
)
_MODES = ("image_dp", "request_dp", "sp", "tp", "adaptive")


class _Shard:
    def __init__(self, handle: safe_open) -> None:
        self.handle = handle
        self.keys = set(handle.keys())

    def has(self, name: str) -> bool:
        return name in self.keys

    def get_tensor(self, name: str) -> torch.Tensor:
        return self.handle.get_tensor(name)


class _SingleImagePolicy(Qwen3VLVisionTransformer):
    """First experiment: switch to SP only for one large image."""

    def select_mode(self, grids: list[list[int]]) -> str:
        return "sp" if len(grids) == 1 and grids[0][0] == 1 and grids[0][1] * grids[0][2] >= 2048 else "dp"


def _load_towers(
    model: Path,
    device: torch.device,
    include_single_policy: bool = False,
    *,
    modes: tuple[str, ...] = ("replicated", "dp", "sp", "tp", "adaptive"),
    parallel_size: int | None = None,
) -> dict[str, Qwen3VLVisionTransformer]:
    cfg = Qwen3VLVisionConfig.from_dict(json.loads((model / "config.json").read_text())["vision_config"])
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({path for name, path in index.items() if name.startswith("model.visual.")})
    if parallel_size is None:
        parallel_size = dist.get_world_size()
    towers = {}
    with ExitStack() as stack:
        loader = ScopedWeightLoader(
            [_Shard(stack.enter_context(safe_open(model / path, framework="pt"))) for path in shards],
            src_prefixes=("model.visual.",),
        )
        if include_single_policy:
            modes = (*modes, "single_sp")
        for mode in modes:
            cls = _SingleImagePolicy if mode == "single_sp" else Qwen3VLVisionTransformer
            tower = cls(
                cfg,
                torch.bfloat16,
                device,
                parallel_mode="adaptive" if mode == "single_sp" else mode,
                parallel_rank=dist.get_rank() % parallel_size,
                parallel_size=parallel_size,
            ).eval()
            load_qwen3_vl_vision_weights(
                tower, loader, depth=cfg.depth, deepstack_levels=len(cfg.deepstack_visual_indexes)
            )
            towers[mode] = tower
    if "dp" in towers:
        towers["image_dp"] = towers["request_dp"] = towers["dp"]
    return towers


def _inputs(processor: object, requests: list, device: torch.device) -> tuple:
    images = []
    for i, size in enumerate(size for request in requests for size in request):
        with Image.open(_IMAGES[i % len(_IMAGES)]) as src:
            img = src.convert("RGB").resize(size, Image.Resampling.BICUBIC)
        if i >= len(_IMAGES):
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        images.append(img)
    data = processor(images=images, return_tensors="pt", do_resize=False)
    grid = data["image_grid_thw"]
    pixels = data["pixel_values"].to(torch.bfloat16)
    digest = hashlib.sha256(pixels.view(torch.uint8).numpy().tobytes()).hexdigest()
    return pixels.to(device), grid.to(device, dtype=torch.int32), list(map(len, requests)), digest


def _errors(out: torch.Tensor, ref: torch.Tensor, counts: list[int], width: int) -> list:
    if out.shape != ref.shape:
        raise ValueError(f"output {tuple(out.shape)} differs from reference {tuple(ref.shape)}")
    stats = []
    for actual, expected in zip(out.cpu().split(counts), ref.split(counts)):
        streams = []
        for x, y in zip(actual.float().split(width, 1), expected.float().split(width, 1)):
            d = x - y
            streams.append(
                {
                    "max_abs": d.abs().max().item(),
                    "relative_l2": (d.norm() / y.norm()).item(),
                    "min_row_cos": F.cosine_similarity(x, y, dim=1).min().item(),
                }
            )
        stats.append(streams)
    return stats


def _run(mode: str, towers: dict, batch: tuple) -> torch.Tensor:
    pixels, grid, request_sizes, _ = batch
    sizes = request_sizes if mode == "request_dp" else None
    return towers[mode](pixels, grid, request_sizes=sizes)


def _init_distributed(
    sp_group_size: int | None = None, *, keep_full_group: bool = False
) -> tuple[int, torch.device, dist.ProcessGroup]:
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", rank)
    torch.npu.set_device(device)
    # torchrun owns MASTER_PORT. Publish a fresh port for xLLM's TP store.
    import socket

    store, global_rank, world = next(dist.rendezvous("env://"))
    if global_rank == 0:
        with socket.socket() as sock:
            sock.bind(("", 0))
            port = sock.getsockname()[1]
        store.set("vision_tp_port", str(port))
    host = os.environ["MASTER_ADDR"]
    port = int(store.get("vision_tp_port"))
    width = world if sp_group_size is None else sp_group_size
    if width < 1 or world % width:
        raise ValueError(f"SP group size {width} must divide world size {world}")
    tp_width = world if keep_full_group else width
    distributed.init_tp_group(
        host, port, global_rank % tp_width, tp_width, str(device), global_rank, world, global_rank // tp_width
    )
    if keep_full_group and width < world:
        groups = [list(range(i, i + width)) for i in range(0, world, width)]
        distributed.init_group("vision_sp", host, port, groups, global_rank % width, str(device), global_rank, world)
    if width < world:
        # One replica of each image partition spans a contiguous SP group.
        # Corresponding lanes exchange the final images across partitions.
        lanes = [list(range(i, world, width)) for i in range(width)]
        distributed.init_group(
            "vision_image_dp", host, port, lanes, global_rank // width, str(device), global_rank, world
        )
    control = dist.new_group(backend="gloo")
    return global_rank, device, control


@torch.inference_mode()
def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single-only", action="store_true", help="Reproduce the initial single-image switching rule")
    parser.add_argument("--samples", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument(
        "--images", type=Path, nargs="+", help="Also measure each original photo and their packed batch"
    )
    parser.add_argument("--cases", nargs="+", choices=[*_CASES, *_SCALE_CASES], default=list(_CASES))
    parser.add_argument("--burst-rounds", type=int, default=0)
    args = parser.parse_args()
    if args.samples < 1 or args.warmup < 1 or args.burst_rounds < 0:
        parser.error("samples and warmup must be positive, burst-rounds must be nonnegative")
    rank, device, control = _init_distributed()
    towers = _load_towers(args.model, device, include_single_policy=args.single_only)
    if args.single_only:
        towers["adaptive"] = towers["single_sp"]
    processor = AutoImageProcessor.from_pretrained(args.model, local_files_only=True)
    needed = list(dict.fromkeys(args.cases + (["hold_small", "hold_large", "hold_mix"] if args.burst_rounds else [])))
    cases = {**_CASES, **_SCALE_CASES}
    batches = {case: _inputs(processor, cases[case], device) for case in needed}
    if args.images:
        photos = []
        for path in args.images:
            with Image.open(path) as image:
                photos.append(image.convert("RGB"))
        groups = {f"photo_{i}": [img] for i, img in enumerate(photos)}
        groups["photos_together"] = photos
        for name, group in groups.items():
            inp = processor(images=group, return_tensors="pt")
            pv = inp["pixel_values"].to(torch.bfloat16)
            digest = hashlib.sha256(pv.view(torch.uint8).numpy().tobytes()).hexdigest()
            batches[name] = (
                pv.to(device),
                inp["image_grid_thw"].to(device, dtype=torch.int32),
                [1] * len(group),
                digest,
            )
        args.cases += list(groups)
    result = dict(
        policy="single" if args.single_only else "dominant",
        parameter_bytes={m: sum(p.numel() * p.element_size() for p in t.parameters()) for m, t in towers.items()},
        model=str(args.model),
        dtype="bfloat16",
        world=dist.get_world_size(),
        image_files=[str(p) for p in (args.images or [])],
        devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        warmup=args.warmup,
        samples=args.samples,
        cases={},
        bursts={},
    )
    rng = random.Random(11230)
    for case in args.cases:
        batch = batches[case]
        pixels, grid, requests, digest = batch
        patches = grid.prod(1).tolist()
        base = towers["replicated"]
        width = base.cfg.out_hidden_size
        counts = [n // base.spatial_merge_size**2 for n in patches]
        ref = base(pixels, grid).cpu()
        # Independent encodes exercise both image isolation and original token order.
        solo = torch.cat([base(p, g).cpu() for p, g in zip(pixels.split(patches), grid.split(1))])
        meta = dict(
            grid=grid.tolist(),
            request_images=requests,
            pixels_sha256=digest,
            adaptive_mode=towers["adaptive"].select_mode(grid.tolist()),
            packed_vs_single=_errors(ref, solo, counts, width),
            modes={},
        )
        result["cases"][case] = meta
        for mode in _MODES:
            value = _run(mode, towers, batch)
            rank_zero = value.clone()
            dist.broadcast(rank_zero, 0)
            if not torch.equal(value, rank_zero):
                raise AssertionError(f"{mode}/{case} ranks disagree")
            quality = _errors(value, ref, counts, width)
            meta["modes"][mode] = dict(ms=[], vs_packed=quality, vs_single=_errors(value, solo, counts, width))
            worst = max(s["relative_l2"] for item in quality for s in item)
            if not all(math.isfinite(v) for item in quality for s in item for v in s.values()):
                raise AssertionError(f"{mode}/{case} produced non-finite features")
            meta["modes"][mode]["within_10pct_relative_l2"] = worst < 0.10
            if rank == 0 and worst >= 0.10:
                logger.warning("%s/%s exceeds the 10%% relative-L2 diagnostic (%.4f)", case, mode, worst)
            if case == "small16" and mode in ("image_dp", "request_dp", "adaptive"):
                # Matched local shapes remove kernel shape effects from the ordering check.
                world = dist.get_world_size()
                groups = (
                    [list(range(16))]
                    if mode == "request_dp"
                    else [list(range(r, 16, world)) for r in range(min(world, 16))]
                )
                restored = {}
                chunks = pixels.split(patches)
                for group in groups:
                    group_ref = base(torch.cat([chunks[i] for i in group]), grid[group])
                    restored.update(zip(group, group_ref.split([counts[i] for i in group])))
                exact = torch.equal(value, torch.cat([restored[i] for i in range(16)]))
                if not exact:
                    raise AssertionError(f"{mode} misplaced gathered features")
                meta["modes"][mode]["same_partition_exact"] = True
            if case == "small16" and mode != "request_dp":
                first_two = pixels[: sum(patches[:2])]
                # Same pixels in two temporal units of one grid, or two equal image grids.
                as_images = _run(mode, towers, (first_two, grid[:2], [2], digest))
                clip_grid = grid[:1].clone()
                clip_grid[:, 0] = 2
                as_video = _run(mode, towers, (first_two, clip_grid, [1], digest))
                meta["modes"][mode]["two_frames_vs_images"] = _errors(as_video, as_images.cpu(), counts[:2], width)
            if case in ("odd", "small16"):
                changed = pixels.clone()
                changed[: patches[0]].zero_()
                perturbed = _run(mode, towers, (changed, grid, requests, digest))
                if not torch.equal(perturbed[counts[0] :], value[counts[0] :]):
                    raise AssertionError(f"{mode} cross-image leakage")
                meta["modes"][mode]["unmodified_images_exact"] = True
        # Interleave modes in a deterministic shuffled order to reduce thermal/order bias.
        for iteration in range(args.warmup + args.samples):
            modes = list(_MODES)
            rng.shuffle(modes)
            for mode in modes:
                torch.npu.synchronize()
                dist.barrier(group=control)
                start = time.perf_counter()
                output = _run(mode, towers, batch)
                torch.npu.synchronize()
                elapsed = (time.perf_counter() - start) * 1000
                del output
                durations = [None] * dist.get_world_size()
                dist.all_gather_object(durations, elapsed, group=control)
                if iteration >= args.warmup:
                    meta["modes"][mode]["ms"].append(max(durations))
        if rank == 0:
            logger.info("%s median ms %s", case, {m: round(np.median(v["ms"]), 2) for m, v in meta["modes"].items()})
            args.output.write_text(json.dumps(result, indent=2))
    if args.burst_rounds:
        # Six permutations counterbalance batch position for size-bucket tails.
        # All 12 requests arrive together. One queue, three prepacked FIFO batches.
        from itertools import permutations

        wave_orders = list(permutations(("hold_small", "hold_large", "hold_mix")))
        for mode in _MODES:
            result["bursts"][mode] = []
        for round_id in range(-args.warmup, args.burst_rounds):
            modes = list(_MODES)
            rng.shuffle(modes)
            for mode in modes:
                torch.npu.synchronize()
                dist.barrier(group=control)
                arrival = time.perf_counter()
                for case in wave_orders[round_id % len(wave_orders)]:
                    start = time.perf_counter()
                    output = _run(mode, towers, batches[case])
                    torch.npu.synchronize()
                    dist.barrier(group=control)
                    finish = time.perf_counter()
                    del output
                    if round_id >= 0:
                        result["bursts"][mode].append(
                            dict(
                                round=round_id,
                                case=case,
                                queue_ms=(start - arrival) * 1000,
                                service_ms=(finish - start) * 1000,
                                completion_ms=(finish - arrival) * 1000,
                            )
                        )
        if rank == 0:
            args.output.write_text(json.dumps(result, indent=2))
    dist.destroy_process_group()


if __name__ == "__main__":
    _main()
