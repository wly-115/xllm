# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parallel operations over the TP peers that consume the Qwen3-VL embeddings."""

from __future__ import annotations

from collections.abc import Callable
from itertools import accumulate

import torch

from xllm.python import distributed
from xllm.python.models.vision_parallel import all_gather_variable_rows, lpt_item_assignment


def attend_sequence_shard(
    attend: Callable,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    ends: list[int],
    world: int,
) -> torch.Tensor:
    """Exchange sequence shards for head shards, attend by frame, then invert."""
    rows, num_heads, dim = q.shape
    heads = num_heads // world
    qkv = torch.stack((q, k, v), dim=1)
    send = qkv.reshape(rows, 3, world, heads, dim).permute(2, 0, 1, 3, 4).contiguous()
    full = distributed.tp_all_to_all(send, world).reshape(-1, 3, heads, dim)
    q, k, v = full.unbind(1)
    attended = attend(q, k, v, ends).reshape(world, rows, heads, dim).contiguous()
    return distributed.tp_all_to_all(attended, world).transpose(0, 1).reshape(rows, num_heads, dim)


def encode_data_shards(
    encode: Callable,
    pixels: torch.Tensor,
    grids: list[list[int]],
    world: int,
    rank: int,
    merge: int,
    width: int,
    request_sizes: list[int] | None,
) -> torch.Tensor:
    """Run whole media items, or explicitly grouped requests, on one rank each."""
    patches = [t * h * w for t, h, w in grids]
    if request_sizes is None:
        units = [[i] for i in range(len(grids))]
    else:
        if sum(request_sizes) != len(grids) or any(size <= 0 for size in request_sizes):
            raise ValueError("request sizes must partition the input grid rows")
        offsets = list(accumulate(request_sizes, initial=0))
        units = [list(range(left, right)) for left, right in zip(offsets, offsets[1:])]
    order, counts, loads = lpt_item_assignment([sum(patches[i] for i in ids) for ids in units], world)
    bounds = list(accumulate(counts, initial=0))
    items = [sorted(i for j in order[left:right] for i in units[j]) for left, right in zip(bounds, bounds[1:])]
    slices = pixels.split(patches)
    local_ids = items[rank]
    if local_ids:
        local = encode(torch.cat([slices[i] for i in local_ids]), [grids[i] for i in local_ids])
    else:
        local = pixels.new_empty((0, width))
    gathered = all_gather_variable_rows(local, [n // merge for n in loads], rank=rank, world_size=world)
    restored = {}
    for ids, block in zip(items, gathered):
        restored.update(zip(ids, block.split([patches[i] // merge for i in ids])))
    return torch.cat([restored[i] for i in range(len(grids))])
