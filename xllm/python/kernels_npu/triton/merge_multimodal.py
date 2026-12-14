# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Fused NPU Triton kernel for multimodal + 3-level DeepStack scatter."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .utils import get_vectorcore_num


@triton.jit
def _merge_mm_ds3_kernel(
    inputs_embeds_ptr,
    features_ptr,
    mask_ptr,
    feat_pos_ptr,
    ds0_ptr,
    ds1_ptr,
    ds2_ptr,
    num_tokens,
    hidden_dim: tl.constexpr,
    block_h: tl.constexpr,
    num_vc: tl.constexpr,
) -> None:
    """Scatter multimodal features into inputs_embeds and zero-fill/scatter 3 DeepStack tensors."""
    pid = tl.program_id(0)
    num_tiles = hidden_dim // block_h
    total_tasks = num_tokens * num_tiles
    zeros = tl.zeros((block_h,), dtype=tl.bfloat16)
    h_offs = tl.arange(0, block_h)

    for tid in tl.range(pid, total_tasks, num_vc):
        row = tid // num_tiles
        tile = tid % num_tiles
        col_off = tile * block_h + h_offs
        m = tl.load(mask_ptr + row)
        dst_off = row * hidden_dim + col_off
        if m != 0:
            f_row = tl.load(feat_pos_ptr + row)
            src_base = f_row * (4 * hidden_dim) + col_off
            tl.store(inputs_embeds_ptr + dst_off, tl.load(features_ptr + src_base))
            tl.store(ds0_ptr + dst_off, tl.load(features_ptr + src_base + hidden_dim))
            tl.store(ds1_ptr + dst_off, tl.load(features_ptr + src_base + 2 * hidden_dim))
            tl.store(ds2_ptr + dst_off, tl.load(features_ptr + src_base + 3 * hidden_dim))
        else:
            tl.store(ds0_ptr + dst_off, zeros)
            tl.store(ds1_ptr + dst_off, zeros)
            tl.store(ds2_ptr + dst_off, zeros)


def merge_multimodal_deepstack3(
    inputs_embeds: torch.Tensor,
    features: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scatter ``features [V, 4*H]`` into ``inputs_embeds`` and 3 DeepStack tensors."""
    num_tokens, hidden_dim = inputs_embeds.shape
    ds0 = torch.empty_like(inputs_embeds)
    ds1 = torch.empty_like(inputs_embeds)
    ds2 = torch.empty_like(inputs_embeds)
    feat_pos = torch.cumsum(mask.to(torch.int32), dim=0) - 1
    num_vc = get_vectorcore_num()
    _merge_mm_ds3_kernel[(num_vc, 1, 1)](
        inputs_embeds,
        features.to(inputs_embeds.dtype).contiguous(),
        mask,
        feat_pos,
        ds0,
        ds1,
        ds2,
        num_tokens,
        hidden_dim,
        1024,
        num_vc,
    )
    return ds0, ds1, ds2
