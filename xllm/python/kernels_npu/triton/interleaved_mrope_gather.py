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

"""Fused NPU Triton kernel for gathering 3-D interleaved mRoPE frequencies."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .utils import get_vectorcore_num


@triton.jit
def _gather_interleaved_mrope_kernel(
    cache_ptr,
    pos_ptr,
    out_ptr,
    num_tokens,
    rope_dim: tl.constexpr,
    half_dim: tl.constexpr,
    h_end: tl.constexpr,
    w_end: tl.constexpr,
    num_vc: tl.constexpr,
) -> None:
    """Gather [t, h, w] interleaved cos/sin rows into [num_tokens, rope_dim]."""
    pid = tl.program_id(0)
    d_offs = tl.arange(0, rope_dim)
    d_in_half = d_offs % half_dim
    is_h = ((d_in_half % 3) == 1) & (d_in_half < h_end)
    is_w = ((d_in_half % 3) == 2) & (d_in_half < w_end)

    for row in tl.range(pid, num_tokens, num_vc):
        p0 = tl.load(pos_ptr + row)
        p1 = tl.load(pos_ptr + num_tokens + row)
        p2 = tl.load(pos_ptr + 2 * num_tokens + row)
        c0 = tl.load(cache_ptr + p0 * rope_dim + d_offs)
        if p1 == p0 and p2 == p0:
            tl.store(out_ptr + row * rope_dim + d_offs, c0)
        else:
            c1 = tl.load(cache_ptr + p1 * rope_dim + d_offs)
            c2 = tl.load(cache_ptr + p2 * rope_dim + d_offs)
            out = tl.where(is_h, c1, tl.where(is_w, c2, c0))
            tl.store(out_ptr + row * rope_dim + d_offs, out)


def gather_interleaved_mrope(
    mrope_cos_sin: torch.Tensor,
    positions: torch.Tensor,
    mrope_section: list[int],
) -> torch.Tensor:
    """Gather per-token interleaved [cos_half | sin_half] table on NPU."""
    num_tokens = positions.shape[1]
    rope_dim = mrope_cos_sin.shape[1]
    half_dim = rope_dim // 2
    _s0, s1, s2 = mrope_section
    h_end = min(half_dim, s1 * 3)
    w_end = min(half_dim, s2 * 3)
    out = torch.empty((num_tokens, rope_dim), dtype=mrope_cos_sin.dtype, device=mrope_cos_sin.device)
    num_vc = get_vectorcore_num()
    _gather_interleaved_mrope_kernel[(num_vc, 1, 1)](
        mrope_cos_sin,
        positions.contiguous(),
        out,
        num_tokens,
        rope_dim,
        half_dim,
        h_end,
        w_end,
        num_vc,
    )
    return out
