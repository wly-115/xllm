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

"""Fused NPU Triton kernel for ViT 2-D rotary + head_dim zero-padding."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .utils import get_vectorcore_num


@triton.jit
def _vision_rotary_pad_bf16_kernel(
    qkv_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    seq_len,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    out_dim: tl.constexpr,
    block_s: tl.constexpr,
    num_vc: tl.constexpr,
) -> None:
    """Apply NeoX rotary on Q/K and zero-pad Q/K/V from head_dim to out_dim."""
    pid = tl.program_id(0)
    s_per_vc = tl.cdiv(seq_len, num_vc)
    s_start = pid * s_per_vc
    s_end = min(s_start + s_per_vc, seq_len)
    n_iters = tl.cdiv(s_per_vc, block_s)

    h_offs = tl.arange(0, 64)
    h_mask = h_offs < half_dim
    d_offs = tl.arange(0, out_dim)
    d_in_mask = d_offs < head_dim
    p_offs = tl.arange(0, 64)
    zeros = tl.zeros((block_s, 64), dtype=tl.bfloat16)

    for it in tl.range(n_iters):
        s_idx = s_start + it * block_s + tl.arange(0, block_s)
        s_mask = s_idx < s_end
        cs_mask = s_mask[:, None] & h_mask[None, :]
        cos = tl.load(cos_ptr + s_idx[:, None] * half_dim + h_offs[None, :], mask=cs_mask, other=0.0)
        sin = tl.load(sin_ptr + s_idx[:, None] * half_dim + h_offs[None, :], mask=cs_mask, other=0.0)
        p_mask = s_mask[:, None] & (p_offs[None, :] < (out_dim - head_dim))
        v_load_mask = s_mask[:, None] & d_in_mask[None, :]
        v_store_mask = s_mask[:, None] & (d_offs[None, :] >= 0)

        for head in tl.static_range(num_heads):
            q_base = s_idx[:, None] * (3 * num_heads * head_dim) + head * head_dim
            k_base = q_base + num_heads * head_dim
            v_base = q_base + 2 * num_heads * head_dim

            q1 = tl.load(qkv_ptr + q_base + h_offs[None, :], mask=cs_mask, other=0.0)
            q2 = tl.load(qkv_ptr + q_base + half_dim + h_offs[None, :], mask=cs_mask, other=0.0)
            k1 = tl.load(qkv_ptr + k_base + h_offs[None, :], mask=cs_mask, other=0.0)
            k2 = tl.load(qkv_ptr + k_base + half_dim + h_offs[None, :], mask=cs_mask, other=0.0)
            vv = tl.load(qkv_ptr + v_base + d_offs[None, :], mask=v_load_mask, other=0.0)

            out_base = s_idx[:, None] * (num_heads * out_dim) + head * out_dim
            tl.store(q_out_ptr + out_base + h_offs[None, :], (q1 * cos - q2 * sin).to(tl.bfloat16), mask=cs_mask)
            tl.store(
                q_out_ptr + out_base + half_dim + h_offs[None, :],
                (q2 * cos + q1 * sin).to(tl.bfloat16),
                mask=cs_mask,
            )
            tl.store(k_out_ptr + out_base + h_offs[None, :], (k1 * cos - k2 * sin).to(tl.bfloat16), mask=cs_mask)
            tl.store(
                k_out_ptr + out_base + half_dim + h_offs[None, :],
                (k2 * cos + k1 * sin).to(tl.bfloat16),
                mask=cs_mask,
            )
            tl.store(q_out_ptr + out_base + head_dim + p_offs[None, :], zeros, mask=p_mask)
            tl.store(k_out_ptr + out_base + head_dim + p_offs[None, :], zeros, mask=p_mask)
            tl.store(v_out_ptr + out_base + d_offs[None, :], vv, mask=v_store_mask)


@triton.jit
def _vision_rotary_pad_dyn_bf16_kernel(
    qkv_ptr,
    cos_ptr,
    sin_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    seq_len,
    num_heads,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    out_dim: tl.constexpr,
    block_s: tl.constexpr,
    num_vc: tl.constexpr,
) -> None:
    """Apply NeoX rotary on Q/K and zero-pad Q/K/V using dynamic head loop for high head counts."""
    pid = tl.program_id(0)
    s_per_vc = tl.cdiv(seq_len, num_vc)
    s_start = pid * s_per_vc
    s_end = min(s_start + s_per_vc, seq_len)
    n_iters = tl.cdiv(s_per_vc, block_s)

    h_offs = tl.arange(0, 64)
    h_mask = h_offs < half_dim
    d_offs = tl.arange(0, out_dim)
    d_in_mask = d_offs < head_dim
    p_offs = tl.arange(0, 64)
    p_in_mask = p_offs < (out_dim - head_dim)
    zeros = tl.zeros((block_s, 64), dtype=tl.bfloat16)

    for it in tl.range(n_iters):
        s_idx = s_start + it * block_s + tl.arange(0, block_s)
        s_mask = s_idx < s_end
        cs_mask = s_mask[:, None] & h_mask[None, :]
        p_mask = s_mask[:, None] & p_in_mask[None, :]
        v_load_mask = s_mask[:, None] & d_in_mask[None, :]
        m2 = s_mask[:, None]
        cos = tl.load(cos_ptr + s_idx[:, None] * half_dim + h_offs[None, :], mask=cs_mask, other=0.0)
        sin = tl.load(sin_ptr + s_idx[:, None] * half_dim + h_offs[None, :], mask=cs_mask, other=0.0)

        for head in tl.range(0, num_heads):
            q_base = s_idx[:, None] * (3 * num_heads * head_dim) + head * head_dim
            k_base = q_base + num_heads * head_dim
            v_base = q_base + 2 * num_heads * head_dim

            q1 = tl.load(qkv_ptr + q_base + h_offs[None, :], mask=cs_mask, other=0.0)
            q2 = tl.load(qkv_ptr + q_base + half_dim + h_offs[None, :], mask=cs_mask, other=0.0)
            k1 = tl.load(qkv_ptr + k_base + h_offs[None, :], mask=cs_mask, other=0.0)
            k2 = tl.load(qkv_ptr + k_base + half_dim + h_offs[None, :], mask=cs_mask, other=0.0)
            vv = tl.load(qkv_ptr + v_base + d_offs[None, :], mask=v_load_mask, other=0.0)

            out_base = s_idx[:, None] * (num_heads * out_dim) + head * out_dim
            tl.store(q_out_ptr + out_base + h_offs[None, :], q1 * cos - q2 * sin, mask=cs_mask)
            tl.store(q_out_ptr + out_base + half_dim + h_offs[None, :], q2 * cos + q1 * sin, mask=cs_mask)
            tl.store(k_out_ptr + out_base + h_offs[None, :], k1 * cos - k2 * sin, mask=cs_mask)
            tl.store(k_out_ptr + out_base + half_dim + h_offs[None, :], k2 * cos + k1 * sin, mask=cs_mask)
            tl.store(q_out_ptr + out_base + head_dim + p_offs[None, :], zeros, mask=p_mask)
            tl.store(k_out_ptr + out_base + head_dim + p_offs[None, :], zeros, mask=p_mask)
            tl.store(v_out_ptr + out_base + d_offs[None, :], vv, mask=m2)


def vision_qkv_rotary_pad(
    qkv: torch.Tensor,
    cos_half: torch.Tensor,
    sin_half: torch.Tensor,
    out_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Q/K 2-D rotary embedding and Q/K/V zero-padding to ``out_dim``.

    Args:
        qkv: Packed tensor ``[seq_len, 3, num_heads, head_dim]`` in BF16.
        cos_half: Cosine table ``[seq_len, head_dim // 2]`` in BF16.
        sin_half: Sine table ``[seq_len, head_dim // 2]`` in BF16.
        out_dim: Target padded head dimension (e.g. ``128``).

    Returns:
        Contiguous ``(q, k, v)`` tensors of shape ``[seq_len, num_heads, out_dim]``.
    """
    seq_len, _, num_heads, head_dim = qkv.shape
    half_dim = head_dim // 2
    q_out = torch.empty((seq_len, num_heads, out_dim), dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty((seq_len, num_heads, out_dim), dtype=qkv.dtype, device=qkv.device)
    v_out = torch.empty((seq_len, num_heads, out_dim), dtype=qkv.dtype, device=qkv.device)
    num_vc = get_vectorcore_num()
    if num_heads <= 8:
        _vision_rotary_pad_bf16_kernel[(num_vc, 1, 1)](
            qkv.contiguous(),
            cos_half.contiguous(),
            sin_half.contiguous(),
            q_out,
            k_out,
            v_out,
            seq_len,
            num_heads,
            head_dim,
            half_dim,
            out_dim,
            48,
            num_vc,
        )
    else:
        _vision_rotary_pad_dyn_bf16_kernel[(num_vc, 1, 1)](
            qkv.contiguous(),
            cos_half.contiguous(),
            sin_half.contiguous(),
            q_out,
            k_out,
            v_out,
            seq_len,
            num_heads,
            head_dim,
            half_dim,
            out_dim,
            48,
            num_vc,
        )
    return q_out, k_out, v_out
