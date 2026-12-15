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

"""NPU Triton implementation of split QKV, RMSNorm, and RoPE."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .utils import (
    extract_slice,
    get_element,
    get_vectorcore_num,
    insert_slice,
)


@triton.jit
def _split_qkv_rmsnorm_rope_kernel(
    input_gm_ptr,
    q_gm_ptr,
    k_gm_ptr,
    v_gm_ptr,
    q_weight_ptr,
    k_weight_ptr,
    batch_size,
    q_hidden_size: tl.constexpr,
    kv_hidden_size: tl.constexpr,
    total_hidden_size: tl.constexpr,
    eps: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    HALF_ROPE_DIM: tl.constexpr,
    num_vectorcore: tl.constexpr,
    batch_size_per_iter_per_vec: tl.constexpr,
    qk_head_nums_per_iter_per_vec: tl.constexpr,
    q_head_num: tl.constexpr,
    kv_head_num: tl.constexpr,
    qk_head_num_sum: tl.constexpr,
    v_batch_size_per_iter_per_vec: tl.constexpr,
    positions_gm_ptr,
    cos_sin_cache_gm_ptr,
):
    row_pid = tl.program_id(0)

    q_weight_values = tl.load(q_weight_ptr + tl.arange(0, HEAD_DIM))
    k_weight_values = tl.load(k_weight_ptr + tl.arange(0, HEAD_DIM))

    batch_size_per_vec = tl.cdiv(batch_size, num_vectorcore)
    iter_num_per_vec = tl.cdiv(batch_size_per_vec, batch_size_per_iter_per_vec)
    v_iter_num_per_vec = tl.cdiv(batch_size_per_vec, v_batch_size_per_iter_per_vec)
    input_batch_offset = row_pid * batch_size_per_vec
    mblk_idx = tl.arange(0, batch_size_per_iter_per_vec) + input_batch_offset
    nblk_idx = tl.arange(0, q_hidden_size + kv_hidden_size)
    nmask = nblk_idx < total_hidden_size

    input_batch_offset_end = min(input_batch_offset + batch_size_per_vec, batch_size)

    pos_indices = input_batch_offset + tl.arange(0, batch_size_per_iter_per_vec)
    output_q_nblk_idx = tl.arange(0, q_hidden_size)
    output_q_nmask = output_q_nblk_idx < q_hidden_size
    output_kv_nblk_idx = tl.arange(0, kv_hidden_size)
    output_kv_nmask = output_kv_nblk_idx < kv_hidden_size
    sin_cos_range = tl.arange(0, ROPE_DIM)
    cos_sin_cache_offset = cos_sin_cache_gm_ptr + sin_cos_range

    for iter in tl.range(iter_num_per_vec):
        pos_offset = iter * batch_size_per_iter_per_vec
        x = tl.load(
            positions_gm_ptr + pos_indices + pos_offset,
            mask=(pos_indices + pos_offset) < input_batch_offset_end,
        )
        mmask = (mblk_idx + pos_offset) < input_batch_offset_end
        mask = (mmask[:, None]) & (nmask[None, :])
        idx = (mblk_idx + pos_offset)[:, None] * total_hidden_size + nblk_idx[None, :]
        values_tmp1 = tl.load(input_gm_ptr + idx, mask=mask).reshape(qk_head_nums_per_iter_per_vec, HEAD_DIM)

        values_tmp3 = tl.zeros((batch_size_per_iter_per_vec, ROPE_DIM), dtype=tl.bfloat16)
        for i in tl.range(batch_size_per_iter_per_vec):
            pos = get_element(x, (i,))
            values_tmp3 = insert_slice(
                values_tmp3.reshape(batch_size_per_iter_per_vec, ROPE_DIM),
                tl.load(pos * ROPE_DIM + cos_sin_cache_offset[:, None]).reshape(1, ROPE_DIM),
                offsets=(i, 0),
                sizes=(1, ROPE_DIM),
                strides=(1, 1),
            )
        values_tmp3 = values_tmp3.reshape(batch_size_per_iter_per_vec, 1, ROPE_DIM)
        cos = extract_slice(
            values_tmp3,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, 1, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        sin = extract_slice(
            values_tmp3,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, 1, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )

        normalized_values = values_tmp1.to(tl.float32)
        normalized_values = normalized_values * normalized_values
        normalized_values = tl.sum(normalized_values, axis=1) / HEAD_DIM
        normalized_values = 1 / tl.sqrt(normalized_values + eps).reshape(qk_head_nums_per_iter_per_vec, 1)
        normalized_values = values_tmp1 * normalized_values

        # Q: norm * weight + rope
        normalized_values_tmp = extract_slice(
            normalized_values.reshape(batch_size_per_iter_per_vec, qk_head_num_sum, HEAD_DIM),
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HEAD_DIM),
            strides=(1, 1, 1),
        )
        normalized_values_tmp = (normalized_values_tmp * q_weight_values).to(tl.bfloat16)

        values_tmp = tl.zeros((batch_size_per_iter_per_vec, q_head_num, ROPE_DIM), dtype=tl.bfloat16)
        x1 = extract_slice(
            normalized_values_tmp,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        x2 = extract_slice(
            normalized_values_tmp,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        values_tmp = insert_slice(
            values_tmp,
            x1 * cos - x2 * sin,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        values_tmp = insert_slice(
            values_tmp,
            x2 * cos + x1 * sin,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, q_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        q_output_idx = output_q_nblk_idx[None, :] + (mblk_idx + pos_offset)[:, None] * q_hidden_size
        q_mask = (mmask[:, None]) & (output_q_nmask[None, :])
        tl.store(
            q_gm_ptr + q_output_idx,
            values_tmp.reshape(batch_size_per_iter_per_vec, q_hidden_size),
            mask=q_mask,
        )

        # K: norm * weight + rope
        normalized_values_tmp1 = extract_slice(
            normalized_values.reshape(batch_size_per_iter_per_vec, qk_head_num_sum, HEAD_DIM),
            offsets=(0, q_head_num, 0),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HEAD_DIM),
            strides=(1, 1, 1),
        )
        normalized_values_tmp1 = (normalized_values_tmp1 * k_weight_values).to(tl.bfloat16)

        values_tmp2 = tl.zeros((batch_size_per_iter_per_vec, kv_head_num, ROPE_DIM), dtype=tl.bfloat16)
        x1 = extract_slice(
            normalized_values_tmp1,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        x2 = extract_slice(
            normalized_values_tmp1,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        values_tmp2 = insert_slice(
            values_tmp2,
            x1 * cos - x2 * sin,
            offsets=(0, 0, 0),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        values_tmp2 = insert_slice(
            values_tmp2,
            x2 * cos + x1 * sin,
            offsets=(0, 0, HALF_ROPE_DIM),
            sizes=(batch_size_per_iter_per_vec, kv_head_num, HALF_ROPE_DIM),
            strides=(1, 1, 1),
        )
        kv_output_idx = output_kv_nblk_idx[None, :] + (mblk_idx + pos_offset)[:, None] * kv_hidden_size
        kv_mask = (mmask[:, None]) & (output_kv_nmask[None, :])
        tl.store(
            k_gm_ptr + kv_output_idx,
            values_tmp2.reshape(batch_size_per_iter_per_vec, kv_hidden_size),
            mask=kv_mask,
        )

    # V: just copy
    mblk_idx = tl.arange(0, v_batch_size_per_iter_per_vec) + input_batch_offset
    nblk_idx = tl.arange(q_hidden_size + kv_hidden_size, total_hidden_size)
    nmask = nblk_idx < total_hidden_size
    out_nblk_idx = tl.arange(0, kv_hidden_size)
    out_nmask = out_nblk_idx < kv_hidden_size

    for _ in tl.range(v_iter_num_per_vec):
        mmask = mblk_idx < input_batch_offset_end
        mask = (mmask[:, None]) & (nmask[None, :])
        idx = mblk_idx[:, None] * total_hidden_size + nblk_idx[None, :]
        values = tl.load(input_gm_ptr + idx, mask=mask)
        out_idx = mblk_idx[:, None] * kv_hidden_size + out_nblk_idx[None, :]
        out_mask = (mmask[:, None]) & (out_nmask[None, :])
        tl.store(v_gm_ptr + out_idx, values, mask=out_mask)
        mblk_idx += v_batch_size_per_iter_per_vec



@triton.jit
def _prefill_split_qkv_seq_rmsnorm_rope_kernel(
    qkv_ptr,
    cs_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    qw_ptr,
    kw_ptr,
    num_tokens,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    total_hidden: tl.constexpr,
    q_hidden: tl.constexpr,
    kv_hidden: tl.constexpr,
    eps: tl.constexpr,
    block_n: tl.constexpr,
    num_vc: tl.constexpr,
) -> None:
    """Persistent head-sharded split+RMSNorm+RoPE for token-aligned [N, rope_dim] cos_sin_cache."""
    pid = tl.program_id(0)
    num_tiles_n = tl.cdiv(num_tokens, block_n)
    tasks_per_tile: tl.constexpr = q_heads + kv_heads + 1
    total_tasks = num_tiles_n * tasks_per_tile
    h_idx = tl.arange(0, half_dim)
    v_idx = tl.arange(0, kv_hidden)
    qw1 = tl.load(qw_ptr + h_idx).to(tl.float32)
    qw2 = tl.load(qw_ptr + half_dim + h_idx).to(tl.float32)
    kw1 = tl.load(kw_ptr + h_idx).to(tl.float32)
    kw2 = tl.load(kw_ptr + half_dim + h_idx).to(tl.float32)

    for task_id in tl.range(pid, total_tasks, num_vc):
        pid_h = task_id % tasks_per_tile
        pid_n = task_id // tasks_per_tile
        n_idx = pid_n * block_n + tl.arange(0, block_n)
        m2 = (n_idx < num_tokens)[:, None]
        in_row = n_idx[:, None] * total_hidden

        if pid_h < q_heads:
            cos = tl.load(cs_ptr + n_idx[:, None] * rope_dim + h_idx[None, :], mask=m2, other=0.0)
            sin = tl.load(cs_ptr + n_idx[:, None] * rope_dim + half_dim + h_idx[None, :], mask=m2, other=0.0)
            off = pid_h * head_dim
            x1 = tl.load(qkv_ptr + in_row + off + h_idx[None, :], mask=m2, other=0.0)
            x2 = tl.load(qkv_ptr + in_row + off + half_dim + h_idx[None, :], mask=m2, other=0.0)
            x1f = x1.to(tl.float32)
            x2f = x2.to(tl.float32)
            ss = (tl.sum(x1f * x1f + x2f * x2f, axis=1) / head_dim)[:, None]
            rms = 1.0 / tl.sqrt(ss + eps)
            n1 = (x1f * rms * qw1[None, :]).to(tl.bfloat16)
            n2 = (x2f * rms * qw2[None, :]).to(tl.bfloat16)
            q_row = n_idx[:, None] * q_hidden
            tl.store(q_out_ptr + q_row + off + h_idx[None, :], n1 * cos - n2 * sin, mask=m2)
            tl.store(q_out_ptr + q_row + off + half_dim + h_idx[None, :], n2 * cos + n1 * sin, mask=m2)
        elif pid_h < q_heads + kv_heads:
            cos = tl.load(cs_ptr + n_idx[:, None] * rope_dim + h_idx[None, :], mask=m2, other=0.0)
            sin = tl.load(cs_ptr + n_idx[:, None] * rope_dim + half_dim + h_idx[None, :], mask=m2, other=0.0)
            kh = pid_h - q_heads
            in_off = q_hidden + kh * head_dim
            x1 = tl.load(qkv_ptr + in_row + in_off + h_idx[None, :], mask=m2, other=0.0)
            x2 = tl.load(qkv_ptr + in_row + in_off + half_dim + h_idx[None, :], mask=m2, other=0.0)
            x1f = x1.to(tl.float32)
            x2f = x2.to(tl.float32)
            ss = (tl.sum(x1f * x1f + x2f * x2f, axis=1) / head_dim)[:, None]
            rms = 1.0 / tl.sqrt(ss + eps)
            n1 = (x1f * rms * kw1[None, :]).to(tl.bfloat16)
            n2 = (x2f * rms * kw2[None, :]).to(tl.bfloat16)
            k_row = n_idx[:, None] * kv_hidden
            tl.store(k_out_ptr + k_row + kh * head_dim + h_idx[None, :], n1 * cos - n2 * sin, mask=m2)
            tl.store(k_out_ptr + k_row + kh * head_dim + half_dim + h_idx[None, :], n2 * cos + n1 * sin, mask=m2)
        else:
            vv = tl.load(qkv_ptr + in_row + q_hidden + kv_hidden + v_idx[None, :], mask=m2, other=0.0)
            tl.store(v_out_ptr + n_idx[:, None] * kv_hidden + v_idx[None, :], vv, mask=m2)


@triton.jit
def _decode_split_qkv_1core_rmsnorm_rope_kernel(
    qkv_ptr,
    cos_sin_ptr,
    pos_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    qw_ptr,
    kw_ptr,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    q_hidden: tl.constexpr,
    kv_hidden: tl.constexpr,
    eps,
) -> None:
    """Fast single-core M=1 BF16 split QKV + QK RMSNorm + NeoX RoPE for decode graph."""
    pos = tl.load(pos_ptr).to(tl.int64)
    d = tl.arange(0, half_dim)
    cs_base = pos * rope_dim
    cos = tl.load(cos_sin_ptr + cs_base + d)
    sin = tl.load(cos_sin_ptr + cs_base + half_dim + d)
    qw1 = tl.load(qw_ptr + d).to(tl.float32)
    qw2 = tl.load(qw_ptr + half_dim + d).to(tl.float32)
    kw1 = tl.load(kw_ptr + d).to(tl.float32)
    kw2 = tl.load(kw_ptr + half_dim + d).to(tl.float32)

    hq = tl.arange(0, q_heads)[:, None]
    x1 = tl.load(qkv_ptr + hq * head_dim + d[None, :])
    x2 = tl.load(qkv_ptr + hq * head_dim + half_dim + d[None, :])
    x1f = x1.to(tl.float32)
    x2f = x2.to(tl.float32)
    ss = (tl.sum(x1f * x1f + x2f * x2f, axis=1) / head_dim)[:, None]
    rms = 1.0 / tl.sqrt(ss + eps)
    n1 = (x1f * rms * qw1[None, :]).to(tl.bfloat16)
    n2 = (x2f * rms * qw2[None, :]).to(tl.bfloat16)
    tl.store(q_out_ptr + hq * head_dim + d[None, :], n1 * cos[None, :] - n2 * sin[None, :])
    tl.store(q_out_ptr + hq * head_dim + half_dim + d[None, :], n2 * cos[None, :] + n1 * sin[None, :])

    hk = tl.arange(0, kv_heads)[:, None]
    kx1 = tl.load(qkv_ptr + q_hidden + hk * head_dim + d[None, :])
    kx2 = tl.load(qkv_ptr + q_hidden + hk * head_dim + half_dim + d[None, :])
    kx1f = kx1.to(tl.float32)
    kx2f = kx2.to(tl.float32)
    kss = (tl.sum(kx1f * kx1f + kx2f * kx2f, axis=1) / head_dim)[:, None]
    krms = 1.0 / tl.sqrt(kss + eps)
    kn1 = (kx1f * krms * kw1[None, :]).to(tl.bfloat16)
    kn2 = (kx2f * krms * kw2[None, :]).to(tl.bfloat16)
    tl.store(k_out_ptr + hk * head_dim + d[None, :], kn1 * cos[None, :] - kn2 * sin[None, :])
    tl.store(k_out_ptr + hk * head_dim + half_dim + d[None, :], kn2 * cos[None, :] + kn1 * sin[None, :])

    vd = tl.arange(0, kv_hidden)
    tl.store(v_out_ptr + vd, tl.load(qkv_ptr + q_hidden + kv_hidden + vd))


def split_qkv_rmsnorm_rope(
    qkv: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_hidden_size: int,
    kv_hidden_size: int,
    head_dim: int,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_vectorcore = get_vectorcore_num()
    rope_dim = cos_sin_cache.shape[-1]
    batch_size = qkv.shape[0]
    total_hidden_size = q_hidden_size + kv_hidden_size * 2

    q_output = torch.empty(batch_size, q_hidden_size, device=qkv.device, dtype=qkv.dtype)
    k_output = torch.empty(batch_size, kv_hidden_size, device=qkv.device, dtype=qkv.dtype)
    v_output = torch.empty(batch_size, kv_hidden_size, device=qkv.device, dtype=qkv.dtype)

    q_head_num = q_hidden_size // head_dim
    kv_head_num = kv_hidden_size // head_dim
    is_pow2_hd = (head_dim & (head_dim - 1)) == 0
    is_pow2_qh = (q_head_num & (q_head_num - 1)) == 0
    is_pow2_kvh_count = (kv_head_num & (kv_head_num - 1)) == 0
    is_pow2_kvh = (kv_hidden_size & (kv_hidden_size - 1)) == 0

    if (
        batch_size == 1
        and positions.ndim == 1
        and positions.numel() == 1
        and qkv.dtype == torch.bfloat16
        and rope_dim == head_dim
        and is_pow2_hd
        and is_pow2_qh
        and is_pow2_kvh_count
        and is_pow2_kvh
        and q_head_num <= 16
        and cos_sin_cache.is_contiguous()
    ):
        _decode_split_qkv_1core_rmsnorm_rope_kernel[(1, 1, 1)](
            qkv.contiguous(),
            cos_sin_cache,
            positions,
            q_output,
            k_output,
            v_output,
            q_weight,
            k_weight,
            q_head_num,
            kv_head_num,
            head_dim,
            rope_dim // 2,
            rope_dim,
            q_hidden_size,
            kv_hidden_size,
            eps,
        )
        return q_output, k_output, v_output

    if (
        positions.ndim == 2
        and cos_sin_cache.shape[0] == batch_size
        and qkv.dtype == torch.bfloat16
        and rope_dim == head_dim
        and is_pow2_hd
        and is_pow2_kvh
        and q_head_num <= 16
    ):
        _prefill_split_qkv_seq_rmsnorm_rope_kernel[(num_vectorcore, 1, 1)](
            qkv.contiguous(),
            cos_sin_cache.contiguous(),
            q_output,
            k_output,
            v_output,
            q_weight,
            k_weight,
            batch_size,
            q_head_num,
            kv_head_num,
            head_dim,
            rope_dim // 2,
            rope_dim,
            total_hidden_size,
            q_hidden_size,
            kv_hidden_size,
            eps,
            32,
            num_vectorcore,
        )
        return q_output, k_output, v_output

    UB_SIZE = 87040
    factor = 5 * q_hidden_size + 3 * kv_hidden_size + rope_dim * 2 + q_head_num * rope_dim // 2
    batch_size_per_iter_per_vec = max(1, int(UB_SIZE / qkv.element_size()) // factor)
    qk_head_num_sum = q_head_num + kv_head_num
    qk_head_nums_per_iter_per_vec = batch_size_per_iter_per_vec * qk_head_num_sum
    v_batch_size_per_iter_per_vec = int(UB_SIZE / torch.bfloat16.itemsize // (kv_hidden_size + 1))

    grid = (num_vectorcore, 1, 1)
    _split_qkv_rmsnorm_rope_kernel[grid](
        qkv,
        q_output,
        k_output,
        v_output,
        q_weight,
        k_weight,
        batch_size,
        q_hidden_size,
        kv_hidden_size,
        total_hidden_size,
        eps,
        head_dim,
        rope_dim,
        rope_dim // 2,
        num_vectorcore,
        batch_size_per_iter_per_vec,
        qk_head_nums_per_iter_per_vec,
        q_head_num,
        kv_head_num,
        qk_head_num_sum,
        v_batch_size_per_iter_per_vec,
        positions,
        cos_sin_cache,
    )
    return q_output, k_output, v_output


@triton.jit
def _prefill_split_qkv_seq_rmsnorm_rope_cache_kernel(
    qkv_ptr,
    cs_ptr,
    slot_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    qw_ptr,
    kw_ptr,
    num_tokens,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    total_hidden: tl.constexpr,
    q_hidden: tl.constexpr,
    kv_hidden: tl.constexpr,
    eps: tl.constexpr,
    block_n: tl.constexpr,
    num_vc: tl.constexpr,
) -> None:
    """Persistent head-sharded split+RMSNorm+RoPE fused with contiguous-page KV cache write."""
    pid = tl.program_id(0)
    num_tiles_n = tl.cdiv(num_tokens, block_n)
    tasks_per_tile: tl.constexpr = q_heads + kv_heads + 1
    total_tasks = num_tiles_n * tasks_per_tile
    h_idx = tl.arange(0, half_dim)
    v_idx = tl.arange(0, kv_hidden)
    qw1 = tl.load(qw_ptr + h_idx).to(tl.float32)
    qw2 = tl.load(qw_ptr + half_dim + h_idx).to(tl.float32)
    kw1 = tl.load(kw_ptr + h_idx).to(tl.float32)
    kw2 = tl.load(kw_ptr + half_dim + h_idx).to(tl.float32)

    for task_id in tl.range(pid, total_tasks, num_vc):
        pid_h = task_id % tasks_per_tile
        pid_n = task_id // tasks_per_tile
        t_start = pid_n * block_n
        n_idx = t_start + tl.arange(0, block_n)
        m2 = (n_idx < num_tokens)[:, None]
        in_row = n_idx[:, None] * total_hidden

        if pid_h < q_heads:
            cos = tl.load(cs_ptr + n_idx[:, None] * rope_dim + h_idx[None, :], mask=m2, other=0.0)
            sin = tl.load(cs_ptr + n_idx[:, None] * rope_dim + half_dim + h_idx[None, :], mask=m2, other=0.0)
            off = pid_h * head_dim
            x1 = tl.load(qkv_ptr + in_row + off + h_idx[None, :], mask=m2, other=0.0)
            x2 = tl.load(qkv_ptr + in_row + off + half_dim + h_idx[None, :], mask=m2, other=0.0)
            x1f = x1.to(tl.float32)
            x2f = x2.to(tl.float32)
            ss = (tl.sum(x1f * x1f + x2f * x2f, axis=1) / head_dim)[:, None]
            rms = 1.0 / tl.sqrt(ss + eps)
            n1 = (x1f * rms * qw1[None, :]).to(tl.bfloat16)
            n2 = (x2f * rms * qw2[None, :]).to(tl.bfloat16)
            q_row = n_idx[:, None] * q_hidden
            tl.store(q_out_ptr + q_row + off + h_idx[None, :], n1 * cos - n2 * sin, mask=m2)
            tl.store(q_out_ptr + q_row + off + half_dim + h_idx[None, :], n2 * cos + n1 * sin, mask=m2)
        elif pid_h < q_heads + kv_heads:
            cos = tl.load(cs_ptr + n_idx[:, None] * rope_dim + h_idx[None, :], mask=m2, other=0.0)
            sin = tl.load(cs_ptr + n_idx[:, None] * rope_dim + half_dim + h_idx[None, :], mask=m2, other=0.0)
            s0 = tl.load(slot_ptr + t_start).to(tl.int64)
            kh = pid_h - q_heads
            in_off = q_hidden + kh * head_dim
            x1 = tl.load(qkv_ptr + in_row + in_off + h_idx[None, :], mask=m2, other=0.0)
            x2 = tl.load(qkv_ptr + in_row + in_off + half_dim + h_idx[None, :], mask=m2, other=0.0)
            x1f = x1.to(tl.float32)
            x2f = x2.to(tl.float32)
            ss = (tl.sum(x1f * x1f + x2f * x2f, axis=1) / head_dim)[:, None]
            rms = 1.0 / tl.sqrt(ss + eps)
            n1 = (x1f * rms * kw1[None, :]).to(tl.bfloat16)
            n2 = (x2f * rms * kw2[None, :]).to(tl.bfloat16)
            o1 = n1 * cos - n2 * sin
            o2 = n2 * cos + n1 * sin
            k_row = n_idx[:, None] * kv_hidden
            tl.store(k_out_ptr + k_row + kh * head_dim + h_idx[None, :], o1, mask=m2)
            tl.store(k_out_ptr + k_row + kh * head_dim + half_dim + h_idx[None, :], o2, mask=m2)
            if s0 >= 0:
                c_row = (s0 + tl.arange(0, block_n))[:, None] * kv_hidden + kh * head_dim
                tl.store(k_cache_ptr + c_row + h_idx[None, :], o1, mask=m2)
                tl.store(k_cache_ptr + c_row + half_dim + h_idx[None, :], o2, mask=m2)
        else:
            s0 = tl.load(slot_ptr + t_start).to(tl.int64)
            vv = tl.load(qkv_ptr + in_row + q_hidden + kv_hidden + v_idx[None, :], mask=m2, other=0.0)
            tl.store(v_out_ptr + n_idx[:, None] * kv_hidden + v_idx[None, :], vv, mask=m2)
            if s0 >= 0:
                c_row = (s0 + tl.arange(0, block_n))[:, None] * kv_hidden
                tl.store(v_cache_ptr + c_row + v_idx[None, :], vv, mask=m2)


@triton.jit
def _decode_split_qkv_1core_rmsnorm_rope_cache_kernel(
    qkv_ptr,
    cos_sin_ptr,
    pos_ptr,
    slot_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    qw_ptr,
    kw_ptr,
    q_heads: tl.constexpr,
    kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    half_dim: tl.constexpr,
    rope_dim: tl.constexpr,
    q_hidden: tl.constexpr,
    kv_hidden: tl.constexpr,
    eps,
) -> None:
    """Single-core M=1 BF16 split QKV + QK RMSNorm + RoPE fused with paged KV cache write."""
    pos = tl.load(pos_ptr).to(tl.int64)
    slot = tl.load(slot_ptr).to(tl.int64)
    d = tl.arange(0, half_dim)
    cs_base = pos * rope_dim
    cos = tl.load(cos_sin_ptr + cs_base + d)
    sin = tl.load(cos_sin_ptr + cs_base + half_dim + d)
    qw1 = tl.load(qw_ptr + d).to(tl.float32)
    qw2 = tl.load(qw_ptr + half_dim + d).to(tl.float32)
    kw1 = tl.load(kw_ptr + d).to(tl.float32)
    kw2 = tl.load(kw_ptr + half_dim + d).to(tl.float32)

    hq = tl.arange(0, q_heads)[:, None]
    x1 = tl.load(qkv_ptr + hq * head_dim + d[None, :])
    x2 = tl.load(qkv_ptr + hq * head_dim + half_dim + d[None, :])
    x1f = x1.to(tl.float32)
    x2f = x2.to(tl.float32)
    ss = (tl.sum(x1f * x1f + x2f * x2f, axis=1) / head_dim)[:, None]
    rms = 1.0 / tl.sqrt(ss + eps)
    n1 = (x1f * rms * qw1[None, :]).to(tl.bfloat16)
    n2 = (x2f * rms * qw2[None, :]).to(tl.bfloat16)
    tl.store(q_out_ptr + hq * head_dim + d[None, :], n1 * cos[None, :] - n2 * sin[None, :])
    tl.store(q_out_ptr + hq * head_dim + half_dim + d[None, :], n2 * cos[None, :] + n1 * sin[None, :])

    hk = tl.arange(0, kv_heads)[:, None]
    kx1 = tl.load(qkv_ptr + q_hidden + hk * head_dim + d[None, :])
    kx2 = tl.load(qkv_ptr + q_hidden + hk * head_dim + half_dim + d[None, :])
    kx1f = kx1.to(tl.float32)
    kx2f = kx2.to(tl.float32)
    kss = (tl.sum(kx1f * kx1f + kx2f * kx2f, axis=1) / head_dim)[:, None]
    krms = 1.0 / tl.sqrt(kss + eps)
    kn1 = (kx1f * krms * kw1[None, :]).to(tl.bfloat16)
    kn2 = (kx2f * krms * kw2[None, :]).to(tl.bfloat16)
    ko1 = kn1 * cos[None, :] - kn2 * sin[None, :]
    ko2 = kn2 * cos[None, :] + kn1 * sin[None, :]
    tl.store(k_out_ptr + hk * head_dim + d[None, :], ko1)
    tl.store(k_out_ptr + hk * head_dim + half_dim + d[None, :], ko2)

    vd = tl.arange(0, kv_hidden)
    vv = tl.load(qkv_ptr + q_hidden + kv_hidden + vd)
    tl.store(v_out_ptr + vd, vv)

    if slot >= 0:
        c_base = slot * kv_hidden
        tl.store(k_cache_ptr + c_base + hk * head_dim + d[None, :], ko1)
        tl.store(k_cache_ptr + c_base + hk * head_dim + half_dim + d[None, :], ko2)
        tl.store(v_cache_ptr + c_base + vd, vv)


def split_qkv_rmsnorm_rope_with_cache(
    qkv: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    q_hidden_size: int,
    kv_hidden_size: int,
    head_dim: int,
    eps: float,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run fused split_qkv + RMSNorm + RoPE + paged KV cache write when preconditions hold."""
    if (
        qkv.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or v_cache.dtype != torch.bfloat16
        or k_cache.ndim != 4
        or v_cache.ndim != 4
        or not k_cache.is_contiguous()
        or not v_cache.is_contiguous()
        or not slot_mapping.is_contiguous()
        or slot_mapping.device != qkv.device
        or slot_mapping.dtype not in (torch.int32, torch.int64)
    ):
        return None
    rope_dim = cos_sin_cache.shape[-1]
    batch_size = qkv.shape[0]
    q_head_num = q_hidden_size // head_dim
    kv_head_num = kv_hidden_size // head_dim
    if (
        rope_dim != head_dim
        or k_cache.shape[2] != kv_head_num
        or k_cache.shape[3] != head_dim
        or v_cache.shape[2] != kv_head_num
        or v_cache.shape[3] != head_dim
        or (head_dim & (head_dim - 1)) != 0
        or (kv_hidden_size & (kv_hidden_size - 1)) != 0
        or q_head_num > 16
    ):
        return None

    if (
        batch_size == 1
        and positions.ndim == 1
        and positions.numel() == 1
        and slot_mapping.numel() == 1
        and (q_head_num & (q_head_num - 1)) == 0
        and (kv_head_num & (kv_head_num - 1)) == 0
        and cos_sin_cache.is_contiguous()
    ):
        q_output = torch.empty(1, q_hidden_size, device=qkv.device, dtype=qkv.dtype)
        k_output = torch.empty(1, kv_hidden_size, device=qkv.device, dtype=qkv.dtype)
        v_output = torch.empty(1, kv_hidden_size, device=qkv.device, dtype=qkv.dtype)
        _decode_split_qkv_1core_rmsnorm_rope_cache_kernel[(1, 1, 1)](
            qkv.contiguous(),
            cos_sin_cache,
            positions,
            slot_mapping,
            q_output,
            k_output,
            v_output,
            k_cache,
            v_cache,
            q_weight,
            k_weight,
            q_head_num,
            kv_head_num,
            head_dim,
            rope_dim // 2,
            rope_dim,
            q_hidden_size,
            kv_hidden_size,
            eps,
        )
        return q_output, k_output, v_output

    if (
        positions.ndim == 2
        and cos_sin_cache.shape[0] == batch_size
        and slot_mapping.numel() == batch_size
        and (k_cache.shape[1] % 32) == 0
    ):
        num_vectorcore = get_vectorcore_num()
        total_hidden_size = q_hidden_size + kv_hidden_size * 2
        q_output = torch.empty(batch_size, q_hidden_size, device=qkv.device, dtype=qkv.dtype)
        k_output = torch.empty(batch_size, kv_hidden_size, device=qkv.device, dtype=qkv.dtype)
        v_output = torch.empty(batch_size, kv_hidden_size, device=qkv.device, dtype=qkv.dtype)
        _prefill_split_qkv_seq_rmsnorm_rope_cache_kernel[(num_vectorcore, 1, 1)](
            qkv.contiguous(),
            cos_sin_cache.contiguous(),
            slot_mapping,
            q_output,
            k_output,
            v_output,
            k_cache,
            v_cache,
            q_weight,
            k_weight,
            batch_size,
            q_head_num,
            kv_head_num,
            head_dim,
            rope_dim // 2,
            rope_dim,
            total_hidden_size,
            q_hidden_size,
            kv_hidden_size,
            eps,
            32,
            num_vectorcore,
        )
        return q_output, k_output, v_output

    return None
