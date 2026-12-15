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

"""Single-core NPU Triton SwiGLU kernel for M=1 decode."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _decode_swiglu_1core_kernel(
    x_ptr,
    y_ptr,
    inter_dim: tl.constexpr,
    block_d: tl.constexpr,
) -> None:
    """Apply SiLU(gate) * up on a single BF16 row using 1 vector core."""
    for off in tl.static_range(0, inter_dim, block_d):
        d = off + tl.arange(0, block_d)
        gate = tl.load(x_ptr + d).to(tl.float32)
        up = tl.load(x_ptr + inter_dim + d).to(tl.float32)
        act = gate / (1.0 + tl.exp(-gate)) * up
        tl.store(y_ptr + d, act.to(tl.bfloat16))


def decode_swiglu_1core(value: torch.Tensor) -> torch.Tensor:
    """Run single-core SwiGLU on a contiguous ``[1, 2 * inter_dim]`` BF16 NPU tensor."""
    inter_dim = value.shape[1] // 2
    out = torch.empty((1, inter_dim), dtype=value.dtype, device=value.device)
    _decode_swiglu_1core_kernel[(1, 1, 1)](value, out, inter_dim, 1024)
    return out
