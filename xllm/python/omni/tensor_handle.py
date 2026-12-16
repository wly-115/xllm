# Copyright 2026 The xLLM Authors. All Rights Reserved.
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
# ==============================================================================
"""Transport-agnostic tensor handle contract for multi-stage orchestration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

DTYPE_ITEMSIZE: dict[str, int] = {
    "UINT8": 1,
    "FP16": 2,
    "BF16": 2,
    "INT32": 4,
    "FP32": 4,
    "INT64": 8,
}


def dtype_itemsize(datatype: str) -> int:
    if datatype not in DTYPE_ITEMSIZE:
        raise ValueError(f"Unsupported tensor datatype: {datatype}")
    return DTYPE_ITEMSIZE[datatype]


@dataclass(frozen=True)
class TensorSpec:
    name: str
    datatype: str
    wire_ndim: int = 2
    hidden_dim: int | None = None


@dataclass(frozen=True)
class RemoteTensorRef:
    opaque_handle: str
    producer_instance_id: str
    producer_epoch: int
    control_endpoint: str
    request_uid: str
    attempt_id: str
    tensor_key: str
    byte_length: int
    lease_ttl_ms: int
    data_endpoint: str = ""


@dataclass(frozen=True)
class TensorHandle:
    """2D [T, D] conditioning tensor supporting inline binary or RDMA refs."""

    spec: TensorSpec
    shape: tuple[int, ...]
    parameters: dict[str, Any] = field(default_factory=dict)
    inline_bytes: memoryview | None = None
    remote_ref: RemoteTensorRef | None = None

    def __post_init__(self) -> None:
        if len(self.shape) != self.spec.wire_ndim or any(d <= 0 for d in self.shape):
            raise ValueError(
                f"{self.spec.name} requires positive {self.spec.wire_ndim}D shape, got {self.shape}"
            )
        if self.spec.hidden_dim is not None and self.shape[-1] != self.spec.hidden_dim:
            raise ValueError(
                f"{self.spec.name} hidden_dim mismatch: expected {self.spec.hidden_dim}, got {self.shape[-1]}"
            )
        if (self.inline_bytes is None) == (self.remote_ref is None):
            raise ValueError(f"{self.spec.name} must set exactly one of inline_bytes or remote_ref")
        actual = len(self.inline_bytes) if self.inline_bytes is not None else self.remote_ref.byte_length
        if actual != self.byte_length:
            raise ValueError(f"{self.spec.name} byte_length ({actual}) != expected ({self.byte_length})")

    @property
    def is_inline(self) -> bool:
        return self.inline_bytes is not None

    @property
    def is_remote(self) -> bool:
        return self.remote_ref is not None

    @property
    def byte_length(self) -> int:
        return math.prod(self.shape) * dtype_itemsize(self.spec.datatype)

    @property
    def seq_len(self) -> int:
        return self.shape[0]

    def slice_rows_inline(self, start: int, end: int | None = None) -> TensorHandle:
        """Zero-copy row slice along dim 0 for Phase-1 inline binary handles."""
        if self.inline_bytes is None:
            raise RuntimeError("slice_rows_inline requires inline_bytes")
        total_rows = self.shape[0]
        stop = total_rows if end is None else end
        row_stride = self.byte_length // total_rows
        return TensorHandle(
            spec=self.spec,
            shape=(stop - start, *self.shape[1:]),
            parameters=dict(self.parameters),
            inline_bytes=self.inline_bytes[start * row_stride : stop * row_stride],
        )

    def with_params(self, updates: dict[str, Any]) -> TensorHandle:
        return TensorHandle(
            spec=self.spec,
            shape=self.shape,
            parameters={**self.parameters, **updates},
            inline_bytes=self.inline_bytes,
            remote_ref=self.remote_ref,
        )
