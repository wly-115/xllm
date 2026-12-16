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
"""Stage-agnostic request/response envelopes and StageBackend registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

from xllm.python.omni.config import PoolConfig
from xllm.python.omni.tensor_handle import TensorHandle
from xllm.python.omni.transport.base import MediaAttachment, StageTransport


@dataclass(frozen=True)
class StageRequest:
    """Generic stage invocation envelope decoupled from concrete protocols."""

    meta: dict[str, Any] = field(default_factory=dict)
    tensors: dict[str, TensorHandle] = field(default_factory=dict)
    media: list[MediaAttachment] = field(default_factory=list)
    raw_body: bytes | memoryview | None = None


@dataclass(frozen=True)
class StageResponse:
    """Generic stage response envelope carrying tensors, metadata, or raw body."""

    status: int = 200
    content_type: str = "application/json; charset=utf-8"
    headers: dict[str, str] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    tensors: dict[str, TensorHandle] = field(default_factory=dict)
    raw_body: bytes = b""


class StageBackend(ABC):
    """Protocol plugin encapsulating wire details for a physical stage pool."""

    @abstractmethod
    async def invoke(
        self,
        *,
        endpoint: str,
        pool_config: PoolConfig,
        request: StageRequest,
        transport: StageTransport,
        timeout_s: float,
        request_id: str,
    ) -> StageResponse:
        """Execute a stage request against the given physical pool endpoint."""


BackendCls = TypeVar("BackendCls", bound=type[StageBackend])
_BACKEND_REGISTRY: dict[str, StageBackend] = {}


def register_backend(protocol: str) -> Callable[[BackendCls], BackendCls]:
    """Register a StageBackend implementation by pool protocol name."""

    def _decorator(cls: BackendCls) -> BackendCls:
        _BACKEND_REGISTRY[protocol] = cls()
        return cls

    return _decorator


def get_backend(protocol: str) -> StageBackend:
    if protocol not in _BACKEND_REGISTRY:
        raise KeyError(
            f"Unknown stage backend protocol {protocol!r}; "
            f"registered: {sorted(_BACKEND_REGISTRY.keys())}"
        )
    return _BACKEND_REGISTRY[protocol]
