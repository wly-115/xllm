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
"""Abstract transport interface for VLM -> DiT stage communication."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from xllm.python.omni.tensor_handle import TensorHandle


@dataclass(frozen=True)
class MediaAttachment:
    """Raw binary media entry forwarded to a DiT stage via media_sources."""

    name: str
    modality: str  # "image" | "video" | "audio"
    data: bytes | memoryview


@dataclass(frozen=True)
class VLMEmbeddingResult:
    """Result returned by a VLM embedding stage call."""

    embedding: TensorHandle
    token_tags: list[int] | None = None
    token_ids: list[int] | None = None


@dataclass(frozen=True)
class RawHttpResponse:
    """Raw HTTP response returned by a terminal DiT stage."""

    status: int
    content_type: str
    headers: dict[str, str]
    body: bytes


class StageTransport(ABC):
    """Transport abstraction decoupled from Walk business logic."""

    @abstractmethod
    async def encode_vlm(
        self,
        endpoint: str,
        model: str,
        messages: list[dict[str, Any]],
        *,
        timeout_s: float,
        request_id: str,
        binary_attachments: list[bytes | memoryview] | None = None,
        use_prompt_as_is: bool = False,
        expected_hidden_dim: int | None = None,
        trim_prefix_rows: int = 0,
    ) -> VLMEmbeddingResult:
        """Invoke POST /v1/embeddings on a VLM stage endpoint."""

    @abstractmethod
    async def generate_dit(
        self,
        endpoint: str,
        route_path: str,
        payload_json: dict[str, Any],
        tensors: dict[str, TensorHandle],
        *,
        timeout_s: float,
        request_id: str,
        media_attachments: list[MediaAttachment] | None = None,
    ) -> RawHttpResponse:
        """Invoke POST /v1/image/generation or /v1/video/generation on a DiT endpoint."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying network/transport resources."""
