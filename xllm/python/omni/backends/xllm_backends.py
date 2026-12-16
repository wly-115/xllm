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
"""Built-in xLLM StageBackend plugins for VLM embeddings and DiT generation."""

from __future__ import annotations

from typing import Any

from xllm.python.omni.config import PoolConfig
from xllm.python.omni.transport.base import StageTransport

from .base import StageBackend, StageRequest, StageResponse, register_backend


@register_backend("xllm_vlm_embed")
class XllmVlmEmbedBackend(StageBackend):
    """Backend invoking xLLM /v1/embeddings (Phase-1 Binary HTTP / Phase-2 RDMA)."""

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
        model = str(request.meta.get("model") or pool_config.model_name or "")
        messages: list[dict[str, Any]] = request.meta["messages"]
        result = await transport.encode_vlm(
            endpoint=endpoint,
            model=model,
            messages=messages,
            timeout_s=timeout_s,
            request_id=request_id,
            binary_attachments=request.meta.get("binary_attachments"),
            use_prompt_as_is=bool(request.meta.get("use_prompt_as_is", False)),
            expected_hidden_dim=request.meta.get("expected_hidden_dim"),
            trim_prefix_rows=int(request.meta.get("trim_prefix_rows", 0)),
        )
        return StageResponse(
            status=200,
            tensors={"embedding": result.embedding},
            meta={
                "token_tags": result.token_tags,
                "token_ids": result.token_ids,
            },
        )


class _XllmDitBackend(StageBackend):
    """Shared base for xLLM DiT image/video generation endpoints."""

    route_path: str = ""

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
        payload_json = dict(request.meta.get("payload_json") or {})
        if pool_config.model_name:
            payload_json["model"] = pool_config.model_name
        route_path = str(request.meta.get("route_path") or self.route_path)
        raw_resp = await transport.generate_dit(
            endpoint=endpoint,
            route_path=route_path,
            payload_json=payload_json,
            tensors=request.tensors,
            timeout_s=timeout_s,
            request_id=request_id,
            media_attachments=request.media or None,
        )
        return StageResponse(
            status=raw_resp.status,
            content_type=raw_resp.content_type,
            headers=raw_resp.headers,
            raw_body=raw_resp.body,
        )


@register_backend("xllm_dit_image")
class XllmDitImageBackend(_XllmDitBackend):
    """Backend invoking xLLM /v1/image/generation."""

    route_path = "/v1/image/generation"


@register_backend("xllm_dit_video")
class XllmDitVideoBackend(_XllmDitBackend):
    """Backend invoking xLLM /v1/video/generation."""

    route_path = "/v1/video/generation"
