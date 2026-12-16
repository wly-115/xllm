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
"""Base StageWalk abstraction, registry, and shared walk-level helpers."""

from __future__ import annotations

import asyncio
import base64
import io
from abc import ABC, abstractmethod
from typing import Any, Callable, Mapping, TypeVar

from PIL import Image

from xllm.python.omni.backends.base import StageRequest, StageResponse
from xllm.python.omni.config import PoolConfig, RouteConfig
from xllm.python.omni.runtime.conductor import (
    RequestValidationError,
    StageReservationPlan,
    WalkContext,
)
from xllm.python.omni.tensor_handle import TensorHandle
from xllm.python.omni.transport.base import MediaAttachment, VLMEmbeddingResult

T = TypeVar("T")
WalkCls = TypeVar("WalkCls", bound=type["StageWalk"])
_WALK_REGISTRY: dict[str, StageWalk] = {}


def register_walk(name: str) -> Callable[[WalkCls], WalkCls]:
    """Register a StageWalk implementation by logical walk name."""

    def _decorator(cls: WalkCls) -> WalkCls:
        _WALK_REGISTRY[name] = cls()
        return cls

    return _decorator


def get_walk(name: str) -> StageWalk:
    if name not in _WALK_REGISTRY:
        raise KeyError(
            f"Unknown omni walk {name!r}; registered: {sorted(_WALK_REGISTRY.keys())}"
        )
    return _WALK_REGISTRY[name]


def parse_size_str(size_str: str | None, default: tuple[int, int]) -> tuple[int, int]:
    """Parse 'W*H' or 'WxH' size strings used by xLLM DiT APIs."""
    if not size_str:
        return default
    parts = size_str.lower().replace("x", "*").split("*")
    if len(parts) != 2:
        raise RequestValidationError(f"Invalid size format {size_str!r}; expected 'W*H'")
    try:
        width = int(parts[0].strip())
        height = int(parts[1].strip())
    except ValueError as exc:
        raise RequestValidationError(
            f"Invalid integer dimensions in size={size_str!r}"
        ) from exc
    if width <= 0 or height <= 0:
        raise RequestValidationError(f"Size dimensions must be positive: {size_str!r}")
    return width, height


def decode_base64_image(raw_str: str) -> bytes:
    """Decode raw base64 or data:image/...;base64,... string into image bytes."""
    payload = raw_str.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]
    try:
        return base64.b64decode(payload)
    except Exception as exc:
        raise RequestValidationError("Failed to decode base64 image input") from exc


def encode_pil_to_bmp_bytes(image: Image.Image) -> bytes:
    """Encode a PIL RGB image to lossless uncompressed BMP bytes for fast VLM transfer."""
    buf = io.BytesIO()
    image.save(buf, format="BMP")
    return buf.getvalue()


async def transform_images_parallel(
    raw_images: list[bytes],
    transform_fn: Callable[[bytes], T],
) -> list[T]:
    """Run CPU-bound image decode/resize/encode off the event loop in parallel."""
    if not raw_images:
        return []
    if len(raw_images) == 1:
        return [await asyncio.to_thread(transform_fn, raw_images[0])]
    return list(
        await asyncio.gather(*(asyncio.to_thread(transform_fn, b) for b in raw_images))
    )


def build_binary_image_content(
    images_bmp: list[bytes],
    *,
    picture_prefix_fmt: str,
    prompt: str,
) -> tuple[list[dict[str, Any]], list[bytes]]:
    """Build MMContent items referencing binary BMP attachments (zero Base64)."""
    content: list[dict[str, Any]] = []
    attachments: list[bytes] = []
    offset = 0
    for idx, bmp_bytes in enumerate(images_bmp, start=1):
        length = len(bmp_bytes)
        content.append({"type": "text", "text": picture_prefix_fmt.format(idx=idx)})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/bmp;binary,{offset},{length}"},
            }
        )
        attachments.append(bmp_bytes)
        offset += length
    content.append({"type": "text", "text": prompt})
    return content, attachments


def extract_request_images(
    req_json: dict[str, Any],
    req_binary: memoryview,
) -> list[bytes]:
    """Extract ordered raw image bytes from input.images and input.media_sources."""
    inp = req_json.get("input") or {}
    images: list[bytes] = []
    for item in inp.get("images") or []:
        if isinstance(item, str) and item.strip():
            images.append(decode_base64_image(item))

    for media in inp.get("media_sources") or []:
        if not isinstance(media, dict):
            continue
        modality = str(media.get("modality", "image") or "image").lower()
        if modality != "image":
            continue
        media_type = str(media.get("type", "")).lower()
        if media_type == "binary" and isinstance(media.get("binary"), dict):
            bin_ref = media["binary"]
            offset = int(bin_ref["offset"])
            length = int(bin_ref["length"])
            if offset < 0 or offset + length > len(req_binary):
                raise RequestValidationError(
                    f"Binary media_source slice [{offset}:{offset + length}] out of bounds"
                )
            images.append(bytes(req_binary[offset : offset + length]))
            continue
        b64_val = media.get("base64") or media.get("data")
        if b64_val:
            images.append(decode_base64_image(str(b64_val)))
    return images


def count_media_modalities(req_json: dict[str, Any]) -> dict[str, int]:
    """Count image/video/audio media inputs across input.images and input.media_sources."""
    inp = req_json.get("input") or {}
    counts: dict[str, int] = {"image": 0, "video": 0, "audio": 0}
    for item in inp.get("images") or []:
        if isinstance(item, str) and item.strip():
            counts["image"] += 1
    for media in inp.get("media_sources") or []:
        if not isinstance(media, dict):
            continue
        modality = str(media.get("modality", "image") or "image").lower()
        counts[modality] = counts.get(modality, 0) + 1
    return counts


def extract_passthrough_media_attachments(
    req_json: dict[str, Any],
    req_binary: memoryview,
) -> tuple[dict[str, Any], list[MediaAttachment]]:
    """Detach binary media_sources from request JSON so they can be repacked cleanly."""
    clean_json = dict(req_json)
    inp = dict(clean_json.get("input") or {})
    raw_media = inp.get("media_sources")
    if not raw_media:
        return clean_json, []

    kept_media: list[dict[str, Any]] = []
    attachments: list[MediaAttachment] = []
    for media in raw_media:
        if not isinstance(media, dict):
            continue
        media_type = str(media.get("type", "")).lower()
        bin_ref = media.get("binary")
        if media_type == "binary" and isinstance(bin_ref, dict):
            offset = int(bin_ref["offset"])
            length = int(bin_ref["length"])
            if offset < 0 or offset + length > len(req_binary):
                raise RequestValidationError(
                    f"Binary media_source slice [{offset}:{offset + length}] out of bounds"
                )
            attachments.append(
                MediaAttachment(
                    name=str(media.get("name", "")),
                    modality=str(media.get("modality", "image") or "image"),
                    data=req_binary[offset : offset + length],
                )
            )
        else:
            kept_media.append(media)

    if kept_media:
        inp["media_sources"] = kept_media
    else:
        inp.pop("media_sources", None)
    clean_json["input"] = inp
    return clean_json, attachments


def plan_stage_reservation(
    stage_role: str,
    route: RouteConfig,
    pool_configs: Mapping[str, PoolConfig],
    *,
    estimated_exec_ms: float | None = None,
    hold_slot_on_cancel: bool = True,
) -> list[StageReservationPlan]:
    """Build a single-stage reservation plan for a walk's bottleneck stage."""
    pool_name = route.stages.get(stage_role)
    if not pool_name or pool_name not in pool_configs:
        raise RequestValidationError(
            f"Route {route.model_id!r} missing required {stage_role!r} stage binding"
        )
    est = (
        estimated_exec_ms
        if estimated_exec_ms is not None
        else pool_configs[pool_name].estimated_base_ms
    )
    return [
        StageReservationPlan(
            stage_role=stage_role,
            estimated_exec_ms=est,
            hold_slot_on_cancel=hold_slot_on_cancel,
        )
    ]


async def call_vlm_embed_stage(
    ctx: WalkContext,
    stage_role: str,
    messages: list[dict[str, Any]],
    *,
    binary_attachments: list[bytes | memoryview] | None = None,
    use_prompt_as_is: bool = False,
    expected_hidden_dim: int | None = None,
    trim_prefix_rows: int = 0,
) -> VLMEmbeddingResult:
    """Walk-level helper invoking an xllm_vlm_embed stage via generic call_stage."""
    meta: dict[str, Any] = {
        "model": ctx.resolve_pool(stage_role).config.model_name or ctx.route.model_id,
        "messages": messages,
        "use_prompt_as_is": use_prompt_as_is,
        "trim_prefix_rows": trim_prefix_rows,
    }
    if binary_attachments is not None:
        meta["binary_attachments"] = binary_attachments
    if expected_hidden_dim is not None:
        meta["expected_hidden_dim"] = expected_hidden_dim
    resp = await ctx.call_stage(stage_role, StageRequest(meta=meta))
    return VLMEmbeddingResult(
        embedding=resp.tensors["embedding"],
        token_tags=resp.meta.get("token_tags"),
        token_ids=resp.meta.get("token_ids"),
    )


async def call_dit_stage(
    ctx: WalkContext,
    stage_role: str,
    request_json: dict[str, Any],
    request_binary: memoryview,
    tensors: dict[str, TensorHandle],
    *,
    default_params: dict[str, Any] | None = None,
) -> StageResponse:
    """Walk-level helper invoking an xllm_dit_image/video stage via generic call_stage."""
    dit_json, media_attachments = extract_passthrough_media_attachments(
        request_json, request_binary
    )
    if default_params:
        dit_params = dict(dit_json.get("parameters") or {})
        for key, val in default_params.items():
            dit_params.setdefault(key, val)
        dit_json["parameters"] = dit_params
    return await ctx.call_stage(
        stage_role,
        StageRequest(
            meta={"payload_json": dit_json},
            tensors=tensors,
            media=media_attachments,
        ),
        hold_slot_on_cancel=True,
    )


class StageWalk(ABC):
    """Logical execution path for a multi-stage generation model."""

    modality: str = "image"  # "image" | "video"

    def plan_reservations(
        self,
        request_json: dict[str, Any],
        route: RouteConfig,
        pool_configs: Mapping[str, PoolConfig],
    ) -> list[StageReservationPlan]:
        """Declare bottleneck stages that Conductor should pre-reserve upfront."""
        del request_json, route, pool_configs
        return []

    @abstractmethod
    def validate_request(self, request_json: dict[str, Any], route: RouteConfig) -> None:
        """Fail fast on model-specific constraints before spending stage compute."""

    @abstractmethod
    async def run(
        self,
        request_json: dict[str, Any],
        request_binary: memoryview,
        ctx: WalkContext,
    ) -> StageResponse:
        """Execute the logical walk across bound stage pools."""
