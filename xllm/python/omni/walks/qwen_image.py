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
"""Qwen-Image-Edit-Plus and Qwen-Image-2.1 walks with concurrent CFG encoding."""

from __future__ import annotations

import asyncio
import io
import math
from typing import Any, Mapping

from PIL import Image

from xllm.python.omni.backends.base import StageResponse
from xllm.python.omni.config import PoolConfig, RouteConfig
from xllm.python.omni.runtime.conductor import (
    RequestValidationError,
    StageReservationPlan,
    WalkContext,
)
from xllm.python.omni.tensor_handle import TensorHandle
from xllm.python.omni.transport.base import VLMEmbeddingResult

from .base import (
    StageWalk,
    build_binary_image_content,
    call_dit_stage,
    call_vlm_embed_stage,
    encode_pil_to_bmp_bytes,
    extract_request_images,
    parse_size_str,
    plan_stage_reservation,
    register_walk,
    transform_images_parallel,
)

QWEN_EDIT_VLM_TARGET_AREA = 147456  # 384 * 384
QWEN_EDIT_DROP_IDX = 64
QWEN_EDIT_SYSTEM_PROMPT = (
    "Describe the key features of the input image (color, shape, size, texture, "
    "objects, background), then explain how the user's text instruction should "
    "alter or modify the image. Generate a new image that meets the user's "
    "requirements while maintaining consistency with the original input where "
    "appropriate."
)

QWEN21_HIDDEN_DIM = 4096
QWEN21_SIZE_ALIGN = 32
QWEN21_MAX_IMAGES = 4
QWEN21_DEFAULT_IMAGE_PAD_TOKEN_ID = 151655
QWEN21_SYSTEM_PROMPT = (
    "Comprehend and analyze the provided prompt. If input images are given, "
    "carefully examine their visual details and follow the editing or "
    "generation instructions faithfully."
)


def _compute_area_aligned_size(
    w: int, h: int, target_area: int, align: int
) -> tuple[int, int]:
    ratio = w / float(h)
    new_w = max(align, int(round(math.sqrt(target_area * ratio) / align)) * align)
    new_h = max(align, int(round((new_w / ratio) / align)) * align)
    return new_w, new_h


def _resize_to_target_area_bmp(
    raw_bytes: bytes, target_area: int, align: int = 32
) -> bytes:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    new_w, new_h = _compute_area_aligned_size(*img.size, target_area, align)
    if (new_w, new_h) != img.size:
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return encode_pil_to_bmp_bytes(img)


def _resize_qwen21_rgba_and_white_bg_bmp(
    raw_bytes: bytes,
    target_area: int = 1048576,
) -> tuple[bytes, int, int]:
    """Lanczos RGBA resize aligned to 32 + white-background RGB composite for VLM."""
    rgba = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
    new_w, new_h = _compute_area_aligned_size(*rgba.size, target_area, QWEN21_SIZE_ALIGN)
    if (new_w, new_h) != rgba.size:
        rgba = rgba.resize((new_w, new_h), Image.Resampling.LANCZOS)
    bg = Image.new("RGBA", (new_w, new_h), (255, 255, 255, 255))
    rgb = Image.alpha_composite(bg, rgba).convert("RGB")
    return encode_pil_to_bmp_bytes(rgb), new_w, new_h


def _build_qwen_messages(
    system_prompt: str,
    user_prompt: str,
    vlm_images_bmp: list[bytes],
    *,
    picture_prefix_fmt: str,
) -> tuple[list[dict[str, Any]], list[bytes]]:
    content, attachments = build_binary_image_content(
        vlm_images_bmp, picture_prefix_fmt=picture_prefix_fmt, prompt=user_prompt
    )
    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]
    return messages, attachments


@register_walk("qwen_image_edit_plus")
class QwenImageEditPlusWalk(StageWalk):
    """Disaggregated walk for Qwen-Image-Edit-Plus (Qwen2.5-VL -> Edit-Plus DiT)."""

    modality = "image"

    def validate_request(self, request_json: dict[str, Any], route: RouteConfig) -> None:
        del route
        inp = request_json.get("input") or {}
        if not str(inp.get("prompt", "")).strip():
            raise RequestValidationError("Qwen-Image-Edit-Plus requires a non-empty prompt")

    def plan_reservations(
        self,
        request_json: dict[str, Any],
        route: RouteConfig,
        pool_configs: Mapping[str, PoolConfig],
    ) -> list[StageReservationPlan]:
        del request_json
        return plan_stage_reservation("dit", route, pool_configs)

    async def run(
        self,
        request_json: dict[str, Any],
        request_binary: memoryview,
        ctx: WalkContext,
    ) -> StageResponse:
        inp = request_json.get("input") or {}
        params = request_json.get("parameters") or {}
        prompt = str(inp.get("prompt", ""))
        neg_prompt = str(inp.get("negative_prompt", "") or "")
        true_cfg_scale = float(params.get("true_cfg_scale", 1.0))
        drop_idx = int(ctx.route.options.get("drop_idx", QWEN_EDIT_DROP_IDX))

        raw_images = extract_request_images(request_json, request_binary)
        vlm_images_bmp = await transform_images_parallel(
            raw_images,
            lambda b: _resize_to_target_area_bmp(
                b, QWEN_EDIT_VLM_TARGET_AREA, align=28
            ),
        )

        pos_messages, attachments = _build_qwen_messages(
            QWEN_EDIT_SYSTEM_PROMPT,
            prompt,
            vlm_images_bmp,
            picture_prefix_fmt="Picture {idx}: ",
        )
        if true_cfg_scale > 1.0 and bool(neg_prompt.strip()):
            neg_messages, _ = _build_qwen_messages(
                QWEN_EDIT_SYSTEM_PROMPT,
                neg_prompt,
                vlm_images_bmp,
                picture_prefix_fmt="Picture {idx}: ",
            )
            pos_res, neg_res = await asyncio.gather(
                call_vlm_embed_stage(
                    ctx,
                    "vlm",
                    pos_messages,
                    binary_attachments=attachments or None,
                    trim_prefix_rows=drop_idx,
                ),
                call_vlm_embed_stage(
                    ctx,
                    "vlm",
                    neg_messages,
                    binary_attachments=attachments or None,
                    trim_prefix_rows=drop_idx,
                ),
            )
            tensors: dict[str, TensorHandle] = {
                "prompt_embed": pos_res.embedding,
                "negative_prompt_embed": neg_res.embedding,
            }
        else:
            pos_res = await call_vlm_embed_stage(
                ctx,
                "vlm",
                pos_messages,
                binary_attachments=attachments or None,
                trim_prefix_rows=drop_idx,
            )
            tensors = {"prompt_embed": pos_res.embedding}

        return await call_dit_stage(ctx, "dit", request_json, request_binary, tensors)


@register_walk("qwen_image_21")
class QwenImage21Walk(StageWalk):
    """Disaggregated walk for Qwen-Image-2.1 (Qwen3-VL n_layers-1 -> Qwen2.1 DiT)."""

    modality = "image"

    def validate_request(self, request_json: dict[str, Any], route: RouteConfig) -> None:
        del route
        params = request_json.get("parameters") or {}
        width, height = parse_size_str(params.get("size"), (1024, 1024))
        if width % QWEN21_SIZE_ALIGN != 0 or height % QWEN21_SIZE_ALIGN != 0:
            raise RequestValidationError(
                f"Qwen-Image-2.1 requires width and height divisible by 32, "
                f"got {width}x{height}"
            )
        steps = int(params.get("num_inference_steps", 28))
        if steps < 2:
            raise RequestValidationError(
                f"Qwen-Image-2.1 requires num_inference_steps >= 2, got {steps}"
            )
        if "seed" in params and int(params["seed"]) < 0:
            raise RequestValidationError("Qwen-Image-2.1 requires non-negative seed")

    def plan_reservations(
        self,
        request_json: dict[str, Any],
        route: RouteConfig,
        pool_configs: Mapping[str, PoolConfig],
    ) -> list[StageReservationPlan]:
        del request_json
        return plan_stage_reservation("dit", route, pool_configs)

    async def run(
        self,
        request_json: dict[str, Any],
        request_binary: memoryview,
        ctx: WalkContext,
    ) -> StageResponse:
        inp = request_json.get("input") or {}
        params = request_json.get("parameters") or {}
        prompt = str(inp.get("prompt", "")) or " "
        neg_prompt_raw = inp.get("negative_prompt")
        true_cfg_scale = float(params.get("true_cfg_scale", 1.0))

        raw_images = extract_request_images(request_json, request_binary)
        if len(raw_images) > QWEN21_MAX_IMAGES:
            raise RequestValidationError(
                f"Qwen-Image-2.1 supports at most {QWEN21_MAX_IMAGES} images, "
                f"got {len(raw_images)}"
            )

        target_area = int(ctx.route.options.get("dit_vae_image_size", 1048576))
        transformed = await transform_images_parallel(
            raw_images,
            lambda b: _resize_qwen21_rgba_and_white_bg_bmp(b, target_area),
        )
        vlm_images_bmp: list[bytes] = [item[0] for item in transformed]
        input_image_sizes: list[int] = []
        for _, w, h in transformed:
            input_image_sizes.extend([w, h])

        image_pad_token_id = int(
            ctx.route.options.get("image_pad_token_id", QWEN21_DEFAULT_IMAGE_PAD_TOKEN_ID)
        )
        configured_drop_idx = max(0, int(ctx.route.options.get("drop_idx", 0)))
        im_end_token_id = int(ctx.route.options.get("im_end_token_id", 151645))

        def _finalize_branch(vlm_res: VLMEmbeddingResult) -> TensorHandle:
            token_ids = vlm_res.token_ids
            if token_ids is None or len(token_ids) != vlm_res.embedding.seq_len:
                raise RuntimeError(
                    "Qwen-Image-2.1 requires VLM pool with "
                    "--enable_return_embedding_token_ids=true"
                )
            sliced = vlm_res.embedding
            trimmed_ids = token_ids
            if configured_drop_idx == 0:
                try:
                    first_end = token_ids.index(im_end_token_id)
                    drop_idx = (
                        first_end + 2
                        if first_end + 2 < len(token_ids)
                        else first_end + 1
                    )
                except ValueError:
                    drop_idx = 0
                if drop_idx > 0 and sliced.is_inline:
                    sliced = sliced.slice_rows_inline(drop_idx, None)
                    trimmed_ids = token_ids[drop_idx:]
            extra_params: dict[str, Any] = {
                "prompt_embeds_mask": [1] * len(trimmed_ids),
            }
            if vlm_images_bmp:
                extra_params["image_pad_mask"] = [
                    1 if tid == image_pad_token_id else 0 for tid in trimmed_ids
                ]
                extra_params["input_image_sizes"] = list(input_image_sizes)
            return sliced.with_params(extra_params)

        pos_messages, attachments = _build_qwen_messages(
            QWEN21_SYSTEM_PROMPT,
            prompt,
            vlm_images_bmp,
            picture_prefix_fmt="<image{idx}>",
        )
        if true_cfg_scale > 1.0:
            neg_prompt = str(neg_prompt_raw) if neg_prompt_raw else " "
            neg_messages, _ = _build_qwen_messages(
                QWEN21_SYSTEM_PROMPT,
                neg_prompt,
                vlm_images_bmp,
                picture_prefix_fmt="<image{idx}>",
            )
            pos_res, neg_res = await asyncio.gather(
                call_vlm_embed_stage(
                    ctx,
                    "vlm",
                    pos_messages,
                    binary_attachments=attachments or None,
                    expected_hidden_dim=QWEN21_HIDDEN_DIM,
                    trim_prefix_rows=configured_drop_idx,
                ),
                call_vlm_embed_stage(
                    ctx,
                    "vlm",
                    neg_messages,
                    binary_attachments=attachments or None,
                    expected_hidden_dim=QWEN21_HIDDEN_DIM,
                    trim_prefix_rows=configured_drop_idx,
                ),
            )
            tensors: dict[str, TensorHandle] = {
                "prompt_embed": _finalize_branch(pos_res),
                "negative_prompt_embed": _finalize_branch(neg_res),
            }
        else:
            pos_res = await call_vlm_embed_stage(
                ctx,
                "vlm",
                pos_messages,
                binary_attachments=attachments or None,
                expected_hidden_dim=QWEN21_HIDDEN_DIM,
                trim_prefix_rows=configured_drop_idx,
            )
            tensors = {"prompt_embed": _finalize_branch(pos_res)}

        return await call_dit_stage(ctx, "dit", request_json, request_binary, tensors)
