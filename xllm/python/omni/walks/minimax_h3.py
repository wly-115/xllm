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
"""MiniMax-H3-Image and MiniMax-H3-Video (FL2VA / Ref2VA) walks."""

from __future__ import annotations

import asyncio
import io
from typing import Any, Mapping

from PIL import Image

from scripts.logger import logger

from xllm.python.omni.backends.base import StageRequest, StageResponse
from xllm.python.omni.config import PoolConfig, RouteConfig
from xllm.python.omni.runtime.conductor import (
    RequestValidationError,
    StageReservationPlan,
    WalkContext,
)
from xllm.python.omni.tensor_handle import TensorHandle

from .base import (
    StageWalk,
    build_binary_image_content,
    call_dit_stage,
    call_vlm_embed_stage,
    count_media_modalities,
    encode_pil_to_bmp_bytes,
    extract_passthrough_media_attachments,
    extract_request_images,
    parse_size_str,
    plan_stage_reservation,
    register_walk,
    transform_images_parallel,
)

H3_HIDDEN_DIM = 5120
H3_IMAGE_STEPS = 6
H3_IMAGE_VLM_SHORT_SIDE = 1024
H3_IMAGE_ALIGN = 32


def _align_to(val: int, align: int) -> int:
    return max(align, int(round(val / align)) * align)


def _resize_h3_image_to_bmp(raw_bytes: bytes) -> bytes:
    """Match pipeline_minimax_h3_image.h VLM preprocessing: short side 1024, align 32."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    w, h = img.size
    short_side = min(w, h)
    if short_side > 0 and short_side != H3_IMAGE_VLM_SHORT_SIDE:
        scale = H3_IMAGE_VLM_SHORT_SIDE / float(short_side)
        new_w = _align_to(int(round(w * scale)), H3_IMAGE_ALIGN)
        new_h = _align_to(int(round(h * scale)), H3_IMAGE_ALIGN)
        if (new_w, new_h) != (w, h):
            img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return encode_pil_to_bmp_bytes(img)


def _resize_fl2va_first_frame_to_bmp(
    raw_bytes: bytes, target_w: int, target_h: int
) -> bytes:
    """Match pipeline_minimax_h3.h FL2VA first frame: direct Lanczos resize."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    if img.size != (target_w, target_h):
        img = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return encode_pil_to_bmp_bytes(img)


def _resize_fl2va_last_frame_to_bmp(
    raw_bytes: bytes, target_w: int, target_h: int
) -> bytes:
    """Match pipeline_minimax_h3.h FL2VA last frame: aspect-ratio cover + center crop."""
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    src_w, src_h = img.size
    scale = max(target_w / float(src_w), target_h / float(src_h))
    scaled_w = max(target_w, int(round(src_w * scale)))
    scaled_h = max(target_h, int(round(src_h * scale)))
    resized = img.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
    left = (scaled_w - target_w) // 2
    top = (scaled_h - target_h) // 2
    return encode_pil_to_bmp_bytes(
        resized.crop((left, top, left + target_w, top + target_h))
    )


async def _encode_h3_prompt(
    ctx: WalkContext,
    prompt: str,
    vlm_images_bmp: list[bytes],
    *,
    picture_prefix_fmt: str,
) -> TensorHandle:
    content, attachments = build_binary_image_content(
        vlm_images_bmp, picture_prefix_fmt=picture_prefix_fmt, prompt=prompt
    )
    messages = [{"role": "user", "content": content}]
    vlm_res = await call_vlm_embed_stage(
        ctx,
        "vlm",
        messages,
        binary_attachments=attachments or None,
        expected_hidden_dim=H3_HIDDEN_DIM,
    )
    if vlm_res.token_tags is None or len(vlm_res.token_tags) != vlm_res.embedding.seq_len:
        raise RuntimeError(
            "VLM pool did not return valid token_tags matching embedding length; "
            "ensure --enable_return_embedding_modality_tags=true on qwen3_vl_h3."
        )
    return vlm_res.embedding.with_params({"prompt_token_tags": vlm_res.token_tags})


def _validate_h3_video_common(request_json: dict[str, Any], label: str) -> None:
    inp = request_json.get("input") or {}
    if not str(inp.get("prompt", "")).strip():
        raise RequestValidationError(f"{label} requires a non-empty prompt")
    params = request_json.get("parameters") or {}
    seconds = int(params.get("seconds", 5))
    if seconds < 5 or seconds > 15:
        raise RequestValidationError(f"{label} requires seconds in [5, 15], got {seconds}")
    num_videos = int(params.get("num_videos_per_prompt", 1))
    if num_videos != 1:
        raise RequestValidationError(
            f"{label} requires num_videos_per_prompt=1, got {num_videos}"
        )


@register_walk("minimax_h3_image")
class MiniMaxH3ImageWalk(StageWalk):
    """Disaggregated walk for MiniMax-H3-Image (Qwen3-VL layer-49 -> H3 Image DiT)."""

    modality = "image"

    def validate_request(self, request_json: dict[str, Any], route: RouteConfig) -> None:
        del route
        inp = request_json.get("input") or {}
        if not str(inp.get("prompt", "")).strip():
            raise RequestValidationError("MiniMax-H3-Image requires a non-empty prompt")
        params = request_json.get("parameters") or {}
        num_images = int(params.get("num_images_per_prompt", 1))
        if num_images != 1:
            raise RequestValidationError(
                f"MiniMax-H3-Image requires num_images_per_prompt=1, got {num_images}"
            )
        if "num_inference_steps" in params:
            steps = int(params["num_inference_steps"])
            if steps != H3_IMAGE_STEPS:
                raise RequestValidationError(
                    f"MiniMax-H3-Image requires num_inference_steps={H3_IMAGE_STEPS}, "
                    f"got {steps}"
                )

    def plan_reservations(
        self,
        request_json: dict[str, Any],
        route: RouteConfig,
        pool_configs: Mapping[str, PoolConfig],
    ) -> list[StageReservationPlan]:
        pool_name = route.stages.get("dit", "")
        base_ms = pool_configs[pool_name].estimated_base_ms if pool_name in pool_configs else 1_000.0
        params = request_json.get("parameters") or {}
        w, h = parse_size_str(params.get("size"), (1024, 1024))
        est_ms = base_ms * max(1.0, (w * h) / float(2048 * 2048))
        return plan_stage_reservation(
            "dit", route, pool_configs, estimated_exec_ms=est_ms
        )

    async def run(
        self,
        request_json: dict[str, Any],
        request_binary: memoryview,
        ctx: WalkContext,
    ) -> StageResponse:
        inp = request_json.get("input") or {}
        raw_images = extract_request_images(request_json, request_binary)

        async def _run_vlm() -> TensorHandle:
            vlm_images_bmp = await transform_images_parallel(
                raw_images, _resize_h3_image_to_bmp
            )
            return await _encode_h3_prompt(
                ctx,
                str(inp.get("prompt", "")),
                vlm_images_bmp,
                picture_prefix_fmt="Picture {idx}: ",
            )

        enable_vae_preencode = bool(
            ctx.route.options.get("enable_vae_preencode", True)
        )
        if raw_images and enable_vae_preencode:
            dit_json_base, media_attachments = extract_passthrough_media_attachments(
                request_json, request_binary
            )
            preencode_params = dict(dit_json_base.get("parameters") or {})
            preencode_params.setdefault("num_inference_steps", H3_IMAGE_STEPS)
            preencode_params["vae_preencode_only"] = True
            preencode_params["vae_cache_key"] = ctx.request_id
            preencode_inp = {
                k: v
                for k, v in (dit_json_base.get("input") or {}).items()
                if k in ("images", "media_sources")
            }
            preencode_json = {
                "model": dit_json_base.get("model", ctx.route.model_id),
                "input": preencode_inp,
                "parameters": preencode_params,
            }

            async def _run_vae_preencode() -> bool:
                try:
                    resp = await ctx.call_stage(
                        "dit",
                        StageRequest(
                            meta={"payload_json": preencode_json},
                            media=media_attachments,
                        ),
                        hold_slot_on_cancel=True,
                        keep_reservation=True,
                        metric_stage="dit_vae_preencode",
                    )
                    if resp.status != 200:
                        detail = resp.raw_body[:256].decode("utf-8", errors="replace")
                        logger.warning(
                            f"DiT VAE pre-encode returned HTTP {resp.status} for "
                            f"req={ctx.request_id}; falling back to inline VAE encode: "
                            f"{detail}"
                        )
                        return False
                    return True
                except Exception as exc:
                    logger.warning(
                        f"DiT VAE pre-encode failed for req={ctx.request_id}; "
                        f"falling back to inline VAE encode: {exc}"
                    )
                    return False

            prompt_embed, preencode_ok = await asyncio.gather(
                _run_vlm(), _run_vae_preencode()
            )
            if preencode_ok:
                clean_json = dict(request_json)
                clean_inp = dict(clean_json.get("input") or {})
                clean_inp.pop("images", None)
                clean_inp.pop("media_sources", None)
                clean_json["input"] = clean_inp
                clean_params = dict(clean_json.get("parameters") or {})
                clean_params["vae_cache_key"] = ctx.request_id
                clean_json["parameters"] = clean_params
                return await call_dit_stage(
                    ctx,
                    "dit",
                    clean_json,
                    memoryview(b""),
                    {"prompt_embed": prompt_embed},
                    default_params={"num_inference_steps": H3_IMAGE_STEPS},
                )
        else:
            prompt_embed = await _run_vlm()

        return await call_dit_stage(
            ctx,
            "dit",
            request_json,
            request_binary,
            {"prompt_embed": prompt_embed},
            default_params={"num_inference_steps": H3_IMAGE_STEPS},
        )


@register_walk("minimax_h3_video_fl2va")
class MiniMaxH3VideoFl2vaWalk(StageWalk):
    """Disaggregated walk for MiniMax-H3 Video FL2VA (T2VA & First/Last frame)."""

    modality = "video"

    def validate_request(self, request_json: dict[str, Any], route: RouteConfig) -> None:
        del route
        _validate_h3_video_common(request_json, "MiniMax-H3 FL2VA")
        counts = count_media_modalities(request_json)
        if counts.get("video", 0) > 0 or counts.get("audio", 0) > 0:
            raise RequestValidationError(
                "MiniMax-H3 FL2VA does not accept reference video/audio inputs; "
                "use a ref2va route instead"
            )
        if counts.get("image", 0) > 2:
            raise RequestValidationError(
                f"MiniMax-H3 FL2VA accepts at most 2 keyframe images, "
                f"got {counts['image']}"
            )

    def plan_reservations(
        self,
        request_json: dict[str, Any],
        route: RouteConfig,
        pool_configs: Mapping[str, PoolConfig],
    ) -> list[StageReservationPlan]:
        pool_name = route.stages.get("dit", "")
        base_ms = pool_configs[pool_name].estimated_base_ms if pool_name in pool_configs else 45_000.0
        params = request_json.get("parameters") or {}
        seconds = max(5, int(params.get("seconds", 5)))
        w, h = parse_size_str(params.get("size"), (1280, 720))
        scale = (seconds / 5.0) * ((w * h) / float(1280 * 720))
        return plan_stage_reservation(
            "dit", route, pool_configs, estimated_exec_ms=base_ms * max(0.5, scale)
        )

    async def run(
        self,
        request_json: dict[str, Any],
        request_binary: memoryview,
        ctx: WalkContext,
    ) -> StageResponse:
        inp = request_json.get("input") or {}
        params = request_json.get("parameters") or {}
        target_w, target_h = parse_size_str(params.get("size"), (1280, 720))

        raw_images = extract_request_images(request_json, request_binary)
        tasks = []
        if len(raw_images) >= 1:
            tasks.append(
                asyncio.to_thread(
                    _resize_fl2va_first_frame_to_bmp, raw_images[0], target_w, target_h
                )
            )
        if len(raw_images) == 2:
            tasks.append(
                asyncio.to_thread(
                    _resize_fl2va_last_frame_to_bmp, raw_images[1], target_w, target_h
                )
            )
        vlm_images_bmp = list(await asyncio.gather(*tasks)) if tasks else []

        prompt_embed = await _encode_h3_prompt(
            ctx,
            str(inp.get("prompt", "")),
            vlm_images_bmp,
            picture_prefix_fmt="<Picture {idx}>: ",
        )
        return await call_dit_stage(
            ctx,
            "dit",
            request_json,
            request_binary,
            {"prompt_embed": prompt_embed},
        )


@register_walk("minimax_h3_video_ref2va")
class MiniMaxH3VideoRef2vaWalk(StageWalk):
    """MiniMax-H3-Video Ref2VA walk (up to 9 ref images, 1 ref video, 1 ref audio)."""

    modality = "video"

    def validate_request(self, request_json: dict[str, Any], route: RouteConfig) -> None:
        del route
        _validate_h3_video_common(request_json, "MiniMax-H3 ref2va")
        counts = count_media_modalities(request_json)
        if counts.get("image", 0) > 9:
            raise RequestValidationError(
                f"MiniMax-H3 ref2va accepts at most 9 reference images, got {counts['image']}"
            )
        if counts.get("video", 0) > 1:
            raise RequestValidationError(
                f"MiniMax-H3 ref2va accepts at most 1 reference video, got {counts['video']}"
            )
        if counts.get("audio", 0) > 1:
            raise RequestValidationError(
                f"MiniMax-H3 ref2va accepts at most 1 reference audio, got {counts['audio']}"
            )

    def plan_reservations(
        self,
        request_json: dict[str, Any],
        route: RouteConfig,
        pool_configs: Mapping[str, PoolConfig],
    ) -> list[StageReservationPlan]:
        pool_name = route.stages.get("dit", "")
        base_ms = pool_configs[pool_name].estimated_base_ms if pool_name in pool_configs else 45_000.0
        params = request_json.get("parameters") or {}
        seconds = max(5, int(params.get("seconds", 5)))
        steps = int(params.get("num_inference_steps", 30))
        est_ms = base_ms * (seconds / 5.0) * max(0.25, steps / 30.0)
        return plan_stage_reservation(
            "dit", route, pool_configs, estimated_exec_ms=est_ms
        )

    async def run(
        self,
        request_json: dict[str, Any],
        request_binary: memoryview,
        ctx: WalkContext,
    ) -> StageResponse:
        inp = request_json.get("input") or {}
        raw_images = extract_request_images(request_json, request_binary)
        vlm_images_bmp = await transform_images_parallel(
            raw_images, _resize_h3_image_to_bmp
        )
        prompt_embed = await _encode_h3_prompt(
            ctx,
            str(inp.get("prompt", "")),
            vlm_images_bmp,
            picture_prefix_fmt="<Picture {idx}>: ",
        )
        return await call_dit_stage(
            ctx,
            "dit",
            request_json,
            request_binary,
            {"prompt_embed": prompt_embed},
        )
