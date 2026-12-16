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
"""aiohttp HTTP gateway exposing native xLLM image/video generation endpoints."""

from __future__ import annotations

import json
import uuid
from typing import Any

from aiohttp import web

from scripts.logger import logger
from xllm.python.omni.backends.base import get_backend
from xllm.python.omni.config import OmniConfig
from xllm.python.omni.transport.base import StageTransport
from xllm.python.omni.transport.binary_http import BinaryHttpTransport
from xllm.python.omni.transport.mooncake_ref import MooncakeRefTransport
from xllm.python.omni.walks.base import get_walk

from .conductor import Conductor, RequestValidationError
from .pool import CapacityRejectedError

CONDUCTOR_APP_KEY: web.AppKey[Conductor] = web.AppKey("conductor", Conductor)


def _parse_incoming_body(
    infer_len_str: str | None,
    raw_body: bytes,
) -> tuple[dict[str, Any], memoryview]:
    """Parse standard JSON or xLLM Infer-Content-Length binary HTTP request."""
    if infer_len_str is None:
        return json.loads(raw_body.decode("utf-8")), memoryview(b"")
    json_len = int(infer_len_str)
    if json_len < 0 or json_len > len(raw_body):
        raise RequestValidationError(
            f"Infer-Content-Length ({json_len}) out of bounds for body ({len(raw_body)})"
        )
    return json.loads(raw_body[:json_len].decode("utf-8")), memoryview(raw_body)[json_len:]


def _error_response(status: int, code: str, message: str) -> web.Response:
    body = json.dumps({"error": {"code": code, "message": message}})
    return web.Response(
        status=status,
        body=body.encode("utf-8"),
        content_type="application/json",
    )


def create_transport(config: OmniConfig) -> StageTransport:
    if config.transport.mode == "binary_http":
        return BinaryHttpTransport(
            connect_timeout_s=config.transport.connect_timeout_ms / 1000.0,
            max_connections_per_host=config.transport.max_connections_per_host,
        )
    if config.transport.mode == "mooncake_rdma":
        return MooncakeRefTransport(
            connect_timeout_s=config.transport.connect_timeout_ms / 1000.0,
            max_connections_per_host=config.transport.max_connections_per_host,
        )
    raise ValueError(f"Unsupported transport mode: {config.transport.mode}")


def create_omni_app(
    config: OmniConfig,
    transport: StageTransport | None = None,
) -> web.Application:
    """Create the aiohttp web.Application for xLLM Omni orchestration."""
    # Ensure built-in backends and walks are registered before validating config.
    import xllm.python.omni.backends.xllm_backends  # noqa: F401
    import xllm.python.omni.walks.minimax_h3  # noqa: F401
    import xllm.python.omni.walks.qwen_image  # noqa: F401

    for pool in config.pools.values():
        _ = get_backend(pool.protocol)
    for model_id, route in config.routes.items():
        _ = get_walk(route.walk)
        logger.info(
            f"Registered omni route: model={model_id} walk={route.walk} "
            f"stages={route.stages}"
        )

    active_transport = transport if transport is not None else create_transport(config)
    conductor = Conductor(config, active_transport)
    max_body_bytes = config.server.max_request_body_mib * 1024 * 1024
    app = web.Application(client_max_size=max_body_bytes)
    app[CONDUCTOR_APP_KEY] = conductor

    async def _handle_generation(
        request: web.Request,
        expected_modality: str,
    ) -> web.Response:
        raw_body = await request.read()
        try:
            req_json, req_bin = _parse_incoming_body(
                request.headers.get("Infer-Content-Length"), raw_body
            )
        except (ValueError, UnicodeDecodeError) as exc:
            return _error_response(400, "invalid_request_error", str(exc))

        model_id = str(req_json.get("model", "")).strip()
        if not model_id:
            return _error_response(
                400, "invalid_request_error", "Missing required field: model"
            )

        try:
            route = conductor.resolve_route(model_id)
            walk = get_walk(route.walk)
            if walk.modality != expected_modality:
                raise RequestValidationError(
                    f"Model {model_id!r} serves {walk.modality}, not {expected_modality}"
                )
            req_id = request.headers.get("x-request-id") or f"omni-{uuid.uuid4().hex[:12]}"
            stage_resp = await conductor.execute_walk(
                walk=walk,
                route=route,
                request_json=req_json,
                request_binary=req_bin,
                request_id=req_id,
            )
        except RequestValidationError as exc:
            return _error_response(400, "invalid_request_error", str(exc))
        except CapacityRejectedError as exc:
            return _error_response(429, "capacity_exhausted", str(exc))
        except TimeoutError as exc:
            return _error_response(504, "deadline_exceeded", str(exc))
        except Exception as exc:
            logger.exception(f"Unhandled error in omni walk for model={model_id}")
            return _error_response(500, "internal_error", str(exc))

        out_headers: dict[str, str] = {}
        for k, v in stage_resp.headers.items():
            if k.lower() in ("x-json-length", "x-request-id"):
                out_headers[k] = v
        return web.Response(
            status=stage_resp.status,
            body=stage_resp.raw_body,
            content_type=stage_resp.content_type.split(";")[0].strip(),
            headers=out_headers,
        )

    async def handle_image(request: web.Request) -> web.Response:
        return await _handle_generation(request, expected_modality="image")

    async def handle_video(request: web.Request) -> web.Response:
        return await _handle_generation(request, expected_modality="video")

    async def handle_models(_request: web.Request) -> web.Response:
        data = [
            {"id": model_id, "object": "model", "walk": route.walk}
            for model_id, route in config.routes.items()
        ]
        return web.json_response({"object": "list", "data": data})

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(conductor.health_snapshot())

    async def handle_metrics(request: web.Request) -> web.Response:
        accept = request.headers.get("Accept", "")
        fmt = request.query.get("format", "")
        if fmt == "prometheus" or "text/plain" in accept:
            return web.Response(
                text=conductor.prometheus_metrics(),
                content_type="text/plain",
            )
        return web.json_response(conductor.metrics_snapshot())

    app.router.add_post("/v1/image/generation", handle_image)
    app.router.add_post("/v1/video/generation", handle_video)
    if config.server.expose_openai_plural_aliases:
        app.router.add_post("/v1/images/generations", handle_image)
        app.router.add_post("/v1/videos/generations", handle_video)
    app.router.add_get("/v1/models", handle_models)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/metrics", handle_metrics)

    async def _on_cleanup(target_app: web.Application) -> None:
        await target_app[CONDUCTOR_APP_KEY].close()

    app.on_cleanup.append(_on_cleanup)
    return app
