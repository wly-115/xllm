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
"""Focused end-to-end tests for xllm.python.omni orchestrator, backends, and walks."""

from __future__ import annotations

import asyncio
import base64
import io
import json
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from xllm.python.omni.backends.base import (
    StageBackend,
    StageRequest,
    StageResponse,
    register_backend,
)
from xllm.python.omni.config import (
    OmniConfig,
    PoolConfig,
    RouteConfig,
    ServerConfig,
    TransportConfig,
    load_omni_config,
    load_omni_config_from_dict,
)
from xllm.python.omni.runtime.conductor import WalkContext
from xllm.python.omni.runtime.server import CONDUCTOR_APP_KEY, create_omni_app
from xllm.python.omni.tensor_handle import TensorHandle, TensorSpec
from xllm.python.omni.transport.base import StageTransport
from xllm.python.omni.transport.binary_http import (
    pack_binary_http_request,
    pack_tensor_for_http,
    unpack_binary_http_response,
)
from xllm.python.omni.walks.base import StageWalk, get_walk, register_walk


def _make_png_b64(width: int = 64, height: int = 64) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), (20, 120, 220)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_xllm_binary_response(
    payload_json: dict[str, Any], raw_bin: bytes
) -> web.Response:
    json_bytes = json.dumps(payload_json, separators=(",", ":")).encode("utf-8")
    return web.Response(
        status=200,
        body=json_bytes + raw_bin,
        content_type="application/octet-stream",
        headers={"X-Json-Length": str(len(json_bytes))},
    )


def _parse_xllm_binary_request(
    headers: dict[str, str], body: bytes
) -> tuple[dict[str, Any], bytes]:
    infer_len = headers.get("Infer-Content-Length") or headers.get("infer-content-length")
    if infer_len is None:
        return json.loads(body.decode("utf-8")), b""
    assert "Content-Length" in headers or "content-length" in headers
    n = int(infer_len)
    return json.loads(body[:n].decode("utf-8")), body[n:]


def test_binary_http_framing_and_tensor_handle_contract() -> None:
    """Verify 2D wire invariant, zero-copy slicing, framing headers, and YAML config."""
    example_cfg = load_omni_config(
        Path("examples/omni/minimax_h3_and_qwen_image.yaml")
    )
    assert example_cfg.pools["qwen3_vl_h3"].protocol == "xllm_vlm_embed"
    assert example_cfg.routes["minimax-h3-image"].stages["vlm"] == "qwen3_vl_h3"
    assert example_cfg.routes["minimax-h3-video-fl2va"].stages["vlm"] == "qwen3_vl_h3"

    raw = bytes(range(256)) * 4  # 1024 bytes -> [8, 64] BF16
    spec = TensorSpec(name="prompt_embed", datatype="BF16", wire_ndim=2, hidden_dim=64)
    handle = TensorHandle(spec=spec, shape=(8, 64), inline_bytes=memoryview(raw))
    sliced = handle.slice_rows_inline(2, 6).with_params(
        {"prompt_token_tags": [1, 0, 1, 1]}
    )
    assert sliced.shape == (4, 64)
    assert bytes(sliced.inline_bytes) == raw[2 * 128 : 6 * 128]

    with pytest.raises(ValueError, match="2D"):
        TensorHandle(spec=spec, shape=(1, 8, 64), inline_bytes=memoryview(raw))

    chunks: list[bytes | memoryview] = []
    t_json, new_off = pack_tensor_for_http(sliced, chunks, 0)
    assert new_off == 512
    assert t_json["shape"] == [4, 64]
    assert t_json["parameters"]["prompt_token_tags"] == {
        "int64_tensor_param": [1, 0, 1, 1]
    }
    headers, req_chunks = pack_binary_http_request({"input": {"prompt_embed": t_json}}, chunks)
    body = b"".join(bytes(c) for c in req_chunks)
    assert int(headers["Content-Length"]) == len(body)
    assert int(headers["Infer-Content-Length"]) == len(body) - 512

    resp_json, resp_bin = unpack_binary_http_response(
        {"X-Json-Length": headers["Infer-Content-Length"]}, body
    )
    assert resp_json["input"]["prompt_embed"]["shape"] == [4, 64]
    assert bytes(resp_bin) == bytes(sliced.inline_bytes)


def test_end_to_end_walks_against_mock_stage_servers() -> None:
    """Exercise all 4 Phase-1 walks over real local aiohttp servers."""

    async def _run() -> None:
        recorded_dit: list[tuple[str, dict[str, Any], bytes]] = []

        async def mock_vlm_embed(request: web.Request) -> web.Response:
            body = await request.read()
            req_json, req_bin = _parse_xllm_binary_request(dict(request.headers), body)
            model = req_json["model"]
            img_urls = [
                c["image_url"]["url"]
                for m in req_json["messages"]
                if isinstance(m.get("content"), list)
                for c in m["content"]
                if c.get("type") == "image_url"
            ]
            for url in img_urls:
                assert url.startswith("data:image/bmp;binary,")
                off_str, len_str = url.split(",", 1)[1].split(",")
                off, length = int(off_str), int(len_str)
                assert 0 <= off and off + length <= len(req_bin)
                assert req_bin[off : off + 2] == b"BM"
            has_img = bool(img_urls)
            if model == "qwen3-vl-h3":
                seq_len, hidden = 6, 5120
                tags = [1, 0, 0, 1, 1, 1] if has_img else [1] * seq_len
                token_ids = None
            elif model == "qwen25-vl-edit":
                seq_len, hidden, tags, token_ids = 70, 64, None, None
            else:
                seq_len, hidden, tags = 8, 4096, None
                token_ids = [151644, 10, 151645, 198, 20, 151655, 151655, 30]
            raw_tensor = b"\x3c\x00" * (seq_len * hidden)
            meta: dict[str, Any] = {}
            if tags is not None:
                meta["token_tags"] = {
                    "datatype": "INT64",
                    "shape": [seq_len],
                    "contents": {"int64_contents": tags},
                }
            if token_ids is not None:
                meta["token_ids"] = {
                    "datatype": "INT64",
                    "shape": [seq_len],
                    "contents": {"int64_contents": token_ids},
                }
            resp = {
                "data": [
                    {
                        "index": 0,
                        "mm_embeddings": [
                            {
                                "embedding": {
                                    "datatype": "BF16",
                                    "shape": [seq_len, hidden],
                                    "parameters": {
                                        "is_binary": {"bool_param": True},
                                        "offset": {"int64_param": 0},
                                        "len": {"int64_param": len(raw_tensor)},
                                    },
                                },
                                "metadata": meta,
                            }
                        ],
                    }
                ]
            }
            return _build_xllm_binary_response(resp, raw_tensor)

        preencoded_keys: list[str] = []

        async def mock_dit(request: web.Request) -> web.Response:
            body = await request.read()
            req_json, raw_bin = _parse_xllm_binary_request(dict(request.headers), body)
            if (req_json.get("parameters") or {}).get("vae_preencode_only"):
                key = req_json["parameters"].get("vae_cache_key")
                assert key
                assert len(raw_bin) > 0 or bool((req_json.get("input") or {}).get("images"))
                preencoded_keys.append(key)
                return web.json_response({"output": {"results": []}})
            recorded_dit.append((request.path, req_json, raw_bin))
            return _build_xllm_binary_response(
                {"output": {"results": [{"width": 512, "height": 512}]}},
                b"FAKE_MEDIA_BYTES",
            )

        backend_app = web.Application(client_max_size=32 * 1024 * 1024)
        backend_app.router.add_post("/v1/embeddings", mock_vlm_embed)
        backend_app.router.add_post("/v1/image/generation", mock_dit)
        backend_app.router.add_post("/v1/video/generation", mock_dit)
        backend_srv = TestServer(backend_app)
        await backend_srv.start_server()
        base = f"http://127.0.0.1:{backend_srv.port}"

        cfg = load_omni_config_from_dict(
            {
                "server": {"host": "127.0.0.1", "port": 8000, "expose_openai_plural_aliases": True},
                "transport": {"mode": "binary_http"},
                "pools": {
                    "qwen3_vl_h3": {"protocol": "xllm_vlm_embed", "model_name": "qwen3-vl-h3", "endpoints": [base]},
                    "qwen2_5_vl_edit": {"protocol": "xllm_vlm_embed", "model_name": "qwen25-vl-edit", "endpoints": [base]},
                    "qwen3_vl_q21": {"protocol": "xllm_vlm_embed", "model_name": "qwen3-vl-q21", "endpoints": [base]},
                    "h3_img_dit": {"protocol": "xllm_dit_image", "endpoints": [base]},
                    "h3_vid_dit": {"protocol": "xllm_dit_video", "endpoints": [base]},
                    "edit_dit": {"protocol": "xllm_dit_image", "endpoints": [base]},
                    "q21_dit": {"protocol": "xllm_dit_image", "endpoints": [base]},
                },
                "routes": {
                    "minimax-h3-image": {"walk": "minimax_h3_image", "stages": {"vlm": "qwen3_vl_h3", "dit": "h3_img_dit"}},
                    "minimax-h3-video-fl2va": {"walk": "minimax_h3_video_fl2va", "stages": {"vlm": "qwen3_vl_h3", "dit": "h3_vid_dit"}},
                    "qwen-image-edit-plus": {"walk": "qwen_image_edit_plus", "stages": {"vlm": "qwen2_5_vl_edit", "dit": "edit_dit"}},
                    "qwen-image-2.1": {"walk": "qwen_image_21", "stages": {"vlm": "qwen3_vl_q21", "dit": "q21_dit"}},
                },
            }
        )
        img_b64 = _make_png_b64(64, 64)
        try:
            async with TestClient(TestServer(create_omni_app(cfg))) as client:
                r = await client.post(
                    "/v1/image/generation",
                    json={"model": "minimax-h3-image", "input": {"prompt": "a cat", "images": [img_b64]}},
                )
                assert r.status == 200 and "X-Json-Length" in r.headers
                path, djson, dbin = recorded_dit[-1]
                assert path == "/v1/image/generation"
                assert djson["parameters"]["num_inference_steps"] == 6
                pe = djson["input"]["prompt_embed"]
                assert pe["shape"] == [6, 5120]
                assert pe["parameters"]["prompt_token_tags"]["int64_tensor_param"] == [1, 0, 0, 1, 1, 1]
                assert djson["parameters"]["vae_cache_key"] in preencoded_keys
                assert "images" not in djson["input"] and "media_sources" not in djson["input"]
                assert len(dbin) == 6 * 5120 * 2

                r = await client.post(
                    "/v1/videos/generations",
                    json={"model": "minimax-h3-video-fl2va", "input": {"prompt": "ocean waves"}, "parameters": {"seconds": 6}},
                )
                assert r.status == 200 and recorded_dit[-1][0] == "/v1/video/generation"
                r = await client.post(
                    "/v1/video/generation",
                    json={
                        "model": "minimax-h3-video-fl2va",
                        "input": {"prompt": "bad", "media_sources": [{"name": "a", "modality": "audio"}]},
                    },
                )
                assert r.status == 400

                r = await client.post(
                    "/v1/images/generations",
                    json={
                        "model": "qwen-image-edit-plus",
                        "input": {"prompt": "make red", "negative_prompt": "blurry", "images": [img_b64]},
                        "parameters": {"true_cfg_scale": 4.0},
                    },
                )
                assert r.status == 200
                _, ejson, _ = recorded_dit[-1]
                assert ejson["input"]["prompt_embed"]["shape"] == [6, 64]
                assert ejson["input"]["negative_prompt_embed"]["shape"] == [6, 64]

                r = await client.post(
                    "/v1/image/generation",
                    json={
                        "model": "qwen-image-2.1",
                        "input": {"prompt": "edit sky", "images": [img_b64]},
                        "parameters": {"size": "512*512", "num_inference_steps": 4, "true_cfg_scale": 3.0},
                    },
                )
                assert r.status == 200
                _, qjson, _ = recorded_dit[-1]
                qpe = qjson["input"]["prompt_embed"]
                assert qpe["shape"] == [4, 4096]
                assert qpe["parameters"]["image_pad_mask"]["int64_tensor_param"] == [0, 1, 1, 0]
                assert len(qpe["parameters"]["input_image_sizes"]["int64_tensor_param"]) == 2
                assert qjson["input"]["negative_prompt_embed"]["shape"] == [4, 4096]
        finally:
            await backend_srv.close()

    asyncio.run(_run())


def test_slo_admission_rejects_before_vlm_and_cancellation_holds_dit_slot() -> None:
    """Verify early-abort skips VLM and mid-DiT cancellation holds slot until terminal."""

    async def _run() -> None:
        vlm_calls = 0
        dit_started = asyncio.Event()
        dit_release = asyncio.Event()

        async def mock_vlm(_req: web.Request) -> web.Response:
            nonlocal vlm_calls
            vlm_calls += 1
            raw = b"\x3c\x00" * (2 * 5120)
            resp = {
                "data": [{
                    "index": 0,
                    "mm_embeddings": [{
                        "embedding": {
                            "datatype": "BF16",
                            "shape": [2, 5120],
                            "parameters": {
                                "is_binary": {"bool_param": True},
                                "offset": {"int64_param": 0},
                                "len": {"int64_param": len(raw)},
                            },
                        },
                        "metadata": {
                            "token_tags": {"datatype": "INT64", "shape": [2], "contents": {"int64_contents": [1, 1]}}
                        },
                    }],
                }]
            }
            return _build_xllm_binary_response(resp, raw)

        async def mock_dit(_req: web.Request) -> web.Response:
            dit_started.set()
            await dit_release.wait()
            return web.json_response({"ok": True})

        backend = web.Application(client_max_size=32 * 1024 * 1024)
        backend.router.add_post("/v1/embeddings", mock_vlm)
        backend.router.add_post("/v1/image/generation", mock_dit)
        backend_srv = TestServer(backend)
        await backend_srv.start_server()
        base = f"http://127.0.0.1:{backend_srv.port}"

        cfg = load_omni_config_from_dict(
            {
                "server": {"host": "127.0.0.1", "port": 8000},
                "transport": {"mode": "binary_http"},
                "pools": {
                    "vlm": {"protocol": "xllm_vlm_embed", "endpoints": [base]},
                    "dit": {
                        "protocol": "xllm_dit_image",
                        "endpoints": [base],
                        "max_inflight_per_endpoint": 1,
                        "slo_max_eta_ms": 5000,
                        "estimated_base_ms": 4000,
                    },
                },
                "routes": {
                    "minimax-h3-image": {"walk": "minimax_h3_image", "stages": {"vlm": "vlm", "dit": "dit"}},
                },
            }
        )
        conductor = create_omni_app(cfg)[CONDUCTOR_APP_KEY]
        route = conductor.resolve_route("minimax-h3-image")
        walk = get_walk(route.walk)
        req_payload = {"model": "minimax-h3-image", "input": {"prompt": "test"}}

        try:
            t1 = asyncio.create_task(
                conductor.execute_walk(
                    walk=walk, route=route, request_json=req_payload, request_binary=memoryview(b"")
                )
            )
            await asyncio.wait_for(dit_started.wait(), timeout=3.0)
            assert vlm_calls == 1

            with pytest.raises(Exception, match="capacity"):
                await conductor.execute_walk(
                    walk=walk, route=route, request_json=req_payload, request_binary=memoryview(b"")
                )
            assert vlm_calls == 1

            t1.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t1
            assert conductor.get_pool("dit").snapshot()["endpoints"][0]["inflight"] == 1

            dit_release.set()
            await asyncio.sleep(0.05)
            assert conductor.get_pool("dit").snapshot()["endpoints"][0]["inflight"] == 0
            assert conductor.byte_budget.used_bytes == 0
        finally:
            await conductor.close()
            await backend_srv.close()

    asyncio.run(_run())


def test_phase2_mooncake_ref_ref2va_custom_backend_and_metrics() -> None:
    """Verify Phase-2 MooncakeRefTransport, Ref2VA walk, stage-agnostic backend plugin, and /metrics."""

    @register_backend("test_prompt_rewrite")
    class _TestPromptRewriteBackend(StageBackend):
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
            del endpoint, pool_config, transport, timeout_s, request_id
            rewritten = f"rewritten:{request.meta['prompt']}"
            return StageResponse(
                status=200,
                raw_body=json.dumps({"rewritten": rewritten}).encode("utf-8"),
                meta={"prompt": rewritten},
            )

    @register_walk("test_rewrite_only")
    class _TestRewriteWalk(StageWalk):
        modality = "image"

        def validate_request(self, request_json: dict[str, Any], route: RouteConfig) -> None:
            del request_json, route

        async def run(
            self,
            request_json: dict[str, Any],
            request_binary: memoryview,
            ctx: WalkContext,
        ) -> StageResponse:
            del request_binary
            prompt = str((request_json.get("input") or {}).get("prompt", ""))
            return await ctx.call_stage("rewrite", StageRequest(meta={"prompt": prompt}))

    async def _run() -> None:
        img_bytes = base64.b64decode(_make_png_b64(64, 48))
        dit_seen: dict[str, object] = {}

        async def mock_vlm_embed(request: web.Request) -> web.Response:
            raw = await request.read()
            req_json, _ = _parse_xllm_binary_request(dict(request.headers), raw)
            assert req_json["encoding_format"] == "rdma_ref"
            ref_payload = {
                "opaque_handle": "st_deadbeef_1_0",
                "producer_instance_id": "vlm-h3-0",
                "producer_epoch": 1,
                "control_endpoint": "127.0.0.1:29001",
                "data_endpoint": "127.0.0.1:29002",
                "request_uid": req_json.get("service_request_id", "req-0"),
                "attempt_id": "att-0",
                "tensor_key": "prompt_embed",
                "datatype": "BF16",
                "shape": [5, 5120],
                "byte_length": 5 * 5120 * 2,
                "lease_ttl_ms": 30000,
            }
            return web.json_response(
                {
                    "data": [
                        {
                            "mm_embeddings": [
                                {
                                    "embedding": {
                                        "name": "prompt_embed",
                                        "datatype": "BF16",
                                        "shape": [5, 5120],
                                        "parameters": {
                                            "remote_tensor_ref": {
                                                "string_param": json.dumps(ref_payload)
                                            }
                                        },
                                    },
                                    "metadata": {
                                        "token_tags": {
                                            "datatype": "INT64",
                                            "shape": [5],
                                            "contents": {"int64_contents": [0, 1, 1, 1, 1]},
                                        }
                                    },
                                }
                            ]
                        }
                    ]
                }
            )

        async def mock_dit_video(request: web.Request) -> web.Response:
            raw = await request.read()
            req_json, bin_part = _parse_xllm_binary_request(dict(request.headers), raw)
            dit_seen["prompt_embed"] = req_json["input"]["prompt_embed"]
            dit_seen["binary_len"] = len(bin_part)
            return web.json_response({"output": {"results": [{"video": "mp4-ok"}]}})

        vlm_app = web.Application(client_max_size=32 * 1024 * 1024)
        vlm_app.router.add_post("/v1/embeddings", mock_vlm_embed)
        dit_app = web.Application(client_max_size=32 * 1024 * 1024)
        dit_app.router.add_post("/v1/video/generation", mock_dit_video)

        vlm_srv = TestServer(vlm_app)
        dit_srv = TestServer(dit_app)
        await vlm_srv.start_server()
        await dit_srv.start_server()
        try:
            cfg = OmniConfig(
                server=ServerConfig(host="127.0.0.1", port=0),
                transport=TransportConfig(mode="mooncake_rdma"),
                pools={
                    "qwen3_vl_h3": PoolConfig(
                        name="qwen3_vl_h3",
                        protocol="xllm_vlm_embed",
                        endpoints=(f"http://127.0.0.1:{vlm_srv.port}",),
                    ),
                    "minimax_h3_video_ref2va_dit": PoolConfig(
                        name="minimax_h3_video_ref2va_dit",
                        protocol="xllm_dit_video",
                        endpoints=(f"http://127.0.0.1:{dit_srv.port}",),
                    ),
                    "rewrite_llm": PoolConfig(
                        name="rewrite_llm",
                        protocol="test_prompt_rewrite",
                        endpoints=("http://127.0.0.1:1",),
                    ),
                },
                routes={
                    "minimax-h3-video-ref2va": RouteConfig(
                        model_id="minimax-h3-video-ref2va",
                        walk="minimax_h3_video_ref2va",
                        stages={
                            "vlm": "qwen3_vl_h3",
                            "dit": "minimax_h3_video_ref2va_dit",
                        },
                    ),
                    "rewrite-test": RouteConfig(
                        model_id="rewrite-test",
                        walk="test_rewrite_only",
                        stages={"rewrite": "rewrite_llm"},
                    ),
                },
            )
            async with TestClient(TestServer(create_omni_app(cfg))) as client:
                headers, chunks = pack_binary_http_request(
                    {
                        "model": "minimax-h3-video-ref2va",
                        "input": {
                            "prompt": "A panda playing guitar",
                            "media_sources": [
                                {
                                    "type": "binary",
                                    "name": "image",
                                    "modality": "image",
                                    "binary": {"offset": 0, "length": len(img_bytes)},
                                }
                            ],
                        },
                        "parameters": {"seconds": 5, "num_videos_per_prompt": 1},
                    },
                    [img_bytes],
                )
                body = b"".join(bytes(c) for c in chunks)
                resp = await client.post("/v1/video/generation", headers=headers, data=body)
                assert resp.status == 200
                pe = dit_seen["prompt_embed"]
                assert isinstance(pe, dict)
                assert "remote_tensor_ref" in pe["parameters"]
                assert "is_binary" not in pe["parameters"]
                assert dit_seen["binary_len"] == len(img_bytes)

                # Verify custom non-VLM/DiT StageBackend works with zero Conductor changes.
                rw_resp = await client.post(
                    "/v1/image/generation",
                    json={"model": "rewrite-test", "input": {"prompt": "hello"}},
                )
                assert rw_resp.status == 200
                assert (await rw_resp.json())["rewritten"] == "rewritten:hello"

                m_json = await (await client.get("/metrics")).json()
                assert m_json["requests_total"] == 2
                assert m_json["requests_succeeded"] == 2
                assert m_json["remote_refs_produced"] == 1
                assert m_json["stage_calls"] == {"vlm": 1, "dit": 1, "rewrite": 1}

                m_prom = await (await client.get("/metrics?format=prometheus")).text()
                assert 'xllm_omni_stage_calls_total{stage="rewrite"} 1' in m_prom
        finally:
            await vlm_srv.close()
            await dit_srv.close()

    asyncio.run(_run())
