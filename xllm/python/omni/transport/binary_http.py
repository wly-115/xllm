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
"""Phase-1 Binary HTTP transport matching xLLM Infer-Content-Length / X-Json-Length."""

from __future__ import annotations

import json
import struct
from typing import Any, AsyncIterator

import aiohttp

from xllm.python.omni.tensor_handle import TensorHandle, TensorSpec

from .base import MediaAttachment, RawHttpResponse, StageTransport, VLMEmbeddingResult


def encode_proto_parameter(value: Any) -> dict[str, Any]:
    """Convert a Python value into xllm.proto.Parameter JSON representation."""
    if isinstance(value, bool):
        return {"bool_param": value}
    if isinstance(value, int):
        return {"int64_param": value}
    if isinstance(value, float):
        return {"double_param": value}
    if isinstance(value, str):
        return {"string_param": value}
    if isinstance(value, (list, tuple)):
        return {"int64_tensor_param": [int(v) for v in value]}
    raise TypeError(f"Unsupported proto::Parameter value type: {type(value)!r}")


def pack_tensor_for_http(
    handle: TensorHandle,
    binary_chunks: list[bytes | memoryview],
    current_offset: int,
) -> tuple[dict[str, Any], int]:
    """Pack a 2D [T, D] TensorHandle into proto::Tensor JSON + binary chunk."""
    assert handle.inline_bytes is not None
    byte_len = len(handle.inline_bytes)
    params: dict[str, Any] = {
        **{k: encode_proto_parameter(v) for k, v in handle.parameters.items()},
        "is_binary": {"bool_param": True},
        "offset": {"int64_param": current_offset},
        "len": {"int64_param": byte_len},
    }

    tensor_json: dict[str, Any] = {
        "name": handle.spec.name,
        "datatype": handle.spec.datatype,
        "shape": list(handle.shape),
        "parameters": params,
    }
    binary_chunks.append(handle.inline_bytes)
    return tensor_json, current_offset + byte_len


def pack_binary_http_request(
    payload_json: dict[str, Any],
    binary_chunks: list[bytes | memoryview],
) -> tuple[dict[str, str], list[bytes | memoryview]]:
    """Build exact xLLM Infer-Content-Length request headers and body chunks."""
    json_bytes = json.dumps(
        payload_json, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    bin_len = sum(len(chunk) for chunk in binary_chunks)
    total_len = len(json_bytes) + bin_len
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Content-Length": str(total_len),
    }
    if bin_len > 0:
        headers["Infer-Content-Length"] = str(len(json_bytes))
    chunks: list[bytes | memoryview] = [json_bytes]
    chunks.extend(binary_chunks)
    return headers, chunks


def unpack_binary_http_response(
    headers: dict[str, str],
    body: bytes,
) -> tuple[dict[str, Any], memoryview]:
    """Unpack an xLLM response using X-Json-Length when binary payload is attached."""
    x_json_len_str: str | None = None
    for key, value in headers.items():
        if key.lower() == "x-json-length":
            x_json_len_str = value
            break

    if x_json_len_str is None:
        return json.loads(body.decode("utf-8")), memoryview(b"")

    json_len = int(x_json_len_str)
    if json_len < 0 or json_len > len(body):
        raise ValueError(
            f"Invalid X-Json-Length={json_len} for response body size={len(body)}"
        )
    json_obj = json.loads(body[:json_len].decode("utf-8"))
    return json_obj, memoryview(body)[json_len:]


def extract_int_list_from_proto_tensor(
    tensor_json: dict[str, Any],
    bin_view: memoryview,
) -> list[int]:
    """Extract a 1D int list from proto::Tensor (TensorContents or binary)."""
    params = tensor_json.get("parameters") or {}
    is_bin_param = params.get("is_binary") or {}
    if is_bin_param.get("bool_param"):
        offset = int(params["offset"]["int64_param"])
        length = int(params["len"]["int64_param"])
        raw = bin_view[offset : offset + length]
        dtype = str(tensor_json.get("datatype", "INT64"))
        if dtype == "INT64":
            return list(struct.unpack(f"<{length // 8}q", raw))
        if dtype == "INT32":
            return list(struct.unpack(f"<{length // 4}i", raw))
        raise ValueError(f"Unsupported integer metadata datatype: {dtype}")

    contents = tensor_json.get("contents") or {}
    if "int64_contents" in contents and contents["int64_contents"]:
        return [int(v) for v in contents["int64_contents"]]
    if "int_contents" in contents and contents["int_contents"]:
        return [int(v) for v in contents["int_contents"]]
    return []


def extract_vlm_metadata(
    emb_entry: dict[str, Any],
    bin_view: memoryview,
) -> tuple[list[int] | None, list[int] | None]:
    """Extract optional token_tags and token_ids from an mm_embeddings entry."""
    metadata = emb_entry.get("metadata") or {}
    token_tags = (
        extract_int_list_from_proto_tensor(metadata["token_tags"], bin_view)
        if "token_tags" in metadata
        else None
    )
    token_ids = (
        extract_int_list_from_proto_tensor(metadata["token_ids"], bin_view)
        if "token_ids" in metadata
        else None
    )
    return token_tags, token_ids


def _get_first_mm_embedding(resp_json: dict[str, Any]) -> dict[str, Any]:
    data_list = resp_json.get("data") or []
    if not data_list:
        raise ValueError("VLM /v1/embeddings response missing data[0]")
    mm_list = data_list[0].get("mm_embeddings") or []
    if not mm_list:
        raise ValueError(
            "VLM /v1/embeddings response missing mm_embeddings; "
            "ensure --enable_return_mm_full_embeddings=true"
        )
    return mm_list[0]


async def _iter_chunks(chunks: list[bytes | memoryview]) -> AsyncIterator[bytes | memoryview]:
    for chunk in chunks:
        yield chunk


class BinaryHttpTransport(StageTransport):
    """Persistent aiohttp transport speaking xLLM's native binary HTTP protocol."""

    def __init__(
        self,
        *,
        connect_timeout_s: float = 5.0,
        max_connections_per_host: int = 64,
    ) -> None:
        self._connect_timeout_s = connect_timeout_s
        self._max_connections_per_host = max_connections_per_host
        self._session: aiohttp.ClientSession | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            connector = aiohttp.TCPConnector(
                limit_per_host=self._max_connections_per_host,
                enable_cleanup_closed=True,
            )
            self._session = aiohttp.ClientSession(connector=connector)
        return self._session

    async def _post_binary_http(
        self,
        url: str,
        payload_json: dict[str, Any],
        binary_chunks: list[bytes | memoryview],
        *,
        timeout_s: float,
        request_id: str,
    ) -> RawHttpResponse:
        headers, chunks = pack_binary_http_request(payload_json, binary_chunks)
        headers["x-request-id"] = request_id
        session = self._get_session()
        timeout = aiohttp.ClientTimeout(
            total=timeout_s, connect=min(self._connect_timeout_s, timeout_s)
        )
        async with session.post(
            url,
            headers=headers,
            data=_iter_chunks(chunks),
            timeout=timeout,
        ) as resp:
            body = await resp.read()
            resp_headers = {k: v for k, v in resp.headers.items()}
            return RawHttpResponse(
                status=resp.status,
                content_type=resp.headers.get(
                    "Content-Type", "application/json; charset=utf-8"
                ),
                headers=resp_headers,
                body=body,
            )

    def _build_vlm_request_json(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        request_id: str,
        use_prompt_as_is: bool,
        trim_prefix_rows: int,
    ) -> dict[str, Any]:
        del trim_prefix_rows
        req_json: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "encoding_format": "binary",
            "service_request_id": request_id,
        }
        if use_prompt_as_is:
            req_json["use_prompt_as_is"] = True
        return req_json

    def _parse_vlm_embedding(
        self,
        emb_entry: dict[str, Any],
        bin_view: memoryview,
        *,
        request_id: str,
        expected_hidden_dim: int | None,
        trim_prefix_rows: int,
    ) -> VLMEmbeddingResult:
        del request_id
        emb_proto = emb_entry["embedding"]
        datatype = str(emb_proto["datatype"])
        shape = tuple(int(d) for d in emb_proto["shape"])
        params = emb_proto["parameters"]
        offset = int(params["offset"]["int64_param"])
        length = int(params["len"]["int64_param"])

        handle = TensorHandle(
            spec=TensorSpec(
                name="prompt_embed",
                datatype=datatype,
                wire_ndim=2,
                hidden_dim=expected_hidden_dim,
            ),
            shape=shape,
            inline_bytes=bin_view[offset : offset + length],
        )
        token_tags, token_ids = extract_vlm_metadata(emb_entry, bin_view)
        if trim_prefix_rows > 0:
            handle = handle.slice_rows_inline(trim_prefix_rows)
            token_tags = token_tags[trim_prefix_rows:] if token_tags is not None else None
            token_ids = token_ids[trim_prefix_rows:] if token_ids is not None else None
        return VLMEmbeddingResult(
            embedding=handle,
            token_tags=token_tags,
            token_ids=token_ids,
        )

    def _pack_dit_tensor(
        self,
        handle: TensorHandle,
        binary_chunks: list[bytes | memoryview],
        offset: int,
    ) -> tuple[dict[str, Any], int]:
        return pack_tensor_for_http(handle, binary_chunks, offset)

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
        if trim_prefix_rows < 0:
            raise ValueError(f"trim_prefix_rows must be >= 0, got {trim_prefix_rows}")
        req_json = self._build_vlm_request_json(
            model,
            messages,
            request_id=request_id,
            use_prompt_as_is=use_prompt_as_is,
            trim_prefix_rows=trim_prefix_rows,
        )
        attachments = list(binary_attachments) if binary_attachments else []
        url = f"{endpoint.rstrip('/')}/v1/embeddings"
        raw_resp = await self._post_binary_http(
            url, req_json, attachments, timeout_s=timeout_s, request_id=request_id
        )
        if raw_resp.status != 200:
            detail = raw_resp.body[:512].decode("utf-8", errors="replace")
            raise RuntimeError(
                f"VLM /v1/embeddings failed (status={raw_resp.status}, "
                f"endpoint={endpoint}): {detail}"
            )
        resp_json, bin_view = unpack_binary_http_response(raw_resp.headers, raw_resp.body)
        emb_entry = _get_first_mm_embedding(resp_json)
        return self._parse_vlm_embedding(
            emb_entry,
            bin_view,
            request_id=request_id,
            expected_hidden_dim=expected_hidden_dim,
            trim_prefix_rows=trim_prefix_rows,
        )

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
        body_json = dict(payload_json)
        input_section = dict(body_json.get("input") or {})
        binary_chunks: list[bytes | memoryview] = []
        offset = 0

        for field_name, handle in tensors.items():
            tensor_proto, offset = self._pack_dit_tensor(handle, binary_chunks, offset)
            input_section[field_name] = tensor_proto

        if media_attachments:
            media_list = list(input_section.get("media_sources") or [])
            for item in media_attachments:
                byte_len = len(item.data)
                entry: dict[str, Any] = {
                    "type": "binary",
                    "modality": item.modality,
                    "binary": {"offset": offset, "length": byte_len},
                }
                if item.name:
                    entry["name"] = item.name
                media_list.append(entry)
                binary_chunks.append(item.data)
                offset += byte_len
            input_section["media_sources"] = media_list

        body_json["input"] = input_section
        normalized_path = route_path if route_path.startswith("/") else f"/{route_path}"
        url = f"{endpoint.rstrip('/')}{normalized_path}"
        return await self._post_binary_http(
            url, body_json, binary_chunks, timeout_s=timeout_s, request_id=request_id
        )

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
