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
"""Phase-2 Mooncake RDMA transport using opaque RemoteTensorRef handoff."""

from __future__ import annotations

import json
from typing import Any

from xllm.python.omni.tensor_handle import RemoteTensorRef, TensorHandle, TensorSpec

from .base import VLMEmbeddingResult
from .binary_http import (
    BinaryHttpTransport,
    encode_proto_parameter,
    extract_vlm_metadata,
    pack_tensor_for_http,
)


def _remote_ref_to_json(ref: RemoteTensorRef, handle: TensorHandle) -> str:
    """Serialize RemoteTensorRef into the C++ StageTensorDescriptor JSON format."""
    return json.dumps(
        {
            "opaque_handle": ref.opaque_handle,
            "producer_instance_id": ref.producer_instance_id,
            "producer_epoch": ref.producer_epoch,
            "control_endpoint": ref.control_endpoint,
            "data_endpoint": ref.data_endpoint,
            "request_uid": ref.request_uid,
            "attempt_id": ref.attempt_id,
            "tensor_key": ref.tensor_key,
            "datatype": handle.spec.datatype,
            "shape": list(handle.shape),
            "byte_length": ref.byte_length,
            "lease_ttl_ms": ref.lease_ttl_ms,
        },
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _parse_remote_ref_from_embed_item(
    item: dict[str, Any],
    *,
    fallback_request_id: str,
) -> tuple[RemoteTensorRef, tuple[int, ...], str]:
    """Parse RemoteTensorRef + 2D shape + datatype from VLM rdma_ref response."""
    emb_obj = item.get("embedding", {})
    ref_obj = item.get("remote_ref") or emb_obj.get("remote_ref")
    if ref_obj is None:
        params = emb_obj.get("parameters", {})
        raw_param = params.get("remote_tensor_ref")
        if isinstance(raw_param, dict) and "string_param" in raw_param:
            ref_obj = json.loads(raw_param["string_param"])
        elif isinstance(raw_param, str):
            ref_obj = json.loads(raw_param)
    if not isinstance(ref_obj, dict):
        raise ValueError(
            "VLM rdma_ref response missing remote_ref / parameters.remote_tensor_ref"
        )

    datatype = str(emb_obj.get("datatype") or ref_obj.get("datatype", "BF16")).upper()
    raw_shape = emb_obj.get("shape") or ref_obj.get("shape")
    if not isinstance(raw_shape, list) or len(raw_shape) != 2:
        raise ValueError(
            f"Expected 2D [T, D] shape in rdma_ref response, got {raw_shape!r}"
        )
    shape = (int(raw_shape[0]), int(raw_shape[1]))

    ref = RemoteTensorRef(
        opaque_handle=str(ref_obj["opaque_handle"]),
        producer_instance_id=str(ref_obj.get("producer_instance_id", "")),
        producer_epoch=int(ref_obj.get("producer_epoch", 1)),
        control_endpoint=str(ref_obj["control_endpoint"]),
        data_endpoint=str(ref_obj.get("data_endpoint", "")),
        request_uid=str(ref_obj.get("request_uid", fallback_request_id)),
        attempt_id=str(ref_obj.get("attempt_id", "0")),
        tensor_key=str(ref_obj.get("tensor_key", "prompt_embed")),
        byte_length=int(ref_obj["byte_length"]),
        lease_ttl_ms=int(ref_obj.get("lease_ttl_ms", 60_000)),
    )
    return ref, shape, datatype


class MooncakeRefTransport(BinaryHttpTransport):
    """Phase-2 control-plane transport forwarding opaque RemoteTensorRef handles."""

    def _build_vlm_request_json(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        request_id: str,
        use_prompt_as_is: bool,
        trim_prefix_rows: int,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "encoding_format": "rdma_ref",
            "service_request_id": request_id,
        }
        if use_prompt_as_is:
            payload["use_prompt_as_is"] = True
        if trim_prefix_rows > 0:
            payload["trim_prefix_rows"] = trim_prefix_rows
        return payload

    def _parse_vlm_embedding(
        self,
        emb_entry: dict[str, Any],
        bin_view: memoryview,
        *,
        request_id: str,
        expected_hidden_dim: int | None,
        trim_prefix_rows: int,
    ) -> VLMEmbeddingResult:
        del trim_prefix_rows
        ref, shape, datatype = _parse_remote_ref_from_embed_item(
            emb_entry, fallback_request_id=request_id
        )
        handle = TensorHandle(
            spec=TensorSpec(
                name=ref.tensor_key or "prompt_embed",
                datatype=datatype,
                wire_ndim=2,
                hidden_dim=expected_hidden_dim,
            ),
            shape=shape,
            remote_ref=ref,
        )
        token_tags, token_ids = extract_vlm_metadata(emb_entry, bin_view)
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
        if not handle.is_remote:
            return pack_tensor_for_http(handle, binary_chunks, offset)
        assert handle.remote_ref is not None
        proto_params = {
            k: encode_proto_parameter(v) for k, v in handle.parameters.items()
        }
        proto_params["remote_tensor_ref"] = encode_proto_parameter(
            _remote_ref_to_json(handle.remote_ref, handle)
        )
        tensor_json = {
            "name": handle.spec.name,
            "datatype": handle.spec.datatype,
            "shape": list(handle.shape),
            "parameters": proto_params,
        }
        return tensor_json, offset
