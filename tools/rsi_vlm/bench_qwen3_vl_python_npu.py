#!/usr/bin/env python3
# Copyright 2026 The xLLM Authors.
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

"""Deterministic direct-NPU multi-scenario benchmark for Python Qwen3-VL.

Runs real Qwen3-VL-8B-Instruct weights directly on idle Ascend 910 NPU dies
across four deterministic scenarios (high-res single image, skewed multi-image,
balanced multi-image, and multi-clip video), measuring end-to-end ViT +
multimodal merge + LLM prefill + 3 decode steps latency (ms) and exporting
visual embeddings, DeepStack features, and prefill/decode logits to a ``.pt``
artifact for numerical regression verification.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import socket
import sys
import time
from types import SimpleNamespace
from typing import Any

# Default to verified idle NPU dies (NPU 5 & NPU 6, Phy-ID 10,11,12,13) before
# importing torch / torch_npu so device visibility is fixed cleanly.
os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "10,11,12,13")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import torch.multiprocessing as mp  # noqa: E402

from scripts.logger import logger  # noqa: E402


@dataclass(frozen=True)
class _ScenarioSpec:
    name: str
    modality: str
    grids: tuple[tuple[int, int, int], ...]
    text_tokens: int
    decode_steps: int
    seed: int


_SCENARIOS: tuple[_ScenarioSpec, ...] = (
    _ScenarioSpec(
        name="hd_image",
        modality="image",
        grids=((1, 96, 96),),
        text_tokens=256,
        decode_steps=3,
        seed=101,
    ),
    _ScenarioSpec(
        name="skew_multi_image",
        modality="image",
        grids=((1, 96, 96), (1, 16, 16), (1, 16, 16), (1, 16, 16)),
        text_tokens=256,
        decode_steps=3,
        seed=202,
    ),
    _ScenarioSpec(
        name="balanced_multi_image",
        modality="image",
        grids=((1, 48, 48), (1, 48, 48), (1, 48, 48), (1, 48, 48)),
        text_tokens=256,
        decode_steps=3,
        seed=303,
    ),
    _ScenarioSpec(
        name="video_clips",
        modality="video",
        grids=((4, 48, 48), (4, 32, 32)),
        text_tokens=256,
        decode_steps=3,
        seed=404,
    ),
)

_BLOCK_SIZE = 128
_NUM_KV_BLOCKS = 64
_PREFIX_TEXT_TOKENS = 16
_XLLM_OPS_LIB: Any = None


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _register_xllm_ops_if_needed() -> None:
    global _XLLM_OPS_LIB
    if _XLLM_OPS_LIB is not None or hasattr(torch.ops.xllm_ops, "rms_norm"):
        return
    import torch_npu

    lib = torch.library.Library("xllm_ops", "DEF")
    _XLLM_OPS_LIB = lib
    schemas = (
        "rms_norm(Tensor input, Tensor weight, float eps) -> Tensor",
        "fused_add_rms_norm(Tensor(a!) input, Tensor(b!) residual, Tensor weight, float eps) -> (Tensor, Tensor)",
        "fused_add_gemma_rms_norm(Tensor input, Tensor residual, Tensor weight, float eps) -> (Tensor, Tensor)",
        "rms_norm_cast_va(Tensor x, Tensor gamma, float eps) -> (Tensor, Tensor)",
        "rms_norm_dynamic_quant(Tensor input, Tensor weight, float eps) -> (Tensor, Tensor)",
        "silu_and_mul(Tensor input) -> Tensor",
        "reshape_paged_cache(Tensor slot_mapping, Tensor(c!) keys, Tensor(d!) values, Tensor(a!) key_cache, Tensor(b!) value_cache) -> Tensor",
        (
            "update_decode_graph_metadata(Tensor tokens, Tensor positions, Tensor slot_mapping, "
            "Tensor kv_seq_lens, Tensor paged_kv_indptr, Tensor paged_kv_indices, Tensor paged_kv_last_page_len, "
            "Tensor(a!) dst_tokens, Tensor(b!) dst_positions, Tensor(c!) dst_slot_mapping, "
            "Tensor(d!) dst_kv_seq_lens, Tensor(e!) dst_kv_seq_lens_delta, "
            "Tensor(f!) dst_paged_kv_indptr, Tensor(g!) dst_paged_kv_indices, Tensor(h!) dst_paged_kv_last_page_len, "
            "int padded_num_tokens) -> Tensor"
        ),
        "supports_sparse_flash_mla_swa() -> bool",
        (
            "sparse_flash_mla_swa_metadata(Tensor cu_seqlens_q, Tensor kv_seq_lens, Tensor ori_block_table, "
            "int max_kv_len, int num_heads, int page_size, int visible_window) -> (Tensor, Tensor, Tensor)"
        ),
        (
            "sparse_flash_mla_swa(Tensor q, Tensor ori_kv, Tensor ori_block_table, Tensor cu_seqlens_q, "
            "Tensor kv_seq_lens, Tensor ori_sparse_indices, Tensor ori_topk_length, Tensor? sinks, Tensor metadata) -> Tensor"
        ),
    )
    for schema in schemas:
        lib.define(schema)

    def _rms_norm_impl(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        return torch_npu.npu_rms_norm(x.contiguous(), w, epsilon=eps)[0]

    def _fused_add_rms_norm_impl(
        x: torch.Tensor,
        r: torch.Tensor,
        w: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        y, _, r_out = torch_npu.npu_add_rms_norm(x, r, w, eps)
        return y, r_out

    def _silu_and_mul_impl(x: torch.Tensor) -> torch.Tensor:
        return torch_npu.npu_swiglu(x, dim=-1)

    def _reshape_paged_cache_impl(
        slot_mapping: torch.Tensor,
        keys: torch.Tensor,
        values: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
    ) -> torch.Tensor:
        torch_npu._npu_reshape_and_cache(keys, values, key_cache, value_cache, slot_mapping)
        return key_cache

    lib.impl("rms_norm", _rms_norm_impl, "PrivateUse1")
    lib.impl("fused_add_rms_norm", _fused_add_rms_norm_impl, "PrivateUse1")
    lib.impl("silu_and_mul", _silu_and_mul_impl, "PrivateUse1")
    lib.impl("reshape_paged_cache", _reshape_paged_cache_impl, "PrivateUse1")


class _SafetensorsLoader:
    def __init__(self, model_dir: Path) -> None:
        from safetensors import safe_open

        self._handles = [
            safe_open(str(path), framework="pt", device="cpu")
            for path in sorted(model_dir.glob("*.safetensors"))
        ]
        if not self._handles:
            raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
        self._key_map: dict[str, Any] = {}
        for handle in self._handles:
            for key in handle.keys():
                self._key_map[key] = handle

    def has(self, name: str) -> bool:
        return name in self._key_map

    def get_tensor(self, name: str) -> torch.Tensor:
        return self._key_map[name].get_tensor(name)


def _build_model_config(model_dir: Path, rank: int, world_size: int) -> dict[str, Any]:
    hf = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tc = hf["text_config"]
    vc = hf["vision_config"]
    return {
        "model_type": "qwen3_vl",
        "hidden_size": tc["hidden_size"],
        "n_layers": tc["num_hidden_layers"],
        "n_heads": tc["num_attention_heads"],
        "n_kv_heads": tc["num_key_value_heads"],
        "head_dim": tc["head_dim"],
        "intermediate_size": tc["intermediate_size"],
        "rms_norm_eps": tc["rms_norm_eps"],
        "rope_theta": tc["rope_theta"],
        "max_position_embeddings": tc["max_position_embeddings"],
        "vocab_size": tc["vocab_size"],
        "tie_word_embeddings": hf.get("tie_word_embeddings", False),
        "rope_scaling_mrope_section": tc["rope_scaling"]["mrope_section"],
        "tp_size": world_size,
        "tp_rank": rank,
        "dtype": "bfloat16",
        "device": f"npu:{rank}",
        "mm_deepstack_visual_indexes": vc["deepstack_visual_indexes"],
        "mm_num_hidden_layers": vc["depth"],
        "mm_hidden_size": vc["hidden_size"],
        "mm_num_attention_heads": vc["num_heads"],
        "mm_patch_size": vc["patch_size"],
        "mm_temporal_patch_size": vc["temporal_patch_size"],
        "mm_spatial_merge_size": vc["spatial_merge_size"],
        "mm_intermediate_size": vc["intermediate_size"],
        "mm_projection_dim": vc["out_hidden_size"],
        "mm_num_channels": vc["in_channels"],
        "mm_hidden_act": vc["hidden_act"],
        "mm_num_position_embeddings": vc["num_position_embeddings"],
        "mm_encoder_parallel_mode": "auto",
    }


def _build_mrope_positions(
    prefix_len: int,
    grids: tuple[tuple[int, int, int], ...],
    suffix_len: int,
    merge_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    """Builds exact 3D Qwen3-VL mRoPE positions ``[3, seq_len]`` and next decode pos."""
    t_list: list[int] = list(range(prefix_len))
    h_list: list[int] = list(range(prefix_len))
    w_list: list[int] = list(range(prefix_len))
    cursor = prefix_len
    for gt, gh, gw in grids:
        mh = gh // merge_size
        mw = gw // merge_size
        for ti in range(gt):
            for hi in range(mh):
                for wi in range(mw):
                    t_list.append(cursor + ti)
                    h_list.append(cursor + hi)
                    w_list.append(cursor + wi)
        cursor += max(gt, mh, mw)
    for idx in range(suffix_len):
        pos = cursor + idx
        t_list.append(pos)
        h_list.append(pos)
        w_list.append(pos)
    positions = torch.tensor([t_list, h_list, w_list], dtype=torch.int64, device=device)
    return positions.contiguous(), cursor + suffix_len


def _build_synthetic_patches(
    total_patches: int,
    patch_dim: int,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Creates realistic deterministic patches bounded in [-1, 1]."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.linspace(0.0, 4.0 * math.pi, total_patches, dtype=torch.float32).unsqueeze(1)
    dim_phase = torch.linspace(0.0, 2.0 * math.pi, patch_dim, dtype=torch.float32).unsqueeze(0)
    smooth = 0.35 * torch.sin(idx + dim_phase) + 0.15 * torch.cos(0.5 * idx - 2.0 * dim_phase)
    texture = 0.25 * torch.randn((total_patches, patch_dim), generator=gen, dtype=torch.float32)
    return (smooth + texture).clamp(-1.0, 1.0).to(device=device, dtype=dtype).contiguous()


def _make_prefill_meta(seq_len: int, device: torch.device) -> SimpleNamespace:
    return SimpleNamespace(
        slot_mapping=torch.arange(seq_len, dtype=torch.int32, device=device),
        paged_kv_indptr=None,
        paged_kv_indices=None,
        paged_kv_last_page_len=None,
        qo_indptr=None,
        q_cu_seq_lens=torch.tensor([0, seq_len], dtype=torch.int32, device=device),
        q_cu_seq_lens_host_values=[0, seq_len],
        kv_cu_seq_lens=None,
        kv_seq_lens_host=torch.tensor([seq_len], dtype=torch.int32, device="cpu"),
        kv_seq_lens_host_values=[seq_len],
        new_cache_slots_host_values=None,
        q_seq_lens_host=torch.tensor([seq_len], dtype=torch.int32, device="cpu"),
        paged_kv_indptr_host=None,
        paged_kv_last_page_len_host=None,
        block_table=None,
        kv_seq_lens=None,
        max_query_len=seq_len,
        max_seq_len=seq_len,
        multi_block_tables=(),
        is_prefill=True,
        is_chunked_prefill=False,
        is_mixed=False,
        is_spec_verify=False,
        use_dflash_proposal_attention=False,
        is_dummy=False,
        local_slot_mapping=None,
        kv_split_size=1,
        kv_split_rank=0,
        has_kv_shard=False,
    )


def _make_decode_meta(total_kv_len: int, slot: int, device: torch.device) -> SimpleNamespace:
    num_blocks = (total_kv_len + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    block_table = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)
    return SimpleNamespace(
        slot_mapping=torch.tensor([slot], dtype=torch.int32, device=device),
        paged_kv_indptr=None,
        paged_kv_indices=None,
        paged_kv_last_page_len=None,
        qo_indptr=None,
        q_cu_seq_lens=None,
        q_cu_seq_lens_host_values=None,
        kv_cu_seq_lens=None,
        kv_seq_lens_host=torch.tensor([total_kv_len], dtype=torch.int32, device="cpu"),
        kv_seq_lens_host_values=[total_kv_len],
        new_cache_slots_host_values=None,
        q_seq_lens_host=torch.tensor([1], dtype=torch.int32, device="cpu"),
        paged_kv_indptr_host=None,
        paged_kv_last_page_len_host=None,
        block_table=block_table,
        kv_seq_lens=torch.tensor([total_kv_len], dtype=torch.int32, device=device),
        max_query_len=1,
        max_seq_len=total_kv_len,
        multi_block_tables=(),
        is_prefill=False,
        is_chunked_prefill=False,
        is_mixed=False,
        is_spec_verify=False,
        use_dflash_proposal_attention=False,
        is_dummy=False,
        local_slot_mapping=None,
        kv_split_size=1,
        kv_split_rank=0,
        has_kv_shard=False,
    )


def _build_scenario_inputs(
    spec: _ScenarioSpec,
    patch_dim: int,
    merge_size: int,
    variant_seed_offset: int,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any]:
    total_patches = sum(gt * gh * gw for gt, gh, gw in spec.grids)
    merge_sq = merge_size * merge_size
    token_counts = [(gt * gh * gw) // merge_sq for gt, gh, gw in spec.grids]
    vis_tokens = sum(token_counts)
    suffix_tokens = spec.text_tokens - _PREFIX_TEXT_TOKENS
    seq_len = _PREFIX_TEXT_TOKENS + vis_tokens + suffix_tokens

    seed = spec.seed + variant_seed_offset
    patches = _build_synthetic_patches(total_patches, patch_dim, seed, dtype, device)
    grid_tensor = torch.tensor(spec.grids, dtype=torch.int32, device=device)

    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    input_ids = torch.randint(100, 30000, (seq_len,), generator=gen, dtype=torch.int64).to(device)
    mask = torch.zeros(seq_len, dtype=torch.bool, device=device)
    mask[_PREFIX_TEXT_TOKENS : _PREFIX_TEXT_TOKENS + vis_tokens] = True

    positions, decode_start_pos = _build_mrope_positions(
        _PREFIX_TEXT_TOKENS,
        spec.grids,
        suffix_tokens,
        merge_size,
        device,
    )

    if spec.modality == "image":
        enc_inputs = {"pixel_values": patches, "image_grid_thw": grid_tensor}
        emb_key, mask_key = "image|embedding", "image|mask"
    else:
        enc_inputs = {"pixel_values_videos": patches, "video_grid_thw": grid_tensor}
        emb_key, mask_key = "video|embedding", "video|mask"

    decode_steps_data = []
    for step in range(spec.decode_steps):
        decode_steps_data.append(
            (
                _make_decode_meta(seq_len + step + 1, seq_len + step, device),
                torch.tensor([decode_start_pos + step], dtype=torch.int64, device=device),
            )
        )

    return {
        "spec": spec,
        "enc_inputs": enc_inputs,
        "token_counts": {spec.modality: token_counts},
        "emb_key": emb_key,
        "mask_key": mask_key,
        "input_ids": input_ids,
        "mask": mask,
        "positions": positions,
        "prefill_meta": _make_prefill_meta(seq_len, device),
        "selected_indices": torch.tensor([seq_len - 1], dtype=torch.int64, device=device),
        "decode_steps": decode_steps_data,
    }


def _execute_scenario(
    model: Any,
    backend: Any,
    kv_caches: list[Any],
    device: torch.device,
    out_hidden_size: int,
    item: dict[str, Any],
    *,
    capture_outputs: bool = False,
    profile_stages: bool = False,
) -> tuple[dict[str, torch.Tensor] | None, dict[str, float] | None]:
    from xllm.python.model_executor.forward_context import ForwardContext, forward_context

    t0 = time.perf_counter() if profile_stages else 0.0
    enc_out = model.encode_multimodal(item["enc_inputs"], item["token_counts"])
    merged_emb = torch.cat(enc_out[item["emb_key"]], dim=0)
    if profile_stages:
        torch.npu.synchronize()
        t_vit = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
    else:
        t_vit = 0.0

    mm_inputs = model.prepare_multimodal_inputs(
        item["input_ids"],
        {item["emb_key"]: merged_emb, item["mask_key"]: item["mask"]},
    )
    if profile_stages:
        torch.npu.synchronize()
        t_merge = (time.perf_counter() - t1) * 1000.0
        t2 = time.perf_counter()
    else:
        t_merge = 0.0

    prefill_meta = item["prefill_meta"]
    backend.prepare(prefill_meta, graph_mode=False)
    ctx = ForwardContext(
        attention_backend=backend,
        device=device,
        metadata=prefill_meta,
        layer_caches=kv_caches,
    )
    with forward_context(ctx):
        hidden = model.model(item["input_ids"], item["positions"], **mm_inputs.forward_kwargs())
        prefill_logits = model.compute_logits(hidden, item["selected_indices"])
    if profile_stages:
        torch.npu.synchronize()
        t_prefill = (time.perf_counter() - t2) * 1000.0
        t3 = time.perf_counter()
    else:
        t_prefill = 0.0

    decode_logits_list: list[torch.Tensor] = []
    cur_ids = prefill_logits.argmax(dim=-1)
    for d_meta, d_pos in item["decode_steps"]:
        backend.prepare(d_meta, graph_mode=False)
        d_ctx = ForwardContext(
            attention_backend=backend,
            device=device,
            metadata=d_meta,
            layer_caches=kv_caches,
        )
        with forward_context(d_ctx):
            d_hid = model.model(cur_ids, d_pos)
            d_logits = model.compute_logits(d_hid, None)
        cur_ids = d_logits.argmax(dim=-1)
        if capture_outputs:
            decode_logits_list.append(d_logits.detach().clone())

    if profile_stages:
        torch.npu.synchronize()
        t_decode = (time.perf_counter() - t3) * 1000.0
        stage_times = {
            "vit_ms": t_vit,
            "merge_ms": t_merge,
            "prefill_ms": t_prefill,
            "decode_ms": t_decode,
        }
    else:
        stage_times = None

    if not capture_outputs:
        return None, stage_times

    spec: _ScenarioSpec = item["spec"]
    prefix = spec.name
    tensors = {
        f"{prefix}_vit_main": merged_emb[:, :out_hidden_size].detach().clone(),
        f"{prefix}_deepstack": merged_emb[:, out_hidden_size:].detach().clone(),
        f"{prefix}_prefill_logits": prefill_logits.detach().clone(),
        f"{prefix}_decode_logits": torch.cat(decode_logits_list, dim=0).detach(),
    }
    return tensors, stage_times


def _worker(
    rank: int,
    world_size: int,
    port: int,
    args_dict: dict[str, Any],
) -> None:
    import torch_npu

    torch.npu.set_device(rank)
    device = torch.device(f"npu:{rank}")

    _register_xllm_ops_if_needed()

    import xllm.python as xpy

    xpy.initialize_runtime()

    from xllm.python import distributed
    from xllm.python.attention.backend import LayerCache
    from xllm.python.attention.npu_paged_attention import NpuPagedAttentionBackend
    from xllm.python.models.qwen3_vl import Qwen3VLForConditionalGeneration

    t_init_start = time.perf_counter()
    distributed.init_tp_group("127.0.0.1", port, rank, world_size, f"npu:{rank}", rank, world_size, 0)

    model_dir = Path(args_dict["model"])
    cfg = _build_model_config(model_dir, rank, world_size)
    model = Qwen3VLForConditionalGeneration(cfg)
    loader = _SafetensorsLoader(model_dir)
    model.load_weights([loader], rank, world_size)
    model.eval()
    del loader

    if hasattr(model, "profile_vision_encoder"):
        model.profile_vision_encoder()

    first_attn = model.model.layers[0].self_attn.attn
    backend = NpuPagedAttentionBackend(
        num_heads=first_attn.num_heads,
        num_kv_heads=first_attn.num_kv_heads,
        head_dim=first_attn.head_dim,
        scale=first_attn.scale,
        sliding_window=0,
        is_mla=False,
        device=device,
        dtype=torch.bfloat16,
    )
    kv_caches = [
        LayerCache(
            key=torch.empty(
                _NUM_KV_BLOCKS,
                _BLOCK_SIZE,
                first_attn.num_kv_heads,
                first_attn.head_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
            value=torch.empty(
                _NUM_KV_BLOCKS,
                _BLOCK_SIZE,
                first_attn.num_kv_heads,
                first_attn.head_dim,
                dtype=torch.bfloat16,
                device=device,
            ),
        )
        for _ in range(cfg["n_layers"])
    ]
    backend.bind_kv_caches(kv_caches)

    patch_dim = cfg["mm_num_channels"] * cfg["mm_temporal_patch_size"] * cfg["mm_patch_size"] ** 2
    merge_size = cfg["mm_spatial_merge_size"]
    out_hidden_size = cfg["mm_projection_dim"]

    # Build canonical inputs (bench_idx == 0) and alternating variant (warmup & bench_idx > 0)
    # so cross-run value memoization is prevented while run 0 remains bit-deterministic.
    canonical_suite = [
        _build_scenario_inputs(spec, patch_dim, merge_size, 0, torch.bfloat16, device)
        for spec in _SCENARIOS
    ]
    variant_suite = [
        _build_scenario_inputs(spec, patch_dim, merge_size, 1000, torch.bfloat16, device)
        for spec in _SCENARIOS
    ]

    torch.npu.synchronize()
    dist.barrier()
    init_ms = (time.perf_counter() - t_init_start) * 1000.0

    latencies_ms: list[float] = []
    saved_tensors: dict[str, torch.Tensor] = {}

    with torch.inference_mode():
        for _ in range(args_dict["warmup"]):
            dist.barrier()
            for item in variant_suite:
                _execute_scenario(model, backend, kv_caches, device, out_hidden_size, item)
            torch.npu.synchronize()
            dist.barrier()

        for bench_idx in range(args_dict["runs"]):
            suite = canonical_suite if bench_idx == 0 else (variant_suite if bench_idx % 2 == 1 else canonical_suite)
            capture = (bench_idx == 0) and (rank == 0)
            dist.barrier()
            t0 = time.perf_counter()
            for item in suite:
                tensors, _ = _execute_scenario(
                    model,
                    backend,
                    kv_caches,
                    device,
                    out_hidden_size,
                    item,
                    capture_outputs=capture,
                    profile_stages=False,
                )
                if capture and tensors is not None:
                    saved_tensors.update(tensors)
            torch.npu.synchronize()
            dist.barrier()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        stage_summary: dict[str, dict[str, float]] = {}
        if args_dict["profile_stages"]:
            for item in canonical_suite:
                spec: _ScenarioSpec = item["spec"]
                _, stage_times = _execute_scenario(
                    model,
                    backend,
                    kv_caches,
                    device,
                    out_hidden_size,
                    item,
                    capture_outputs=False,
                    profile_stages=True,
                )
                if rank == 0 and stage_times is not None:
                    stage_summary[spec.name] = stage_times

    if rank == 0:
        cpu_tensors: dict[str, torch.Tensor] = {}
        for key, tensor in saved_tensors.items():
            cpu_t = tensor.cpu().contiguous()
            if cpu_t.numel() == 0 or not torch.isfinite(cpu_t).all():
                raise RuntimeError(f"Invalid output tensor {key}: shape={tuple(cpu_t.shape)}")
            cpu_tensors[key] = cpu_t

        output_path = Path(args_dict["output"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cpu_tensors, str(output_path))

        sorted_lat = sorted(latencies_ms)
        p50_ms = sorted_lat[len(sorted_lat) // 2]
        metrics = {
            "ok": True,
            "init_ms": init_ms,
            "latencies_ms": latencies_ms,
            "p50_ms": p50_ms,
            "stage_breakdown_ms": stage_summary,
        }
        metrics_path = Path(args_dict["metrics_json"])
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

        logger.info(f"Qwen3-VL direct NPU benchmark P50={p50_ms:.2f}ms init={init_ms:.1f}ms runs={latencies_ms}")
        for name, st in stage_summary.items():
            total_s = st["vit_ms"] + st["merge_ms"] + st["prefill_ms"] + st["decode_ms"]
            logger.info(
                f"STAGE[{name}]: vit={st['vit_ms']:.2f}ms merge={st['merge_ms']:.2f}ms "
                f"prefill={st['prefill_ms']:.2f}ms decode3={st['decode_ms']:.2f}ms sum={total_s:.2f}ms"
            )
        if stage_summary:
            tot_vit = sum(v["vit_ms"] for v in stage_summary.values())
            tot_merge = sum(v["merge_ms"] for v in stage_summary.values())
            tot_prefill = sum(v["prefill_ms"] for v in stage_summary.values())
            tot_decode = sum(v["decode_ms"] for v in stage_summary.values())
            logger.info(
                f"STAGE_TOTAL: vit={tot_vit:.2f}ms merge={tot_merge:.2f}ms "
                f"prefill={tot_prefill:.2f}ms decode={tot_decode:.2f}ms"
            )

    dist.destroy_process_group()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct NPU benchmark for Python Qwen3-VL.")
    parser.add_argument(
        "--model",
        type=str,
        default="/mnt/cfs/9n-das-admin/llm_models/Qwen3-VL-8B-Instruct",
        help="Path to local Qwen3-VL model weights.",
    )
    parser.add_argument(
        "--inputs-dir",
        type=str,
        default="",
        help="Optional inputs directory (unused; deterministic suite generated internally).",
    )
    parser.add_argument("--output", type=str, required=True, help="Output .pt tensor artifact path.")
    parser.add_argument("--metrics-json", type=str, required=True, help="Output JSON metrics path.")
    parser.add_argument("--warmup", type=int, default=2, help="Number of warmup iterations.")
    parser.add_argument("--runs", type=int, default=5, help="Number of measured benchmark runs.")
    parser.add_argument("--world-size", type=int, default=4, help="Number of NPU worker processes.")
    parser.add_argument(
        "--no-profile-stages",
        action="store_true",
        help="Disable post-benchmark stage breakdown profiling pass.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    port = _find_free_port()
    args_dict = {
        "model": args.model,
        "output": args.output,
        "metrics_json": args.metrics_json,
        "warmup": args.warmup,
        "runs": args.runs,
        "profile_stages": not args.no_profile_stages,
    }
    mp.spawn(_worker, args=(args.world_size, port, args_dict), nprocs=args.world_size, join=True)


if __name__ == "__main__":
    main()
