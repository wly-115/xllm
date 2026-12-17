# Copyright 2025-2026 The xLLM Authors.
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

"""Qwen3-VL multimodal model (Python model executor target).

Architecture: ViT with deepstack feature extraction + Qwen3 LLM with
deepstack residual injection at the first N decoder layers.

Deepstack flow:
  pixel_values → ViT blocks → [intermediate layers 8,16,24] → deepstack_merger_list
                → main merger → cat([main, ds_0, ds_1, ds_2])
  → split into main + multiscale
  → main: masked_scatter into text embeds at image_token positions
  → multiscale: scattered into zero tensors → injected as residual at LLM layers 0,1,2
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import cast

import torch
import torch.nn as nn

from xllm.python import kernels
from xllm.python.layers import (
    ColumnParallelLinear,
    HiddenParallelEmbedding,
    RMSNorm,
    RotaryEmbedding,
)
from xllm.python.model_executor.cp_utils import cp_merge_rows, cp_shard_positions, cp_shard_rows
from xllm.python.model_executor.forward_context import ForwardContext, get_forward_context
from xllm.python.model_loader import (
    ParallelLoadContext,
    ScopedWeightLoader,
    load_causal_lm_weights,
)
from xllm.python.models.base import PyModelBase
from xllm.python.models.multimodal import (
    EncoderOutputs,
    EncoderTokenCounts,
    MultimodalData,
    MultimodalInputs,
    encode_batched_vision,
    merge_multimodal_embeddings,
)
from xllm.python.models.qwen3 import (
    Qwen3Config,
    Qwen3DecoderLayer,
)
from xllm.python.models.qwen3_vl_vision import (
    Qwen3VLVisionConfig,
    Qwen3VLVisionTransformer,
    load_qwen3_vl_vision_weights,
)

# ---------------------------------------------------------------------------
# mRoPE cos/sin cache (LLM)
# ---------------------------------------------------------------------------


def build_mrope_table(
    head_dim: int,
    max_position_embeddings: int,
    rope_theta: float,
    dtype: torch.dtype,
    device: torch.device | str,
) -> torch.Tensor:
    """Build the ``[max_pos, head_dim]`` = ``[cos_half | sin_half]`` cache.

    Consumed by ``torch_npu.npu_mrope`` (``cache_mode='default'``): the
    time/height/width section combination and the rotation are done by
    ``npu_mrope`` from ``positions [3, N]`` + ``mrope_section``, so — unlike a
    hand-rolled apply — no Python-side section slicing is needed. Mirrors
    Mirrors vllm-ascend's ``AscendMRotaryEmbedding`` usage. The caller passes
    ``rotary_mode='half'`` (NeoX ``rotate_half``) and ``cache_mode='interleave'``
    (interleaved cos/sin layout): ``mrope_interleaved`` governs how the T/H/W
    frequencies are arranged, which ``npu_mrope`` applies via ``mrope_section``
    + the interleaved cache; the Q/K rotation itself stays NeoX. Verified
    bit-identical to HF ``apply_rotary_pos_emb`` by
    ``tests/python/verify_qwen3_vl_mrope_vs_hf.py`` (maxdiff 0).
    """
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    t = torch.arange(max_position_embeddings, dtype=torch.float32, device=device)
    freqs = torch.outer(t, inv_freq)  # [max_pos, head_dim/2]
    cos_half = freqs.cos().to(dtype)
    sin_half = freqs.sin().to(dtype)
    return torch.cat([cos_half, sin_half], dim=-1).contiguous()


# ---------------------------------------------------------------------------
# LLM with deepstack injection
# ---------------------------------------------------------------------------


class Qwen3VLModel(nn.Module):
    """Qwen3 LLM extended with deepstack residual injection.

    After each of the first ``num_deepstacks`` decoder layers, the
    corresponding deepstack embedding is added to the hidden states.
    """

    def __init__(self, cfg: Qwen3Config, dtype: torch.dtype, device: torch.device) -> None:
        super().__init__()
        self.cfg = cfg
        tp = cfg.tp_size
        assert cfg.hidden_size % tp == 0
        self.embed_tokens = HiddenParallelEmbedding(
            cfg.vocab_size,
            cfg.hidden_size // tp,
            tp,
            dtype=dtype,
            device=device,
        )
        self.rotary = RotaryEmbedding(
            cfg.head_dim,
            cfg.max_position_embeddings,
            cfg.rope_theta,
            dtype=dtype,
            device=device,
        )
        self.head_dim = cfg.head_dim
        # mRoPE: build the concat [cos|sin] table when configured. Layout is
        # [max_pos, 2*head_dim] = [cos(freqs),cos(freqs) | sin(freqs),sin(freqs)],
        # matching C++ get_concat_rotary_embedding(head_dim, ...)
        # (rotary_embedding_util.cpp) so apply_sliced_mrope indexing is in-bounds.
        self.mrope_section = list(getattr(cfg, "mrope_section", []) or [])
        if self.mrope_section:
            self.register_buffer(
                "_mrope_cos_sin",
                build_mrope_table(
                    cfg.head_dim,
                    cfg.max_position_embeddings,
                    cfg.rope_theta,
                    dtype,
                    device,
                ),
                persistent=False,
            )
        self.layers = cast(
            Sequence[Qwen3DecoderLayer],
            nn.ModuleList([Qwen3DecoderLayer(cfg, i, dtype, device) for i in range(cfg.n_layers)]),
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)

    def _validate_cp_inputs(
        self,
        context: ForwardContext,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None,
    ) -> None:
        cp_context = context.cp_context
        metadata = context.metadata
        if context.layer_synchronizer is not None or self.cfg.layers_to_capture:
            raise NotImplementedError("Qwen3-VL CP does not support PD or auxiliary hidden capture")
        # The dense runner builds its plan from query lengths only, so checking
        # has_prefix alone would miss a cached prefix in the original metadata.
        q_lens = metadata.q_seq_lens_host
        kv_lens = metadata.kv_seq_lens_host
        if q_lens is None or kv_lens is None:
            raise ValueError("Qwen3-VL CP requires host query and KV sequence lengths")
        q_lengths = q_lens.tolist()
        if cp_context.has_prefix or q_lengths != kv_lens.tolist():
            raise NotImplementedError("Qwen3-VL CP does not support an existing KV prefix")
        total_global = cp_context.restore_index.numel()
        if hidden.shape[0] != total_global or sum(q_lengths) != total_global:
            raise ValueError("Qwen3-VL CP requires global, unsharded input embeddings")
        if (
            positions.dim() != 1 and not (positions.dim() == 2 and positions.shape[0] == 3 and self.mrope_section)
        ) or positions.shape[-1] != total_global:
            raise ValueError("Qwen3-VL CP positions must be global [T] or configured mRoPE [3, T]")
        if deepstack_input_embeds is not None:
            if len(deepstack_input_embeds) > len(self.layers):
                raise ValueError("Qwen3-VL CP has more DeepStack levels than decoder layers")
            if any(level.shape != hidden.shape for level in deepstack_input_embeds):
                raise ValueError("Qwen3-VL CP DeepStack embeddings must match global text rows")

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor:
        hidden, _ = self._forward_with_residual(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack_input_embeds,
            gather_residual=False,
        )
        return hidden

    def forward_with_residual(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None = None,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self._forward_with_residual(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack_input_embeds,
            gather_residual=True,
        )

    def _forward_with_residual(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None,
        gather_residual: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)

        positions = positions.to(torch.int64).contiguous()
        context = get_forward_context()
        cp_context = context.cp_context
        if cp_context is not None:
            self._validate_cp_inputs(context, hidden, positions, deepstack_input_embeds)
            # Fusion has already placed visual features in the global text
            # stream. Shard every stream with the same per-forward plan here;
            # the runner and vision tower continue to consume global inputs.
            hidden = cp_shard_rows(hidden, cp_context)
            positions = cp_shard_positions(positions, cp_context).contiguous()
            if deepstack_input_embeds is not None:
                deepstack_input_embeds = tuple(cp_shard_rows(level, cp_context) for level in deepstack_input_embeds)
        cos, sin = None, None
        mrope_sec: list[int] | None = None
        cos_sin_cache = self.rotary.cos_sin_cache
        # Prefill carries mRoPE positions [3, N] (time/height/width): the
        # attention applies torch_npu.npu_mrope with the [cos_half|sin_half]
        # table + mrope_section. Decode positions are collapsed to 1-D by
        # PyExecutorImpl (mRoPE == standard RoPE then) -> fused qk_norm+rope.
        if positions.dim() == 2 and self.mrope_section:
            cos_sin_cache = self._mrope_cos_sin
            mrope_sec = self.mrope_section
        else:
            cos, sin = self.rotary(positions)

        residual: torch.Tensor | None = None
        for i, layer in enumerate(self.layers):
            hidden, residual = layer(hidden, residual, positions, cos_sin_cache, cos, sin, mrope_sec)
            # Deepstack injection: add deepstack embeds after the first
            # N layers.
            if deepstack_input_embeds is not None and i < len(deepstack_input_embeds):
                hidden = hidden + deepstack_input_embeds[i]

        hidden, pre_norm_residual = self.norm(hidden, residual)
        if cp_context is not None:
            hidden = cp_merge_rows(hidden, cp_context)
            if gather_residual:
                pre_norm_residual = cp_merge_rows(pre_norm_residual, cp_context)
        return hidden, pre_norm_residual


# ---------------------------------------------------------------------------
# Top-level conditional generation model
# ---------------------------------------------------------------------------


class Qwen3VLForConditionalGeneration(PyModelBase):
    """Qwen3-VL top-level model: ViT + LLM + lm_head.

    The ``self.model`` attribute (required by ``PyModelBase``) is the
    :class:`Qwen3VLModel` LLM.  Vision encoding and embedding merge happen
    in :meth:`encode_multimodal` and :meth:`prepare_multimodal_inputs`, which are called
    before the runner drives ``self.model``.
    """

    cache_multimodal_embeddings = True

    model: Qwen3VLModel
    lm_head: ColumnParallelLinear

    def __init__(self, config: dict) -> None:
        super().__init__()

        # Parse configs. PyCausalLM hands us a FLAT ModelArgs dict (built by
        # build_config_dict via visit_properties): text fields are top-level
        # (hidden_size, n_layers, n_heads, tie_word_embeddings, tp_size, ...),
        # vision fields are "mm_"-prefixed, and mrope_section is
        # "rope_scaling_mrope_section". Both Qwen3Config.from_dict and
        # Qwen3VLVisionConfig.from_dict read this flat layout directly.
        vision_cfg = Qwen3VLVisionConfig.from_dict(config)
        text_cfg = Qwen3Config.from_dict(config)
        # Qwen3-VL uses multimodal RoPE (mRoPE): positions arrive as [3, N]
        # (time/height/width). Propagate mrope_section so the LLM can build the
        # mRoPE cos/sin table for prefill.
        rope_scaling = config.get("text_config", {}).get("rope_scaling", {}) or {}
        mrope_section = config.get("rope_scaling_mrope_section") or rope_scaling.get("mrope_section") or []
        text_cfg.mrope_section = list(mrope_section)

        dtype = self.resolve_dtype(config.get("dtype") or config.get("torch_dtype"))
        device = torch.device(config.get("device", "cuda"))
        self.dtype = dtype
        self.device = device

        self.vision_cfg = vision_cfg
        self.text_cfg = text_cfg

        # Deepstack parameters
        self.deepstack_num_level = len(vision_cfg.deepstack_visual_indexes)

        # Vision tower
        mode = config.get("vision_parallel_mode", os.getenv("XLLM_QWEN3_VL_VISION_PARALLEL"))
        if config.get("enable_mm_encoder_dp"):
            if mode is not None and mode != "dp":
                raise ValueError("enable_mm_encoder_dp requires vision_parallel_mode=dp")
            mode = "dp"
        self.vision_model = Qwen3VLVisionTransformer(
            vision_cfg,
            dtype=dtype,
            device=device,
            parallel_mode=mode if mode is not None else "replicated",
            parallel_rank=int(config.get("tp_rank", 0)),
            parallel_size=text_cfg.tp_size,
        )

        # LLM (self.model is required by PyModelBase / the executor runner)
        self.model = Qwen3VLModel(text_cfg, dtype=dtype, device=device)  # pyright: ignore[reportIncompatibleVariableOverride]

        # LM head
        tp = text_cfg.tp_size
        assert text_cfg.vocab_size % tp == 0
        self.lm_head = ColumnParallelLinear(  # pyright: ignore[reportIncompatibleVariableOverride]
            text_cfg.hidden_size,
            text_cfg.vocab_size // tp,
            tp,
            gather_output=True,
            dtype=dtype,
            device=device,
        )

    # ------------------------------------------------------------------
    # Connection logic: ViT → LLM
    # ------------------------------------------------------------------

    def encode(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        request_sizes: list[int] | None = None,
    ) -> torch.Tensor:
        """Stage 1: vision encode → image_embeds.

        Args:
            pixel_values: ``(total_patches, C*t*p*p)`` flattened patches.
            grid_thw: ``(num_images, 3)`` T/H/W per image.
            request_sizes: optional counts of contiguous items per request for encoder DP.

        Returns:
            ``image_embeds`` of shape
            ``(total_image_tokens, out_hidden_size * (1 + num_deepstacks))``.
        """
        pixel_values = pixel_values.to(dtype=self.vision_model.dtype, device=self.vision_model.device)
        grid_thw = grid_thw.to(dtype=torch.int32, device=self.vision_model.device)
        if request_sizes is not None:
            return self.vision_model(pixel_values, grid_thw, request_sizes=request_sizes)
        return self.vision_model(pixel_values, grid_thw)

    def encode_multimodal(self, data: MultimodalData, token_counts: EncoderTokenCounts) -> EncoderOutputs:
        return encode_batched_vision(self.encode, data, token_counts)

    def prepare_multimodal_inputs(self, input_ids: torch.Tensor, data: MultimodalData) -> MultimodalInputs:
        inputs_embeds = self.model.embed_tokens(input_ids)
        if not self.deepstack_num_level:
            return MultimodalInputs(merge_multimodal_embeddings(inputs_embeds, data))
        deepstack = tuple(torch.zeros_like(inputs_embeds) for _ in range(self.deepstack_num_level))
        merge_multimodal_embeddings(inputs_embeds, data, deepstack)
        return MultimodalInputs(inputs_embeds, deepstack)

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def load_weights(self, state_dicts: list, tp_rank: int, tp_size: int) -> None:
        """Load ViT + LLM + lm_head weights from a HuggingFace Qwen3-VL checkpoint.

        Key layout: ``model.visual.*`` -> ``vision_model.*``,
        ``model.language_model.*`` -> ``model.*``, ``lm_head.*`` -> ``lm_head.*``.
        """
        self._load_vision_weights(ScopedWeightLoader(state_dicts, src_prefixes=("model.visual.",)))
        all_weights = ScopedWeightLoader(state_dicts, src_prefixes=("model.language_model.", "model.", ""))
        load_causal_lm_weights(
            self.model,
            self.lm_head.weight,
            all_weights,
            ParallelLoadContext(tp_rank, tp_size),
            tie_word_embeddings=self.text_cfg.tie_word_embeddings,
        )

    def _load_vision_weights(self, weights: ScopedWeightLoader) -> None:
        load_qwen3_vl_vision_weights(
            self.vision_model,
            weights,
            depth=self.vision_cfg.depth,
            deepstack_levels=len(self.vision_cfg.deepstack_visual_indexes),
        )
