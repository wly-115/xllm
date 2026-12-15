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

from collections.abc import Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, cast
import weakref

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from xllm.python import distributed, kernels
from xllm.python.kernels_npu.linear import prepare_weights_nz
from xllm.python.kernels_npu.triton.interleaved_mrope_gather import gather_interleaved_mrope
from xllm.python.kernels_npu.triton.merge_multimodal import merge_multimodal_deepstack3
from xllm.python.kernels_npu.triton.vision_rotary_pad import vision_qkv_rotary_pad
from xllm.python.layers import (
    ColumnParallelLinear,
    HiddenParallelEmbedding,
    RMSNorm,
    RotaryEmbedding,
)
from xllm.python.model_executor.cp_utils import cp_merge_rows, cp_shard_positions, cp_shard_rows
from xllm.python.model_executor.forward_context import (
    AclGraphCaptureContext,
    AclGraphExecutionState,
    ForwardContext,
    forward_context,
    get_forward_context,
)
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

# ---------------------------------------------------------------------------
# Vision config
# ---------------------------------------------------------------------------


@dataclass
class Qwen3VLVisionConfig:
    """Configuration for the Qwen3-VL vision tower."""

    deepstack_visual_indexes: list[int] = field(default_factory=lambda: [8, 16, 24])
    depth: int = 27
    hidden_size: int = 1152
    num_heads: int = 16
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    intermediate_size: int = 4304
    out_hidden_size: int = 5120
    in_channels: int = 3
    hidden_act: str = "gelu_pytorch_tanh"
    num_position_embeddings: int = 2304

    @classmethod
    def from_dict(cls, d: dict) -> Qwen3VLVisionConfig:
        def pick(*keys: str, default: Any = None) -> Any:
            for k in keys:
                if k in d and d[k] is not None:
                    return d[k]
            return default

        # PyCausalLM passes a flat ModelArgs dict (per REGISTER_MODEL_ARGS in
        # models/vlm/qwen3_vl.h): vision fields carry the ``mm_`` prefix. Fall
        # back to the nested HF ``vision_config.*`` layout for standalone tests.
        return cls(
            deepstack_visual_indexes=list(
                pick(
                    "mm_deepstack_visual_indexes",
                    "deepstack_visual_indexes",
                    default=[8, 16, 24],
                )
            ),
            depth=int(pick("mm_num_hidden_layers", "depth", default=27)),
            hidden_size=int(pick("mm_hidden_size", "hidden_size", default=1152)),
            num_heads=int(pick("mm_num_attention_heads", "num_heads", default=16)),
            patch_size=int(pick("mm_patch_size", "patch_size", default=16)),
            temporal_patch_size=int(pick("mm_temporal_patch_size", "temporal_patch_size", default=2)),
            spatial_merge_size=int(pick("mm_spatial_merge_size", "spatial_merge_size", default=2)),
            intermediate_size=int(pick("mm_intermediate_size", "intermediate_size", default=4304)),
            out_hidden_size=int(pick("mm_projection_dim", "out_hidden_size", default=5120)),
            in_channels=int(pick("mm_num_channels", "in_channels", default=3)),
            hidden_act=str(pick("mm_hidden_act", "hidden_act", default="gelu_pytorch_tanh")),
            num_position_embeddings=int(
                pick(
                    "mm_num_position_embeddings",
                    "num_position_embeddings",
                    default=2304,
                )
            ),
        )


# ---------------------------------------------------------------------------
# Shared vision-tower weight loading
# ---------------------------------------------------------------------------

# Checkpoint tensors of one vision block / merger; the two maps differ only in
# ``patch_embed`` carrying an extra ".proj" on the checkpoint side.
_VISION_BLOCK_TENSORS: tuple[str, ...] = (
    "norm1.weight",
    "norm1.bias",
    "norm2.weight",
    "norm2.bias",
    "attn.qkv.weight",
    "attn.qkv.bias",
    "attn.proj.weight",
    "attn.proj.bias",
    "mlp.linear_fc1.weight",
    "mlp.linear_fc1.bias",
    "mlp.linear_fc2.weight",
    "mlp.linear_fc2.bias",
)
_VISION_MERGER_TENSORS: tuple[str, ...] = (
    "norm.weight",
    "norm.bias",
    "linear_fc1.weight",
    "linear_fc1.bias",
    "linear_fc2.weight",
    "linear_fc2.bias",
)


def load_qwen3_vl_vision_weights(
    vision_model: nn.Module,
    weights: ScopedWeightLoader,
    *,
    depth: int,
    deepstack_levels: int,
) -> None:
    """Load a Qwen3-VL vision tower; replicated across ranks, no TP sharding.

    The key layout belongs to ``Qwen3VLVisionTransformer``, so every host that
    reuses that module shares this table. ``deepstack_levels`` is 0 for hosts
    whose checkpoint carries no DeepStack mergers (Qwen3.5).
    """
    params: dict[str, torch.Tensor] = dict(vision_model.named_parameters())

    def copy(param_name: str, ckpt_name: str | None = None) -> None:
        source = ckpt_name or param_name
        if not weights.has(source):
            raise KeyError(f"checkpoint is missing vision tensor {source!r} required by parameter {param_name!r}")
        weights.load_tensor(params[param_name], source)

    copy("patch_embed.weight", "patch_embed.proj.weight")
    copy("patch_embed.bias", "patch_embed.proj.bias")
    copy("pos_embed.weight")

    for i in range(depth):
        for name in _VISION_BLOCK_TENSORS:
            copy(f"blocks.{i}.{name}")
    for name in _VISION_MERGER_TENSORS:
        copy(f"merger.{name}")
    for i in range(deepstack_levels):
        for name in _VISION_MERGER_TENSORS:
            copy(f"deepstack_merger_list.{i}.{name}")


# ---------------------------------------------------------------------------
# Vision rotary position embedding helpers
# ---------------------------------------------------------------------------


class Qwen3VLVisionRotaryEmbedding(nn.Module):
    """Pre-computed cos/sin cache for the 2-D vision rotary.

    Uses ``partial_rotary_factor = 0.5`` (only the first ``head_dim // 2``
    dimensions of each head are rotated).  The rotary dimension is further
    split into two halves: the first half encodes the *height* position and
    the second half encodes the *width* position (2-D rotary).
    """

    cos_cache: torch.Tensor
    sin_cache: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        max_position: int = 8192,
        theta: float = 10000.0,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.rotary_dim = head_dim // 2  # partial_rotary_factor = 0.5
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, self.rotary_dim, 2, dtype=torch.float32, device=device) / self.rotary_dim)
        )
        t = torch.arange(max_position, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)  # (max_position, rotary_dim // 2)
        cos = freqs.cos()
        sin = freqs.sin()
        if dtype is not None:
            cos = cos.to(dtype)
            sin = sin.to(dtype)
        self.register_buffer("cos_cache", cos.contiguous(), persistent=False)
        self.register_buffer("sin_cache", sin.contiguous(), persistent=False)

    def forward(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Index the cache by 2-D position ids.

        Args:
            pos_ids: ``(total_tokens, 2)`` — (h_pos, w_pos) per token.

        Returns:
            ``(cos, sin)`` each of shape ``(total_tokens, rotary_dim)``.
        """
        # cos_cache[pos_ids]: (total_tokens, 2, rotary_dim // 2)
        # flatten(1):        (total_tokens, rotary_dim)
        cos = self.cos_cache[pos_ids].flatten(1)
        sin = self.sin_cache[pos_ids].flatten(1)
        return cos, sin


def _apply_vision_rotary_packed(
    qkv: torch.Tensor,
    cos_full: torch.Tensor,
    sin_full: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply 2D rotary to packed Q and K in one fused kernel call."""
    seq_length, _, heads, head_dim = qkv.shape
    qk = qkv[:, :2].reshape(1, seq_length, 2 * heads, head_dim).contiguous()
    if qk.device.type == "npu":
        import torch_npu

        qk_rot = torch_npu.npu_rotary_mul(qk, cos_full, sin_full)
        q, k = qk_rot.reshape(seq_length, 2, heads, head_dim).unbind(dim=1)
        return q, k, qkv[:, 2]
    q, k = qk.reshape(seq_length, 2, heads, head_dim).unbind(dim=1)
    q_embed, k_embed = _apply_vision_rotary(q, k, cos_full, sin_full)
    return q_embed, k_embed, qkv[:, 2]


def _apply_vision_rotary(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_full: torch.Tensor,
    sin_full: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the 2-D vision rotary to Q and K over the FULL head_dim (fused).

    ``cos_full``/``sin_full`` are the pre-expanded ``(1, T, 1, head_dim)`` neox
    tables — the half-width cos/sin (``[h || w]`` frequencies) duplicated via
    ``cat((cos, cos))`` exactly as HF ``Qwen3VLVisionTransformer`` builds
    ``emb = cat((rotary_pos_emb, rotary_pos_emb))`` (modeling_qwen3_vl.py:790),
    then a full ``head_dim`` rotation. Expansion is done ONCE for all 27 layers
    in :meth:`Qwen3VLVisionTransformer.forward` (the table is identical across
    layers), avoiding a per-layer ``cat``+``reshape`` on the same inputs.

    One fused ``torch_npu.npu_rotary_mul`` call per tensor (``rotary_mode``
    defaults to ``'half'`` = neox), mirroring vllm-ascend's
    ``AscendApplyRotaryEmb``. Bit-identical to HF
    ``apply_rotary_pos_emb_vision`` (CPU-verified, maxdiff 0.0).

    Args:
        q, k: ``(total_tokens, num_heads, head_dim)``.
        cos_full, sin_full: ``(1, total_tokens, 1, head_dim)``.
    """
    q_embed = kernels.vision_rotary_mul(q, cos_full, sin_full)
    k_embed = kernels.vision_rotary_mul(k, cos_full, sin_full)
    return q_embed, k_embed


# ---------------------------------------------------------------------------
# Vision building blocks
# ---------------------------------------------------------------------------


class Qwen3VLVisionPatchMerger(nn.Module):
    """Patch merger: norm → reshape → linear_fc1 → GELU → linear_fc2.

    When ``use_postshuffle_norm`` is ``False`` (main merger), the LayerNorm
    is applied *before* the spatial-merge reshape (per-patch norm).
    When ``True`` (deepstack mergers), the norm is applied *after* the
    reshape (per-merge-group norm).
    """

    def __init__(
        self,
        d_model: int,
        context_dim: int,
        spatial_merge_size: int = 2,
        use_postshuffle_norm: bool = False,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm

        norm_dim = self.hidden_size if use_postshuffle_norm else context_dim
        self.norm = nn.LayerNorm(norm_dim, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        # Exact GELU (erf), matching HF/vllm Qwen3VLVisionPatchMerger — NOT the
        # tanh approximation the ViT MLP uses (gelu_pytorch_tanh).
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, d_model, bias=True)
        if dtype is not None and device is not None:
            self.to(dtype=dtype, device=device)

    def forward(self, x: torch.Tensor, min_rows: int = 0) -> torch.Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(x.view(-1, self.hidden_size))
        else:
            x = self.norm(x).view(-1, self.hidden_size)
        orig_rows = x.shape[0]
        if min_rows > orig_rows:
            x = F.pad(x, (0, 0, 0, min_rows - orig_rows), value=0)
        x = self.linear_fc1(x)
        x = self.act_fn(x)
        x = self.linear_fc2(x)
        return x[:orig_rows] if min_rows > orig_rows else x


# npu_fusion_attention natively supports head_dim in {64, 128, ...}. Qwen3-VL
# ViT head_dim is 72, so q/k/v are padded to 128 then sliced back. Mirrors
# vllm-ascend's AscendMMEncoderAttention (MIN_PAD_SIZE/MAX_PAD_SIZE).
_MIN_FUSED_HEAD_DIM = 64
_MAX_FUSED_HEAD_DIM = 128


class Qwen3VLVisionAttention(nn.Module):
    """ViT attention: 2-D rotary + fused varlen flash attention.

    All frames run in a single ``torch_npu.npu_fusion_attention`` varlen call
    (TND layout, ``actual_seq_qlen`` = cumulative per-frame lengths from
    ``cu_seqlens``), mirroring vllm-ascend's ``AscendMMEncoderAttention``.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scaling = self.head_dim**-0.5
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=True)
        # head_dim 72 is not a native npu_fusion_attention size: pad to 128.
        self.pad_to_max = self.head_dim > _MIN_FUSED_HEAD_DIM and self.head_dim < _MAX_FUSED_HEAD_DIM
        self._qkv_shard_meta: tuple[int, int, int] | None = None
        self._qkv_shard_w: torch.Tensor | None = None
        self._qkv_shard_b: torch.Tensor | None = None
        self._qkv_perm_meta: tuple[int, int] | None = None
        self._qkv_perm_w: torch.Tensor | None = None
        self._qkv_perm_b: torch.Tensor | None = None
        if dtype is not None and device is not None:
            self.to(dtype=dtype, device=device)

    def _get_qkv_shard(self, head_rank: int, head_world: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight_ver = self.qkv.weight._version
        meta = (head_rank, head_world, weight_ver)
        if self._qkv_shard_meta != meta or self._qkv_shard_w is None:
            local_heads = self.num_heads // head_world
            h_start = head_rank * local_heads
            h_end = h_start + local_heads
            w_shard = (
                self.qkv.weight.view(3, self.num_heads, self.head_dim, self.hidden_size)[:, h_start:h_end]
                .reshape(3 * local_heads * self.head_dim, self.hidden_size)
                .contiguous()
                .clone()
            )
            if w_shard.device.type == "npu" and w_shard.dtype in (torch.float16, torch.bfloat16):
                w_shard = prepare_weights_nz(w_shard)
            self._qkv_shard_w = w_shard
            if self.qkv.bias is not None:
                self._qkv_shard_b = (
                    self.qkv.bias.view(3, self.num_heads, self.head_dim)[:, h_start:h_end]
                    .reshape(3 * local_heads * self.head_dim)
                    .contiguous()
                )
            else:
                self._qkv_shard_b = None
            self._qkv_shard_meta = meta
        return self._qkv_shard_w, self._qkv_shard_b

    def _get_qkv_perm_nd(self, head_world: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        weight_ver = self.qkv.weight._version
        meta = (head_world, weight_ver)
        if self._qkv_perm_meta != meta or self._qkv_perm_w is None:
            local_heads = self.num_heads // head_world
            self._qkv_perm_w = (
                self.qkv.weight.data.view(3, head_world, local_heads, self.head_dim, self.hidden_size)
                .permute(1, 0, 2, 3, 4)
                .reshape(3 * self.num_heads * self.head_dim, self.hidden_size)
                .contiguous()
            )
            if self.qkv.bias is not None:
                self._qkv_perm_b = (
                    self.qkv.bias.data.view(3, head_world, local_heads, self.head_dim)
                    .permute(1, 0, 2, 3)
                    .reshape(3 * self.num_heads * self.head_dim)
                    .contiguous()
                )
            else:
                self._qkv_perm_b = None
            self._qkv_perm_meta = meta
        return self._qkv_perm_w, self._qkv_perm_b

    def forward(
        self,
        x: torch.Tensor,
        actual_seq: list[int],
        rotary_cos_full: torch.Tensor,
        rotary_sin_full: torch.Tensor,
        rotary_cos_half: torch.Tensor | None = None,
        rotary_sin_half: torch.Tensor | None = None,
        head_group: dist.ProcessGroup | None = None,
        head_world_size: int = 1,
        head_rank: int = 0,
    ) -> torch.Tensor:
        seq_length = x.shape[0]
        if head_world_size > 1 and head_group is not None:
            local_heads = self.num_heads // head_world_size
            w_loc, b_loc = self._get_qkv_shard(head_rank, head_world_size)
            qkv_loc = F.linear(x, w_loc, b_loc).reshape(seq_length, 3, local_heads, self.head_dim)
            if (
                self.pad_to_max
                and self.head_dim == 72
                and qkv_loc.device.type == "npu"
                and qkv_loc.dtype == torch.bfloat16
                and rotary_cos_half is not None
                and rotary_sin_half is not None
            ):
                q, k, v = vision_qkv_rotary_pad(
                    qkv_loc,
                    rotary_cos_half,
                    rotary_sin_half,
                    _MAX_FUSED_HEAD_DIM,
                )
            else:
                q, k, v = _apply_vision_rotary_packed(qkv_loc, rotary_cos_full, rotary_sin_full)
                if self.pad_to_max:
                    pad = _MAX_FUSED_HEAD_DIM - self.head_dim
                    q = F.pad(q, (0, pad), value=0)
                    k = F.pad(k, (0, pad), value=0)
                    v = F.pad(v, (0, pad), value=0)
            attn_local = kernels.vision_fusion_attention(
                q.contiguous(),
                k.contiguous(),
                v.contiguous(),
                actual_seq_qlen=actual_seq,
                actual_seq_kvlen=actual_seq,
                num_heads=local_heads,
                scale=self.scaling,
                input_layout="TND",
            )
            if self.pad_to_max:
                attn_local = attn_local[..., : self.head_dim]
            gathered = torch.empty(
                (head_world_size, seq_length, local_heads, self.head_dim),
                dtype=attn_local.dtype,
                device=attn_local.device,
            )
            dist.all_gather_into_tensor(gathered, attn_local.contiguous(), group=head_group)
            attn_output = gathered.permute(1, 0, 2, 3).reshape(seq_length, self.hidden_size).contiguous()
            return self.proj(attn_output)

        qkv = self.qkv(x).reshape(seq_length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)  # each (seq_length, num_heads, head_dim)

        q, k = _apply_vision_rotary(q, k, rotary_cos_full, rotary_sin_full)

        # actual_seq (CPU cumulative per-frame lengths) is pre-computed once in
        # the ViT forward and reused across all layers — see comment there.
        if self.pad_to_max:
            pad = _MAX_FUSED_HEAD_DIM - self.head_dim
            q = F.pad(q, (0, pad), value=0)
            k = F.pad(k, (0, pad), value=0)
            v = F.pad(v, (0, pad), value=0)
        attn_output = kernels.vision_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            actual_seq_qlen=actual_seq,
            actual_seq_kvlen=actual_seq,
            num_heads=self.num_heads,
            scale=self.scaling,
            input_layout="TND",
        )
        if self.pad_to_max:
            attn_output = attn_output[..., : self.head_dim]

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.proj(attn_output)


class Qwen3VLVisionMLP(nn.Module):
    """ViT MLP: linear_fc1 → GELU → linear_fc2."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = "gelu_pytorch_tanh",
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        if hidden_act == "gelu_pytorch_tanh":
            self.act_fn = nn.GELU(approximate="tanh")
        elif hidden_act == "gelu":
            self.act_fn = nn.GELU()
        elif hidden_act == "silu":
            self.act_fn = nn.SiLU()
        else:
            raise ValueError(f"Unsupported hidden_act: {hidden_act}")
        self.linear_fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)
        self._npu_tanh_gelu: Any = None
        if hidden_act == "gelu_pytorch_tanh" and device is not None and torch.device(device).type == "npu":
            import torch_npu

            self._npu_tanh_gelu = torch_npu.npu_gelu
        if dtype is not None and device is not None:
            self.to(dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.linear_fc1(x)
        if self._npu_tanh_gelu is not None and hidden.device.type == "npu":
            hidden = self._npu_tanh_gelu(hidden, approximate="tanh")
        elif isinstance(self.act_fn, nn.GELU) and self.act_fn.approximate == "tanh" and hidden.device.type == "npu":
            import torch_npu

            hidden = torch_npu.npu_gelu(hidden, approximate="tanh")
        else:
            hidden = self.act_fn(hidden)
        return self.linear_fc2(hidden)


class Qwen3VLVisionBlock(nn.Module):
    """Pre-norm ViT transformer block with LayerNorm."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        hidden_act: str = "gelu_pytorch_tanh",
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(hidden_size, num_heads, dtype=dtype, device=device)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.mlp = Qwen3VLVisionMLP(hidden_size, intermediate_size, hidden_act, dtype=dtype, device=device)

    def forward(
        self,
        x: torch.Tensor,
        actual_seq: list[int],
        rotary_cos_full: torch.Tensor,
        rotary_sin_full: torch.Tensor,
        rotary_cos_half: torch.Tensor | None = None,
        rotary_sin_half: torch.Tensor | None = None,
        head_group: dist.ProcessGroup | None = None,
        head_world_size: int = 1,
        head_rank: int = 0,
    ) -> torch.Tensor:
        x = x + self.attn(
            self.norm1(x),
            actual_seq,
            rotary_cos_full,
            rotary_sin_full,
            rotary_cos_half=rotary_cos_half,
            rotary_sin_half=rotary_sin_half,
            head_group=head_group,
            head_world_size=head_world_size,
            head_rank=head_rank,
        )
        seq_len = x.shape[0]
        if head_world_size > 1 and head_group is not None and seq_len >= head_world_size:
            pad_s = (head_world_size - (seq_len % head_world_size)) % head_world_size
            chunk_size = (seq_len + pad_s) // head_world_size
            start = head_rank * chunk_size
            end = min(start + chunk_size, seq_len)
            if start < end:
                x_slice = x[start:end]
                local_out = x_slice + self.mlp(self.norm2(x_slice))
                if local_out.shape[0] < chunk_size:
                    local_buf = x.new_empty((chunk_size, x.shape[1]))
                    local_buf[: local_out.shape[0]].copy_(local_out)
                    local_out = local_buf
            else:
                local_out = x.new_empty((chunk_size, x.shape[1]))
            gathered = x.new_empty((head_world_size * chunk_size, x.shape[1]))
            dist.all_gather_into_tensor(gathered, local_out, group=head_group)
            return gathered[:seq_len] if pad_s else gathered
        x = x + self.mlp(self.norm2(x))
        return x

    def forward_dp_chunk(
        self,
        x_loc: torch.Tensor,
        local_actual_seq: list[int],
        rotary_cos_half_loc: torch.Tensor,
        rotary_sin_half_loc: torch.Tensor,
        proj_pad_buf: torch.Tensor,
    ) -> torch.Tensor:
        """Run full ViT block on rank-local whole frames with zero intra-layer collectives."""
        attn = self.attn
        chunk_size = x_loc.shape[0]
        head_dim = attn.head_dim

        qkv = attn.qkv(self.norm1(x_loc)).view(chunk_size, 3, attn.num_heads, head_dim)
        q, k, v = vision_qkv_rotary_pad(qkv, rotary_cos_half_loc, rotary_sin_half_loc, _MAX_FUSED_HEAD_DIM)
        attn_out = kernels.vision_fusion_attention(
            q,
            k,
            v,
            actual_seq_qlen=local_actual_seq,
            actual_seq_kvlen=local_actual_seq,
            num_heads=attn.num_heads,
            scale=attn.scaling,
            input_layout="TND",
        )
        if attn.pad_to_max:
            attn_out = attn_out[..., :head_dim]
        proj_pad_buf[:chunk_size].view(chunk_size, attn.num_heads, head_dim).copy_(attn_out)
        proj_out = attn.proj(proj_pad_buf)
        x_loc.add_(proj_out if proj_pad_buf.shape[0] == chunk_size else proj_out[:chunk_size])
        x_loc.add_(self.mlp(self.norm2(x_loc)))
        return x_loc

    def forward_sp_chunk(
        self,
        x_loc: torch.Tensor,
        seq_len: int,
        actual_seq: list[int],
        rotary_cos_full: torch.Tensor,
        rotary_sin_full: torch.Tensor,
        rotary_cos_half: torch.Tensor | None,
        rotary_sin_half: torch.Tensor | None,
        head_group: dist.ProcessGroup,
        head_world_size: int,
        head_rank: int,
        qkv_recv_buf: torch.Tensor | None = None,
        gathered_attn_buf: torch.Tensor | None = None,
        attn_a2a_recv_buf: torch.Tensor | None = None,
        proj_pad_buf: torch.Tensor | None = None,
        proj_chunk_rows: int = 0,
    ) -> torch.Tensor:
        """Run full-block ViT SP step keeping x sharded across head_world ranks."""
        attn = self.attn
        chunk_size = x_loc.shape[0]
        local_heads = attn.num_heads // head_world_size
        head_dim = attn.head_dim
        qkv_chunk_elems = 3 * local_heads * head_dim

        n1_loc = self.norm1(x_loc)
        w_perm, b_perm = attn._get_qkv_perm_nd(head_world_size)
        qkv_send = (
            F.linear(n1_loc, w_perm, b_perm)
            .view(chunk_size, head_world_size, qkv_chunk_elems)
            .permute(1, 0, 2)
            .contiguous()
        )
        qkv_recv = qkv_recv_buf if qkv_recv_buf is not None else x_loc.new_empty((head_world_size, chunk_size, qkv_chunk_elems))
        dist.all_to_all_single(qkv_recv, qkv_send, group=head_group)
        qkv_loc = qkv_recv.view(seq_len, 3, local_heads, head_dim)

        if (
            attn.pad_to_max
            and head_dim == 72
            and qkv_loc.device.type == "npu"
            and qkv_loc.dtype == torch.bfloat16
            and rotary_cos_half is not None
            and rotary_sin_half is not None
        ):
            q, k, v = vision_qkv_rotary_pad(qkv_loc, rotary_cos_half, rotary_sin_half, _MAX_FUSED_HEAD_DIM)
        else:
            q, k, v = _apply_vision_rotary_packed(qkv_loc, rotary_cos_full, rotary_sin_full)
            if attn.pad_to_max:
                pad = _MAX_FUSED_HEAD_DIM - head_dim
                q = F.pad(q, (0, pad), value=0)
                k = F.pad(k, (0, pad), value=0)
                v = F.pad(v, (0, pad), value=0)
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()

        attn_local = kernels.vision_fusion_attention(
            q,
            k,
            v,
            actual_seq_qlen=actual_seq,
            actual_seq_kvlen=actual_seq,
            num_heads=local_heads,
            scale=attn.scaling,
            input_layout="TND",
        )
        if attn.pad_to_max:
            attn_local = attn_local[..., :head_dim]

        if attn_a2a_recv_buf is not None and proj_pad_buf is not None:
            local_proj_dim = local_heads * head_dim
            attn_send = attn_local.contiguous().view(head_world_size, chunk_size, local_proj_dim)
            dist.all_to_all_single(attn_a2a_recv_buf, attn_send, group=head_group)
            proj_pad_buf[:chunk_size].view(chunk_size, head_world_size, local_proj_dim).copy_(
                attn_a2a_recv_buf.permute(1, 0, 2)
            )
            if proj_chunk_rows > 0:
                pos = 0
                while pos < chunk_size:
                    end = min(pos + proj_chunk_rows, chunk_size)
                    x_loc[pos:end].add_(attn.proj(proj_pad_buf[pos:end]))
                    pos = end
            else:
                proj_out = attn.proj(proj_pad_buf)
                x_loc.add_(proj_out if proj_pad_buf.shape[0] == chunk_size else proj_out[:chunk_size])
        else:
            gathered = (
                gathered_attn_buf
                if gathered_attn_buf is not None
                else attn_local.new_empty((head_world_size, seq_len, local_heads, head_dim))
            )
            dist.all_gather_into_tensor(gathered, attn_local.contiguous(), group=head_group)
            attn_output = gathered.permute(1, 0, 2, 3).reshape(seq_len, attn.hidden_size)
            start = head_rank * chunk_size
            x_loc.add_(attn.proj(attn_output)[start : start + chunk_size])
        x_loc.add_(self.mlp(self.norm2(x_loc)))
        return x_loc


# ---------------------------------------------------------------------------
# Full vision transformer
# ---------------------------------------------------------------------------


class Qwen3VLVisionTransformer(nn.Module):
    """Qwen3-VL vision tower with deepstack feature extraction.

    Forward returns a concatenation of the main merger output and the
    deepstack merger outputs:
        ``cat([main, ds_0, ds_1, ...], dim=1)``
    of shape ``(total_image_tokens, out_hidden_size * (1 + num_deepstacks))``.
    """

    def __init__(
        self,
        vision_config: Qwen3VLVisionConfig,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.cfg = vision_config
        self.dtype = dtype
        self.device = device

        self.hidden_size = vision_config.hidden_size
        self.num_heads = vision_config.num_heads
        self.num_position_embeddings = vision_config.num_position_embeddings
        self.patch_size = vision_config.patch_size
        self.spatial_merge_size = vision_config.spatial_merge_size
        self.temporal_patch_size = vision_config.temporal_patch_size
        self.deepstack_visual_indexes = vision_config.deepstack_visual_indexes
        self.num_grid_per_side = int(self.num_position_embeddings**0.5)

        self.out_hidden_size = vision_config.out_hidden_size * (1 + len(self.deepstack_visual_indexes))

        # Patch embedding (Conv3d)
        kernel_size = (
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        self.patch_embed = nn.Conv3d(
            vision_config.in_channels,
            self.hidden_size,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

        # Learned position embedding
        self.pos_embed = nn.Embedding(self.num_position_embeddings, self.hidden_size)

        # Rotary position embedding for ViT attention
        head_dim = self.hidden_size // self.num_heads
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(head_dim, max_position=8192, dtype=dtype, device=device)

        # Transformer blocks
        self.blocks = nn.ModuleList(
            [
                Qwen3VLVisionBlock(
                    self.hidden_size,
                    self.num_heads,
                    vision_config.intermediate_size,
                    hidden_act=vision_config.hidden_act,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(vision_config.depth)
            ]
        )

        # Main patch merger
        self.merger = Qwen3VLVisionPatchMerger(
            d_model=vision_config.out_hidden_size,
            context_dim=self.hidden_size,
            spatial_merge_size=self.spatial_merge_size,
            use_postshuffle_norm=False,
            dtype=dtype,
            device=device,
        )

        # Deepstack mergers
        self.deepstack_merger_list = nn.ModuleList(
            [
                Qwen3VLVisionPatchMerger(
                    d_model=vision_config.out_hidden_size,
                    context_dim=self.hidden_size,
                    spatial_merge_size=self.spatial_merge_size,
                    use_postshuffle_norm=True,
                    dtype=dtype,
                    device=device,
                )
                for _ in range(len(self.deepstack_visual_indexes))
            ]
        )
        # Bounded static table cache keyed strictly by grid_thw geometry (zero pixel dependency).
        self._geom_cache: dict[
            tuple[tuple[tuple[int, int, int], ...], int],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]],
        ] = {}
        self._nz_packed = False
        self._ds_stream: Any = None

        self.to(dtype=dtype, device=device)

    # -- position helpers --------------------------------------------------

    @staticmethod
    def _rot_pos_ids(h: int, w: int, spatial_merge_size: int, device: torch.device) -> torch.Tensor:
        """Compute (h*w, 2) position ids for the 2-D rotary."""
        h_div = h // spatial_merge_size
        w_div = w // spatial_merge_size

        hpos_ids = torch.arange(h, device=device).unsqueeze(1).expand(-1, w)
        hpos_ids = hpos_ids.reshape(h_div, spatial_merge_size, w_div, spatial_merge_size)
        hpos_ids = hpos_ids.permute(0, 2, 1, 3).flatten()

        wpos_ids = torch.arange(w, device=device).unsqueeze(0).expand(h, -1)
        wpos_ids = wpos_ids.reshape(h_div, spatial_merge_size, w_div, spatial_merge_size)
        wpos_ids = wpos_ids.permute(0, 2, 1, 3).flatten()

        return torch.stack([hpos_ids, wpos_ids], dim=-1)

    def _compute_rot_pos_emb(self, grid_thw_list: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        pos_ids = []
        for t, h, w in grid_thw_list:
            ids = self._rot_pos_ids(h, w, self.spatial_merge_size, self.device)
            if t > 1:
                ids = ids.repeat(t, 1)
            pos_ids.append(ids)
        pos_ids = torch.cat(pos_ids, dim=0)
        cos, sin = self.rotary_pos_emb(pos_ids)
        return cos, sin

    def _fast_pos_embed_interpolate(self, grid_thw_list: list[list[int]]) -> torch.Tensor:
        """Bilinearly interpolate the learned pos_embed to each image's grid."""
        num_grid = self.num_grid_per_side
        m_size = self.spatial_merge_size
        hidden_dim = self.pos_embed.embedding_dim

        outputs = []
        for t, h, w in grid_thw_list:
            h_idxs = torch.linspace(0, num_grid - 1, h, dtype=torch.float32, device=self.device)
            w_idxs = torch.linspace(0, num_grid - 1, w, dtype=torch.float32, device=self.device)

            h_floor = h_idxs.to(torch.long)
            w_floor = w_idxs.to(torch.long)
            h_ceil = torch.clamp(h_floor + 1, max=num_grid - 1)
            w_ceil = torch.clamp(w_floor + 1, max=num_grid - 1)

            dh = h_idxs - h_floor
            dw = w_idxs - w_floor

            dh_grid, dw_grid = torch.meshgrid(dh, dw, indexing="ij")
            h_floor_grid, w_floor_grid = torch.meshgrid(h_floor, w_floor, indexing="ij")
            h_ceil_grid, w_ceil_grid = torch.meshgrid(h_ceil, w_ceil, indexing="ij")

            w11 = dh_grid * dw_grid
            w10 = dh_grid - w11
            w01 = dw_grid - w11
            w00 = 1 - dh_grid - w01

            h_grid = torch.stack([h_floor_grid, h_floor_grid, h_ceil_grid, h_ceil_grid])
            w_grid = torch.stack([w_floor_grid, w_ceil_grid, w_floor_grid, w_ceil_grid])
            indices = (h_grid * num_grid + w_grid).reshape(4, -1)
            weights = torch.stack([w00, w01, w10, w11], dim=0).reshape(4, -1, 1)
            weights = weights.to(dtype=self.dtype)

            embeds = self.pos_embed(indices)  # (4, h*w, hidden_dim)
            embeds = embeds * weights
            combined = embeds.sum(dim=0)  # (h*w, hidden_dim)

            combined = combined.reshape(h // m_size, m_size, w // m_size, m_size, hidden_dim)
            combined = combined.permute(0, 2, 1, 3, 4).reshape(1, -1, hidden_dim)
            repeated = combined.expand(t, -1, -1).reshape(-1, hidden_dim)
            outputs.append(repeated)

        return torch.cat(outputs, dim=0)

    @staticmethod
    def _compute_cu_seqlens(grid_thw: torch.Tensor, device: torch.device) -> torch.Tensor:
        """Cumulative sequence lengths for per-frame varlen attention."""
        cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            dim=0, dtype=torch.int32
        )
        return torch.cat([torch.zeros(1, dtype=torch.int32, device=device), cu_seqlens])

    # -- forward -----------------------------------------------------------

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = pixel_values.to(device=self.device, dtype=self.dtype, non_blocking=True)

        # Patch embedding
        L = hidden_states.shape[0]
        hidden_states = hidden_states.view(
            L,
            -1,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        hidden_states = self.patch_embed(hidden_states).view(L, self.hidden_size)

        if not self._nz_packed and self.device.type == "npu" and self.dtype in (torch.float16, torch.bfloat16):
            for blk in self.blocks:
                blk.mlp.linear_fc1.weight.data = prepare_weights_nz(blk.mlp.linear_fc1.weight.data)
                blk.mlp.linear_fc2.weight.data = prepare_weights_nz(blk.mlp.linear_fc2.weight.data)
            self.merger.linear_fc1.weight.data = prepare_weights_nz(self.merger.linear_fc1.weight.data)
            self.merger.linear_fc2.weight.data = prepare_weights_nz(self.merger.linear_fc2.weight.data)
            for ds_merger in self.deepstack_merger_list:
                ds_merger.linear_fc1.weight.data = prepare_weights_nz(ds_merger.linear_fc1.weight.data)
                ds_merger.linear_fc2.weight.data = prepare_weights_nz(ds_merger.linear_fc2.weight.data)
            self._nz_packed = True

        grid_thw_list = grid_thw.tolist()
        geom_tuple = tuple((int(t), int(h), int(w)) for t, h, w in grid_thw_list)
        cache_key = (geom_tuple, self.pos_embed.weight._version)
        cached = self._geom_cache.get(cache_key)
        if cached is None:
            pos_embeds = self._fast_pos_embed_interpolate(grid_thw_list)
            rotary_cos, rotary_sin = self._compute_rot_pos_emb(grid_thw_list)
            rotary_cos_half = rotary_cos.contiguous()
            rotary_sin_half = rotary_sin.contiguous()
            head_dim = self.hidden_size // self.num_heads
            rotary_cos_full = torch.cat((rotary_cos_half, rotary_cos_half), dim=-1).reshape(1, -1, 1, head_dim)
            rotary_sin_full = torch.cat((rotary_sin_half, rotary_sin_half), dim=-1).reshape(1, -1, 1, head_dim)
            actual_seq = []
            running_seq = 0
            for t_dim, h_dim, w_dim in geom_tuple:
                frame_tokens = h_dim * w_dim
                for _ in range(t_dim):
                    running_seq += frame_tokens
                    actual_seq.append(running_seq)
            if len(self._geom_cache) >= 64:
                self._geom_cache.pop(next(iter(self._geom_cache)))
            self._geom_cache[cache_key] = (
                pos_embeds,
                rotary_cos_full,
                rotary_sin_full,
                rotary_cos_half,
                rotary_sin_half,
                actual_seq,
            )
        else:
            pos_embeds, rotary_cos_full, rotary_sin_full, rotary_cos_half, rotary_sin_half, actual_seq = cached

        hidden_states.add_(pos_embeds)

        head_group: dist.ProcessGroup | None = None
        head_world = 1
        head_rank = 0
        if dist.is_available() and dist.is_initialized():
            tp_pg = distributed.named_group("tp", self.device)
            if tp_pg is not None:
                ws = dist.get_world_size(tp_pg)
                if ws > 1 and self.num_heads % ws == 0:
                    head_group = tp_pg
                    head_world = ws
                    head_rank = dist.get_rank(tp_pg)

        # Transformer blocks with dual-stream overlapped deepstack mergers
        deepstack_features: list[torch.Tensor] = []
        ds_map = {layer_idx: ds_idx for ds_idx, layer_idx in enumerate(self.deepstack_visual_indexes)}
        use_ds_stream = bool(ds_map) and self.device.type == "npu"
        if use_ds_stream:
            if self._ds_stream is None:
                self._ds_stream = torch.npu.Stream(device=self.device)
            main_stream = torch.npu.current_stream(self.device)
            ds_stream = self._ds_stream

        seq_len = hidden_states.shape[0]
        last_layer = len(self.blocks) - 1
        sharded_output = False
        if head_world > 1 and head_group is not None and seq_len > 0 and seq_len % head_world == 0:
            chunk_size = seq_len // head_world
            start = head_rank * chunk_size
            hidden_loc = hidden_states[start : start + chunk_size].contiguous()
            local_heads = self.num_heads // head_world
            head_dim = self.hidden_size // self.num_heads
            is_bf16_npu_1152 = (
                hidden_loc.device.type == "npu"
                and hidden_loc.dtype == torch.bfloat16
                and self.hidden_size == 1152
            )
            merge_unit = self.spatial_merge_size**2
            can_shard_merger = (
                hidden_loc.device.type == "npu"
                and hidden_loc.dtype == torch.bfloat16
                and (chunk_size % merge_unit == 0)
            )
            merger_min_rows = 1024 if can_shard_merger else 0

            # Check if frames partition cleanly across ranks at exact chunk_size boundaries
            # so every rank processes disjoint whole frames with zero intra-layer collectives.
            seq_boundaries = set(actual_seq)
            can_dp_frames = (
                is_bf16_npu_1152
                and head_dim == 72
                and can_shard_merger
                and seq_len <= 10240
                and chunk_size >= 2048
                and all(((r + 1) * chunk_size) in seq_boundaries for r in range(head_world))
            )

            if can_dp_frames:
                local_actual_seq = [e - start for e in actual_seq if start < e <= start + chunk_size]
                rot_cos_half_loc = rotary_cos_half[start : start + chunk_size].contiguous()
                rot_sin_half_loc = rotary_sin_half[start : start + chunk_size].contiguous()
                proj_m = chunk_size + 16 if (chunk_size % 32 == 0) else chunk_size
                proj_pad_buf = hidden_loc.new_zeros((proj_m, self.hidden_size))
                qkv_recv_buf = None
                gathered_attn_buf = None
                attn_a2a_recv_buf = None
                proj_chunk_rows = 0
            else:
                qkv_recv_buf = hidden_loc.new_empty((head_world, chunk_size, 3 * local_heads * head_dim))
                use_a2a_proj_pad = is_bf16_npu_1152 and seq_len <= 10240 and chunk_size >= 2048
                proj_chunk_rows = 0
                if use_a2a_proj_pad:
                    gathered_attn_buf = None
                    attn_a2a_recv_buf = hidden_loc.new_empty((head_world, chunk_size, local_heads * head_dim))
                    proj_m = chunk_size + 16 if (chunk_size % 32 == 0) else chunk_size
                    proj_pad_buf = hidden_loc.new_zeros((proj_m, self.hidden_size))
                else:
                    gathered_attn_buf = hidden_loc.new_empty((head_world, seq_len, local_heads, head_dim))
                    attn_a2a_recv_buf = None
                    proj_pad_buf = None

            for layer_num, blk in enumerate(self.blocks):
                if can_dp_frames:
                    hidden_loc = blk.forward_dp_chunk(
                        hidden_loc,
                        local_actual_seq,
                        rot_cos_half_loc,
                        rot_sin_half_loc,
                        proj_pad_buf,
                    )
                else:
                    hidden_loc = blk.forward_sp_chunk(
                        hidden_loc,
                        seq_len,
                        actual_seq,
                        rotary_cos_full,
                        rotary_sin_full,
                        rotary_cos_half,
                        rotary_sin_half,
                        head_group,
                        head_world,
                        head_rank,
                        qkv_recv_buf,
                        gathered_attn_buf,
                        attn_a2a_recv_buf,
                        proj_pad_buf,
                        proj_chunk_rows,
                    )
                ds_idx = ds_map.get(layer_num)
                if can_shard_merger:
                    if ds_idx is not None:
                        if use_ds_stream:
                            ds_inp = hidden_loc.clone()
                            ds_inp.record_stream(ds_stream)
                            ev_ready = main_stream.record_event()
                            with torch.npu.stream(ds_stream):
                                ds_stream.wait_event(ev_ready)
                                deepstack_features.append(
                                    self.deepstack_merger_list[ds_idx](ds_inp, min_rows=merger_min_rows)
                                )
                        else:
                            deepstack_features.append(
                                self.deepstack_merger_list[ds_idx](hidden_loc, min_rows=merger_min_rows)
                            )
                    if layer_num == last_layer:
                        hidden_states = hidden_loc
                        sharded_output = True
                elif ds_idx is not None or layer_num == last_layer:
                    gathered_x = hidden_loc.new_empty((seq_len, hidden_loc.shape[1]))
                    dist.all_gather_into_tensor(gathered_x, hidden_loc, group=head_group)
                    if ds_idx is not None:
                        if use_ds_stream:
                            gathered_x.record_stream(ds_stream)
                            ev_ready = main_stream.record_event()
                            with torch.npu.stream(ds_stream):
                                ds_stream.wait_event(ev_ready)
                                deepstack_features.append(self.deepstack_merger_list[ds_idx](gathered_x))
                        else:
                            deepstack_features.append(self.deepstack_merger_list[ds_idx](gathered_x))
                    if layer_num == last_layer:
                        hidden_states = gathered_x
        else:
            merger_min_rows = 0
            for layer_num, blk in enumerate(self.blocks):
                hidden_states = blk(
                    hidden_states,
                    actual_seq,
                    rotary_cos_full,
                    rotary_sin_full,
                    rotary_cos_half=rotary_cos_half,
                    rotary_sin_half=rotary_sin_half,
                    head_group=head_group,
                    head_world_size=head_world,
                    head_rank=head_rank,
                )
                ds_idx = ds_map.get(layer_num)
                if ds_idx is not None:
                    if use_ds_stream:
                        ds_inp = hidden_states
                        ds_inp.record_stream(ds_stream)
                        ev_ready = main_stream.record_event()
                        with torch.npu.stream(ds_stream):
                            ds_stream.wait_event(ev_ready)
                            deepstack_features.append(self.deepstack_merger_list[ds_idx](ds_inp))
                    else:
                        deepstack_features.append(self.deepstack_merger_list[ds_idx](hidden_states))

        # Main merger
        main_feature = self.merger(hidden_states, min_rows=merger_min_rows)
        if use_ds_stream:
            for ds_feat in deepstack_features:
                ds_feat.record_stream(main_stream)
            main_stream.wait_stream(ds_stream)

        # Concatenate: [main, ds_0, ds_1, ...]
        hidden_states = torch.cat(
            [main_feature] + deepstack_features, dim=1
        )  # (total_image_tokens, out_hidden_size * (1 + num_deepstacks))
        if sharded_output and head_group is not None:
            gathered_out = hidden_states.new_empty((head_world, hidden_states.shape[0], hidden_states.shape[1]))
            dist.all_gather_into_tensor(gathered_out, hidden_states.contiguous(), group=head_group)
            return gathered_out.view(-1, hidden_states.shape[1])
        return hidden_states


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


@dataclass
class _SelfDecodeGraphEntry:
    backend_ref: weakref.ref[Any]
    caches_id: int
    bucket_cols: int
    num_seqs: int
    static_ids: torch.Tensor
    static_pos: torch.Tensor
    static_slot_mapping: torch.Tensor
    static_block_table: torch.Tensor
    static_kv_seq_lens: torch.Tensor
    static_meta: SimpleNamespace
    stream: Any
    exec_state: AclGraphExecutionState
    warmup_ctx: ForwardContext
    graph: Any
    tasks: list[Any]
    static_out: torch.Tensor
    static_res: torch.Tensor


@dataclass
class _SelfPrefillGraphEntry:
    backend_ref: weakref.ReferenceType[Any]
    caches_id: int
    seq_len: int
    num_deepstack: int
    static_embeds: torch.Tensor
    static_pos: torch.Tensor
    static_slot_mapping: torch.Tensor
    static_deepstack: tuple[torch.Tensor, ...] | None
    static_meta: SimpleNamespace
    stream: Any
    graph: Any
    static_out: torch.Tensor
    static_res: torch.Tensor


class Qwen3VLModel(nn.Module):
    """Qwen3 LLM extended with deepstack residual injection.

    After each of the first ``num_deepstacks`` decoder layers, the
    corresponding deepstack embedding is added to the hidden states.
    """

    decoder_layer_cls = Qwen3DecoderLayer
    rotary_cls = RotaryEmbedding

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
        self.rotary = self.rotary_cls(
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
            nn.ModuleList([self.decoder_layer_cls(cfg, i, dtype, device) for i in range(cfg.n_layers)]),
        )
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps, dtype=dtype, device=device)
        self._decode_graphs: dict[tuple[int, int, int, int, int | None], _SelfDecodeGraphEntry] = {}
        self._decode_graph_pool: Any | None = None
        self._prefill_graphs: dict[tuple[int, int, int, int | None], _SelfPrefillGraphEntry] = {}
        self._prefill_graph_pool: Any | None = None
        self._prefill_graph_stream: Any | None = None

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

    @staticmethod
    def _extract_host_kv_lens(meta: Any, num_seqs: int) -> list[int] | None:
        kv_vals = getattr(meta, "kv_seq_lens_host_values", None)
        if kv_vals is not None and len(kv_vals) >= num_seqs:
            return [int(v) for v in kv_vals[:num_seqs]]
        kv_host = getattr(meta, "kv_seq_lens_host", None)
        if kv_host is not None and kv_host.device.type == "cpu":
            vals = kv_host.tolist()
            if len(vals) == num_seqs + 1:
                return [int(vals[i + 1] - vals[i]) for i in range(num_seqs)]
            if len(vals) >= num_seqs:
                return [int(v) for v in vals[:num_seqs]]
        return None

    @staticmethod
    def _fill_decode_graph_entry(
        entry: _SelfDecodeGraphEntry,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        meta: Any,
        kv_list: list[int],
    ) -> None:
        entry.static_ids.copy_(input_ids, non_blocking=True)
        entry.static_pos.copy_(positions, non_blocking=True)
        entry.static_slot_mapping.copy_(meta.slot_mapping, non_blocking=True)
        cols = int(meta.block_table.shape[1])
        if meta.block_table.shape[0] == 1:
            entry.static_block_table.view(-1)[:cols].copy_(meta.block_table.view(-1), non_blocking=True)
        else:
            entry.static_block_table[:, :cols].copy_(meta.block_table, non_blocking=True)
        entry.static_kv_seq_lens.copy_(meta.kv_seq_lens, non_blocking=True)
        entry.static_meta.kv_seq_lens_host_values[:] = kv_list

    def _run_decode_graph(
        self,
        context: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        meta = context.metadata
        if (
            self.training
            or torch.is_grad_enabled()
            or positions.dim() != 1
            or input_ids.device.type != "npu"
            or context.acl_graph is not None
            or context.execution_state is not None
            or context.cp_context is not None
            or context.layer_synchronizer is not None
            or context.weight_stream_synchronizer is not None
            or context.layer_load_context is not None
            or context.attention_backend is None
            or context.layer_caches is None
            or meta is None
            or getattr(meta, "is_prefill", True)
            or getattr(meta, "is_chunked_prefill", False)
            or getattr(meta, "is_mixed", False)
            or getattr(meta, "is_spec_verify", False)
            or getattr(meta, "is_dummy", False)
            or getattr(meta, "has_kv_shard", False)
        ):
            return None
        block_table = getattr(meta, "block_table", None)
        slot_mapping = getattr(meta, "slot_mapping", None)
        kv_seq_lens = getattr(meta, "kv_seq_lens", None)
        if block_table is None or slot_mapping is None or kv_seq_lens is None:
            return None
        if block_table.device.type != "npu" or slot_mapping.device.type != "npu":
            return None

        num_seqs = int(block_table.shape[0])
        kv_list = self._extract_host_kv_lens(meta, num_seqs)
        if kv_list is None:
            return None

        num_tokens = int(input_ids.numel())
        cols = int(block_table.shape[1])
        bucket_cols = ((cols + 31) // 32) * 32
        backend = context.attention_backend
        key = (id(backend), num_tokens, num_seqs, bucket_cols, input_ids.device.index)
        entry = self._decode_graphs.get(key)
        if entry is not None and (entry.backend_ref() is not backend or entry.caches_id != id(context.layer_caches)):
            entry = None

        caller_stream = torch.npu.current_stream(input_ids.device)
        if entry is None:
            page_size = int(getattr(backend, "page_size", 128) or 128)
            static_ids = torch.zeros_like(input_ids)
            static_pos = torch.zeros_like(positions)
            static_sm = torch.zeros_like(slot_mapping)
            static_bt = torch.zeros((num_seqs, bucket_cols), dtype=torch.int32, device=block_table.device)
            static_kvl = torch.ones_like(kv_seq_lens)
            static_meta = SimpleNamespace(
                slot_mapping=static_sm,
                paged_kv_indptr=None,
                paged_kv_indices=None,
                paged_kv_last_page_len=None,
                qo_indptr=None,
                q_cu_seq_lens=None,
                q_cu_seq_lens_host_values=None,
                kv_cu_seq_lens=None,
                kv_seq_lens_host=None,
                kv_seq_lens_host_values=list(kv_list),
                new_cache_slots_host_values=None,
                q_seq_lens_host=getattr(meta, "q_seq_lens_host", None),
                paged_kv_indptr_host=None,
                paged_kv_last_page_len_host=None,
                block_table=static_bt,
                kv_seq_lens=static_kvl,
                max_query_len=num_tokens,
                max_seq_len=max(int(getattr(meta, "max_seq_len", 1)), bucket_cols * page_size),
                multi_block_tables=(),
                is_prefill=False,
                is_chunked_prefill=False,
                is_mixed=False,
                is_spec_verify=False,
                use_dflash_proposal_attention=False,
                is_dummy=False,
                local_slot_mapping=None,
                kv_split_size=int(getattr(meta, "kv_split_size", 1)),
                kv_split_rank=int(getattr(meta, "kv_split_rank", 0)),
                has_kv_shard=False,
            )
            exec_state = AclGraphExecutionState(persistent_buffers={})
            stream = torch.npu.Stream(device=input_ids.device)
            if self._decode_graph_pool is None:
                self._decode_graph_pool = torch.npu.graph_pool_handle()
            warmup_ctx = ForwardContext(
                backend,
                context.device,
                static_meta,
                context.layer_caches,
                execution_state=exec_state,
            )
            entry = _SelfDecodeGraphEntry(
                backend_ref=weakref.ref(backend),
                caches_id=id(context.layer_caches),
                bucket_cols=bucket_cols,
                num_seqs=num_seqs,
                static_ids=static_ids,
                static_pos=static_pos,
                static_slot_mapping=static_sm,
                static_block_table=static_bt,
                static_kv_seq_lens=static_kvl,
                static_meta=static_meta,
                stream=stream,
                exec_state=exec_state,
                warmup_ctx=warmup_ctx,
                graph=torch.npu.NPUGraph(),
                tasks=[],
                static_out=torch.empty(0, device=input_ids.device),
                static_res=torch.empty(0, device=input_ids.device),
            )
            self._fill_decode_graph_entry(entry, input_ids, positions, meta, kv_list)
            stream.wait_stream(caller_stream)
            with forward_context(warmup_ctx), torch.npu.stream(stream):
                backend.prepare(static_meta, graph_mode=True)
                for _ in range(2):
                    _ = self._forward_eager_internal(
                        static_ids,
                        static_pos,
                        inputs_embeds=None,
                        deepstack_input_embeds=None,
                        gather_residual=False,
                    )
            stream.synchronize()

            cap_ctx = AclGraphCaptureContext(stream, [])
            cap_fwd_ctx = ForwardContext(
                backend,
                context.device,
                static_meta,
                context.layer_caches,
                acl_graph=cap_ctx,
                execution_state=exec_state,
            )
            with forward_context(cap_fwd_ctx):
                backend.prepare(static_meta, graph_mode=True)
                with torch.npu.graph(entry.graph, pool=self._decode_graph_pool, stream=stream):
                    static_out, static_res = self._forward_eager_internal(
                        static_ids,
                        static_pos,
                        inputs_embeds=None,
                        deepstack_input_embeds=None,
                        gather_residual=False,
                    )
            entry.tasks = cap_ctx.tasks
            entry.static_out = static_out
            entry.static_res = static_res
            caller_stream.wait_stream(stream)
            if len(self._decode_graphs) >= 16:
                self._decode_graphs.pop(next(iter(self._decode_graphs)))
            self._decode_graphs[key] = entry
            return static_out.clone(), static_res

        self._fill_decode_graph_entry(entry, input_ids, positions, meta, kv_list)
        entry.stream.wait_stream(caller_stream)
        with forward_context(entry.warmup_ctx), torch.npu.stream(entry.stream):
            backend.prepare(entry.static_meta, graph_mode=True)
            for task in entry.tasks:
                torch.npu.graph_task_update_begin(entry.stream, task.handle)
                task.update()
                torch.npu.graph_task_update_end(entry.stream)
                task.event.record(entry.stream)
            entry.graph.replay()
        caller_stream.wait_stream(entry.stream)
        return entry.static_out.clone(), entry.static_res

    def _run_prefill_graph(
        self,
        context: ForwardContext,
        inputs_embeds: torch.Tensor,
        positions: torch.Tensor,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        meta = context.metadata
        if (
            self.training
            or torch.is_grad_enabled()
            or inputs_embeds.device.type != "npu"
            or inputs_embeds.ndim != 2
            or positions.dim() != 2
            or positions.shape[0] != 3
            or positions.shape[1] != inputs_embeds.shape[0]
            or context.acl_graph is not None
            or context.execution_state is not None
            or context.cp_context is not None
            or context.layer_synchronizer is not None
            or context.weight_stream_synchronizer is not None
            or context.layer_load_context is not None
            or context.attention_backend is None
            or context.layer_caches is None
            or meta is None
            or not getattr(meta, "is_prefill", False)
            or getattr(meta, "is_chunked_prefill", False)
            or getattr(meta, "is_mixed", False)
            or getattr(meta, "is_spec_verify", False)
            or getattr(meta, "is_dummy", False)
            or getattr(meta, "has_kv_shard", False)
            or getattr(meta, "block_table", None) is not None
        ):
            return None

        seq_len = int(inputs_embeds.shape[0])
        slot_mapping = getattr(meta, "slot_mapping", None)
        if (
            slot_mapping is None
            or slot_mapping.device.type != "npu"
            or int(slot_mapping.numel()) != seq_len
            or int(getattr(meta, "max_query_len", 0)) != seq_len
            or int(getattr(meta, "max_seq_len", 0)) != seq_len
        ):
            return None

        q_cu = getattr(meta, "q_cu_seq_lens_host_values", None)
        if q_cu is not None and (len(q_cu) != 2 or int(q_cu[0]) != 0 or int(q_cu[1]) != seq_len):
            return None
        q_lens = getattr(meta, "q_seq_lens_host", None)
        if q_lens is not None and (int(q_lens.numel()) != 1 or int(q_lens[0]) != seq_len):
            return None

        num_ds = 0
        if deepstack_input_embeds is not None:
            num_ds = len(deepstack_input_embeds)
            for t in deepstack_input_embeds:
                if t.shape != inputs_embeds.shape or t.dtype != inputs_embeds.dtype or t.device != inputs_embeds.device:
                    return None

        backend = context.attention_backend
        key = (id(backend), seq_len, num_ds, inputs_embeds.device.index)
        entry = self._prefill_graphs.get(key)
        if entry is not None and (
            entry.backend_ref() is not backend
            or entry.caches_id != id(context.layer_caches)
            or entry.static_embeds.dtype != inputs_embeds.dtype
            or entry.static_slot_mapping.dtype != slot_mapping.dtype
        ):
            entry = None

        caller_stream = torch.npu.current_stream(inputs_embeds.device)
        if entry is None:
            static_embeds = torch.empty_like(inputs_embeds)
            static_pos = torch.empty(positions.shape, dtype=torch.int64, device=inputs_embeds.device)
            static_sm = torch.empty_like(slot_mapping)
            static_ds = (
                tuple(torch.empty_like(t) for t in deepstack_input_embeds)
                if deepstack_input_embeds is not None
                else None
            )
            static_meta = SimpleNamespace(
                slot_mapping=static_sm,
                paged_kv_indptr=getattr(meta, "paged_kv_indptr", None),
                paged_kv_indices=getattr(meta, "paged_kv_indices", None),
                paged_kv_last_page_len=getattr(meta, "paged_kv_last_page_len", None),
                qo_indptr=getattr(meta, "qo_indptr", None),
                q_cu_seq_lens=getattr(meta, "q_cu_seq_lens", None),
                q_cu_seq_lens_host_values=[0, seq_len],
                kv_cu_seq_lens=getattr(meta, "kv_cu_seq_lens", None),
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
                kv_split_size=int(getattr(meta, "kv_split_size", 1)),
                kv_split_rank=int(getattr(meta, "kv_split_rank", 0)),
                has_kv_shard=False,
            )
            if self._prefill_graph_pool is None:
                self._prefill_graph_pool = torch.npu.graph_pool_handle()
            if self._prefill_graph_stream is None:
                self._prefill_graph_stream = torch.npu.Stream(device=inputs_embeds.device)
            stream = self._prefill_graph_stream
            dummy_ids = torch.empty((seq_len,), dtype=torch.int64, device=inputs_embeds.device)
            cap_fwd_ctx = ForwardContext(
                backend,
                context.device,
                static_meta,
                context.layer_caches,
            )
            stream.wait_stream(caller_stream)
            with forward_context(cap_fwd_ctx), torch.npu.stream(stream):
                static_embeds.copy_(inputs_embeds, non_blocking=True)
                static_pos.copy_(positions, non_blocking=True)
                static_sm.copy_(slot_mapping, non_blocking=True)
                if static_ds is not None and deepstack_input_embeds is not None:
                    for dst, src in zip(static_ds, deepstack_input_embeds):
                        dst.copy_(src, non_blocking=True)
                backend.prepare(static_meta, graph_mode=False)
                _ = self._forward_eager_internal(
                    dummy_ids,
                    static_pos,
                    inputs_embeds=static_embeds,
                    deepstack_input_embeds=static_ds,
                    gather_residual=False,
                )
            stream.synchronize()

            graph = torch.npu.NPUGraph()
            with forward_context(cap_fwd_ctx):
                backend.prepare(static_meta, graph_mode=False)
                with torch.npu.graph(graph, pool=self._prefill_graph_pool, stream=stream):
                    static_out, static_res = self._forward_eager_internal(
                        dummy_ids,
                        static_pos,
                        inputs_embeds=static_embeds,
                        deepstack_input_embeds=static_ds,
                        gather_residual=False,
                    )
            with torch.npu.stream(stream):
                graph.replay()
            caller_stream.wait_stream(stream)
            entry = _SelfPrefillGraphEntry(
                backend_ref=weakref.ref(backend),
                caches_id=id(context.layer_caches),
                seq_len=seq_len,
                num_deepstack=num_ds,
                static_embeds=static_embeds,
                static_pos=static_pos,
                static_slot_mapping=static_sm,
                static_deepstack=static_ds,
                static_meta=static_meta,
                stream=stream,
                graph=graph,
                static_out=static_out,
                static_res=static_res,
            )
            if len(self._prefill_graphs) >= 8:
                self._prefill_graphs.pop(next(iter(self._prefill_graphs)))
            self._prefill_graphs[key] = entry
            return static_out.clone(), static_res

        entry.stream.wait_stream(caller_stream)
        with torch.npu.stream(entry.stream):
            entry.static_embeds.copy_(inputs_embeds, non_blocking=True)
            entry.static_pos.copy_(positions, non_blocking=True)
            entry.static_slot_mapping.copy_(slot_mapping, non_blocking=True)
            if entry.static_deepstack is not None and deepstack_input_embeds is not None:
                for dst, src in zip(entry.static_deepstack, deepstack_input_embeds):
                    dst.copy_(src, non_blocking=True)
            entry.graph.replay()
        caller_stream.wait_stream(entry.stream)
        return entry.static_out.clone(), entry.static_res

    def _forward_with_residual(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None,
        gather_residual: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not gather_residual:
            if inputs_embeds is None and deepstack_input_embeds is None:
                graph_out = self._run_decode_graph(get_forward_context(), input_ids, positions)
                if graph_out is not None:
                    return graph_out
            elif inputs_embeds is not None:
                graph_out = self._run_prefill_graph(
                    get_forward_context(),
                    inputs_embeds,
                    positions,
                    deepstack_input_embeds,
                )
                if graph_out is not None:
                    return graph_out
        return self._forward_eager_internal(
            input_ids,
            positions,
            inputs_embeds=inputs_embeds,
            deepstack_input_embeds=deepstack_input_embeds,
            gather_residual=gather_residual,
        )

    def _embed_tokens_fast(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed tokens with single all_gather_into_tensor on NPU TP."""
        tp_size = self.embed_tokens.tp_size
        if tp_size > 1 and input_ids.device.type == "npu":
            tp_pg = distributed.named_group("tp", input_ids.device)
            if tp_pg is not None:
                local = F.embedding(input_ids, self.embed_tokens.weight)
                if local.ndim == 2 and local.shape[0] == 1:
                    gathered = local.new_empty((tp_size, local.shape[1]))
                    dist.all_gather_into_tensor(gathered, local.contiguous(), group=tp_pg)
                    return gathered.view(1, -1)
                if local.ndim == 2:
                    gathered = local.new_empty((tp_size, local.shape[0], local.shape[1]))
                    dist.all_gather_into_tensor(gathered, local.contiguous(), group=tp_pg)
                    return gathered.permute(1, 0, 2).reshape(local.shape[0], -1)
                if local.ndim > 2:
                    flat = local.reshape(-1, local.shape[-1]).contiguous()
                    gathered = flat.new_empty((tp_size, flat.shape[0], flat.shape[1]))
                    dist.all_gather_into_tensor(gathered, flat, group=tp_pg)
                    return gathered.permute(1, 0, 2).reshape(*local.shape[:-1], -1)
        return self.embed_tokens(input_ids)

    def _forward_eager_internal(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        inputs_embeds: torch.Tensor | None,
        deepstack_input_embeds: tuple[torch.Tensor, ...] | None,
        gather_residual: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = inputs_embeds if inputs_embeds is not None else self._embed_tokens_fast(input_ids)

        if positions.dtype != torch.int64 or not positions.is_contiguous():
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
            half_dim = self.head_dim // 2
            if len(self.mrope_section) == 3 and sum(self.mrope_section) == half_dim:
                # Gather 3D interleaved mRoPE [t, h, w] frequencies once on NPU
                # into a [N, head_dim] [cos_half | sin_half] table so all layers
                # use Triton split_qkv_rmsnorm_rope instead of 2x rms_norm + npu_mrope.
                if self._mrope_cos_sin.device.type == "npu" and (self.head_dim & (self.head_dim - 1)) == 0:
                    cos_sin_cache = gather_interleaved_mrope(self._mrope_cos_sin, positions, self.mrope_section)
                else:
                    _s0, s1, s2 = self.mrope_section
                    cos_sin_cache = self._mrope_cos_sin[positions[0]].clone()
                    p1 = self._mrope_cos_sin[positions[1]]
                    p2 = self._mrope_cos_sin[positions[2]]
                    h_end = min(half_dim, s1 * 3)
                    w_end = min(half_dim, s2 * 3)
                    cos_sin_cache[:, 1:h_end:3] = p1[:, 1:h_end:3]
                    cos_sin_cache[:, 2:w_end:3] = p2[:, 2:w_end:3]
                    cos_sin_cache[:, half_dim + 1 : half_dim + h_end : 3] = p1[:, half_dim + 1 : half_dim + h_end : 3]
                    cos_sin_cache[:, half_dim + 2 : half_dim + w_end : 3] = p2[:, half_dim + 2 : half_dim + w_end : 3]
                    positions = torch.arange(positions.shape[1], dtype=torch.int64, device=positions.device)
                mrope_sec = None
            else:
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
                hidden.add_(deepstack_input_embeds[i])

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
        self.vision_model = Qwen3VLVisionTransformer(vision_cfg, dtype=dtype, device=device)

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
    ) -> torch.Tensor:
        """Stage 1: vision encode → image_embeds.

        Args:
            pixel_values: ``(total_patches, C*t*p*p)`` flattened patches.
            grid_thw: ``(num_images, 3)`` T/H/W per image.

        Returns:
            ``image_embeds`` of shape
            ``(total_image_tokens, out_hidden_size * (1 + num_deepstacks))``.
        """
        pixel_values = pixel_values.to(dtype=self.vision_model.dtype, device=self.vision_model.device)
        if grid_thw.dtype != torch.int32:
            grid_thw = grid_thw.to(dtype=torch.int32)
        image_embeds = self.vision_model(pixel_values, grid_thw)
        return image_embeds

    def encode_multimodal(self, data: MultimodalData, token_counts: EncoderTokenCounts) -> EncoderOutputs:
        return encode_batched_vision(self.encode, data, token_counts)

    def prepare_multimodal_inputs(self, input_ids: torch.Tensor, data: MultimodalData) -> MultimodalInputs:
        inputs_embeds = self.model._embed_tokens_fast(input_ids)
        if not self.deepstack_num_level:
            return MultimodalInputs(merge_multimodal_embeddings(inputs_embeds, data))
        if (
            self.deepstack_num_level == 3
            and inputs_embeds.device.type == "npu"
            and inputs_embeds.dtype == torch.bfloat16
            and inputs_embeds.shape[1] % 1024 == 0
        ):
            emb_keys = [k for k in data if k.endswith("|embedding")]
            if len(emb_keys) == 1:
                modality = emb_keys[0].removesuffix("|embedding")
                features = data[emb_keys[0]]
                mask = data[f"{modality}|mask"]
                if (
                    isinstance(features, torch.Tensor)
                    and isinstance(mask, torch.Tensor)
                    and features.ndim == 2
                    and features.shape[1] == 4 * inputs_embeds.shape[1]
                    and mask.ndim == 1
                    and mask.numel() == inputs_embeds.shape[0]
                    and mask.dtype == torch.bool
                    and mask.device == inputs_embeds.device
                ):
                    deepstack = merge_multimodal_deepstack3(inputs_embeds, features, mask)
                    return MultimodalInputs(inputs_embeds, deepstack)
        deepstack = tuple(torch.zeros_like(inputs_embeds) for _ in range(self.deepstack_num_level))
        merge_multimodal_embeddings(inputs_embeds, data, deepstack)
        return MultimodalInputs(inputs_embeds, deepstack)

    def compute_logits(self, hidden: torch.Tensor, selected_idxes: torch.Tensor | None) -> torch.Tensor:
        if self.lm_head is None:
            raise RuntimeError("LM head must be loaded or shared before computing logits")
        if selected_idxes is not None and selected_idxes.numel() > 0:
            hidden = hidden.index_select(0, selected_idxes)
        if (
            hidden.shape[0] == 1
            and self.lm_head.gather_output
            and self.lm_head.tp_size > 1
            and hidden.device.type == "npu"
        ):
            tp_pg = distributed.named_group("tp", hidden.device)
            if tp_pg is not None:
                local = F.linear(hidden, self.lm_head.weight, self.lm_head.bias)
                gathered = local.new_empty((self.lm_head.tp_size, local.shape[1]))
                dist.all_gather_into_tensor(gathered, local.contiguous(), group=tp_pg)
                return gathered.view(1, -1)
        return self.lm_head(hidden)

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
        if self.device.type == "npu" and self.dtype in (torch.float16, torch.bfloat16):
            for layer in self.model.layers:
                layer.self_attn.qkv_proj.weight.data = prepare_weights_nz(layer.self_attn.qkv_proj.weight.data)
            if not self.text_cfg.tie_word_embeddings:
                self.lm_head.weight.data = prepare_weights_nz(self.lm_head.weight.data)

    def _load_vision_weights(self, weights: ScopedWeightLoader) -> None:
        load_qwen3_vl_vision_weights(
            self.vision_model,
            weights,
            depth=self.vision_cfg.depth,
            deepstack_levels=len(self.vision_cfg.deepstack_visual_indexes),
        )
