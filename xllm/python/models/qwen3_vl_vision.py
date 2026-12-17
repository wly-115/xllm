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

"""Qwen3-VL vision tower shared by the VLM executor and encoder benchmarks."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from itertools import accumulate
from types import ModuleType
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from xllm.python import distributed
from xllm.python.model_loader import ScopedWeightLoader
from xllm.python.models.qwen3_vl_vision_parallel import attend_sequence_shard, encode_data_shards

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
    vision_model: Qwen3VLVisionTransformer,
    weights: ScopedWeightLoader,
    *,
    depth: int,
    deepstack_levels: int,
) -> None:
    """Load replicated tensors and any rank-local transformer block shards.

    The key layout belongs to ``Qwen3VLVisionTransformer``, so every host that
    reuses that module shares this table. ``deepstack_levels`` is 0 for hosts
    whose checkpoint carries no DeepStack mergers (Qwen3.5).
    """
    params: dict[str, torch.Tensor] = dict(vision_model.named_parameters())

    def copy(param_name: str, ckpt_name: str | None = None) -> None:
        source = ckpt_name or param_name
        if not weights.has(source):
            raise KeyError(f"checkpoint is missing vision tensor {source!r} required by parameter {param_name!r}")
        world = vision_model.layer_tp_size
        rank = vision_model.parallel_rank
        if world > 1 and param_name.startswith("blocks."):
            if ".attn.qkv." in param_name:
                fused = weights.get_tensor(source)
                shards = [weights.shard_value(part, source, 0, rank, world) for part in fused.chunk(3)]
                weights.copy(params[param_name], torch.cat(shards), source)
                return
            if ".mlp.linear_fc1." in param_name:
                weights.load_tensor(params[param_name], source, dim=0, rank=rank, world_size=world)
                return
            if param_name.endswith(("attn.proj.weight", "mlp.linear_fc2.weight")):
                weights.load_tensor(params[param_name], source, dim=1, rank=rank, world_size=world)
                return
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_postshuffle_norm:
            x = self.norm(x.view(-1, self.hidden_size))
        else:
            x = self.norm(x).view(-1, self.hidden_size)
        x = self.linear_fc1(x)
        x = self.act_fn(x)
        return self.linear_fc2(x)


# npu_fusion_attention natively supports head_dim in {64, 128, ...}. Qwen3-VL
# ViT head_dim is 72, so q/k/v are padded to 128 then sliced back. Mirrors
# vllm-ascend's AscendMMEncoderAttention (MIN_PAD_SIZE/MAX_PAD_SIZE).
_MIN_FUSED_HEAD_DIM = 64
_MAX_FUSED_HEAD_DIM = 128


def _vision_backend(x: torch.Tensor) -> ModuleType:
    if x.device.type == "npu":
        # Both ViT ops are provided by torch_npu, including standalone encoders.
        from xllm.python.kernels_npu import vision

        return vision
    from xllm.python import kernels

    return kernels


class _VisionRowLinear(nn.Linear):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        partial = F.linear(x, self.weight)
        distributed.tp_all_reduce(partial)
        return partial + self.bias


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
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads // tp_size
        self.head_dim = hidden_size // num_heads
        self.scaling = self.head_dim**-0.5
        self.qkv = nn.Linear(hidden_size, (hidden_size // tp_size) * 3, bias=True)
        row_linear = _VisionRowLinear if tp_size > 1 else nn.Linear
        self.proj = row_linear(hidden_size // tp_size, hidden_size, bias=True)
        # head_dim 72 is not a native npu_fusion_attention size: pad to 128.
        self.pad_to_max = self.head_dim > _MIN_FUSED_HEAD_DIM and self.head_dim < _MAX_FUSED_HEAD_DIM
        if dtype is not None and device is not None:
            self.to(dtype=dtype, device=device)

    def rotate(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        return _vision_backend(x).vision_rotary_mul(x, cos, sin)

    def forward(
        self,
        x: torch.Tensor,
        actual_seq: list[int],
        rotary_cos_full: torch.Tensor,
        rotary_sin_full: torch.Tensor,
        sp_size: int = 1,
        kv_span: tuple[int, int, list[int]] | None = None,
    ) -> torch.Tensor:
        seq_length = x.shape[0]
        qkv = self.qkv(x).reshape(seq_length, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=1)  # each (seq_length, num_heads, head_dim)

        q = self.rotate(q, rotary_cos_full, rotary_sin_full)
        k = self.rotate(k, rotary_cos_full, rotary_sin_full)
        if kv_span is not None:
            start, stop, kv_ends = kv_span
            full_kv = distributed.tp_all_gather(torch.stack((k, v), dim=1), 0, sp_size)
            k, v = full_kv[start:stop].unbind(1)
            attn_output = self.attend(q, k, v, actual_seq, kv_ends)
        elif sp_size > 1:
            attn_output = attend_sequence_shard(self.attend, q, k, v, actual_seq, sp_size)
        else:
            attn_output = self.attend(q, k, v, actual_seq)
        return self.proj(attn_output.reshape(seq_length, -1).contiguous())

    def attend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        actual_seq: list[int],
        kv_ends: list[int] | None = None,
    ) -> torch.Tensor:
        # actual_seq (CPU cumulative per-frame lengths) is pre-computed once in
        # the ViT forward and reused across all layers — see comment there.
        if self.pad_to_max:
            pad = _MAX_FUSED_HEAD_DIM - self.head_dim
            q = F.pad(q, (0, pad), value=0)
            k = F.pad(k, (0, pad), value=0)
            v = F.pad(v, (0, pad), value=0)
        attn_output = _vision_backend(q).vision_fusion_attention(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            actual_seq_qlen=actual_seq,
            actual_seq_kvlen=actual_seq if kv_ends is None else kv_ends,
            num_heads=q.shape[1],
            scale=self.scaling,
            input_layout="TND",
        )
        if self.pad_to_max:
            attn_output = attn_output[..., : self.head_dim]

        return attn_output


class Qwen3VLVisionMLP(nn.Module):
    """ViT MLP: linear_fc1 → GELU → linear_fc2."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str = "gelu_pytorch_tanh",
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden_size, intermediate_size // tp_size, bias=True)
        if hidden_act == "gelu_pytorch_tanh":
            self.act_fn = nn.GELU(approximate="tanh")
        elif hidden_act == "gelu":
            self.act_fn = nn.GELU()
        elif hidden_act == "silu":
            self.act_fn = nn.SiLU()
        else:
            raise ValueError(f"Unsupported hidden_act: {hidden_act}")
        row_linear = _VisionRowLinear if tp_size > 1 else nn.Linear
        self.linear_fc2 = row_linear(intermediate_size // tp_size, hidden_size, bias=True)
        if dtype is not None and device is not None:
            self.to(dtype=dtype, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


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
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(hidden_size, num_heads, dtype=dtype, device=device, tp_size=tp_size)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.mlp = Qwen3VLVisionMLP(
            hidden_size, intermediate_size, hidden_act, dtype=dtype, device=device, tp_size=tp_size
        )

    def forward(
        self,
        x: torch.Tensor,
        actual_seq: list[int],
        rotary_cos_full: torch.Tensor,
        rotary_sin_full: torch.Tensor,
        sp_size: int = 1,
        kv_span: tuple[int, int, list[int]] | None = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), actual_seq, rotary_cos_full, rotary_sin_full, sp_size, kv_span)
        x = x + self.mlp(self.norm2(x))
        return x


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
        *,
        parallel_mode: str = "replicated",
        parallel_rank: int = 0,
        parallel_size: int = 1,
    ) -> None:
        super().__init__()
        if parallel_mode not in {"replicated", "dp", "tp", "sp", "sp_kv", "adaptive"}:
            raise ValueError(f"unknown vision parallel mode {parallel_mode!r}")
        if not 0 <= parallel_rank < parallel_size:
            raise ValueError("invalid vision parallel rank or size")
        if parallel_mode in {"sp", "tp", "adaptive"} and vision_config.num_heads % parallel_size:
            raise ValueError("vision heads must be divisible by the parallel size")
        if parallel_mode == "tp" and vision_config.intermediate_size % parallel_size:
            raise ValueError("vision MLP width must be divisible by the TP size")
        self.parallel_mode = parallel_mode
        self.parallel_rank = parallel_rank
        self.parallel_size = parallel_size
        self.layer_tp_size = parallel_size if parallel_mode == "tp" else 1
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
                    tp_size=self.layer_tp_size,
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

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        *,
        request_sizes: list[int] | None = None,
    ) -> torch.Tensor:
        grids = grid_thw.tolist()
        pixels = pixel_values.to(device=self.device, dtype=self.dtype, non_blocking=True)
        mode = self.parallel_mode
        if mode == "adaptive":
            mode = self.select_mode(grids)
        if self.parallel_size > 1 and mode == "dp":
            return encode_data_shards(
                self._encode,
                pixels,
                grids,
                self.parallel_size,
                self.parallel_rank,
                self.spatial_merge_size**2,
                self.out_hidden_size,
                request_sizes,
            )
        sp_size = self.parallel_size if mode in {"sp", "sp_kv"} else 1
        return self._encode(pixels, grids, sp_size)

    def select_mode(self, grids: list[list[int]]) -> str:
        # Calibrated on two Ascend ranks. With a dominant frame, image DP leaves
        # its peer waiting while SP splits both the MLP and that frame's attention.
        if any(t != 1 for t, _, _ in grids):
            return "dp"
        lengths = [h * w for _, h, w in grids]
        largest = max(lengths, default=0)
        return "sp" if largest >= 2048 and 3 * largest >= 2 * sum(lengths) else "dp"

    def _encode(self, hidden_states: torch.Tensor, grid_thw_list: list[list[int]], sp_size: int = 1) -> torch.Tensor:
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

        # Add position embeddings
        pos_embeds = self._fast_pos_embed_interpolate(grid_thw_list)
        hidden_states = hidden_states + pos_embeds

        # Rotary position embeddings. The half-width cos/sin table
        # (rotary_dim = head_dim // 2) is identical across all 27 blocks, so
        # expand it to the full head_dim neox table ONCE here (cat((cos, cos))
        # + reshape to the 1S1D r1 layout npu_rotary_mul expects) instead of
        # recomputing it in every layer's attention. Mirrors vllm-ascend's
        # AscendApplyRotaryEmb cat trick.
        rotary_cos, rotary_sin = self._compute_rot_pos_emb(grid_thw_list)
        head_dim = self.hidden_size // self.num_heads
        rotary_cos_full = torch.cat((rotary_cos, rotary_cos), dim=-1).reshape(1, -1, 1, head_dim)
        rotary_sin_full = torch.cat((rotary_sin, rotary_sin), dim=-1).reshape(1, -1, 1, head_dim)

        actual_seq = list(accumulate(h * w for t, h, w in grid_thw_list for _ in range(t)))
        rows = hidden_states.size(0)
        merge = self.spatial_merge_size**2
        kv_span = None
        if sp_size > 1:
            pad = -rows % (merge * sp_size)
            if pad:
                # A separate attention sequence isolates padding from every real frame.
                hidden_states = F.pad(hidden_states, (0, 0, 0, pad))
                rotary_cos_full = F.pad(rotary_cos_full, (0, 0, 0, 0, 0, pad), value=1)
                rotary_sin_full = F.pad(rotary_sin_full, (0, 0, 0, 0, 0, pad))
                actual_seq.append(rows + pad)
            hidden_states = hidden_states.chunk(sp_size)[self.parallel_rank]
            rotary_cos_full = rotary_cos_full.chunk(sp_size, dim=1)[self.parallel_rank].contiguous()
            rotary_sin_full = rotary_sin_full.chunk(sp_size, dim=1)[self.parallel_rank].contiguous()

        if sp_size > 1 and self.parallel_mode == "sp_kv":
            # A query shard can intersect either end of a frame. Include that
            # frame's complete KV interval and describe the shorter local Q interval.
            left = self.parallel_rank * hidden_states.size(0)
            right = left + hidden_states.size(0)
            first = bisect_right(actual_seq, left)
            last = bisect_left(actual_seq, right)
            kv_start = actual_seq[first - 1] if first else 0
            ends = actual_seq[first : last + 1]
            kv_span = (kv_start, ends[-1], [end - kv_start for end in ends])
            actual_seq = [min(end, right) - left for end in ends]

        # Transformer blocks with deepstack feature collection
        deepstack_features: list[torch.Tensor] = []
        for layer_num, blk in enumerate(self.blocks):
            hidden_states = blk(hidden_states, actual_seq, rotary_cos_full, rotary_sin_full, sp_size, kv_span)
            if layer_num in self.deepstack_visual_indexes:
                idx = self.deepstack_visual_indexes.index(layer_num)
                ds_feat = self.deepstack_merger_list[idx](hidden_states)
                deepstack_features.append(ds_feat)

        # Main merger
        main_feature = self.merger(hidden_states)

        # Concatenate: [main, ds_0, ds_1, ...]
        hidden_states = torch.cat(
            [main_feature] + deepstack_features, dim=1
        )  # (total_image_tokens, out_hidden_size * (1 + num_deepstacks))
        if sp_size > 1:
            hidden_states = distributed.tp_all_gather(hidden_states.contiguous(), 0, sp_size)[: rows // merge]
        return hidden_states
