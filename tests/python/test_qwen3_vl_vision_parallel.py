# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two real Gloo ranks, a small FP32 tower and the normal multimodal entry point."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _rank_main(rank: int, store: str) -> None:
    from xllm.python import distributed
    from xllm.python.model_loader import ScopedWeightLoader
    from xllm.python.models.qwen3_vl import Qwen3VLForConditionalGeneration

    from . import conftest  # Installs the same CPU kernel namespace in each spawned interpreter.
    from .test_qwen3_5_vl import _cpu_vision_kernels

    dist.init_process_group("gloo", init_method=store, world_size=2, rank=rank, timeout=timedelta(seconds=45))

    def exchange(x: torch.Tensor, world: int) -> torch.Tensor:
        out = torch.empty_like(x)
        dist.all_to_all_single(out, x.contiguous())
        return out

    def gather(x: torch.Tensor, dim: int, world_size: int) -> torch.Tensor:
        chunks = [torch.empty_like(x) for _ in range(world_size)]
        dist.all_gather(chunks, x.contiguous())
        return torch.cat(chunks, dim=dim)

    try:
        with pytest.MonkeyPatch.context() as patch, torch.inference_mode():
            _cpu_vision_kernels(patch)
            patch.setattr(distributed, "tp_all_to_all", exchange, raising=False)
            patch.setattr(distributed, "tp_all_reduce", dist.all_reduce)
            patch.setattr(distributed, "tp_all_gather", gather)
            config = dict(
                device="cpu",
                dtype="float32",
                hidden_size=16,
                n_layers=0,
                n_heads=4,
                head_dim=4,
                max_position_embeddings=32,
                vocab_size=32,
                mm_hidden_size=32,
                mm_num_attention_heads=4,
                mm_intermediate_size=64,
                mm_num_hidden_layers=3,
                mm_projection_dim=16,
                mm_num_position_embeddings=16,
                mm_deepstack_visual_indexes=[0, 1],
                mm_patch_size=2,
                mm_temporal_patch_size=2,
                mm_spatial_merge_size=2,
                tp_size=2,
                tp_rank=rank,
            )
            torch.manual_seed(731)
            base = Qwen3VLForConditionalGeneration(dict(config, vision_parallel_mode="replicated"))
            params = {
                n.replace("patch_embed.", "patch_embed.proj."): p for n, p in base.vision_model.named_parameters()
            }

            class Checkpoint:
                def has(self, name: str) -> bool:
                    return name in params

                def get_tensor(self, name: str) -> torch.Tensor:
                    return params[name]

            # Three distinct grids, nine merge groups: the SP tail needs padding.
            # The longest item belongs to rank zero in DP, despite being in the middle.
            data = {
                "pixel_values": torch.randn(36, 24),
                "image_grid_thw": torch.tensor([[1, 2, 4], [1, 4, 6], [1, 2, 2]]),
                "pixel_values_videos": torch.randn(16, 24),
                "video_grid_thw": torch.tensor([[2, 2, 4]]),
            }
            counts = {"image": [2, 6, 1], "video": [4]}
            expected = base.encode_multimodal(data, counts)
            for mode in ("dp", "sp", "tp"):
                model = Qwen3VLForConditionalGeneration(dict(config, vision_parallel_mode=mode))
                model._load_vision_weights(ScopedWeightLoader([Checkpoint()]))
                actual = model.encode_multimodal(data, counts)
                for modality, refs in expected.items():
                    assert len(actual[modality]) == len(refs)
                    for out, ref in zip(actual[modality], refs, strict=True):
                        torch.testing.assert_close(out, ref, rtol=3e-5, atol=2e-6)
    finally:
        dist.destroy_process_group()


def test_encoder_modes_preserve_order_and_features(tmp_path: Path) -> None:
    mp.spawn(_rank_main, args=((tmp_path / "vision.store").as_uri(),), nprocs=2, join=True)
