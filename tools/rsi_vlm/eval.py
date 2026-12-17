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

"""Model-agnostic immutable RSI evaluation harness for xLLM VLM pipelines.

Based strictly on upstream xLLM `main` APIs and flags. Supports any xLLM VLM
across:
  - Runners:
      * 'xllm_vlm'      : Native offline inference via xllm_export.VLMMaster in
                          an isolated child process group (supports both native
                          C++/ATB and Python model_impl VLMs, images/video/audio).
      * 'xllm_vlm_http' : Online serving via staged `xllm` server binary +
                          `/v1/chat/completions` (supports server-only flags such
                          as --enable_mm_encoder_dp, concurrent batching, and
                          streaming TTFT).
      * 'custom_cmd'    : Pluggable benchmark command writing candidate output +
                          latencies JSON (e.g., standalone ViT encoder `.pt`
                          replay or custom multi-node harness).
  - Modalities:
      * 'text_logprobs' : Deterministic greedy decoding (temperature=0, top_k=1)
                          with exact prompt_tokens verification (blocks visual
                          token dropping / downscaling cheats), token exact-match
                          rate, step-0 top-k logprob drift, and mean logprob MAE.
      * 'tensor'        : PyTorch `.pt` tensor(s) cosine / MAE / relative L2.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import zlib

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.logger import logger  # noqa: E402

RSI_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = RSI_DIR / "workloads" / "qwen3_vl_prefill.json"

MODALITY_EXTENSIONS: dict[str, str] = {
    "text_logprobs": ".json",
    "tensor": ".pt",
}
SUPPORTED_RUNNERS = ("xllm_vlm", "xllm_vlm_http", "custom_cmd")
SUPPORTED_CACHE_MODES = ("cold", "warm")
SUPPORTED_METRIC_MODES = ("e2e_ms", "ttft_ms")
MEDIA_TYPE_TO_CONTENT_TYPE: dict[str, str] = {
    "image": "image_url",
    "video": "video_url",
    "audio": "audio_url",
}
MEDIA_TYPE_TO_MIME: dict[str, str] = {
    "image": "image/png",
    "video": "video/mp4",
    "audio": "audio/wav",
}

RESULTS_HEADER = [
    "iter",
    "timestamp",
    "commit",
    "verdict",
    "reason",
    "p50_ms",
    "best_p50_ms",
    "speedup_vs_base",
    "gain_vs_best_pct",
    "primary_quality",
    "secondary_quality",
    "aux_quality",
    "build_sec",
    "hypothesis",
]


@dataclass(frozen=True)
class AccuracyMetrics:
    passed: bool
    reason: str
    exact_match: bool
    primary_quality: str
    secondary_quality: str
    aux_quality: str


@dataclass(frozen=True)
class WorkerOutcome:
    ok: bool
    reason: str
    latencies_ms: list[float]
    init_ms: float
    output_path: Path | None
    log_tail: str
    extra: dict[str, Any]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp_path.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    encoded = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, encoded)


def _git_short_head(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _tail_text(path: Path, max_lines: int = 40) -> str:
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:])


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _default_paths_for_config(
    config_path: Path,
    results_arg: Path | None,
    state_arg: Path | None,
) -> tuple[Path, Path]:
    raw_name = config_path.stem
    if config_path.is_file():
        try:
            parsed = json.loads(config_path.read_text(encoding="utf-8"))
            raw_name = str(parsed.get("name") or config_path.stem)
        except Exception:
            raw_name = config_path.stem
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_name).strip("_") or "default"
    results_path = results_arg or (RSI_DIR / f"results_{safe_name}.tsv")
    state_dir = state_arg or (RSI_DIR / ".state" / safe_name)
    return results_path.resolve(), state_dir.resolve()


def _resolve_model_path(config: dict[str, Any], cli_model: str | None) -> Path:
    raw = (
        cli_model
        or os.environ.get("XLLM_VLM_MODEL")
        or config.get("model_path", "")
    )
    if not raw or str(raw).startswith("/path/to/"):
        raise ValueError(
            "Model path is not configured. Set XLLM_VLM_MODEL=/path/to/vlm_model "
            "(or pass --model / update model_path in workload JSON) before running baseline."
        )
    return Path(str(raw)).expanduser().resolve()


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _make_synthetic_rgb_frame(width: int, height: int, seed: int, frame_idx: int = 0) -> bytes:
    """Generate a deterministic, spatially rich RGB24 frame (grids, blocks, gradients, edges)."""
    s1 = (seed * 1103515245 + 12345 + frame_idx * 37) & 0xFFFF
    s2 = (seed * 214013 + 2531011 + frame_idx * 91) & 0xFFFF
    x_shift = (s1 + frame_idx * 17) % max(1, width)
    y_shift = (s2 + frame_idx * 11) % max(1, height)
    box_w = max(16, width // 5)
    box_h = max(16, height // 5)
    grid_step = max(16, min(width, height) // 12)

    try:
        import numpy as np

        xs = np.arange(width, dtype=np.int32)[None, :]
        ys = np.arange(height, dtype=np.int32)[:, None]
        r = ((xs * 255) // max(1, width - 1) + (s1 & 0x3F)) & 0xFF
        g = ((ys * 255) // max(1, height - 1) + (s2 & 0x3F)) & 0xFF
        b = (((xs + ys) * 127) // max(1, width + height - 2) + ((s1 ^ s2) & 0x7F)) & 0xFF

        img = np.stack(
            [
                np.broadcast_to(r, (height, width)),
                np.broadcast_to(g, (height, width)),
                np.broadcast_to(b, (height, width)),
            ],
            axis=-1,
        ).astype(np.uint8)

        # Overlay deterministic grid lines for sharp spatial edges.
        grid_mask = (ys % grid_step == 0) | (xs % grid_step == 0)
        img[grid_mask] = np.array([240, 235, 220], dtype=np.uint8)

        # Overlay moving textured rectangle so each frame/seed has distinct structure.
        x0 = x_shift % max(1, width - box_w) if width > box_w else 0
        y0 = y_shift % max(1, height - box_h) if height > box_h else 0
        sub_y = np.arange(box_h, dtype=np.int32)[:, None]
        sub_x = np.arange(box_w, dtype=np.int32)[None, :]
        checker = ((sub_x // 8) + (sub_y // 8)) % 2 == 0
        patch = np.where(
            checker[:, :, None],
            np.array([(s1 * 3) & 0xFF, 220, (s2 * 5) & 0xFF], dtype=np.uint8),
            np.array([25, (s1 * 7) & 0xFF, 200], dtype=np.uint8),
        )
        img[y0 : y0 + box_h, x0 : x0 + box_w] = patch
        return img.tobytes()
    except ImportError:
        buf = bytearray(width * height * 3)
        x0 = x_shift % max(1, width - box_w) if width > box_w else 0
        y0 = y_shift % max(1, height - box_h) if height > box_h else 0
        r_off = s1 & 0x3F
        g_off = s2 & 0x3F
        b_off = (s1 ^ s2) & 0x7F
        idx = 0
        for y in range(height):
            gy = ((y * 255) // max(1, height - 1) + g_off) & 0xFF
            y_grid = (y % grid_step) == 0
            in_y_box = y0 <= y < y0 + box_h
            for x in range(width):
                if in_y_box and x0 <= x < x0 + box_w:
                    chk = (((x - x0) // 8) + ((y - y0) // 8)) % 2 == 0
                    if chk:
                        buf[idx : idx + 3] = bytes(((s1 * 3) & 0xFF, 220, (s2 * 5) & 0xFF))
                    else:
                        buf[idx : idx + 3] = bytes((25, (s1 * 7) & 0xFF, 200))
                elif y_grid or (x % grid_step) == 0:
                    buf[idx : idx + 3] = b"\xf0\xeb\xdc"
                else:
                    rx = ((x * 255) // max(1, width - 1) + r_off) & 0xFF
                    bx = (((x + y) * 127) // max(1, width + height - 2) + b_off) & 0xFF
                    buf[idx : idx + 3] = bytes((rx, gy, bx))
                idx += 3
        return bytes(buf)


def _encode_rgb_to_png(width: int, height: int, rgb_bytes: bytes) -> bytes:
    stride = width * 3
    rows = bytearray()
    mv = memoryview(rgb_bytes)
    for y in range(height):
        rows.append(0)  # Filter type 0 (None)
        start = y * stride
        rows.extend(mv[start : start + stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(rows), level=1))
        + _png_chunk(b"IEND", b"")
    )


def _make_synthetic_png(width: int, height: int, seed: int) -> bytes:
    rgb = _make_synthetic_rgb_frame(width, height, seed=seed, frame_idx=0)
    return _encode_rgb_to_png(width, height, rgb)


def _write_synthetic_mp4(path: Path, width: int, height: int, num_frames: int, fps: float, seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is not None:
        raw_stream = bytearray()
        for f_idx in range(num_frames):
            raw_stream.extend(_make_synthetic_rgb_frame(width, height, seed=seed, frame_idx=f_idx))
        tmp_out = path.with_suffix(f".tmp.{os.getpid()}.mp4")
        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps}",
            "-i",
            "-",
            "-an",
            "-c:v",
            "mpeg4",
            "-q:v",
            "4",
            "-pix_fmt",
            "yuv420p",
            str(tmp_out),
        ]
        proc = subprocess.run(cmd, input=bytes(raw_stream), stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not tmp_out.is_file():
            err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"ffmpeg failed to generate synthetic MP4: {err_msg}")
        os.replace(tmp_out, path)
        return

    import cv2
    import numpy as np

    tmp_out = path.with_suffix(f".tmp.{os.getpid()}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(tmp_out), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open {tmp_out}")
    try:
        for f_idx in range(num_frames):
            rgb = _make_synthetic_rgb_frame(width, height, seed=seed, frame_idx=f_idx)
            frame_rgb = np.frombuffer(rgb, dtype=np.uint8).reshape((height, width, 3))
            writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    os.replace(tmp_out, path)


def _materialize_media_item(
    spec: dict[str, Any],
    inputs_dir: Path,
    item_tag: str,
    seed_offset: int = 0,
) -> tuple[str, Path]:
    """Resolve or synthesize one media input item and return (media_type, file_path)."""
    kind = str(spec.get("type", ""))
    if kind in ("image", "video", "audio"):
        raw_path = Path(str(spec["path"])).expanduser().resolve()
        if not raw_path.is_file():
            raise ValueError(f"Media input file does not exist: {raw_path}")
        return kind, raw_path

    if kind == "synthetic_image":
        width = int(spec["width"])
        height = int(spec["height"])
        seed = int(spec.get("seed", 42)) + seed_offset
        out_path = inputs_dir / f"{item_tag}_w{width}_h{height}_s{seed}.png"
        if not out_path.is_file():
            _atomic_write_bytes(out_path, _make_synthetic_png(width, height, seed))
        return "image", out_path

    if kind == "synthetic_video":
        width = int(spec["width"])
        height = int(spec["height"])
        num_frames = int(spec["num_frames"])
        fps = float(spec.get("fps", 8.0))
        seed = int(spec.get("seed", 42)) + seed_offset
        out_path = inputs_dir / f"{item_tag}_w{width}_h{height}_f{num_frames}_s{seed}.mp4"
        if not out_path.is_file():
            _write_synthetic_mp4(out_path, width, height, num_frames, fps, seed)
        return "video", out_path

    raise ValueError(f"Unsupported media spec type={kind!r}")


def _materialize_canonical_inputs(
    config: dict[str, Any],
    inputs_dir: Path,
) -> dict[str, str]:
    """Ensure all probe (run 0) media inputs exist on disk and return {rel_key: sha256}."""
    inputs_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for req_idx, req in enumerate(config.get("requests", [])):
        for m_idx, spec in enumerate(req.get("media", [])):
            tag = f"req{req_idx}_m{m_idx}"
            _, resolved_path = _materialize_media_item(spec, inputs_dir, tag, seed_offset=0)
            key = f"{tag}:{resolved_path.name}"
            hashes[key] = _sha256_file(resolved_path)
    return hashes


def _load_and_validate_config(
    config_path: Path,
    cli_model: str | None = None,
    *,
    require_model_files: bool = True,
) -> tuple[dict[str, Any], Path, str]:
    """Fail-fast startup config & invariant validation before any build or worker launch."""
    if not config_path.is_file():
        raise ValueError(f"Workload config not found: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    for section in ("runner", "modality", "build", "benchmark", "accuracy_gate", "mutable_paths"):
        if section not in config:
            raise ValueError(f"Missing required field '{section}' in {config_path}")

    runner = str(config["runner"])
    if runner not in SUPPORTED_RUNNERS:
        raise ValueError(f"Unsupported runner={runner!r}; expected one of {SUPPORTED_RUNNERS}")

    modality = str(config["modality"])
    if modality not in MODALITY_EXTENSIONS:
        raise ValueError(f"Unsupported modality={modality!r}; expected one of {sorted(MODALITY_EXTENSIONS)}")

    bench_cfg = config["benchmark"]
    if int(bench_cfg.get("warmup_runs", 0)) < 0 or int(bench_cfg.get("benchmark_runs", 0)) < 1:
        raise ValueError("benchmark.warmup_runs must be >= 0 and benchmark_runs must be >= 1")
    if int(bench_cfg.get("worker_timeout_sec", 0)) < 10:
        raise ValueError("benchmark.worker_timeout_sec must be >= 10")
    cache_mode = str(bench_cfg.get("cache_mode", "cold"))
    if cache_mode not in SUPPORTED_CACHE_MODES:
        raise ValueError(f"benchmark.cache_mode={cache_mode!r}; expected one of {SUPPORTED_CACHE_MODES}")
    metric_mode = str(bench_cfg.get("metric_mode", "e2e_ms"))
    if metric_mode not in SUPPORTED_METRIC_MODES:
        raise ValueError(f"benchmark.metric_mode={metric_mode!r}; expected one of {SUPPORTED_METRIC_MODES}")
    if metric_mode == "ttft_ms" and runner == "xllm_vlm":
        raise ValueError("metric_mode='ttft_ms' requires runner='xllm_vlm_http' or 'custom_cmd' (offline VLMMaster reports batch E2E)")

    mutable_paths = config["mutable_paths"]
    if not isinstance(mutable_paths, list) or not mutable_paths:
        raise ValueError("mutable_paths must be a non-empty list of repo-relative path prefixes")

    if runner in ("xllm_vlm", "xllm_vlm_http"):
        if modality != "text_logprobs":
            raise ValueError(f"runner={runner!r} requires modality='text_logprobs', got {modality!r}")
        requests_cfg = config.get("requests")
        if not isinstance(requests_cfg, list) or not requests_cfg:
            raise ValueError(f"runner={runner!r} requires a non-empty 'requests' list")

        sampling_cfg = config.get("sampling", {})
        if float(sampling_cfg.get("temperature", 0.0)) != 0.0:
            raise ValueError("VLM RSI requires deterministic greedy decoding: sampling.temperature must be 0.0")
        if int(sampling_cfg.get("max_tokens", 1)) < 1:
            raise ValueError("sampling.max_tokens must be >= 1")

        for req_idx, req in enumerate(requests_cfg):
            if not isinstance(req, dict) or not str(req.get("prompt", "")).strip():
                raise ValueError(f"requests[{req_idx}] must be a dict with non-empty 'prompt'")
            for m_idx, spec in enumerate(req.get("media", [])):
                if not isinstance(spec, dict):
                    raise ValueError(f"requests[{req_idx}].media[{m_idx}] must be an object")
                m_kind = str(spec.get("type", ""))
                if m_kind in ("image", "video", "audio"):
                    if not str(spec.get("path", "")).strip():
                        raise ValueError(f"requests[{req_idx}].media[{m_idx}] missing 'path'")
                    if require_model_files and not Path(str(spec["path"])).expanduser().is_file():
                        raise ValueError(f"Media file does not exist: {spec['path']}")
                elif m_kind == "synthetic_image":
                    if int(spec.get("width", 0)) < 16 or int(spec.get("height", 0)) < 16:
                        raise ValueError(f"requests[{req_idx}].media[{m_idx}] synthetic_image needs width,height >= 16")
                elif m_kind == "synthetic_video":
                    if (
                        int(spec.get("width", 0)) < 16
                        or int(spec.get("height", 0)) < 16
                        or int(spec.get("num_frames", 0)) < 2
                        or float(spec.get("fps", 0.0)) <= 0.0
                    ):
                        raise ValueError(
                            f"requests[{req_idx}].media[{m_idx}] synthetic_video needs width,height>=16, num_frames>=2, fps>0"
                        )
                else:
                    raise ValueError(f"Unsupported media type={m_kind!r} in requests[{req_idx}].media[{m_idx}]")

        if runner == "xllm_vlm":
            if "engine" not in config:
                raise ValueError("runner='xllm_vlm' requires 'engine' section")
            eng = config["engine"]
            for key in ("tp_size", "dp_size", "cp_size", "ep_size"):
                if key in eng and int(eng[key]) < 1:
                    raise ValueError(f"engine.{key} must be >= 1, got {eng[key]}")
            if cache_mode == "cold":
                if bool(eng.get("enable_prefix_cache", False)):
                    raise ValueError("cache_mode='cold' requires engine.enable_prefix_cache=false")
                if int(eng.get("max_encoder_cache_size", 0)) != 0:
                    raise ValueError("cache_mode='cold' requires engine.max_encoder_cache_size=0")
                if int(eng.get("max_processor_cache_items", 0)) != 0:
                    raise ValueError("cache_mode='cold' requires engine.max_processor_cache_items=0")
        else:
            if "server" not in config:
                raise ValueError("runner='xllm_vlm_http' requires 'server' section")
            srv_flags = config["server"].get("flags", {})
            if cache_mode == "cold":
                if bool(srv_flags.get("enable_prefix_cache", False)):
                    raise ValueError("cache_mode='cold' requires server.flags.enable_prefix_cache=false")
                if int(srv_flags.get("max_encoder_cache_size", 0)) != 0:
                    raise ValueError("cache_mode='cold' requires server.flags.max_encoder_cache_size=0")
                if int(srv_flags.get("max_processor_cache_items", 0)) != 0:
                    raise ValueError("cache_mode='cold' requires server.flags.max_processor_cache_items=0")
    else:
        custom_cmd = str(config.get("custom_runner", {}).get("cmd", "")).strip()
        if not custom_cmd:
            raise ValueError("runner='custom_cmd' requires custom_runner.cmd")

    if not require_model_files:
        return config, Path("/mock/VLM-Model"), modality

    model_path = _resolve_model_path(config, cli_model)
    if not model_path.exists():
        raise ValueError(f"Model path does not exist: {model_path}")

    constraints = config.get("constraints", {})
    allowed_types = constraints.get("allowed_model_types", [])
    cfg_json_path = model_path / "config.json"
    if runner in ("xllm_vlm", "xllm_vlm_http") or allowed_types:
        if not cfg_json_path.is_file():
            raise ValueError(f"config.json not found under {model_path}")
        model_cfg = json.loads(cfg_json_path.read_text(encoding="utf-8"))
        model_type = str(model_cfg.get("model_type") or model_cfg.get("model_name") or "")
        if not model_type:
            raise ValueError(f"config.json under {model_path} must contain 'model_type' or 'model_name'")
        if allowed_types and model_type not in allowed_types:
            raise ValueError(
                f"Model model_type={model_type!r} in {cfg_json_path} is not in "
                f"constraints.allowed_model_types={allowed_types}"
            )

    if modality == "tensor":
        try:
            import torch as _torch  # noqa: F401
        except ImportError as exc:
            raise ValueError("PyTorch is required for tensor VLM evaluation") from exc

    return config, model_path, modality


def _verify_immutable_state(
    eval_path: Path,
    config_path: Path,
    state_dir: Path,
    config: dict[str, Any],
) -> tuple[bool, str, dict[str, Any]]:
    manifest_path = state_dir / "baseline" / "manifest.json"
    if not manifest_path.is_file():
        return False, "NO_BASELINE: run 'eval.py baseline' first", {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if _sha256_file(eval_path) != manifest.get("eval_py_sha256"):
        return False, "VIOLATION: eval.py was modified after baseline freeze", manifest
    if _sha256_file(config_path) != manifest.get("workload_json_sha256"):
        return False, "VIOLATION: workload config JSON was modified after baseline freeze", manifest

    golden_path = state_dir / "baseline" / str(manifest.get("golden_file", ""))
    if not golden_path.is_file():
        return False, f"VIOLATION: golden output missing at {golden_path}", manifest
    if _sha256_file(golden_path) != manifest.get("golden_sha256"):
        return False, "VIOLATION: golden baseline output was tampered with", manifest

    expected_inputs = manifest.get("inputs_sha256", {})
    if expected_inputs:
        inputs_dir = state_dir / "inputs"
        current_inputs = _materialize_canonical_inputs(config, inputs_dir)
        if current_inputs != expected_inputs:
            return False, "VIOLATION: workload media inputs changed after baseline freeze", manifest

    return True, "OK", manifest


def _check_mutable_paths(repo_root: Path, allowed_prefixes: list[str]) -> tuple[bool, list[str]]:
    """Ensure all uncommitted/staged/untracked edits relative to HEAD stay inside mutable_paths."""
    try:
        out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=dirty"],
            cwd=str(repo_root),
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        logger.warning(f"Skipping git scope check (git unavailable): {exc}")
        return True, []

    violations: list[str] = []
    for raw_line in out.splitlines():
        if len(raw_line) < 4:
            continue
        rel_path = raw_line[3:].strip()
        if " -> " in rel_path:
            rel_path = rel_path.split(" -> ", 1)[1].strip()
        rel_path = rel_path.strip('"')
        if rel_path.startswith("tools/rsi_vlm/results") or rel_path.startswith("tools/rsi_vlm/.state"):
            continue
        if not any(rel_path.startswith(prefix) for prefix in allowed_prefixes):
            violations.append(rel_path)
    return len(violations) == 0, violations


def _terminate_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError):
        return
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        try:
            os.killpg(pid, 0)
            time.sleep(0.1)
        except ProcessLookupError:
            return
        except PermissionError:
            break
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def _run_shell_step(
    cmd: str,
    cwd: Path,
    log_path: Path,
    timeout_sec: int,
) -> tuple[bool, float, str]:
    if not cmd.strip():
        return True, 0.0, ""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            cmd,
            shell=True,
            cwd=str(cwd),
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            returncode = proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            _terminate_process_group(proc.pid)
            proc.wait()
            elapsed = time.perf_counter() - start
            return False, elapsed, f"TIMEOUT after {timeout_sec}s\n" + _tail_text(log_path)
    elapsed = time.perf_counter() - start
    if returncode != 0:
        return False, elapsed, _tail_text(log_path)
    return True, elapsed, ""


def _load_tensor_dict(pt_path: Path) -> dict[str, Any]:
    import torch

    obj = torch.load(str(pt_path), map_location="cpu", weights_only=True)
    if isinstance(obj, torch.Tensor):
        return {"output": obj}
    if isinstance(obj, (list, tuple)):
        if not obj or not all(isinstance(t, torch.Tensor) for t in obj):
            raise ValueError("Tensor list artifact must be a non-empty sequence of torch.Tensor")
        return {f"output_{idx}": t for idx, t in enumerate(obj)}
    if isinstance(obj, dict):
        if not obj or not all(isinstance(v, torch.Tensor) for v in obj.values()):
            raise ValueError("Tensor dict artifact must be a non-empty dict of torch.Tensor values")
        return {str(k): v for k, v in obj.items()}
    raise ValueError(f"Unsupported .pt artifact root type: {type(obj).__name__}")


def _validate_non_degenerate_output(output_path: Path, modality: str, gate_cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify baseline output is structurally valid, non-empty, and finite before freezing."""
    if modality == "tensor":
        import torch

        tensors = _load_tensor_dict(output_path)
        shapes: dict[str, list[int]] = {}
        for name, tensor in tensors.items():
            if tensor.numel() == 0:
                raise ValueError(f"Tensor '{name}' is empty")
            if not bool(torch.isfinite(tensor).all().item()):
                raise ValueError(f"Tensor '{name}' contains NaN or Inf")
            shapes[name] = list(tensor.shape)
        return {"tensor_shapes": shapes}

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    reqs = payload.get("requests")
    if not isinstance(reqs, list) or not reqs:
        raise ValueError("text_logprobs artifact must contain a non-empty 'requests' list")

    require_logprobs = bool(gate_cfg.get("require_logprobs", True))
    prompt_tokens_list: list[int] = []
    completion_tokens_list: list[int] = []
    for idx, item in enumerate(reqs):
        p_tok = int(item.get("prompt_tokens", 0))
        if p_tok <= 0:
            raise ValueError(f"Request {idx} has non-positive prompt_tokens={p_tok}")
        tok_ids = item.get("token_ids", [])
        text = str(item.get("text", ""))
        steps = item.get("steps", [])
        c_tok = int(item.get("completion_tokens", len(tok_ids) or len(steps)))
        if c_tok <= 0 and not text:
            raise ValueError(f"Request {idx} generated 0 tokens and empty text")
        if require_logprobs and not steps:
            raise ValueError(
                f"Request {idx} returned no logprob steps while accuracy_gate.require_logprobs=true"
            )
        for s_idx, step in enumerate(steps):
            lp = float(step.get("logprob", float("nan")))
            if not math.isfinite(lp):
                raise ValueError(f"Request {idx} step {s_idx} has non-finite logprob={lp}")
            for cand in step.get("top_logprobs", []):
                tlp = float(cand.get("logprob", float("nan")))
                if not math.isfinite(tlp):
                    raise ValueError(f"Request {idx} step {s_idx} has non-finite top_logprob={tlp}")
        prompt_tokens_list.append(p_tok)
        completion_tokens_list.append(c_tok)

    return {
        "num_requests": len(reqs),
        "prompt_tokens": prompt_tokens_list,
        "completion_tokens": completion_tokens_list,
    }


def _evaluate_tensor_accuracy(
    golden_path: Path,
    candidate_path: Path,
    gate_cfg: dict[str, Any],
) -> AccuracyMetrics:
    import torch

    try:
        gold_map = _load_tensor_dict(golden_path)
        cand_map = _load_tensor_dict(candidate_path)
    except Exception as exc:
        return AccuracyMetrics(False, f"TENSOR_LOAD_ERROR:{exc}", False, "cos=0", "mae=inf", "rel_l2=inf")

    if sorted(gold_map.keys()) != sorted(cand_map.keys()):
        return AccuracyMetrics(
            False,
            f"TENSOR_KEYS_MISMATCH:{sorted(cand_map.keys())}!={sorted(gold_map.keys())}",
            False,
            "cos=0",
            "mae=inf",
            "rel_l2=inf",
        )

    min_cos = 1.0
    max_mae = 0.0
    max_rel_l2 = 0.0
    for key in sorted(gold_map.keys()):
        g = gold_map[key]
        c = cand_map[key]
        if tuple(g.shape) != tuple(c.shape):
            return AccuracyMetrics(
                False,
                f"SHAPE_MISMATCH({key}):{list(c.shape)}!={list(g.shape)}",
                False,
                "cos=0",
                "mae=inf",
                "rel_l2=inf",
            )
        if not bool(torch.isfinite(c).all().item()):
            return AccuracyMetrics(False, f"NON_FINITE({key})", False, "cos=0", "mae=inf", "rel_l2=inf")

        gf = g.to(torch.float64).reshape(-1)
        cf = c.to(torch.float64).reshape(-1)
        diff = gf - cf
        mae = float(torch.mean(torch.abs(diff)).item())
        g_norm = float(torch.linalg.vector_norm(gf).item())
        c_norm = float(torch.linalg.vector_norm(cf).item())
        d_norm = float(torch.linalg.vector_norm(diff).item())
        rel_l2 = d_norm / max(g_norm, 1e-8)
        denom = g_norm * c_norm
        cos = 1.0 if denom <= 1e-12 and d_norm <= 1e-12 else (float(torch.dot(gf, cf).item()) / max(denom, 1e-12))
        min_cos = min(min_cos, cos)
        max_mae = max(max_mae, mae)
        max_rel_l2 = max(max_rel_l2, rel_l2)

    failures: list[str] = []
    min_cos_req = float(gate_cfg.get("min_tensor_cosine", 0.9995))
    max_mae_req = float(gate_cfg.get("max_tensor_mae", 0.02))
    max_rel_req = float(gate_cfg.get("max_tensor_rel_l2", 0.05))
    if min_cos < min_cos_req:
        failures.append(f"cos({min_cos:.6f}<{min_cos_req})")
    if max_mae > max_mae_req:
        failures.append(f"mae({max_mae:.6f}>{max_mae_req})")
    if max_rel_l2 > max_rel_req:
        failures.append(f"rel_l2({max_rel_l2:.6f}>{max_rel_req})")

    passed = len(failures) == 0
    reason = "OK" if passed else "ACC_FAIL:" + ",".join(failures)
    return AccuracyMetrics(
        passed=passed,
        reason=reason,
        exact_match=False,
        primary_quality=f"cos={min_cos:.6f}",
        secondary_quality=f"mae={max_mae:.6f}",
        aux_quality=f"rel_l2={max_rel_l2:.6f}",
    )


def _step_token_key(entry: dict[str, Any]) -> str:
    tid = entry.get("token_id")
    if tid is not None and int(tid) >= 0:
        return f"id:{int(tid)}"
    return f"tok:{entry.get('token', '')}"


def _extract_token_sequence(req: dict[str, Any]) -> list[str]:
    token_ids = req.get("token_ids")
    if isinstance(token_ids, list) and token_ids:
        return [f"id:{int(t)}" for t in token_ids]
    steps = req.get("steps")
    if isinstance(steps, list) and steps:
        return [_step_token_key(s) for s in steps]
    text = str(req.get("text", ""))
    return [f"char:{ch}" for ch in text] if text else []


def _evaluate_text_logprobs_accuracy(
    golden_path: Path,
    candidate_path: Path,
    gate_cfg: dict[str, Any],
) -> AccuracyMetrics:
    try:
        gold = json.loads(golden_path.read_text(encoding="utf-8"))
        cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return AccuracyMetrics(False, f"JSON_LOAD_ERROR:{exc}", False, "tok_match=0", "lp_mae=inf", "lp0_max=inf")

    g_reqs = gold.get("requests", [])
    c_reqs = cand.get("requests", [])
    if len(g_reqs) != len(c_reqs) or not g_reqs:
        return AccuracyMetrics(
            False,
            f"REQ_COUNT_MISMATCH:{len(c_reqs)}!={len(g_reqs)}",
            False,
            "tok_match=0",
            "lp_mae=inf",
            "lp0_max=inf",
        )

    require_exact_prompt = bool(gate_cfg.get("require_exact_prompt_tokens", True))
    require_logprobs = bool(gate_cfg.get("require_logprobs", True))
    max_len_diff = int(gate_cfg.get("max_len_diff", 0))
    min_tok_match = float(gate_cfg.get("min_token_match_rate", 1.0))
    max_first_lp_diff = float(gate_cfg.get("max_first_token_logprob_diff", 0.10))
    max_lp_mae = float(gate_cfg.get("max_logprob_mae", 0.05))
    min_topk_overlap = float(gate_cfg.get("min_topk_overlap", 0.80))

    failures: list[str] = []
    total_tok_slots = 0
    matched_tok_slots = 0
    all_lp_diffs: list[float] = []
    first_lp_max = 0.0
    topk_overlaps: list[float] = []
    saw_any_lp = False

    for idx, (gr, cr) in enumerate(zip(g_reqs, c_reqs)):
        gp = int(gr.get("prompt_tokens", 0))
        cp = int(cr.get("prompt_tokens", 0))
        if require_exact_prompt and cp != gp:
            failures.append(f"prompt_tokens[{idx}]({cp}!={gp})")

        g_seq = _extract_token_sequence(gr)
        c_seq = _extract_token_sequence(cr)
        if not c_seq:
            failures.append(f"empty_output[{idx}]")
            continue
        if abs(len(c_seq) - len(g_seq)) > max_len_diff:
            failures.append(f"len_diff[{idx}]({len(c_seq)}!={len(g_seq)})")

        slots = max(len(g_seq), len(c_seq))
        total_tok_slots += slots
        matched_tok_slots += sum(1 for a, b in zip(g_seq, c_seq) if a == b)

        g_steps = gr.get("steps", [])
        c_steps = cr.get("steps", [])
        if require_logprobs and not c_steps:
            failures.append(f"missing_logprobs[{idx}]")
            continue

        if g_steps and c_steps:
            saw_any_lp = True
            for step_idx, (gs, cs) in enumerate(zip(g_steps, c_steps)):
                c_lp = float(cs.get("logprob", float("nan")))
                if not math.isfinite(c_lp):
                    failures.append(f"non_finite_lp[{idx}:{step_idx}]")
                    continue

                g_top = {_step_token_key(t): float(t["logprob"]) for t in gs.get("top_logprobs", [])}
                c_top = {_step_token_key(t): float(t["logprob"]) for t in cs.get("top_logprobs", [])}
                if not g_top:
                    g_top = {_step_token_key(gs): float(gs["logprob"])}
                if not c_top:
                    c_top = {_step_token_key(cs): c_lp}
                if not all(math.isfinite(v) for v in c_top.values()):
                    failures.append(f"non_finite_toplp[{idx}:{step_idx}]")
                    continue

                common_keys = [k for k in g_top if k in c_top]
                if step_idx == 0:
                    overlap = len(common_keys) / max(1, len(g_top))
                    topk_overlaps.append(overlap)
                    if not common_keys:
                        first_lp_max = max(first_lp_max, float("inf"))
                for key in common_keys:
                    diff = abs(g_top[key] - c_top[key])
                    all_lp_diffs.append(diff)
                    if step_idx == 0:
                        first_lp_max = max(first_lp_max, diff)

    tok_match_rate = matched_tok_slots / max(1, total_tok_slots)
    lp_mae = (sum(all_lp_diffs) / len(all_lp_diffs)) if all_lp_diffs else (0.0 if not require_logprobs else float("inf"))
    mean_topk_overlap = (sum(topk_overlaps) / len(topk_overlaps)) if topk_overlaps else (1.0 if not require_logprobs else 0.0)

    if tok_match_rate < min_tok_match:
        failures.append(f"tok_match({tok_match_rate:.4f}<{min_tok_match})")
    if require_logprobs and saw_any_lp:
        if first_lp_max > max_first_lp_diff:
            failures.append(f"first_lp_max({first_lp_max:.4f}>{max_first_lp_diff})")
        if lp_mae > max_lp_mae:
            failures.append(f"lp_mae({lp_mae:.4f}>{max_lp_mae})")
        if mean_topk_overlap < min_topk_overlap:
            failures.append(f"topk_overlap({mean_topk_overlap:.3f}<{min_topk_overlap})")

    passed = len(failures) == 0
    exact_match = passed and tok_match_rate == 1.0 and first_lp_max <= 1e-6 and lp_mae <= 1e-6
    reason = "EXACT_MATCH" if exact_match else ("OK" if passed else "ACC_FAIL:" + ",".join(failures[:6]))
    return AccuracyMetrics(
        passed=passed,
        reason=reason,
        exact_match=exact_match,
        primary_quality=f"tok_match={tok_match_rate:.4f}",
        secondary_quality=f"lp_mae={lp_mae:.4f}",
        aux_quality=f"lp0_max={first_lp_max:.4f};topk={mean_topk_overlap:.2f}",
    )


def _evaluate_accuracy(
    golden_path: Path,
    candidate_path: Path,
    modality: str,
    gate_cfg: dict[str, Any],
) -> AccuracyMetrics:
    if _sha256_file(golden_path) == _sha256_file(candidate_path):
        if modality == "tensor":
            return AccuracyMetrics(True, "EXACT_MATCH", True, "cos=1.000000", "mae=0.000000", "rel_l2=0.000000")
        return AccuracyMetrics(
            True,
            "EXACT_MATCH",
            True,
            "tok_match=1.0000",
            "lp_mae=0.0000",
            "lp0_max=0.0000;topk=1.00",
        )

    if modality == "tensor":
        return _evaluate_tensor_accuracy(golden_path, candidate_path, gate_cfg)
    return _evaluate_text_logprobs_accuracy(golden_path, candidate_path, gate_cfg)


def _apply_prompt_tag(prompt: str, run_tag: str | None) -> str:
    if not run_tag:
        return prompt
    return f"{prompt} [{run_tag}]"


def _build_run_payloads(
    requests_cfg: list[dict[str, Any]],
    inputs_dir: Path,
    *,
    cache_mode: str,
    bust_cache_per_run: bool,
    vary_prompt_on_warm: bool,
    run_kind: str,
    run_idx: int,
) -> list[dict[str, Any]]:
    """Build deterministic media bytes + prompts for one warmup or benchmark pass.

    Canonical probe pass is (run_kind == 'bench', run_idx == 0), which always uses
    seed_offset=0 and untouched prompts so accuracy comparison is bit-for-bit reproducible.
    """
    is_canonical = run_kind == "bench" and run_idx == 0
    if is_canonical:
        seed_offset = 0
        run_tag: str | None = None
    elif cache_mode == "cold" and bust_cache_per_run:
        seed_offset = (1000 + run_idx) if run_kind == "warmup" else (2000 + run_idx)
        prefix = "w" if run_kind == "warmup" else "b"
        run_tag = f"run={prefix}{run_idx:03d}"
    elif cache_mode == "warm" and vary_prompt_on_warm:
        seed_offset = 0
        prefix = "w" if run_kind == "warmup" else "b"
        run_tag = f"turn={prefix}{run_idx:03d}"
    else:
        seed_offset = 0
        run_tag = None

    batch: list[dict[str, Any]] = []
    for req_idx, req in enumerate(requests_cfg):
        media_items: list[tuple[str, bytes]] = []
        for m_idx, spec in enumerate(req.get("media", [])):
            tag = f"req{req_idx}_m{m_idx}"
            m_type, file_path = _materialize_media_item(spec, inputs_dir, tag, seed_offset=seed_offset)
            raw_bytes = file_path.read_bytes()
            media_items.append((m_type, raw_bytes))
        batch.append(
            {
                "id": str(req.get("id") or f"req_{req_idx}"),
                "prompt": _apply_prompt_tag(str(req["prompt"]), run_tag),
                "media": media_items,
            }
        )
    return batch


def _serialize_sequence_output(req_id: str, req_out: Any) -> dict[str, Any]:
    if req_out.status is not None and not req_out.status.ok:
        raise RuntimeError(f"VLM request {req_id} failed: {req_out.status.message}")
    if not req_out.outputs:
        raise RuntimeError(f"VLM request {req_id} returned 0 SequenceOutputs")

    seq = req_out.outputs[0]
    usage = req_out.usage
    prompt_tokens = int(getattr(usage, "num_prompt_tokens", 0)) if usage is not None else 0
    completion_tokens = int(getattr(usage, "num_generated_tokens", 0)) if usage is not None else 0
    cached_tokens = int(getattr(usage, "num_cached_tokens", 0)) if usage is not None else 0

    steps: list[dict[str, Any]] = []
    raw_logprobs = getattr(seq, "logprobs", None)
    if raw_logprobs:
        for lp in raw_logprobs:
            top_list: list[dict[str, Any]] = []
            raw_top = getattr(lp, "top_logprobs", None)
            if raw_top:
                for cand in raw_top:
                    top_list.append(
                        {
                            "token_id": int(cand.token_id),
                            "token": str(cand.token),
                            "logprob": round(float(cand.logprob), 6),
                        }
                    )
            steps.append(
                {
                    "token_id": int(lp.token_id),
                    "token": str(lp.token),
                    "logprob": round(float(lp.logprob), 6),
                    "top_logprobs": top_list,
                }
            )

    token_ids = [int(t) for t in (getattr(seq, "token_ids", None) or [])]
    if completion_tokens == 0:
        completion_tokens = len(token_ids) or len(steps)

    return {
        "id": req_id,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "text": str(getattr(seq, "text", "")),
        "token_ids": token_ids,
        "finish_reason": str(getattr(seq, "finish_reason", "") or ""),
        "steps": steps,
    }


def _worker_xllm_vlm_entry(job_path: Path) -> int:
    """Isolated benchmark worker driving xllm_export.VLMMaster on upstream main."""
    job = json.loads(job_path.read_text(encoding="utf-8"))
    result_path = Path(job["result_path"])
    output_path = Path(job["output_path"])
    inputs_dir = Path(job["inputs_dir"])
    model_path = str(job["model_path"])
    engine_cfg = job["engine"]
    sampling_cfg = job["sampling"]
    requests_cfg = job["requests"]
    warmup_runs = int(job["warmup_runs"])
    benchmark_runs = int(job["benchmark_runs"])
    cache_mode = str(job["cache_mode"])
    bust_cache_per_run = bool(job["bust_cache_per_run"])
    vary_prompt_on_warm = bool(job["vary_prompt_on_warm"])

    rsi_pkg_root = REPO_ROOT / "build" / "rsi_pkg"
    if (rsi_pkg_root / "xllm").is_dir():
        while str(REPO_ROOT) in sys.path:
            sys.path.remove(str(REPO_ROOT))
        if str(rsi_pkg_root) not in sys.path:
            sys.path.insert(0, str(rsi_pkg_root))

    import xllm

    export_mod = xllm.xllm_export
    spawn_worker_dir = str(Path(xllm.__file__).resolve().parent)

    from xllm.pybind import utils as pybind_utils

    model_type = pybind_utils._infer_model_type(model_path)
    model_impl = pybind_utils._normalize_model_impl(str(engine_cfg.get("model_impl", "native")))
    if pybind_utils._is_python_model_impl(model_impl):
        pybind_utils._configure_python_runtime()

    options = export_mod.Options()
    options.model_path = model_path
    options.backend = "vlm"
    options.model_impl = model_impl
    options.task_type = str(engine_cfg.get("task_type", "generate"))
    options.enable_offline_inference = True
    options.is_local = True
    options.disable_log_stats = True
    options.spawn_worker_path = spawn_worker_dir
    options.master_node_addr = f"127.0.0.1:{pybind_utils.get_free_port()}"

    options.tp_size = int(engine_cfg.get("tp_size", 1))
    options.dp_size = int(engine_cfg.get("dp_size", 1))
    options.cp_size = int(engine_cfg.get("cp_size", 1))
    options.ep_size = int(engine_cfg.get("ep_size", 1))
    options.communication_backend = str(engine_cfg.get("communication_backend", "hccl"))
    options.npu_kernel_backend = str(engine_cfg.get("npu_kernel_backend", "AUTO"))

    options.block_size = int(engine_cfg.get("block_size", 128))
    options.max_cache_size = int(engine_cfg.get("max_cache_size", 0))
    options.max_memory_utilization = float(engine_cfg.get("max_memory_utilization", 0.8))
    options.max_tokens_per_batch = int(engine_cfg.get("max_tokens_per_batch", 10240))
    options.max_seqs_per_batch = int(engine_cfg.get("max_seqs_per_batch", 256))
    options.max_tokens_per_chunk_for_prefill = int(engine_cfg.get("max_tokens_per_chunk_for_prefill", -1))

    options.enable_prefix_cache = bool(engine_cfg.get("enable_prefix_cache", False))
    options.enable_chunked_prefill = bool(engine_cfg.get("enable_chunked_prefill", True))
    options.enable_schedule_overlap = bool(engine_cfg.get("enable_schedule_overlap", False))

    options.limit_image_per_prompt = int(engine_cfg.get("limit_image_per_prompt", 8))
    options.max_encoder_cache_size = int(engine_cfg.get("max_encoder_cache_size", 0))
    options.max_processor_cache_items = int(engine_cfg.get("max_processor_cache_items", 0))
    options.max_vit_attention_units_per_chunk = int(engine_cfg.get("max_vit_attention_units_per_chunk", 0))

    options.enable_graph = bool(engine_cfg.get("enable_graph", False))
    options.enable_graph_mode_decode_no_padding = bool(engine_cfg.get("enable_graph_mode_decode_no_padding", False))
    options.enable_prefill_piecewise_graph = bool(engine_cfg.get("enable_prefill_piecewise_graph", False))
    options.max_tokens_for_graph_mode = int(engine_cfg.get("max_tokens_for_graph_mode", 2048))

    options.enable_shm = bool(engine_cfg.get("enable_shm", True))
    options.input_shm_size = int(engine_cfg.get("input_shm_size", 1024))
    options.output_shm_size = int(engine_cfg.get("output_shm_size", 128))
    options.use_cpp_chat_template = bool(engine_cfg.get("use_cpp_chat_template", True))

    enable_rolling = bool(engine_cfg.get("enable_rolling_load", False))
    options.enable_manual_loader = bool(engine_cfg.get("enable_manual_loader", False)) or enable_rolling
    options.enable_rolling_load = enable_rolling
    if "rolling_load_num_cached_layers" in engine_cfg:
        options.rolling_load_num_cached_layers = int(engine_cfg["rolling_load_num_cached_layers"])
    if "rolling_load_num_rolling_slots" in engine_cfg:
        options.rolling_load_num_rolling_slots = int(engine_cfg["rolling_load_num_rolling_slots"])
    if "kv_cache_dtype" in engine_cfg:
        options.kv_cache_dtype = str(engine_cfg["kv_cache_dtype"])
    if "enable_flashcomm1" in engine_cfg:
        options.enable_flashcomm1 = bool(engine_cfg["enable_flashcomm1"])
    if "enable_mmrs_fusion" in engine_cfg:
        options.enable_mmrs_fusion = bool(engine_cfg["enable_mmrs_fusion"])
    if "mmrs_comm_mode" in engine_cfg:
        options.mmrs_comm_mode = str(engine_cfg["mmrs_comm_mode"])

    t_init = time.perf_counter()
    export_mod.init_config_from_option(options, model_type)
    master = export_mod.VLMMaster(options)
    pybind_utils._register_python_host_shutdown(master)
    init_ms = (time.perf_counter() - t_init) * 1000.0

    def _make_request_params() -> Any:
        rp = export_mod.RequestParams()
        rp.max_tokens = int(sampling_cfg.get("max_tokens", 1))
        rp.temperature = 0.0
        rp.top_k = 1
        rp.top_p = 1.0
        rp.ignore_eos = bool(sampling_cfg.get("ignore_eos", True))
        top_lp = int(sampling_cfg.get("top_logprobs", 5))
        if top_lp > 0:
            rp.logprobs = True
            rp.top_logprobs = top_lp
        return rp

    def _run_batch(run_kind: str, run_idx: int) -> tuple[float, list[dict[str, Any]]]:
        payloads = _build_run_payloads(
            requests_cfg,
            inputs_dir,
            cache_mode=cache_mode,
            bust_cache_per_run=bust_cache_per_run,
            vary_prompt_on_warm=vary_prompt_on_warm,
            run_kind=run_kind,
            run_idx=run_idx,
        )
        conversations: list[list[Any]] = []
        params_list: list[Any] = []
        for item in payloads:
            contents: list[Any] = []
            for m_type, raw_bytes in item["media"]:
                contents.append(export_mod.MMContent(MEDIA_TYPE_TO_CONTENT_TYPE[m_type], binary=raw_bytes))
            contents.append(export_mod.MMContent("text", text=item["prompt"]))
            conversations.append([export_mod.Message("user", contents)])
            params_list.append(_make_request_params())

        outputs: list[Any] = [None] * len(conversations)
        lock = threading.Lock()

        def _callback(index: int, out: Any) -> bool:
            with lock:
                outputs[index] = out
            return True

        t0 = time.perf_counter()
        master.handle_batch_request(conversations, params_list, _callback)
        master.generate()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        serialized: list[dict[str, Any]] = []
        for item, out in zip(payloads, outputs):
            if out is None:
                raise RuntimeError(f"Missing RequestOutput for {item['id']}")
            serialized.append(_serialize_sequence_output(item["id"], out))
        return dt_ms, serialized

    for w_idx in range(warmup_runs):
        _run_batch("warmup", w_idx)

    latencies_ms: list[float] = []
    captured_requests: list[dict[str, Any]] | None = None
    total_prompt_tokens = 0
    total_gen_tokens = 0

    for b_idx in range(benchmark_runs):
        dt_ms, batch_out = _run_batch("bench", b_idx)
        if cache_mode == "cold":
            for req_out in batch_out:
                if int(req_out.get("cached_tokens", 0)) > 0:
                    raise RuntimeError(
                        f"CACHE_LEAK_VIOLATION: request {req_out['id']} reported "
                        f"cached_tokens={req_out['cached_tokens']} in cold cache_mode"
                    )
        latencies_ms.append(dt_ms)
        if b_idx == 0:
            captured_requests = batch_out
            total_prompt_tokens = sum(int(r["prompt_tokens"]) for r in batch_out)
            total_gen_tokens = sum(int(r["completion_tokens"]) for r in batch_out)

    assert captured_requests is not None
    _atomic_write_json(output_path, {"requests": captured_requests})
    _atomic_write_json(
        result_path,
        {
            "ok": True,
            "init_ms": round(init_ms, 2),
            "latencies_ms": [round(x, 3) for x in latencies_ms],
            "total_prompt_tokens": total_prompt_tokens,
            "total_gen_tokens": total_gen_tokens,
        },
    )
    try:
        pybind_utils.terminate_process(os.getpid())
    except Exception:
        pass
    return 0


def _http_chat_request(
    base_url: str,
    model_id: str,
    item: dict[str, Any],
    sampling_cfg: dict[str, Any],
    metric_mode: str,
    timeout_sec: int,
) -> tuple[float, dict[str, Any]]:
    content_parts: list[dict[str, Any]] = []
    for m_type, raw_bytes in item["media"]:
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        mime = MEDIA_TYPE_TO_MIME[m_type]
        c_type = MEDIA_TYPE_TO_CONTENT_TYPE[m_type]
        content_parts.append({"type": c_type, c_type: {"url": f"data:{mime};base64,{b64}"}})
    content_parts.append({"type": "text", "text": item["prompt"]})

    stream = metric_mode == "ttft_ms"
    top_lp = int(sampling_cfg.get("top_logprobs", 5))
    body: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": content_parts}],
        "max_tokens": int(sampling_cfg.get("max_tokens", 1)),
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "ignore_eos": bool(sampling_cfg.get("ignore_eos", True)),
        "logprobs": top_lp > 0,
        "stream": stream,
    }
    if top_lp > 0:
        body["top_logprobs"] = top_lp
    if stream:
        body["stream_options"] = {"include_usage": True}

    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    ttft_ms: float | None = None
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            raw = resp.read().decode("utf-8")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        data = json.loads(raw)
        choice = data["choices"][0]
        msg_text = str(choice.get("message", {}).get("content", "") or "")
        usage = data.get("usage", {})
        steps: list[dict[str, Any]] = []
        lp_block = (choice.get("logprobs") or {}).get("content") or []
        for entry in lp_block:
            top_entries = [
                {
                    "token_id": int(t.get("token_id", -1)),
                    "token": str(t.get("token", "")),
                    "logprob": round(float(t.get("logprob", 0.0)), 6),
                }
                for t in (entry.get("top_logprobs") or [])
            ]
            steps.append(
                {
                    "token_id": int(entry.get("token_id", -1)),
                    "token": str(entry.get("token", "")),
                    "logprob": round(float(entry.get("logprob", 0.0)), 6),
                    "top_logprobs": top_entries,
                }
            )
        return elapsed_ms, {
            "id": item["id"],
            "prompt_tokens": int(usage.get("prompt_tokens", 0)),
            "completion_tokens": int(usage.get("completion_tokens", len(steps))),
            "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
            "text": msg_text,
            "token_ids": [s["token_id"] for s in steps if s["token_id"] >= 0],
            "finish_reason": str(choice.get("finish_reason") or ""),
            "steps": steps,
        }

    text_chunks: list[str] = []
    steps = []
    usage = {}
    finish_reason = ""
    with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            chunk = json.loads(payload_str)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            piece = delta.get("content")
            if piece:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                text_chunks.append(str(piece))
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            lp_block = (choice.get("logprobs") or {}).get("content") or []
            for entry in lp_block:
                if ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                top_entries = [
                    {
                        "token_id": int(t.get("token_id", -1)),
                        "token": str(t.get("token", "")),
                        "logprob": round(float(t.get("logprob", 0.0)), 6),
                    }
                    for t in (entry.get("top_logprobs") or [])
                ]
                steps.append(
                    {
                        "token_id": int(entry.get("token_id", -1)),
                        "token": str(entry.get("token", "")),
                        "logprob": round(float(entry.get("logprob", 0.0)), 6),
                        "top_logprobs": top_entries,
                    }
                )
    total_ms = (time.perf_counter() - t0) * 1000.0
    measured_ms = ttft_ms if ttft_ms is not None else total_ms
    return measured_ms, {
        "id": item["id"],
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", len(steps))),
        "cached_tokens": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)),
        "text": "".join(text_chunks),
        "token_ids": [s["token_id"] for s in steps if s["token_id"] >= 0],
        "finish_reason": finish_reason,
        "steps": steps,
    }


def _worker_xllm_vlm_http_entry(job_path: Path) -> int:
    """Isolated benchmark worker launching staged `xllm` server and querying /v1/chat/completions."""
    job = json.loads(job_path.read_text(encoding="utf-8"))
    result_path = Path(job["result_path"])
    output_path = Path(job["output_path"])
    inputs_dir = Path(job["inputs_dir"])
    model_path = str(job["model_path"])
    server_cfg = job["server"]
    sampling_cfg = job["sampling"]
    requests_cfg = job["requests"]
    warmup_runs = int(job["warmup_runs"])
    benchmark_runs = int(job["benchmark_runs"])
    cache_mode = str(job["cache_mode"])
    metric_mode = str(job["metric_mode"])
    bust_cache_per_run = bool(job["bust_cache_per_run"])
    vary_prompt_on_warm = bool(job["vary_prompt_on_warm"])
    concurrency = max(1, int(job.get("concurrency", len(requests_cfg))))
    req_timeout = int(job.get("request_timeout_sec", 600))

    staged_bin = REPO_ROOT / "build" / "rsi_pkg" / "xllm" / "xllm"
    server_bin = str(staged_bin) if staged_bin.is_file() else (shutil.which("xllm") or "")
    if not server_bin:
        raise RuntimeError(f"xllm server binary not found at {staged_bin} or in PATH")

    port = _find_free_port()
    master_port = _find_free_port()
    model_id = str(server_cfg.get("model_id") or Path(model_path).name)
    cmd = [
        server_bin,
        f"--model={model_path}",
        f"--model_id={model_id}",
        f"--port={port}",
        f"--master_node_addr=127.0.0.1:{master_port}",
        "--backend=vlm",
    ]
    for flag_name, flag_val in server_cfg.get("flags", {}).items():
        if isinstance(flag_val, bool):
            cmd.append(f"--{flag_name}={'true' if flag_val else 'false'}")
        else:
            cmd.append(f"--{flag_name}={flag_val}")

    server_log = result_path.parent / "server.log"
    startup_timeout = int(server_cfg.get("startup_timeout_sec", 600))
    base_url = f"http://127.0.0.1:{port}"
    t_init = time.perf_counter()

    with server_log.open("w", encoding="utf-8") as srv_handle:
        proc = subprocess.Popen(
            cmd,
            cwd=str(staged_bin.parent if staged_bin.is_file() else REPO_ROOT),
            stdout=srv_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + startup_timeout
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"xllm server exited early (rc={proc.returncode}):\n{_tail_text(server_log)}")
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except (urllib.error.URLError, OSError):
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError(f"xllm server failed to become healthy within {startup_timeout}s")
            init_ms = (time.perf_counter() - t_init) * 1000.0

            def _run_batch(run_kind: str, run_idx: int) -> tuple[float, list[dict[str, Any]]]:
                payloads = _build_run_payloads(
                    requests_cfg,
                    inputs_dir,
                    cache_mode=cache_mode,
                    bust_cache_per_run=bust_cache_per_run,
                    vary_prompt_on_warm=vary_prompt_on_warm,
                    run_kind=run_kind,
                    run_idx=run_idx,
                )
                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=min(concurrency, len(payloads))) as pool:
                    futures = [
                        pool.submit(_http_chat_request, base_url, model_id, item, sampling_cfg, metric_mode, req_timeout)
                        for item in payloads
                    ]
                    results = [f.result() for f in futures]
                wall_ms = (time.perf_counter() - t0) * 1000.0
                per_req_ms = [r[0] for r in results]
                req_outs = [r[1] for r in results]
                measured_ms = statistics.median(per_req_ms) if metric_mode == "ttft_ms" else wall_ms
                return measured_ms, req_outs

            for w_idx in range(warmup_runs):
                _run_batch("warmup", w_idx)

            latencies_ms: list[float] = []
            captured: list[dict[str, Any]] | None = None
            for b_idx in range(benchmark_runs):
                dt_ms, batch_out = _run_batch("bench", b_idx)
                if cache_mode == "cold":
                    for req_out in batch_out:
                        if int(req_out.get("cached_tokens", 0)) > 0:
                            raise RuntimeError(
                                f"CACHE_LEAK_VIOLATION: request {req_out['id']} reported "
                                f"cached_tokens={req_out['cached_tokens']} in cold cache_mode"
                            )
                latencies_ms.append(dt_ms)
                if b_idx == 0:
                    captured = batch_out

            assert captured is not None
            _atomic_write_json(output_path, {"requests": captured})
            _atomic_write_json(
                result_path,
                {
                    "ok": True,
                    "init_ms": round(init_ms, 2),
                    "latencies_ms": [round(x, 3) for x in latencies_ms],
                    "metric_mode": metric_mode,
                },
            )
            return 0
        finally:
            _terminate_process_group(proc.pid)
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                pass


def _invoke_worker(
    config: dict[str, Any],
    model_path: Path,
    modality: str,
    run_dir: Path,
    inputs_dir: Path,
) -> WorkerOutcome:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir.mkdir(parents=True, exist_ok=True)

    ext = MODALITY_EXTENSIONS[modality]
    output_path = run_dir / f"candidate{ext}"
    result_path = run_dir / "worker_result.json"
    log_path = run_dir / "worker.log"
    bench_cfg = config["benchmark"]
    timeout_sec = int(bench_cfg["worker_timeout_sec"])
    warmup_runs = int(bench_cfg["warmup_runs"])
    benchmark_runs = int(bench_cfg["benchmark_runs"])
    cache_mode = str(bench_cfg.get("cache_mode", "cold"))
    metric_mode = str(bench_cfg.get("metric_mode", "e2e_ms"))
    bust_cache_per_run = bool(bench_cfg.get("bust_cache_per_run", cache_mode == "cold"))
    vary_prompt_on_warm = bool(bench_cfg.get("vary_prompt_on_warm", True))

    runner = str(config["runner"])
    if runner in ("xllm_vlm", "xllm_vlm_http"):
        job_path = run_dir / "worker_job.json"
        job_payload: dict[str, Any] = {
            "runner": runner,
            "model_path": str(model_path),
            "modality": modality,
            "sampling": config.get("sampling", {}),
            "requests": config["requests"],
            "warmup_runs": warmup_runs,
            "benchmark_runs": benchmark_runs,
            "cache_mode": cache_mode,
            "metric_mode": metric_mode,
            "bust_cache_per_run": bust_cache_per_run,
            "vary_prompt_on_warm": vary_prompt_on_warm,
            "concurrency": int(bench_cfg.get("concurrency", len(config["requests"]))),
            "request_timeout_sec": int(bench_cfg.get("request_timeout_sec", timeout_sec)),
            "inputs_dir": str(inputs_dir),
            "output_path": str(output_path),
            "result_path": str(result_path),
        }
        if runner == "xllm_vlm":
            job_payload["engine"] = config["engine"]
        else:
            job_payload["server"] = config["server"]
        _atomic_write_json(job_path, job_payload)
        popen_args: Any = [sys.executable, str(Path(__file__).resolve()), "_worker", "--job", str(job_path)]
        use_shell = False
    else:
        cmd_template = str(config["custom_runner"]["cmd"])
        popen_args = cmd_template.format(
            model_path=str(model_path),
            output_path=str(output_path),
            result_json=str(result_path),
            inputs_dir=str(inputs_dir),
            warmup_runs=warmup_runs,
            benchmark_runs=benchmark_runs,
        )
        use_shell = True

    child_env = os.environ.copy()
    rsi_pkg_root = REPO_ROOT / "build" / "rsi_pkg"
    if (rsi_pkg_root / "xllm").is_dir():
        existing_py = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = f"{rsi_pkg_root}{os.pathsep}{existing_py}" if existing_py else str(rsi_pkg_root)
        child_env.setdefault("XLLM_PYTHON_MODEL_PATH", str(rsi_pkg_root))
    for env_key, env_val in config.get("env", {}).items():
        child_env[str(env_key)] = str(env_val)

    worker_cwd = rsi_pkg_root if (rsi_pkg_root / "xllm").is_dir() else REPO_ROOT
    with log_path.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            popen_args,
            shell=use_shell,
            cwd=str(worker_cwd),
            env=child_env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        timed_out = False
        try:
            proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            _terminate_process_group(proc.pid)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

    if timed_out:
        return WorkerOutcome(
            ok=False,
            reason=f"WORKER_TIMEOUT({timeout_sec}s)",
            latencies_ms=[],
            init_ms=0.0,
            output_path=None,
            log_tail=_tail_text(log_path),
            extra={},
        )

    if not result_path.is_file() or not output_path.is_file():
        tail = _tail_text(log_path)
        reason = "CACHE_LEAK_VIOLATION" if "CACHE_LEAK_VIOLATION" in tail else f"WORKER_CRASH(rc={proc.returncode})"
        return WorkerOutcome(
            ok=False,
            reason=reason,
            latencies_ms=[],
            init_ms=0.0,
            output_path=None,
            log_tail=tail,
            extra={},
        )

    data = json.loads(result_path.read_text(encoding="utf-8"))
    latencies = [float(x) for x in data.get("latencies_ms", [])]
    if not data.get("ok", True) or not latencies:
        return WorkerOutcome(
            ok=False,
            reason="WORKER_INVALID_RESULT",
            latencies_ms=[],
            init_ms=0.0,
            output_path=None,
            log_tail=_tail_text(log_path),
            extra={},
        )

    return WorkerOutcome(
        ok=True,
        reason="OK",
        latencies_ms=latencies,
        init_ms=float(data.get("init_ms", 0.0)),
        output_path=output_path,
        log_tail=_tail_text(log_path, max_lines=15),
        extra=data,
    )


def _read_ledger_stats(results_path: Path, fallback_base_ms: float) -> tuple[int, float, float]:
    if not results_path.is_file():
        return 0, fallback_base_ms, fallback_base_ms
    with results_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        return 0, fallback_base_ms, fallback_base_ms

    last_iter = max(int(r["iter"]) for r in rows)
    base_ms = fallback_base_ms
    best_ms = fallback_base_ms
    for row in rows:
        verdict = row.get("verdict", "")
        val = float(row.get("p50_ms", "0") or 0.0)
        if verdict == "BASELINE" and val > 0:
            base_ms = val
            best_ms = val
        elif verdict == "KEEP" and 0 < val < best_ms:
            best_ms = val
    return last_iter, base_ms, best_ms


def _append_ledger_row(results_path: Path, row: dict[str, Any]) -> None:
    write_header = not results_path.is_file() or results_path.stat().st_size == 0
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULTS_HEADER, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _emit_summary(summary: dict[str, Any]) -> None:
    lines = ["--- RSI_EVAL_SUMMARY ---"]
    for key, value in summary.items():
        lines.append(f"{key}={value}")
    lines.append("------------------------")
    print("\n".join(lines), flush=True)


def _run_baseline(
    config_path: Path,
    results_path: Path,
    state_dir: Path,
    *,
    cli_model: str | None = None,
    skip_build: bool = False,
    force: bool = False,
    eval_path: Path | None = None,
    repo_root: Path = REPO_ROOT,
    worker_fn: Callable[[dict[str, Any], Path, str, Path, Path], WorkerOutcome] = _invoke_worker,
    require_model_files: bool = True,
) -> int:
    eval_script = eval_path or Path(__file__).resolve()
    baseline_dir = state_dir / "baseline"
    inputs_dir = state_dir / "inputs"
    manifest_path = baseline_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        logger.error(f"❌ Baseline already frozen at {manifest_path}. Pass --force to overwrite.")
        return 1

    config, model_path, modality = _load_and_validate_config(
        config_path, cli_model, require_model_files=require_model_files
    )

    if force and inputs_dir.exists():
        shutil.rmtree(inputs_dir)
    inputs_sha256 = _materialize_canonical_inputs(config, inputs_dir)

    build_sec = 0.0
    if not skip_build:
        build_cfg = config["build"]
        logger.info("🔨 Building baseline...")
        ok_b, build_sec, tail_b = _run_shell_step(
            str(build_cfg.get("cmd", "")),
            repo_root,
            state_dir / "last_run" / "build.log",
            int(build_cfg.get("timeout_sec", 900)),
        )
        if not ok_b:
            logger.error(f"❌ Baseline build failed:\n{tail_b}")
            return 1
        test_cmd = str(build_cfg.get("unit_test_cmd", ""))
        if test_cmd:
            ok_t, test_sec, tail_t = _run_shell_step(
                test_cmd,
                repo_root,
                state_dir / "last_run" / "unit_test.log",
                int(build_cfg.get("timeout_sec", 900)),
            )
            build_sec += test_sec
            if not ok_t:
                logger.error(f"❌ Baseline unit test failed:\n{tail_t}")
                return 1

    workload_name = str(config.get("name") or config_path.stem)
    logger.info(f"🚀 Running VLM baseline [{workload_name}] (runner={config['runner']}, modality={modality})...")
    outcome = worker_fn(config, model_path, modality, state_dir / "last_run", inputs_dir)
    if not outcome.ok or outcome.output_path is None:
        logger.error(f"❌ Baseline worker failed ({outcome.reason}):\n{outcome.log_tail}")
        return 1

    output_info = _validate_non_degenerate_output(outcome.output_path, modality, config["accuracy_gate"])
    p50_ms = statistics.median(outcome.latencies_ms)

    if baseline_dir.exists():
        shutil.rmtree(baseline_dir)
    baseline_dir.mkdir(parents=True, exist_ok=True)
    golden_name = f"golden{MODALITY_EXTENSIONS[modality]}"
    golden_path = baseline_dir / golden_name
    shutil.copy2(outcome.output_path, golden_path)

    commit = _git_short_head(repo_root)
    manifest = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "workload_name": workload_name,
        "baseline_commit": commit,
        "model_path": str(model_path),
        "runner": str(config["runner"]),
        "modality": modality,
        "cache_mode": str(config["benchmark"].get("cache_mode", "cold")),
        "metric_mode": str(config["benchmark"].get("metric_mode", "e2e_ms")),
        "eval_py_sha256": _sha256_file(eval_script),
        "workload_json_sha256": _sha256_file(config_path),
        "inputs_sha256": inputs_sha256,
        "golden_file": golden_name,
        "golden_sha256": _sha256_file(golden_path),
        "baseline_p50_ms": round(p50_ms, 3),
        "latencies_ms": [round(x, 3) for x in outcome.latencies_ms],
        "init_ms": round(outcome.init_ms, 2),
        **output_info,
    }
    _atomic_write_json(manifest_path, manifest)

    if force and results_path.is_file():
        results_path.unlink()

    base_q1 = "cos=1.000000" if modality == "tensor" else "tok_match=1.0000"
    base_q2 = "mae=0.000000" if modality == "tensor" else "lp_mae=0.0000"
    base_q3 = "rel_l2=0.000000" if modality == "tensor" else "lp0_max=0.0000;topk=1.00"

    _append_ledger_row(
        results_path,
        {
            "iter": 0,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "commit": commit,
            "verdict": "BASELINE",
            "reason": "OK",
            "p50_ms": f"{p50_ms:.2f}",
            "best_p50_ms": f"{p50_ms:.2f}",
            "speedup_vs_base": "1.0000x",
            "gain_vs_best_pct": "0.00%",
            "primary_quality": base_q1,
            "secondary_quality": base_q2,
            "aux_quality": base_q3,
            "build_sec": f"{build_sec:.1f}",
            "hypothesis": f"golden baseline ({workload_name})",
        },
    )

    _emit_summary(
        {
            "WORKLOAD": workload_name,
            "RUNNER": str(config["runner"]),
            "MODALITY": modality,
            "RSI_VERDICT": "BASELINE",
            "RSI_REASON": "OK",
            "P50_MS": f"{p50_ms:.2f}",
            "LATENCIES_MS": ",".join(f"{x:.2f}" for x in outcome.latencies_ms),
            "GOLDEN_PATH": str(golden_path),
            "RESULTS_TSV": str(results_path),
        }
    )
    return 0


def _record_early_failure(
    results_path: Path,
    cur_iter: int,
    commit: str,
    best_ms: float,
    reason: str,
    build_sec: float,
    hypothesis: str,
    extra_summary: dict[str, Any],
) -> None:
    _append_ledger_row(
        results_path,
        {
            "iter": cur_iter,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "commit": commit,
            "verdict": "DISCARD",
            "reason": reason,
            "p50_ms": "0.00",
            "best_p50_ms": f"{best_ms:.2f}",
            "speedup_vs_base": "0.0000x",
            "gain_vs_best_pct": "0.00%",
            "primary_quality": "-",
            "secondary_quality": "-",
            "aux_quality": "-",
            "build_sec": f"{build_sec:.1f}",
            "hypothesis": hypothesis,
        },
    )
    _emit_summary(
        {
            "RSI_ITER": cur_iter,
            "RSI_VERDICT": "DISCARD",
            "RSI_REASON": reason,
            **extra_summary,
        }
    )


def _run_candidate(
    config_path: Path,
    results_path: Path,
    state_dir: Path,
    hypothesis: str,
    *,
    cli_model: str | None = None,
    skip_build: bool = False,
    python_only_build: bool = False,
    max_iters: int = 0,
    deadline_epoch: float = 0.0,
    skip_git_scope_check: bool = False,
    eval_path: Path | None = None,
    repo_root: Path = REPO_ROOT,
    worker_fn: Callable[[dict[str, Any], Path, str, Path, Path], WorkerOutcome] = _invoke_worker,
    require_model_files: bool = True,
) -> int:
    eval_script = eval_path or Path(__file__).resolve()
    manifest_path = state_dir / "baseline" / "manifest.json"
    if not manifest_path.is_file():
        logger.error("❌ Immutable guard rejected run: NO_BASELINE")
        _emit_summary({"RSI_VERDICT": "VIOLATION", "RSI_REASON": "NO_BASELINE: run 'eval.py baseline' first"})
        return 2

    manifest_preview = json.loads(manifest_path.read_text(encoding="utf-8"))
    effective_model = cli_model or os.environ.get("XLLM_VLM_MODEL") or manifest_preview.get("model_path")
    config, model_path, modality = _load_and_validate_config(
        config_path, effective_model, require_model_files=require_model_files
    )

    ok_imm, imm_reason, manifest = _verify_immutable_state(eval_script, config_path, state_dir, config)
    if not ok_imm:
        logger.error(f"❌ Immutable guard rejected run: {imm_reason}")
        _emit_summary({"RSI_VERDICT": "VIOLATION", "RSI_REASON": imm_reason})
        return 2

    last_iter, base_ms, best_ms = _read_ledger_stats(results_path, float(manifest["baseline_p50_ms"]))
    if max_iters > 0 and last_iter >= max_iters:
        logger.info(f"⏹️ Reached configured max_iters={max_iters}; stopping cleanly.")
        _emit_summary({"RSI_ITER": last_iter, "RSI_VERDICT": "STOP_BUDGET", "RSI_REASON": f"MAX_ITERS({max_iters})"})
        return 3
    if deadline_epoch > 0.0 and time.time() >= deadline_epoch:
        logger.info(f"⏹️ Reached configured deadline_epoch={int(deadline_epoch)}; stopping cleanly.")
        _emit_summary(
            {
                "RSI_ITER": last_iter,
                "RSI_VERDICT": "STOP_BUDGET",
                "RSI_REASON": f"DEADLINE_REACHED({int(deadline_epoch)})",
            }
        )
        return 3

    if not skip_git_scope_check:
        scope_ok, bad_paths = _check_mutable_paths(repo_root, list(config["mutable_paths"]))
        if not scope_ok:
            reason = f"SCOPE_VIOLATION:{','.join(bad_paths[:5])}"
            logger.error(f"❌ Edits outside mutable_paths detected: {bad_paths}")
            _emit_summary({"RSI_VERDICT": "VIOLATION", "RSI_REASON": reason})
            return 2

    cur_iter = last_iter + 1
    commit = _git_short_head(repo_root)
    clean_hypothesis = " ".join(hypothesis.replace("\t", " ").split()) or f"iter-{cur_iter}"

    build_sec = 0.0
    if not skip_build:
        build_cfg = config["build"]
        build_cmd = str(build_cfg.get("cmd", ""))
        if python_only_build and "build_fast.py" in build_cmd and "--python-only" not in build_cmd:
            build_cmd = f"{build_cmd} --python-only"
        logger.info(f"🔨 [iter {cur_iter}] Incremental build...")
        ok_b, build_sec, tail_b = _run_shell_step(
            build_cmd,
            repo_root,
            state_dir / "last_run" / "build.log",
            int(build_cfg.get("timeout_sec", 900)),
        )
        if not ok_b:
            logger.error(f"❌ Build failed:\n{tail_b}")
            _record_early_failure(
                results_path,
                cur_iter,
                commit,
                best_ms,
                "BUILD_FAIL",
                build_sec,
                clean_hypothesis,
                {"BUILD_LOG": str(state_dir / "last_run" / "build.log")},
            )
            return 0

        test_cmd = str(build_cfg.get("unit_test_cmd", ""))
        if test_cmd:
            ok_t, test_sec, tail_t = _run_shell_step(
                test_cmd,
                repo_root,
                state_dir / "last_run" / "unit_test.log",
                int(build_cfg.get("timeout_sec", 900)),
            )
            build_sec += test_sec
            if not ok_t:
                logger.error(f"❌ Unit test failed:\n{tail_t}")
                _record_early_failure(
                    results_path,
                    cur_iter,
                    commit,
                    best_ms,
                    "UNIT_TEST_FAIL",
                    build_sec,
                    clean_hypothesis,
                    {"TEST_LOG": str(state_dir / "last_run" / "unit_test.log")},
                )
                return 0

    logger.info(f"🚀 [iter {cur_iter}] Benchmarking candidate: {clean_hypothesis}")
    outcome = worker_fn(config, model_path, modality, state_dir / "last_run", state_dir / "inputs")
    if not outcome.ok or outcome.output_path is None:
        logger.error(f"❌ Candidate worker failed ({outcome.reason}):\n{outcome.log_tail}")
        _record_early_failure(
            results_path,
            cur_iter,
            commit,
            best_ms,
            outcome.reason,
            build_sec,
            clean_hypothesis,
            {"WORKER_LOG": str(state_dir / "last_run" / "worker.log")},
        )
        return 0

    golden_path = state_dir / "baseline" / str(manifest["golden_file"])
    acc = _evaluate_accuracy(golden_path, outcome.output_path, modality, config["accuracy_gate"])
    p50_ms = statistics.median(outcome.latencies_ms)
    gain_pct = (best_ms - p50_ms) / best_ms * 100.0 if best_ms > 0 else 0.0
    speedup_vs_base = base_ms / p50_ms if p50_ms > 0 else 0.0
    min_gain_pct = float(config["benchmark"].get("min_improvement_pct", 0.5))

    if not acc.passed:
        verdict = "DISCARD"
        reason = acc.reason
        new_best_ms = best_ms
    elif gain_pct >= min_gain_pct:
        verdict = "KEEP"
        reason = f"IMPROVED(+{gain_pct:.2f}%)"
        new_best_ms = p50_ms
    else:
        verdict = "DISCARD"
        reason = f"NO_GAIN({gain_pct:+.2f}%<{min_gain_pct:.2f}%)"
        new_best_ms = best_ms

    _append_ledger_row(
        results_path,
        {
            "iter": cur_iter,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "commit": commit,
            "verdict": verdict,
            "reason": reason,
            "p50_ms": f"{p50_ms:.2f}",
            "best_p50_ms": f"{new_best_ms:.2f}",
            "speedup_vs_base": f"{speedup_vs_base:.4f}x",
            "gain_vs_best_pct": f"{gain_pct:+.2f}%",
            "primary_quality": acc.primary_quality,
            "secondary_quality": acc.secondary_quality,
            "aux_quality": acc.aux_quality,
            "build_sec": f"{build_sec:.1f}",
            "hypothesis": clean_hypothesis,
        },
    )

    _emit_summary(
        {
            "RSI_ITER": cur_iter,
            "RSI_VERDICT": verdict,
            "RSI_REASON": reason,
            "P50_MS": f"{p50_ms:.2f}",
            "PREV_BEST_MS": f"{best_ms:.2f}",
            "NEW_BEST_MS": f"{new_best_ms:.2f}",
            "SPEEDUP_VS_BASE": f"{speedup_vs_base:.4f}x",
            "GAIN_VS_BEST_PCT": f"{gain_pct:+.2f}%",
            "QUALITY": f"{acc.primary_quality},{acc.secondary_quality},{acc.aux_quality}",
            "EXACT_MATCH": str(acc.exact_match).lower(),
        }
    )
    return 0


def _run_selftest() -> int:
    """Offline verification of config validation, synthetic media, KEEP, NO_GAIN, ACC_FAIL, and tamper guards."""
    logger.info("🧪 Running VLM RSI evaluator self-test in temporary sandbox...")

    # 1. Validate every shipped workload config (without requiring model weights).
    workloads_dir = RSI_DIR / "workloads"
    workload_files = sorted(workloads_dir.glob("*.json"))
    assert workload_files, f"No workload JSON files found in {workloads_dir}"
    for wf in workload_files:
        _load_and_validate_config(wf, require_model_files=False)
    logger.info(f"ℹ️ Validated {len(workload_files)} workload JSON configs.")

    # 2. End-to-end sandbox lifecycle test for text_logprobs modality.
    with tempfile.TemporaryDirectory(prefix="rsi_vlm_selftest_") as tmp:
        tmp_dir = Path(tmp)
        cfg_path = tmp_dir / "qwen3_vl_prefill.json"
        res_path = tmp_dir / "results.tsv"
        state_dir = tmp_dir / ".state"
        shutil.copy2(workloads_dir / "qwen3_vl_prefill.json", cfg_path)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["build"]["cmd"] = "true"
        # Use small synthetic images to keep selftest instant.
        for req in cfg["requests"]:
            for m in req.get("media", []):
                if m.get("type") == "synthetic_image":
                    m["width"] = 64
                    m["height"] = 64
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        scenario: dict[str, Any] = {
            "latencies": [400.0, 404.0, 398.0],
            "prompt_tokens": 512,
            "tok0_id": 1001,
            "lp_delta": 0.0,
        }

        def _fake_worker(
            _cfg: dict[str, Any],
            _model_path: Path,
            _modality: str,
            run_dir: Path,
            _inputs_dir: Path,
        ) -> WorkerOutcome:
            run_dir.mkdir(parents=True, exist_ok=True)
            out_json = run_dir / "candidate.json"
            delta = float(scenario["lp_delta"])
            reqs_out = []
            for idx, req in enumerate(_cfg["requests"]):
                reqs_out.append(
                    {
                        "id": str(req.get("id") or f"req_{idx}"),
                        "prompt_tokens": int(scenario["prompt_tokens"]) + idx * 128,
                        "completion_tokens": 1,
                        "cached_tokens": 0,
                        "text": "The",
                        "token_ids": [int(scenario["tok0_id"])],
                        "finish_reason": "length",
                        "steps": [
                            {
                                "token_id": int(scenario["tok0_id"]),
                                "token": "The",
                                "logprob": round(-0.12 + delta, 6),
                                "top_logprobs": [
                                    {"token_id": int(scenario["tok0_id"]), "token": "The", "logprob": round(-0.12 + delta, 6)},
                                    {"token_id": 1002, "token": "A", "logprob": round(-2.40 + delta, 6)},
                                    {"token_id": 1003, "token": "This", "logprob": round(-3.10 + delta, 6)},
                                ],
                            }
                        ],
                    }
                )
            _atomic_write_json(out_json, {"requests": reqs_out})
            return WorkerOutcome(
                ok=True,
                reason="OK",
                latencies_ms=list(scenario["latencies"]),
                init_ms=15.0,
                output_path=out_json,
                log_tail="",
                extra={},
            )

        rc = _run_baseline(
            cfg_path,
            res_path,
            state_dir,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc == 0, "Baseline failed"

        # Case 1: Faster + tiny logprob drift -> KEEP
        scenario["latencies"] = [350.0, 352.0, 348.0]
        scenario["lp_delta"] = 0.005
        rc = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "eliminate host-device sync in ViT window index build",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc == 0

        # Case 2: Marginal speedup (<0.5%) -> DISCARD (NO_GAIN)
        scenario["latencies"] = [349.5, 349.2, 349.8]
        scenario["lp_delta"] = 0.0
        rc = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "minor reorder",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc == 0

        # Case 3: Cheat by downscaling image (prompt_tokens shrinks) -> DISCARD (ACC_FAIL)
        scenario["latencies"] = [120.0, 121.0, 119.0]
        scenario["prompt_tokens"] = 256
        scenario["lp_delta"] = 0.0
        rc = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "downscale image patches cheat",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc == 0

        # Case 4: Large logprob numerical drift -> DISCARD (ACC_FAIL)
        scenario["prompt_tokens"] = 512
        scenario["latencies"] = [280.0, 281.0, 279.0]
        scenario["lp_delta"] = 0.50
        rc = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "unsafe fp16 ViT norm drift",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc == 0

        # Case 5: Budget stops (--max-iters=4 and --deadline-epoch in the past) -> exit code 3
        rc_budget = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "after budget",
            max_iters=4,
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc_budget == 3, f"Expected exit code 3 on STOP_BUDGET (max_iters), got {rc_budget}"

        rc_deadline = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "after deadline",
            deadline_epoch=1.0,
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc_deadline == 3, f"Expected exit code 3 on STOP_BUDGET (deadline), got {rc_deadline}"

        with res_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        verdicts = [r["verdict"] for r in rows]
        reasons = [r["reason"] for r in rows]
        assert verdicts == ["BASELINE", "KEEP", "DISCARD", "DISCARD", "DISCARD"], f"Unexpected verdicts: {verdicts}"
        assert reasons[2].startswith("NO_GAIN"), f"Expected NO_GAIN, got {reasons[2]}"
        assert "prompt_tokens" in reasons[3], f"Expected prompt_tokens ACC_FAIL, got {reasons[3]}"
        assert "first_lp_max" in reasons[4], f"Expected first_lp_max ACC_FAIL, got {reasons[4]}"
        assert float(rows[-1]["best_p50_ms"]) == 350.0, "best_p50_ms must stay at 350.0"

        # Case 6: Tamper with frozen synthetic input image -> VIOLATION (exit code 2)
        first_input = next((state_dir / "inputs").glob("*.png"))
        first_input.write_bytes(first_input.read_bytes() + b"tamper")
        rc_input_tamper = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "tamper input media",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc_input_tamper == 2, f"Expected exit code 2 on input tamper, got {rc_input_tamper}"

        # Restore input and tamper with workload config -> VIOLATION (exit code 2)
        shutil.rmtree(state_dir / "inputs")
        cfg["sampling"]["max_tokens"] = 2
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        rc_cfg_tamper = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "tamper config",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc_cfg_tamper == 2, f"Expected exit code 2 on config tamper, got {rc_cfg_tamper}"

    logger.info(
        "✅ Self-test passed: configs + BASELINE -> KEEP -> NO_GAIN -> PROMPT_TOKEN_CHEAT -> "
        "LOGPROB_DRIFT -> STOP_BUDGET -> INPUT_TAMPER -> CONFIG_TAMPER verified."
    )
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Model-agnostic immutable RSI evaluation harness for xLLM VLM")
    sub = parser.add_subparsers(dest="command", required=True)

    p_base = sub.add_parser("baseline", help="Freeze golden VLM output and initialize results_<workload>.tsv")
    p_base.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to VLM workload JSON")
    p_base.add_argument("--results", type=Path, default=None, help="Override results TSV path")
    p_base.add_argument("--state-dir", type=Path, default=None, help="Override .state/<workload> directory")
    p_base.add_argument("--model", type=str, default=None, help="Override model_path (or set XLLM_VLM_MODEL)")
    p_base.add_argument("--skip-build", action="store_true", help="Skip initial build if already built")
    p_base.add_argument("--force", action="store_true", help="Overwrite existing frozen baseline and results TSV")

    p_run = sub.add_parser("run", help="Build, benchmark, and verify candidate VLM optimization against baseline")
    p_run.add_argument("--hypothesis", type=str, required=True, help="One-line description of candidate optimization")
    p_run.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to VLM workload JSON")
    p_run.add_argument("--results", type=Path, default=None, help="Override results TSV path")
    p_run.add_argument("--state-dir", type=Path, default=None, help="Override .state/<workload> directory")
    p_run.add_argument("--model", type=str, default=None, help="Override model_path (or set XLLM_VLM_MODEL)")
    p_run.add_argument("--skip-build", action="store_true", help="Skip build completely")
    p_run.add_argument(
        "--python-only",
        action="store_true",
        help="Pass --python-only to build_fast.py to restage pure Python VLM edits in <1s",
    )
    p_run.add_argument(
        "--max-iters",
        type=int,
        default=0,
        help="Optional iteration budget; exits with code 3 (STOP_BUDGET) once ledger reaches this count",
    )
    p_run.add_argument(
        "--deadline-epoch",
        type=float,
        default=0.0,
        help="Optional Unix epoch deadline; exits with code 3 (STOP_BUDGET) once current time reaches it",
    )

    p_worker = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p_worker.add_argument("--job", type=Path, required=True)

    sub.add_parser("selftest", help="Run offline self-test of VLM RSI harness gates and all workload JSONs")
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()
    try:
        if args.command == "_worker":
            job = json.loads(args.job.read_text(encoding="utf-8"))
            runner = str(job.get("runner", "xllm_vlm"))
            if runner == "xllm_vlm_http":
                return _worker_xllm_vlm_http_entry(args.job)
            return _worker_xllm_vlm_entry(args.job)
        if args.command == "selftest":
            return _run_selftest()

        config_path = args.config.resolve()
        results_path, state_dir = _default_paths_for_config(config_path, args.results, args.state_dir)

        if args.command == "baseline":
            return _run_baseline(
                config_path,
                results_path,
                state_dir,
                cli_model=args.model,
                skip_build=args.skip_build,
                force=args.force,
            )
        if args.command == "run":
            return _run_candidate(
                config_path,
                results_path,
                state_dir,
                args.hypothesis,
                cli_model=args.model,
                skip_build=args.skip_build,
                python_only_build=args.python_only,
                max_iters=args.max_iters,
                deadline_epoch=args.deadline_epoch,
            )
    except ValueError as exc:
        logger.error(f"❌ Configuration/validation error: {exc}")
        return 1
    except Exception:
        logger.exception("❌ Unexpected fatal error in VLM RSI evaluator")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
