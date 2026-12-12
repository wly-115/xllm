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

"""Model-agnostic immutable RSI evaluation harness for xLLM DiT pipelines.

Supports any xLLM DiT pipeline across:
  - Runners:
      * 'xllm_dit'   : Native offline inference via xllm_export.DiTMaster in an
                       isolated child process group (handles all registered
                       IMAGE/VIDEO DiT models and clean worker teardown).
      * 'custom_cmd' : Pluggable benchmark command writing candidate output +
                       latencies JSON (for HTTP serving, torchrun, or module
                       latent replay).
  - Modalities:
      * 'video'      : MP4 video (+ optional audio stream) PSNR / worst-frame
                       PSNR / visual cosine / audio cosine & MAE.
      * 'image'      : PNG image PSNR / visual cosine.
      * 'tensor'     : PyTorch .pt tensor(s) cosine / MAE / relative L2.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import re
import shutil
import signal
import statistics
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.logger import logger  # noqa: E402

RSI_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = RSI_DIR / "workloads" / "minimax_h3.json"

MODALITY_EXTENSIONS: dict[str, str] = {
    "video": ".mp4",
    "image": ".png",
    "tensor": ".pt",
}
SUPPORTED_RUNNERS = ("xllm_dit", "custom_cmd")
EXACT_PSNR_DB = 99.0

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
        or os.environ.get("XLLM_DIT_MODEL")
        or os.environ.get("XLLM_MINIMAX_H3_MODEL")
        or config.get("model_path", "")
    )
    if not raw or str(raw).startswith("/path/to/"):
        raise ValueError(
            "Model path is not configured. Set XLLM_DIT_MODEL=/path/to/model "
            "(or pass --model / update model_path in workload JSON) before running baseline."
        )
    return Path(str(raw)).expanduser().resolve()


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

    mutable_paths = config["mutable_paths"]
    if not isinstance(mutable_paths, list) or not mutable_paths:
        raise ValueError("mutable_paths must be a non-empty list of repo-relative path prefixes")

    if runner == "xllm_dit":
        if modality not in ("video", "image"):
            raise ValueError(f"runner='xllm_dit' supports 'video' or 'image' modality, got {modality!r}")
        if "engine" not in config or "request" not in config:
            raise ValueError("runner='xllm_dit' requires 'engine' and 'request' sections")
        engine_cfg = config["engine"]
        for key in ("tp_size", "sp_size", "vae_size", "text_encoder_tp_size", "cfg_size"):
            if key in engine_cfg and int(engine_cfg[key]) < 1:
                raise ValueError(f"engine.{key} must be >= 1, got {engine_cfg[key]}")

        req_cfg = config["request"]
        width = int(req_cfg.get("width", 0))
        height = int(req_cfg.get("height", 0))
        steps = int(req_cfg.get("num_inference_steps", 0))
        if width <= 0 or height <= 0 or steps < 1:
            raise ValueError(f"Invalid request geometry/steps: width={width}, height={height}, steps={steps}")

        for item in req_cfg.get("multimedia", []):
            if not isinstance(item, list) or len(item) != 2:
                raise ValueError(f"Each request.multimedia entry must be [modality, path], got {item!r}")
            m_type, media_file = item
            if m_type not in ("image", "video", "audio"):
                raise ValueError(f"Unsupported multimedia modality: {m_type!r}")
            if require_model_files and not Path(media_file).expanduser().is_file():
                raise ValueError(f"Multimedia input file does not exist: {media_file}")
    else:
        custom_cmd = str(config.get("custom_runner", {}).get("cmd", "")).strip()
        if not custom_cmd:
            raise ValueError("runner='custom_cmd' requires custom_runner.cmd")

    if not require_model_files:
        return config, Path("/mock/DiT-Model"), modality

    model_path = _resolve_model_path(config, cli_model)
    if not model_path.exists():
        raise ValueError(f"Model path does not exist: {model_path}")

    constraints = config.get("constraints", {})
    allowed_classes = constraints.get("allowed_pipeline_classes", [])
    model_index_path = model_path / "model_index.json"
    if runner == "xllm_dit" or allowed_classes:
        if not model_index_path.is_file():
            raise ValueError(f"model_index.json not found under {model_path}")
        model_index = json.loads(model_index_path.read_text(encoding="utf-8"))
        class_name = str(model_index.get("_class_name", ""))
        if allowed_classes and class_name not in allowed_classes:
            raise ValueError(
                f"Pipeline _class_name={class_name!r} in {model_index_path} is not in "
                f"constraints.allowed_pipeline_classes={allowed_classes}"
            )

    if modality == "video":
        if runner == "xllm_dit":
            req_cfg = config["request"]
            num_frames = int(req_cfg.get("num_frames", 0))
            fps = float(req_cfg.get("fps", 0.0))
            if num_frames <= 0 or not (0.0 < fps < math.inf):
                raise ValueError("Video request requires positive num_frames and finite positive fps")
            duration_range = constraints.get("duration_sec_range")
            if duration_range is not None:
                low_s, high_s = float(duration_range[0]), float(duration_range[1])
                duration = num_frames / fps
                if not (low_s <= duration <= high_s):
                    raise ValueError(
                        f"Workload duration num_frames/fps = {num_frames}/{fps} = {duration:.2f}s "
                        f"must lie within [{low_s}, {high_s}]s"
                    )
            if constraints.get("match_audio_vae_sampling_rate"):
                audio_sr = int(req_cfg.get("audio_sampling_rate", 0))
                if audio_sr <= 0:
                    raise ValueError("constraints.match_audio_vae_sampling_rate requires positive audio_sampling_rate")
                audio_vae_cfg_path = model_path / "audio_vae" / "config.json"
                if audio_vae_cfg_path.is_file():
                    audio_vae_cfg = json.loads(audio_vae_cfg_path.read_text(encoding="utf-8"))
                    expected_sr = audio_vae_cfg.get("sampling_rate")
                    if expected_sr is not None and int(expected_sr) != audio_sr:
                        raise ValueError(
                            f"request.audio_sampling_rate={audio_sr} mismatches "
                            f"audio_vae/config.json sampling_rate={expected_sr}"
                        )
        if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
            try:
                import cv2 as _cv2  # noqa: F401
            except ImportError as exc:
                raise ValueError(
                    "Video evaluation requires either 'ffmpeg'+'ffprobe' in PATH or Python 'cv2' (OpenCV)"
                ) from exc
    elif modality == "tensor":
        try:
            import torch as _torch  # noqa: F401
        except ImportError as exc:
            raise ValueError("PyTorch is required for tensor DiT evaluation") from exc

    return config, model_path, modality


def _verify_immutable_state(
    eval_path: Path,
    config_path: Path,
    state_dir: Path,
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
        if rel_path.startswith("tools/rsi_dit/results") or rel_path.startswith("tools/rsi_dit/.state"):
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


@dataclass(frozen=True)
class DecodedMedia:
    """Modality-agnostic raw RGB frames + optional float32 audio buffer."""

    num_frames: int
    height: int
    width: int
    rgb_bytes: bytes
    audio_f32_bytes: bytes | None = None

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.num_frames, self.height, self.width, 3)


def _decode_mp4(mp4_path: Path) -> DecodedMedia:
    if shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None:
        probe_out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=codec_type,width,height",
                "-of",
                "json",
                str(mp4_path),
            ],
            text=True,
        )
        streams = json.loads(probe_out).get("streams", [])
        video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
        if video_stream is None:
            raise ValueError(f"No video stream found in {mp4_path}")
        width = int(video_stream["width"])
        height = int(video_stream["height"])
        has_audio = any(s.get("codec_type") == "audio" for s in streams)

        raw_video = subprocess.check_output(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(mp4_path),
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ]
        )
        frame_bytes = width * height * 3
        if frame_bytes <= 0 or len(raw_video) == 0 or len(raw_video) % frame_bytes != 0:
            raise ValueError(f"Corrupt raw video buffer ({len(raw_video)} bytes) for {width}x{height}")
        num_frames = len(raw_video) // frame_bytes

        raw_audio: bytes | None = None
        if has_audio:
            raw_audio = subprocess.check_output(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(mp4_path),
                    "-vn",
                    "-f",
                    "f32le",
                    "-acodec",
                    "pcm_f32le",
                    "-",
                ]
            )
            if len(raw_audio) % 4 != 0:
                raise ValueError(f"Corrupt f32le audio stream length: {len(raw_audio)} bytes")
        return DecodedMedia(
            num_frames=num_frames,
            height=height,
            width=width,
            rgb_bytes=raw_video,
            audio_f32_bytes=raw_audio,
        )

    # Container fallback when ffmpeg CLI is absent but OpenCV (with libavcodec) is installed.
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise ValueError(f"cv2.VideoCapture failed to open {mp4_path}")
    frames_rgb: list[Any] = []
    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames_rgb:
        raise ValueError(f"Decoded 0 video frames via cv2.VideoCapture from {mp4_path}")
    stacked = np.stack(frames_rgb, axis=0).astype(np.uint8, copy=False)
    num_frames, height, width, _ = stacked.shape
    return DecodedMedia(
        num_frames=int(num_frames),
        height=int(height),
        width=int(width),
        rgb_bytes=stacked.tobytes(),
        audio_f32_bytes=None,
    )


def _decode_png(png_path: Path) -> DecodedMedia:
    raw = png_path.read_bytes()
    try:
        from PIL import Image

        with Image.open(io.BytesIO(raw)) as img:
            if img.format != "PNG":
                raise ValueError(f"Expected PNG output, got {img.format}")
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size
            return DecodedMedia(num_frames=1, height=height, width=width, rgb_bytes=rgb_img.tobytes())
    except ImportError:
        pass

    # Pure-stdlib fallback for standard 8-bit RGB PNG (filter=0) when Pillow is absent.
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    pos = 8
    width = height = 0
    idat_chunks: list[bytes] = []
    while pos + 8 <= len(raw):
        length, chunk_type = struct.unpack(">I4s", raw[pos : pos + 8])
        chunk_data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", chunk_data)
            if bit_depth != 8 or color_type != 2 or interlace != 0:
                raise ValueError("Pillow is required for non-RGB8 or interlaced PNG decoding")
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break
    decompressed = zlib.decompress(b"".join(idat_chunks))
    stride = width * 3
    if len(decompressed) != height * (stride + 1):
        raise ValueError("Unexpected PNG scanline payload size")
    rows: list[bytes] = []
    for y in range(height):
        row_start = y * (stride + 1)
        if decompressed[row_start] != 0:
            raise ValueError("Pillow is required for filtered PNG scanlines")
        rows.append(decompressed[row_start + 1 : row_start + 1 + stride])
    return DecodedMedia(num_frames=1, height=height, width=width, rgb_bytes=b"".join(rows))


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


def _rgb_std(rgb_bytes: bytes) -> float:
    if not rgb_bytes:
        return 0.0
    try:
        import numpy as np

        return float(np.frombuffer(rgb_bytes, dtype=np.uint8).astype(np.float32).std())
    except ImportError:
        n = len(rgb_bytes)
        mean = sum(rgb_bytes) / n
        var = sum((b - mean) ** 2 for b in rgb_bytes) / n
        return math.sqrt(var)


def _visual_metrics(gold: DecodedMedia, cand: DecodedMedia) -> tuple[float, float, float]:
    """Return (overall_psnr_db, min_frame_psnr_db, cosine_similarity)."""
    try:
        import numpy as np

        g = np.frombuffer(gold.rgb_bytes, dtype=np.uint8).astype(np.float64).reshape(gold.shape)
        c = np.frombuffer(cand.rgb_bytes, dtype=np.uint8).astype(np.float64).reshape(cand.shape)
        diff = g - c
        overall_mse = float(np.mean(diff * diff))
        max_frame_mse = float(np.max(np.mean(diff * diff, axis=(1, 2, 3))))
        g_flat = g.ravel()
        c_flat = c.ravel()
        denom = float(np.linalg.norm(g_flat) * np.linalg.norm(c_flat))
        cos = 1.0 if denom <= 1e-12 else float(np.dot(g_flat, c_flat) / denom)
    except ImportError:
        frame_len = gold.height * gold.width * 3
        total_sq = 0.0
        max_frame_mse = 0.0
        dot = 0.0
        norm_g = 0.0
        norm_c = 0.0
        mv_g = memoryview(gold.rgb_bytes)
        mv_c = memoryview(cand.rgb_bytes)
        for f_idx in range(gold.num_frames):
            start = f_idx * frame_len
            end = start + frame_len
            f_sq = 0.0
            for gb, cb in zip(mv_g[start:end], mv_c[start:end]):
                d = float(gb - cb)
                f_sq += d * d
                dot += float(gb * cb)
                norm_g += float(gb * gb)
                norm_c += float(cb * cb)
            total_sq += f_sq
            max_frame_mse = max(max_frame_mse, f_sq / frame_len)
        overall_mse = total_sq / len(gold.rgb_bytes)
        denom = math.sqrt(norm_g) * math.sqrt(norm_c)
        cos = 1.0 if denom <= 1e-12 else dot / denom

    psnr = EXACT_PSNR_DB if overall_mse <= 1e-12 else min(EXACT_PSNR_DB, 10.0 * math.log10((255.0**2) / overall_mse))
    min_fpsnr = (
        EXACT_PSNR_DB if max_frame_mse <= 1e-12 else min(EXACT_PSNR_DB, 10.0 * math.log10((255.0**2) / max_frame_mse))
    )
    return psnr, min_fpsnr, cos


def _audio_metrics(gold_f32: bytes, cand_f32: bytes) -> tuple[bool, int, int, float, float]:
    """Return (cand_finite, gold_samples, cand_samples, audio_cosine, audio_mae)."""
    g_samples = len(gold_f32) // 4
    c_samples = len(cand_f32) // 4
    if c_samples == 0:
        return False, g_samples, 0, 0.0, 1.0
    try:
        import numpy as np

        g = np.frombuffer(gold_f32, dtype=np.float32)
        c = np.frombuffer(cand_f32, dtype=np.float32)
        if not bool(np.isfinite(c).all()):
            return False, g_samples, c_samples, 0.0, 1.0
        n = min(g_samples, c_samples)
        gf = g[:n].astype(np.float64)
        cf = c[:n].astype(np.float64)
        mae = float(np.mean(np.abs(gf - cf)))
        denom = float(np.linalg.norm(gf) * np.linalg.norm(cf))
        cos = 1.0 if denom <= 1e-12 else float(np.dot(gf, cf) / denom)
        return True, g_samples, c_samples, cos, mae
    except ImportError:
        g_vals = struct.unpack(f"<{g_samples}f", gold_f32)
        c_vals = struct.unpack(f"<{c_samples}f", cand_f32)
        if not all(math.isfinite(v) for v in c_vals):
            return False, g_samples, c_samples, 0.0, 1.0
        n = min(g_samples, c_samples)
        abs_err = sum(abs(g_vals[i] - c_vals[i]) for i in range(n)) / n
        dot = sum(g_vals[i] * c_vals[i] for i in range(n))
        ng = math.sqrt(sum(g_vals[i] * g_vals[i] for i in range(n)))
        nc = math.sqrt(sum(c_vals[i] * c_vals[i] for i in range(n)))
        denom = ng * nc
        cos = 1.0 if denom <= 1e-12 else dot / denom
        return True, g_samples, c_samples, cos, abs_err


def _validate_non_degenerate_output(output_path: Path, modality: str) -> dict[str, Any]:
    """Verify baseline output is non-empty, finite, and non-blank before freezing it."""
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

    decoded = _decode_mp4(output_path) if modality == "video" else _decode_png(output_path)
    if decoded.num_frames < 1:
        raise ValueError("Decoded 0 visual frames")
    if _rgb_std(decoded.rgb_bytes) < 0.5:
        raise ValueError("Degenerate constant/black visual output detected (pixel std < 0.5)")
    info: dict[str, Any] = {"visual_shape": list(decoded.shape)}
    if decoded.audio_f32_bytes is not None:
        n_samples = len(decoded.audio_f32_bytes) // 4
        if n_samples == 0:
            raise ValueError("Audio stream is empty")
        finite, _, _, _, _ = _audio_metrics(decoded.audio_f32_bytes, decoded.audio_f32_bytes)
        if not finite:
            raise ValueError("Audio stream contains NaN or Inf")
        info["audio_samples"] = n_samples
    else:
        info["audio_samples"] = 0
    return info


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
            f"psnr={EXACT_PSNR_DB:.2f}dB",
            f"min_fpsnr={EXACT_PSNR_DB:.2f}dB",
            "cos=1.000000",
        )

    if modality == "tensor":
        return _evaluate_tensor_accuracy(golden_path, candidate_path, gate_cfg)

    try:
        gold_media = _decode_mp4(golden_path) if modality == "video" else _decode_png(golden_path)
        cand_media = _decode_mp4(candidate_path) if modality == "video" else _decode_png(candidate_path)
    except Exception as exc:
        return AccuracyMetrics(False, f"DECODE_ERROR:{exc}", False, "psnr=0", "min_fpsnr=0", "cos=0")

    if cand_media.shape != gold_media.shape:
        return AccuracyMetrics(
            False,
            f"SHAPE_MISMATCH:{list(cand_media.shape)}!={list(gold_media.shape)}",
            False,
            "psnr=0",
            "min_fpsnr=0",
            "cos=0",
        )

    if _rgb_std(cand_media.rgb_bytes) < 0.5:
        return AccuracyMetrics(False, "BLANK_OUTPUT", False, "psnr=0", "min_fpsnr=0", "cos=0")

    psnr, min_frame_psnr, visual_cos = _visual_metrics(gold_media, cand_media)

    failures: list[str] = []
    min_psnr_req = float(gate_cfg.get("min_psnr_db", 38.0))
    if psnr < min_psnr_req:
        failures.append(f"psnr({psnr:.2f}<{min_psnr_req})")

    if "min_frame_psnr_db" in gate_cfg:
        min_frame_req = float(gate_cfg["min_frame_psnr_db"])
        if min_frame_psnr < min_frame_req:
            failures.append(f"min_frame_psnr({min_frame_psnr:.2f}<{min_frame_req})")

    if "min_visual_cosine" in gate_cfg:
        min_vcos_req = float(gate_cfg["min_visual_cosine"])
        if visual_cos < min_vcos_req:
            failures.append(f"visual_cos({visual_cos:.6f}<{min_vcos_req})")

    aux_str = f"vcos={visual_cos:.6f}"
    if gold_media.audio_f32_bytes is not None:
        if cand_media.audio_f32_bytes is None:
            return AccuracyMetrics(
                False,
                "MISSING_OR_INVALID_AUDIO",
                False,
                f"psnr={psnr:.2f}dB",
                f"min_fpsnr={min_frame_psnr:.2f}dB",
                "acos=0.000000",
            )
        finite, g_len, c_len, audio_cos, audio_mae = _audio_metrics(
            gold_media.audio_f32_bytes, cand_media.audio_f32_bytes
        )
        if not finite:
            return AccuracyMetrics(
                False,
                "MISSING_OR_INVALID_AUDIO",
                False,
                f"psnr={psnr:.2f}dB",
                f"min_fpsnr={min_frame_psnr:.2f}dB",
                "acos=0.000000",
            )
        if abs(c_len - g_len) > 2048:
            return AccuracyMetrics(
                False,
                f"AUDIO_LEN_MISMATCH:{c_len}!={g_len}",
                False,
                f"psnr={psnr:.2f}dB",
                f"min_fpsnr={min_frame_psnr:.2f}dB",
                "acos=0.000000",
            )
        aux_str = f"acos={audio_cos:.6f}"
        if "min_audio_cosine" in gate_cfg and audio_cos < float(gate_cfg["min_audio_cosine"]):
            failures.append(f"audio_cos({audio_cos:.6f}<{gate_cfg['min_audio_cosine']})")
        if "max_audio_mae" in gate_cfg and audio_mae > float(gate_cfg["max_audio_mae"]):
            failures.append(f"audio_mae({audio_mae:.5f}>{gate_cfg['max_audio_mae']})")

    passed = len(failures) == 0
    reason = "OK" if passed else "ACC_FAIL:" + ",".join(failures)
    return AccuracyMetrics(
        passed=passed,
        reason=reason,
        exact_match=False,
        primary_quality=f"psnr={psnr:.2f}dB",
        secondary_quality=f"min_fpsnr={min_frame_psnr:.2f}dB",
        aux_quality=aux_str,
    )


def _worker_xllm_dit_entry(job_path: Path) -> int:
    """Isolated benchmark worker driving xllm_export.DiTMaster for any registered DiT model."""
    job = json.loads(job_path.read_text(encoding="utf-8"))
    result_path = Path(job["result_path"])
    output_path = Path(job["output_path"])
    modality = str(job["modality"])
    model_path = str(job["model_path"])
    engine_cfg = job["engine"]
    req_cfg = job["request"]
    warmup_runs = int(job["warmup_runs"])
    benchmark_runs = int(job["benchmark_runs"])

    rsi_pkg_root = REPO_ROOT / "build" / "rsi_pkg"
    if (rsi_pkg_root / "xllm").is_dir():
        while str(REPO_ROOT) in sys.path:
            sys.path.remove(str(REPO_ROOT))
        if str(rsi_pkg_root) not in sys.path:
            sys.path.insert(0, str(rsi_pkg_root))

    # Trigger xllm._load_public_api() first so torch_npu and xllm_export.so load in order.
    import xllm

    export_mod = xllm.xllm_export
    spawn_worker_dir = str(Path(xllm.__file__).resolve().parent)

    from xllm.pybind import utils as pybind_utils
    from xllm.pybind.utils import get_free_port

    options = export_mod.Options()
    options.model_path = model_path
    options.backend = "dit"
    options.enable_offline_inference = True
    options.tp_size = int(engine_cfg.get("tp_size", 1))
    options.sp_size = int(engine_cfg.get("sp_size", 1))
    options.cfg_size = int(engine_cfg.get("cfg_size", 1))
    options.text_encoder_tp_size = int(engine_cfg.get("text_encoder_tp_size", 1))
    options.vae_size = int(engine_cfg.get("vae_size", 1))
    options.max_requests_per_batch = int(engine_cfg.get("max_requests_per_batch", 1))
    options.communication_backend = str(engine_cfg.get("communication_backend", "hccl"))
    options.master_node_addr = f"127.0.0.1:{get_free_port()}"
    options.spawn_worker_path = spawn_worker_dir
    options.enable_shm = bool(engine_cfg.get("enable_shm", True))
    options.is_local = True
    options.enable_prefix_cache = False
    options.enable_chunked_prefill = False
    options.enable_schedule_overlap = False
    options.npu_kernel_backend = str(engine_cfg.get("npu_kernel_backend", "AUTO"))
    options.max_tokens_per_batch = int(engine_cfg.get("max_tokens_per_batch", 10240))
    options.output_shm_size = int(engine_cfg.get("output_shm_size", 256))
    options.dit_vae_image_size = int(engine_cfg.get("dit_vae_image_size", 1048576))
    options.dit_cache_policy = str(engine_cfg.get("dit_cache_policy", "None"))
    options.dit_enable_text_encoder = bool(engine_cfg.get("dit_enable_text_encoder", True))
    if "dit_h3_task_type" in engine_cfg:
        options.dit_h3_task_type = str(engine_cfg["dit_h3_task_type"])
    options.dit_laser_attention_enabled = bool(engine_cfg.get("dit_laser_attention_enabled", False))
    enable_rolling = bool(engine_cfg.get("enable_rolling_load", False))
    options.enable_manual_loader = bool(engine_cfg.get("enable_manual_loader", False)) or enable_rolling
    options.enable_rolling_load = enable_rolling
    if "rolling_load_num_cached_layers" in engine_cfg:
        options.rolling_load_num_cached_layers = int(engine_cfg["rolling_load_num_cached_layers"])
    if "rolling_load_num_rolling_slots" in engine_cfg:
        options.rolling_load_num_rolling_slots = int(engine_cfg["rolling_load_num_rolling_slots"])
    options.use_cpp_chat_template = False

    t_init = time.perf_counter()
    export_mod.init_config_from_option(options)
    master = export_mod.DiTMaster(options)
    init_ms = (time.perf_counter() - t_init) * 1000.0

    is_video = modality == "video"
    req_kind = export_mod.DiTRequestKind.VIDEO if is_video else export_mod.DiTRequestKind.IMAGE
    media_names = {"image": "image", "video": "prompt_video", "audio": "prompt_audio"}
    multimedia = [(str(m), Path(p).expanduser().resolve().read_bytes()) for m, p in req_cfg.get("multimedia", [])]

    def _run_once() -> bytes:
        params = export_mod.DiTRequestParams(req_kind)
        params.request_id = f"rsi-{'video' if is_video else 'image'}-{uuid.uuid4().hex}"
        params.input_params.prompt = str(req_cfg.get("prompt", ""))
        params.input_params.negative_prompt = str(req_cfg.get("negative_prompt", ""))
        if "prompt_2" in req_cfg:
            params.input_params.prompt_2 = str(req_cfg["prompt_2"])
        if "negative_prompt_2" in req_cfg:
            params.input_params.negative_prompt_2 = str(req_cfg["negative_prompt_2"])

        gen = params.generation_params
        gen.width = int(req_cfg["width"])
        gen.height = int(req_cfg["height"])
        gen.num_inference_steps = int(req_cfg["num_inference_steps"])
        gen.guidance_scale = float(req_cfg.get("guidance_scale", 1.0))
        gen.true_cfg_scale = float(req_cfg.get("true_cfg_scale", 1.0))
        gen.max_sequence_length = int(req_cfg.get("max_sequence_length", 2048))
        gen.num_images_per_prompt = 1
        gen.seed = int(req_cfg.get("seed", 42))
        gen.seed_is_set = True

        audio_sr = int(req_cfg.get("audio_sampling_rate", 0))
        if is_video:
            gen.num_frames = int(req_cfg["num_frames"])
            gen.video_fps = float(req_cfg["fps"])
            if audio_sr > 0:
                gen.audio_sampling_rate = audio_sr

        for m_type, raw_bytes in multimedia:
            params.input_params.media_sources.add(media_names[m_type], m_type, raw_bytes, audio_sr)

        results: list[Any] = []

        def _on_output(out: Any) -> bool:
            results.append(out)
            return True

        master.handle_request(params, _on_output)
        master.generate()
        if len(results) != 1:
            raise RuntimeError(f"Expected 1 DiTRequestOutput, got {len(results)}")
        req_out = results[0]
        if req_out.status is not None and not req_out.status.ok:
            raise RuntimeError(f"DiT execution failed: {req_out.status.message}")
        if len(req_out.outputs) != 1:
            raise RuntimeError(f"Expected 1 DiTGenerationOutput, got {len(req_out.outputs)}")
        gen_out = req_out.outputs[0]
        payload = gen_out.video if is_video else gen_out.image
        if not payload:
            raise RuntimeError(f"DiT returned empty {modality} bytes")
        return payload

    for _ in range(warmup_runs):
        _run_once()

    latencies_ms: list[float] = []
    captured: bytes | None = None
    for idx in range(benchmark_runs):
        t0 = time.perf_counter()
        payload = _run_once()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        if idx == 0:
            captured = payload

    assert captured is not None
    _atomic_write_bytes(output_path, captured)
    _atomic_write_json(
        result_path,
        {
            "ok": True,
            "init_ms": round(init_ms, 2),
            "latencies_ms": [round(x, 3) for x in latencies_ms],
            "output_bytes": len(captured),
        },
    )
    try:
        pybind_utils.terminate_process(os.getpid())
    except Exception:
        pass
    return 0


def _invoke_worker(
    config: dict[str, Any],
    model_path: Path,
    modality: str,
    run_dir: Path,
) -> WorkerOutcome:
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    ext = MODALITY_EXTENSIONS[modality]
    output_path = run_dir / f"candidate{ext}"
    result_path = run_dir / "worker_result.json"
    log_path = run_dir / "worker.log"
    timeout_sec = int(config["benchmark"]["worker_timeout_sec"])
    warmup_runs = int(config["benchmark"]["warmup_runs"])
    benchmark_runs = int(config["benchmark"]["benchmark_runs"])

    runner = str(config["runner"])
    if runner == "xllm_dit":
        job_path = run_dir / "worker_job.json"
        _atomic_write_json(
            job_path,
            {
                "model_path": str(model_path),
                "modality": modality,
                "engine": config["engine"],
                "request": config["request"],
                "warmup_runs": warmup_runs,
                "benchmark_runs": benchmark_runs,
                "output_path": str(output_path),
                "result_path": str(result_path),
            },
        )
        popen_args: Any = [sys.executable, str(Path(__file__).resolve()), "_worker", "--job", str(job_path)]
        use_shell = False
    else:
        cmd_template = str(config["custom_runner"]["cmd"])
        popen_args = cmd_template.format(
            model_path=str(model_path),
            output_path=str(output_path),
            result_json=str(result_path),
            warmup_runs=warmup_runs,
            benchmark_runs=benchmark_runs,
        )
        use_shell = True

    child_env = os.environ.copy()
    rsi_pkg_root = REPO_ROOT / "build" / "rsi_pkg"
    if (rsi_pkg_root / "xllm").is_dir():
        existing_py = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = f"{rsi_pkg_root}{os.pathsep}{existing_py}" if existing_py else str(rsi_pkg_root)
    for env_key, env_val in config.get("env", {}).items():
        child_env[str(env_key)] = str(env_val)

    worker_cwd = REPO_ROOT / "build" / "rsi_pkg" if (REPO_ROOT / "build" / "rsi_pkg" / "xllm").is_dir() else REPO_ROOT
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
        )

    if not result_path.is_file() or not output_path.is_file():
        return WorkerOutcome(
            ok=False,
            reason=f"WORKER_CRASH(rc={proc.returncode})",
            latencies_ms=[],
            init_ms=0.0,
            output_path=None,
            log_tail=_tail_text(log_path),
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
        )

    return WorkerOutcome(
        ok=True,
        reason="OK",
        latencies_ms=latencies,
        init_ms=float(data.get("init_ms", 0.0)),
        output_path=output_path,
        log_tail=_tail_text(log_path, max_lines=15),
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
    worker_fn: Callable[[dict[str, Any], Path, str, Path], WorkerOutcome] = _invoke_worker,
    require_model_files: bool = True,
) -> int:
    eval_script = eval_path or Path(__file__).resolve()
    baseline_dir = state_dir / "baseline"
    manifest_path = baseline_dir / "manifest.json"
    if manifest_path.is_file() and not force:
        logger.error(f"❌ Baseline already frozen at {manifest_path}. Pass --force to overwrite.")
        return 1

    config, model_path, modality = _load_and_validate_config(
        config_path, cli_model, require_model_files=require_model_files
    )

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
    logger.info(f"🚀 Running DiT baseline [{workload_name}] (modality={modality})...")
    outcome = worker_fn(config, model_path, modality, state_dir / "last_run")
    if not outcome.ok or outcome.output_path is None:
        logger.error(f"❌ Baseline worker failed ({outcome.reason}):\n{outcome.log_tail}")
        return 1

    output_info = _validate_non_degenerate_output(outcome.output_path, modality)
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
        "eval_py_sha256": _sha256_file(eval_script),
        "workload_json_sha256": _sha256_file(config_path),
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

    base_q1 = "cos=1.000000" if modality == "tensor" else f"psnr={EXACT_PSNR_DB:.2f}dB"
    base_q2 = "mae=0.000000" if modality == "tensor" else f"min_fpsnr={EXACT_PSNR_DB:.2f}dB"
    base_q3 = "rel_l2=0.000000" if modality == "tensor" else "cos=1.000000"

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
    skip_git_scope_check: bool = False,
    eval_path: Path | None = None,
    repo_root: Path = REPO_ROOT,
    worker_fn: Callable[[dict[str, Any], Path, str, Path], WorkerOutcome] = _invoke_worker,
    require_model_files: bool = True,
) -> int:
    eval_script = eval_path or Path(__file__).resolve()
    ok_imm, imm_reason, manifest = _verify_immutable_state(eval_script, config_path, state_dir)
    if not ok_imm:
        logger.error(f"❌ Immutable guard rejected run: {imm_reason}")
        _emit_summary({"RSI_VERDICT": "VIOLATION", "RSI_REASON": imm_reason})
        return 2

    effective_model = (
        cli_model
        or os.environ.get("XLLM_DIT_MODEL")
        or os.environ.get("XLLM_MINIMAX_H3_MODEL")
        or manifest.get("model_path")
    )
    config, model_path, modality = _load_and_validate_config(
        config_path, effective_model, require_model_files=require_model_files
    )

    if not skip_git_scope_check:
        scope_ok, bad_paths = _check_mutable_paths(repo_root, list(config["mutable_paths"]))
        if not scope_ok:
            reason = f"SCOPE_VIOLATION:{','.join(bad_paths[:5])}"
            logger.error(f"❌ Edits outside mutable_paths detected: {bad_paths}")
            _emit_summary({"RSI_VERDICT": "VIOLATION", "RSI_REASON": reason})
            return 2

    last_iter, base_ms, best_ms = _read_ledger_stats(results_path, float(manifest["baseline_p50_ms"]))
    cur_iter = last_iter + 1
    commit = _git_short_head(repo_root)
    clean_hypothesis = " ".join(hypothesis.replace("\t", " ").split()) or f"iter-{cur_iter}"

    build_sec = 0.0
    if not skip_build:
        build_cfg = config["build"]
        logger.info(f"🔨 [iter {cur_iter}] Incremental build...")
        ok_b, build_sec, tail_b = _run_shell_step(
            str(build_cfg.get("cmd", "")),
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
    outcome = worker_fn(config, model_path, modality, state_dir / "last_run")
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


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _make_synthetic_png(width: int, height: int, noise_delta: int = 0) -> bytes:
    rows = bytearray()
    for y in range(height):
        rows.append(0)  # Filter type 0 (None)
        gy = max(0, min(255, int(y * 255 // max(1, height - 1)) - noise_delta))
        for x in range(width):
            rx = max(0, min(255, int(x * 255 // max(1, width - 1)) + noise_delta))
            bx = max(0, min(255, (rx + gy) // 2))
            rows.extend((rx, gy, bx))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(rows)))
        + _png_chunk(b"IEND", b"")
    )


def _run_selftest() -> int:
    """Offline end-to-end verification of baseline freeze, KEEP, NO_GAIN, ACC_FAIL, and tamper guard."""
    logger.info("🧪 Running DiT RSI evaluator self-test in temporary sandbox...")
    with tempfile.TemporaryDirectory(prefix="rsi_dit_selftest_") as tmp:
        tmp_dir = Path(tmp)
        cfg_path = tmp_dir / "minimax_h3_image.json"
        res_path = tmp_dir / "results.tsv"
        state_dir = tmp_dir / ".state"
        shutil.copy2(RSI_DIR / "workloads" / "minimax_h3_image.json", cfg_path)
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg["build"]["cmd"] = "true"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

        scenario: dict[str, Any] = {"latencies": [1000.0, 1002.0, 998.0], "noise": 0}

        def _fake_worker(
            _cfg: dict[str, Any],
            _model_path: Path,
            _modality: str,
            run_dir: Path,
        ) -> WorkerOutcome:
            run_dir.mkdir(parents=True, exist_ok=True)
            out_png = run_dir / "candidate.png"
            out_png.write_bytes(_make_synthetic_png(128, 96, int(scenario["noise"])))
            return WorkerOutcome(
                ok=True,
                reason="OK",
                latencies_ms=list(scenario["latencies"]),
                init_ms=10.0,
                output_path=out_png,
                log_tail="",
            )

        rc = _run_baseline(
            cfg_path,
            res_path,
            state_dir,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc == 0, "Baseline failed"

        # 1. Faster + high PSNR -> KEEP
        scenario["latencies"] = [910.0, 912.0, 908.0]
        scenario["noise"] = 1
        rc = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "fuse dit adaln modulation",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc == 0

        # 2. Marginal noise (<0.5%) -> DISCARD (NO_GAIN)
        scenario["latencies"] = [909.0, 908.5, 909.5]
        scenario["noise"] = 0
        rc = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "minor variable reorder",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc == 0

        # 3. Fast but degraded accuracy -> DISCARD (ACC_FAIL)
        scenario["latencies"] = [500.0, 500.0, 500.0]
        scenario["noise"] = 60
        rc = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "skip denoise steps hack",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc == 0

        with res_path.open("r", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        verdicts = [r["verdict"] for r in rows]
        reasons = [r["reason"] for r in rows]
        assert verdicts == ["BASELINE", "KEEP", "DISCARD", "DISCARD"], f"Unexpected verdicts: {verdicts}"
        assert reasons[2].startswith("NO_GAIN"), f"Expected NO_GAIN, got {reasons[2]}"
        assert reasons[3].startswith("ACC_FAIL"), f"Expected ACC_FAIL, got {reasons[3]}"
        assert float(rows[-1]["best_p50_ms"]) == 910.0, "best_p50_ms must not regress or accept ACC_FAIL"

        # 4. Tamper with workload config after freeze -> VIOLATION (exit code 2)
        cfg["request"]["num_inference_steps"] = 2
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        rc_tamper = _run_candidate(
            cfg_path,
            res_path,
            state_dir,
            "tamper steps",
            skip_git_scope_check=True,
            worker_fn=_fake_worker,
            require_model_files=False,
        )
        assert rc_tamper == 2, f"Expected exit code 2 on config tamper, got {rc_tamper}"

    logger.info("✅ Self-test passed: BASELINE -> KEEP -> NO_GAIN -> ACC_FAIL -> TAMPER_VIOLATION verified.")
    return 0


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Model-agnostic immutable RSI evaluation harness for xLLM DiT")
    sub = parser.add_subparsers(dest="command", required=True)

    p_base = sub.add_parser("baseline", help="Freeze golden DiT output and initialize results_<workload>.tsv")
    p_base.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to DiT workload JSON")
    p_base.add_argument("--results", type=Path, default=None, help="Override results TSV path")
    p_base.add_argument("--state-dir", type=Path, default=None, help="Override .state/<workload> directory")
    p_base.add_argument("--model", type=str, default=None, help="Override model_path (or set XLLM_DIT_MODEL)")
    p_base.add_argument("--skip-build", action="store_true", help="Skip initial build if already built")
    p_base.add_argument("--force", action="store_true", help="Overwrite existing frozen baseline and results TSV")

    p_run = sub.add_parser("run", help="Build, benchmark, and verify candidate DiT optimization against baseline")
    p_run.add_argument("--hypothesis", type=str, required=True, help="One-line description of candidate optimization")
    p_run.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to DiT workload JSON")
    p_run.add_argument("--results", type=Path, default=None, help="Override results TSV path")
    p_run.add_argument("--state-dir", type=Path, default=None, help="Override .state/<workload> directory")
    p_run.add_argument("--model", type=str, default=None, help="Override model_path (or set XLLM_DIT_MODEL)")
    p_run.add_argument("--skip-build", action="store_true", help="Skip build when testing pure Python changes")

    p_worker = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p_worker.add_argument("--job", type=Path, required=True)

    sub.add_parser("selftest", help="Run offline self-test of DiT RSI harness gates")
    return parser


def main() -> int:
    args = _build_arg_parser().parse_args()
    try:
        if args.command == "_worker":
            return _worker_xllm_dit_entry(args.job)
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
            )
    except ValueError as exc:
        logger.error(f"❌ Configuration/validation error: {exc}")
        return 1
    except Exception:
        logger.exception("❌ Unexpected fatal error in DiT RSI evaluator")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
