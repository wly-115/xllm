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

"""Fast incremental CMake/Ninja builder for xLLM VLM RSI iterations.

Stages compiled xllm_export, xllm server, spawn_worker, and Python modules into
build/rsi_pkg/xllm/ (gitignored) so the source tree stays 100% clean. Supports
--python-only to restage pure-Python VLM model edits in under a second when no
C++ or TileLang kernel files changed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import setup as xllm_setup  # noqa: E402
from scripts.build_support.env import (  # noqa: E402
    set_cuda_envs,
    set_dcu_envs,
    set_ilu_envs,
    set_maca_envs,
    set_mlu_envs,
    set_musa_envs,
    set_npu_envs,
)
from scripts.build_support.utils import (  # noqa: E402
    _ensure_prebuild_dependencies_installed,
    _ensure_xllm_ops_rebuild_state,
    get_cmake_dir,
    get_cpu_arch,
    get_device_type,
)
from scripts.logger import logger  # noqa: E402


def _apply_device_envs(device: str) -> None:
    dispatch = {
        "npu": set_npu_envs,
        "cuda": set_cuda_envs,
        "mlu": set_mlu_envs,
        "musa": set_musa_envs,
        "dcu": set_dcu_envs,
        "ilu": set_ilu_envs,
        "maca": set_maca_envs,
    }
    fn = dispatch.get(device)
    if fn is not None:
        fn()


def _stage_python_sources(pkg_out_dir: Path, device: str) -> None:
    src_xllm = REPO_ROOT / "xllm"
    pkg_out_dir.mkdir(parents=True, exist_ok=True)

    src_scripts = REPO_ROOT / "scripts"
    dst_scripts = pkg_out_dir.parent / "scripts"
    if src_scripts.is_dir():
        if dst_scripts.exists():
            shutil.rmtree(dst_scripts)
        shutil.copytree(src_scripts, dst_scripts, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    for py_file in ("__init__.py", "launch_server.py"):
        src = src_xllm / py_file
        if src.is_file():
            shutil.copy2(src, pkg_out_dir / py_file)

    for subdir in ("pybind", "auto_config"):
        src_sub = src_xllm / subdir
        dst_sub = pkg_out_dir / subdir
        if src_sub.is_dir():
            if dst_sub.exists():
                shutil.rmtree(dst_sub)
            shutil.copytree(src_sub, dst_sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    py_pkg_src = src_xllm / "python"
    py_pkg_dst = pkg_out_dir / "python"
    if py_pkg_src.is_dir():
        if py_pkg_dst.exists():
            shutil.rmtree(py_pkg_dst)
        shutil.copytree(
            py_pkg_src,
            py_pkg_dst,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "kernels_*"),
        )
        xllm_setup._stage_python_kernel_package(str(py_pkg_src), str(py_pkg_dst), device)


def _has_staged_native_artifacts(pkg_out_dir: Path) -> bool:
    return any(pkg_out_dir.glob("xllm_export*.so")) or (pkg_out_dir / "xllm").is_file()


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast incremental builder for xLLM VLM RSI")
    parser.add_argument("--device", type=str.lower, default="auto", help="Target device (auto, npu, cuda, mlu, ...)")
    parser.add_argument("--jobs", type=int, default=min(32, os.cpu_count() or 16))
    parser.add_argument("--reconfigure", action="store_true", help="Force CMake reconfiguration")
    parser.add_argument(
        "--reuse-installed-opp",
        action="store_true",
        help="Reuse pre-installed container xllm_ops OPP instead of rebuilding global vendor OPP",
    )
    parser.add_argument(
        "--python-only",
        action="store_true",
        help="Restage Python modules only without invoking CMake/Ninja (requires prior native build)",
    )
    args = parser.parse_args()

    device = get_device_type() if args.device == "auto" else args.device
    pkg_out_dir = REPO_ROOT / "build" / "rsi_pkg" / "xllm"
    pkg_out_dir.mkdir(parents=True, exist_ok=True)

    if args.python_only:
        if not _has_staged_native_artifacts(pkg_out_dir):
            logger.error(
                f"❌ --python-only requested but no staged native binaries exist under {pkg_out_dir}. "
                "Run without --python-only first."
            )
            return 1
        _stage_python_sources(pkg_out_dir, device)
        logger.info(f"✅ Restaged Python VLM modules at {pkg_out_dir}")
        return 0

    arch = get_cpu_arch()
    cmake_dir = Path(get_cmake_dir())

    _apply_device_envs(device)
    if device == "npu":
        if args.reuse_installed_opp or os.environ.get("XLLM_RSI_REUSE_OPP") == "1":
            ops_dir = REPO_ROOT / "third_party" / "xllm_ops"
            ops_head = subprocess.check_output(
                ["git", "-c", f"safe.directory={ops_dir}", "rev-parse", "HEAD"],
                cwd=str(ops_dir),
                text=True,
            ).strip()
            os.environ["XLLM_OPS_GIT_HEAD_CACHED"] = ops_head
        else:
            _ensure_xllm_ops_rebuild_state(device)
        xllm_setup._maybe_compile_tilelang_kernels(device, None)

    ninja_file = cmake_dir / "build.ninja"
    ninja_bin = shutil.which("ninja")
    if not ninja_bin:
        logger.error("❌ ninja not found in PATH")
        return 1

    if args.reconfigure or not ninja_file.is_file():
        logger.info(f"⚙️ Configuring CMake in {cmake_dir} (device={device}, arch={arch})...")
        _ensure_prebuild_dependencies_installed(str(REPO_ROOT), force_install=False)
        archive_jobs = min(8, max(1, args.jobs // 4))
        cmake_args = [
            "cmake",
            str(REPO_ROOT),
            "-G",
            "Ninja",
            f"-DCMAKE_MAKE_PROGRAM={ninja_bin}",
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={pkg_out_dir}",
            f"-DCMAKE_RUNTIME_OUTPUT_DIRECTORY={pkg_out_dir}",
            "-DUSE_CCACHE=ON",
            f"-DPython_EXECUTABLE:FILEPATH={sys.executable}",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DBUILD_SHARED_LIBS=OFF",
            f"-DDEVICE_TYPE=USE_{device.upper()}",
            f"-DDEVICE_ARCH={arch.upper()}",
            "-DUSE_ETCD=ON",
            "-DSTORE_USE_ETCD=ON",
            f"-DXLLM_ATB_LAYERS_SOURCE_DIR={REPO_ROOT / 'third_party' / 'xllm_atb_layers'}",
            f"-DCMAKE_JOB_POOLS=archive={archive_jobs}",
        ]
        if device == "npu":
            cmake_args += ["-DUSE_NPU=ON", "-DUSE_XGRAMMAR=ON"]
        elif device == "mlu":
            bangc_arch = os.environ.get("XLLM_MLU_ARCHITECTURES") or "mtp_592"
            cmake_args += ["-DUSE_MLU=ON", "-DUSE_XGRAMMAR=ON", f"-DXLLM_MLU_ARCHITECTURES={bangc_arch}"]
        elif device == "cuda":
            cuda_arch = os.environ.get("TORCH_CUDA_ARCH_LIST", "")
            cmake_args += ["-DUSE_CUDA=ON", f"-DTORCH_CUDA_ARCH_LIST={cuda_arch}"]

        env = os.environ.copy()
        env["VCPKG_MAX_CONCURRENCY"] = str(args.jobs)
        env.setdefault("GOPROXY", "https://goproxy.cn,https://goproxy.io,direct")
        subprocess.check_call(cmake_args, cwd=str(cmake_dir), env=env)

    targets = [
        "xllm_export",
        "spawn_worker",
        "xllm",
        "mooncake_master",
        "mooncake_client",
        "stage_mooncake_etcd_runtime",
    ]
    if device == "mlu":
        targets.append("xllm_mlu_ops")

    logger.info(f"🔨 Building targets {targets} with {args.jobs} jobs...")
    subprocess.check_call(
        ["cmake", "--build", ".", "--parallel", str(args.jobs), "--target", *targets],
        cwd=str(cmake_dir),
    )

    _stage_python_sources(pkg_out_dir, device)
    xllm_setup._stage_mooncake_runtime_binaries(str(cmake_dir), str(pkg_out_dir))
    xllm_setup._stage_triton_npu_runtime_binaries(str(REPO_ROOT), str(pkg_out_dir), device)
    xllm_setup._stage_mlu_bangc_runtime(str(REPO_ROOT), str(pkg_out_dir), device)
    logger.info(f"✅ Staged xLLM VLM RSI build package at {pkg_out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
