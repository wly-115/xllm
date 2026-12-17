# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark a fixed group of physical NPUs through the xLLM HTTP service."""

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import requests

from tools.vision_parallel.shm_counters import capture

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STAGE = ROOT / "build/vision-serving/runtime-reviewed"


def _snapshot() -> str:
    return subprocess.check_output(["npu-smi", "info"], text=True)


def _available(snapshot: str, degree: int) -> set[int]:
    device, processes = snapshot.split("Process id", 1)
    busy = {2 * int(a) + int(b) for a, b in re.findall(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*\d+\s*\|", processes, re.M)}
    available = set()
    health = ""
    for line in device.splitlines():
        if "Ascend910" in line:
            health = line.split("|")[2].strip()
        match = re.match(r"^\|\s*\d+\s+(\d+)\s*\|\s*0000:[^|]+\|\s*\d+\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*(\d+)", line)
        if match and health == "OK":
            chip, used, total = map(int, match.groups())
            if chip not in busy and total - used >= 6000 + 68000 / degree:
                available.add(chip)
    return available


def _stop(children: list[subprocess.Popen]) -> None:
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _run(args: argparse.Namespace, ids: list[int], mode: str) -> None:
    degree = len(ids)
    stage = args.runtime.resolve()
    directory = args.output.resolve() / f"serve{degree}-{mode}"
    directory.mkdir(parents=True, exist_ok=False)
    files = [stage / "xllm/python/models" / name for name in ("qwen3_vl_vision.py", "qwen3_vl_vision_parallel.py")]
    (directory / "runtime.json").write_text(json.dumps({
        "runtime": str(stage), "binary": str(args.binary.resolve()),
        "model": str(args.model), "argv": sys.argv,
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }, indent=2))
    for _ in range(20):
        snapshot = _snapshot()
        (directory / "before-occupancy.txt").write_text(snapshot)
        if set(ids) <= _available(snapshot, degree):
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"insufficient free chips for {ids}. See {directory}")
    devices = ",".join(map(str, ids))
    (directory / "physical-ids.txt").write_text(devices + "\n")
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=devices, ASCEND_VISIBLE_DEVICES=devices,
               XLLM_QWEN3_VL_VISION_PARALLEL=mode, XLLM_VISION_TRACE_DIR=str(directory),
               XLLM_PYTHON_MODEL_PATH=str(stage), PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=f"{stage}:{ROOT}:" + os.getenv("PYTHONPATH", ""),
               HCCL_IF_BASE_PORT="48700", ASCEND_BASE_PORT="48840", ASCEND_PORT_RANGE="64",
               HCCL_NPU_SOCKET_PORT_RANGE="48910-49030", GLOG_logtostderr="1")
    children = []
    with ExitStack() as stack:
        stack.callback(_stop, children)
        for rank in range(degree):
            cmd = [str(args.binary.resolve()), f"--model={args.model}", "--model_id=vision-study",
                   "--backend=vlm", "--model_impl=python", "--npu_kernel_backend=TORCH",
                   "--communication_backend=hccl", "--host=127.0.0.1", f"--port={args.port + 4 * rank}",
                   f"--master_node_addr=127.0.0.1:{args.port + 1}", f"--nnodes={degree}", f"--node_rank={rank}",
                   f"--python_model_path={stage}", "--enable_graph=false", "--enable_schedule_overlap=false",
                   "--enable_prefix_cache=false", "--enable_chunked_prefill=false", f"--max_tokens_per_batch={args.batch_limit}",
                   "--limit_image_per_prompt=16", "--max_seqs_per_batch=16", "--max_encoder_cache_size=0",
                   "--max_processor_cache_items=0", f"--max_cache_size={args.kv_gib * 1024**3}", "--max_memory_utilization=0.9",
                   "--disable_ttft_profiling=true"]
            if args.shm:
                cmd += ["--enable_shm=true", "--input_shm_size=1024", "--output_shm_size=128"]
            if args.rpc_body_mib is not None:
                cmd.append(f"--max_body_size={args.rpc_body_mib * 1024**2}")
            with (directory / f"server-{rank}.log").open("w") as log:
                children.append(subprocess.Popen(cmd, env=env, cwd=stage, stdout=log, stderr=subprocess.STDOUT))
            if rank == 0:
                time.sleep(1)
        end = time.monotonic() + 300
        while all(c.poll() is None for c in children) and time.monotonic() < end:
            try:
                response = requests.get(f"http://127.0.0.1:{args.port}/v1/models", timeout=1)
                if response.ok and response.json().get("data"):
                    break
            except (requests.RequestException, ValueError):
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"xLLM startup failed. Inspect logs in {directory}")
        with (directory / "occupancy.txt").open("w") as monitor, (directory / "client.log").open("w") as log:
            monitor.write(time.strftime("%FT%T%z\n") + _snapshot())
            monitor.flush()
            if args.shm:
                capture(directory)
            client = subprocess.Popen(
                [sys.executable, "-m", "tools.vision_parallel.serving_benchmark", str(directory),
                 "--port", str(args.port), "--degree", str(degree), "--mode", mode, "--suite", args.suite, "--warmup", str(args.warmup),
                 "--samples", str(args.samples), *(["--pilot"] if args.pilot else []),
                 *(["--cases", *args.cases] if args.cases else [])],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            stack.callback(_stop, [client])
            while client.poll() is None:
                time.sleep(4)
                monitor.write(time.strftime("%FT%T%z\n") + _snapshot())
                monitor.flush()
                if args.shm and all(c.poll() is None for c in children):
                    capture(directory)
            if client.returncode:
                raise RuntimeError(f"request validation failed. Inspect {directory / 'client.log'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("devices", help="ascending, comma-separated physical NPU IDs")
    p.add_argument("modes", nargs="+", choices=("dp", "tp", "sp", "sp_kv"))
    p.add_argument("--output", required=True, type=Path, help="new results directory")
    p.add_argument("--suite", choices=("area", "sizes", "imbalance", "sp", "sp_transfer"), default="area")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--cases", nargs="+")
    p.add_argument("--batch-limit", type=int, default=8192)
    p.add_argument("--shm", action="store_true", help="use local worker input/output shared memory")
    p.add_argument("--rpc-body-mib", type=int)
    p.add_argument("--kv-gib", type=int, default=4)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--port", type=int, default=48520)
    p.add_argument("--runtime", type=Path, default=DEFAULT_STAGE, help="staged Python runtime matching the ELF")
    p.add_argument("--binary", type=Path, default=ROOT.parent / "xllm-cp-review-build/build/lib.linux-aarch64-cpython-311/xllm/xllm")
    p.add_argument("--model", type=Path, default=Path("/export/home/models/Qwen3-VL-32B-Instruct"))
    args = p.parse_args()
    ids = [int(s) for s in args.devices.split(",")]
    if ids != sorted(set(ids)) or len(ids) not in (2, 4, 8):
        p.error("use 2, 4 or 8 distinct physical IDs in ascending order")
    if not (args.runtime / "xllm/python/models/qwen3_vl.py").is_file():
        p.error("prepare the compatible Python runtime first")
    def interrupt(signum: int, frame: object) -> None:
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupt)
    for mode in args.modes:
        _run(args, ids, mode)


if __name__ == "__main__":
    main()
