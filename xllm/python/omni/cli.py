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
"""CLI entrypoints for xLLM Omni orchestrator (`serve` and single-node `launch`)."""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from aiohttp import web

from scripts.logger import logger
from xllm.python.omni.config import LocalLaunchSpec, OmniConfig, load_omni_config
from xllm.python.omni.runtime.server import create_omni_app


def _wait_for_health(url: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    logger.info(f"Stage endpoint ready: {url}")
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f"Stage endpoint did not become ready within {timeout_s}s: {url}")


def _build_launch_commands(
    spec: LocalLaunchSpec,
    base_env: dict[str, str],
) -> list[tuple[list[str], dict[str, str]]]:
    """Build per-rank (argv, env) launch tuples matching xLLM Ascend NPU topology."""
    dev_ids = [
        tok.strip().split(":")[-1]
        for tok in spec.devices.split(",")
        if tok.strip()
    ]
    child_env = dict(base_env)
    if dev_ids:
        child_env["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(dev_ids)

    nnodes = max(1, len(dev_ids))
    master_addr = spec.master_node_addr
    if nnodes > 1 and not master_addr and spec.port > 0:
        master_addr = f"127.0.0.1:{spec.port + 100}"

    launches: list[tuple[list[str], dict[str, str]]] = []
    for rank in range(nnodes):
        cmd: list[str] = [spec.binary]
        if spec.model:
            cmd.extend(["--model", spec.model])
        if spec.port > 0:
            cmd.extend(["--port", str(spec.port + rank)])
        if master_addr:
            cmd.extend(["--master_node_addr", master_addr])
        if nnodes > 1:
            cmd.extend(["--nnodes", str(nnodes), "--node_rank", str(rank)])
        cmd.extend(spec.extra_args)
        launches.append((cmd, dict(child_env)))
    return launches


def _run_serve(config: OmniConfig) -> None:
    app = create_omni_app(config)
    logger.info(
        f"Starting xLLM Omni orchestrator on {config.server.host}:{config.server.port} "
        f"(transport={config.transport.mode}, routes={sorted(config.routes.keys())})"
    )
    web.run_app(app, host=config.server.host, port=config.server.port, print=None)


def _run_launch(config: OmniConfig, ready_timeout_s: float) -> None:
    procs: list[subprocess.Popen[bytes]] = []

    def _shutdown(*_args: object) -> None:
        for proc in procs:
            if proc.poll() is None:
                proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        for pool in config.pools.values():
            for spec in pool.local_launch:
                for cmd, child_env in _build_launch_commands(spec, dict(os.environ)):
                    logger.info(
                        f"Launching stage pool={pool.name} "
                        f"devices={child_env.get('ASCEND_RT_VISIBLE_DEVICES', 'default')}: "
                        f"{' '.join(cmd)}"
                    )
                    procs.append(subprocess.Popen(cmd, env=child_env))

        for pool in config.pools.values():
            if pool.local_launch:
                for ep in pool.endpoints:
                    _wait_for_health(ep, timeout_s=ready_timeout_s)

        _run_serve(config)
    finally:
        _shutdown()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="xllm-omni",
        description="xLLM multi-stage disaggregated diffusion orchestrator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run orchestrator against existing stage pools.")
    p_serve.add_argument("--config", type=Path, required=True, help="Path to YAML config.")

    p_launch = sub.add_parser(
        "launch",
        help="Launch local xllm stage processes defined in YAML and start orchestrator.",
    )
    p_launch.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    p_launch.add_argument(
        "--ready-timeout-s",
        type=float,
        default=180.0,
        help="Seconds to wait for each locally launched stage endpoint to pass /health.",
    )

    args = parser.parse_args(argv)
    config = load_omni_config(args.config)
    if args.command == "serve":
        _run_serve(config)
    elif args.command == "launch":
        _run_launch(config, ready_timeout_s=args.ready_timeout_s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
