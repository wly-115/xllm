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
"""YAML configuration schema and startup validation for xLLM Omni."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_TRANSPORT_MODES = frozenset({"binary_http", "mooncake_rdma"})


@dataclass(frozen=True)
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    default_timeout_ms: int = 300_000
    expose_openai_plural_aliases: bool = True
    max_inflight_tensor_mib: int = 2048
    max_request_body_mib: int = 128


@dataclass(frozen=True)
class TransportConfig:
    mode: str = "binary_http"
    connect_timeout_ms: int = 5_000
    max_connections_per_host: int = 64


@dataclass(frozen=True)
class LocalLaunchSpec:
    binary: str = "xllm"
    model: str = ""
    devices: str = ""
    port: int = 0
    master_node_addr: str = ""
    extra_args: tuple[str, ...] = ()


@dataclass(frozen=True)
class PoolConfig:
    name: str
    protocol: str
    endpoints: tuple[str, ...]
    max_inflight_per_endpoint: int = 4
    slo_max_eta_ms: int = 300_000
    estimated_base_ms: float = 1_000.0
    model_name: str = ""
    options: dict[str, Any] = field(default_factory=dict)
    local_launch: tuple[LocalLaunchSpec, ...] = ()


@dataclass(frozen=True)
class RouteConfig:
    model_id: str
    walk: str
    stages: dict[str, str]
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class OmniConfig:
    server: ServerConfig
    transport: TransportConfig
    pools: dict[str, PoolConfig]
    routes: dict[str, RouteConfig]


def _validate_config(config: OmniConfig) -> None:
    if config.transport.mode not in VALID_TRANSPORT_MODES:
        raise ValueError(f"Unsupported transport.mode={config.transport.mode!r}")
    if not config.pools or not config.routes:
        raise ValueError("Config must define at least one pool and one route")
    for name, pool in config.pools.items():
        if not pool.protocol or not pool.endpoints:
            raise ValueError(f"Pool {name!r} requires protocol and endpoints")
    for model_id, route in config.routes.items():
        if not route.walk or not route.stages:
            raise ValueError(f"Route {model_id!r} requires walk and stages")
        for role, pool_name in route.stages.items():
            if pool_name not in config.pools:
                raise ValueError(f"Route {model_id!r} stage {role!r} references unknown pool {pool_name!r}")


def load_omni_config_from_dict(raw: dict[str, Any]) -> OmniConfig:
    srv_raw = raw.get("server") or {}
    server = ServerConfig(
        host=str(srv_raw.get("host", "0.0.0.0")),
        port=int(srv_raw.get("port", 8000)),
        default_timeout_ms=int(srv_raw.get("default_timeout_ms", 300_000)),
        expose_openai_plural_aliases=bool(srv_raw.get("expose_openai_plural_aliases", True)),
        max_inflight_tensor_mib=int(srv_raw.get("max_inflight_tensor_mib", 2048)),
        max_request_body_mib=int(srv_raw.get("max_request_body_mib", 128)),
    )
    trn_raw = raw.get("transport") or {}
    transport = TransportConfig(
        mode=str(trn_raw.get("mode", "binary_http")),
        connect_timeout_ms=int(trn_raw.get("connect_timeout_ms", 5_000)),
        max_connections_per_host=int(trn_raw.get("max_connections_per_host", 64)),
    )
    pools: dict[str, PoolConfig] = {}
    for name, cfg in (raw.get("pools") or {}).items():
        launch_specs = tuple(
            LocalLaunchSpec(
                binary=str(item.get("binary", "xllm")),
                model=str(item.get("model", "")),
                devices=str(item.get("devices", "")),
                port=int(item.get("port", 0)),
                master_node_addr=str(item.get("master_node_addr", "")),
                extra_args=tuple(str(a) for a in item.get("extra_args", [])),
            )
            for item in (cfg.get("local_launch") or [])
        )
        pools[str(name)] = PoolConfig(
            name=str(name),
            protocol=str(cfg.get("protocol", "")).strip(),
            endpoints=tuple(str(ep).rstrip("/") for ep in cfg.get("endpoints", [])),
            max_inflight_per_endpoint=int(cfg.get("max_inflight_per_endpoint", 4)),
            slo_max_eta_ms=int(cfg.get("slo_max_eta_ms", 300_000)),
            estimated_base_ms=float(cfg.get("estimated_base_ms", 1_000.0)),
            model_name=str(cfg.get("model_name", "")),
            options=dict(cfg.get("options") or {}),
            local_launch=launch_specs,
        )
    routes = {
        str(model_id): RouteConfig(
            model_id=str(model_id),
            walk=str(cfg.get("walk", "")),
            stages={str(k): str(v) for k, v in (cfg.get("stages") or {}).items()},
            options=dict(cfg.get("options") or {}),
        )
        for model_id, cfg in (raw.get("routes") or {}).items()
    }
    config = OmniConfig(server=server, transport=transport, pools=pools, routes=routes)
    _validate_config(config)
    return config


def load_omni_config(path: str | Path) -> OmniConfig:
    file_path = Path(path)
    return load_omni_config_from_dict(yaml.safe_load(file_path.read_text(encoding="utf-8")))
