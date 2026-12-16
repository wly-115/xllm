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
"""Stage pool management with ETA routing, reservations, and byte backpressure."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from xllm.python.omni.config import PoolConfig


class CapacityRejectedError(RuntimeError):
    """Raised when a stage pool rejects a request under SLO or byte limits."""


@dataclass
class EndpointState:
    url: str
    inflight: int = 0
    queued_estimated_ms: float = 0.0
    healthy: bool = True
    ema_exec_ms: float = 1_000.0


@dataclass
class StageReservation:
    """Capacity reservation released only on terminal stage completion."""

    pool_name: str
    endpoint: str
    attempt_id: str
    estimated_ms: float
    released: bool = False


class ByteBudget:
    """Global in-flight tensor byte budget preventing Python RSS blowup."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._used_bytes = 0

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    def acquire(self, num_bytes: int) -> None:
        if self._used_bytes + num_bytes > self._max_bytes:
            raise CapacityRejectedError(
                f"In-flight tensor byte budget exhausted: used={self._used_bytes}, "
                f"requested={num_bytes}, max={self._max_bytes}"
            )
        self._used_bytes += num_bytes

    def release(self, num_bytes: int) -> None:
        self._used_bytes = max(0, self._used_bytes - num_bytes)


class StagePool:
    """Stage-agnostic shared microservice pool for any registered backend."""

    def __init__(self, config: PoolConfig) -> None:
        self._config = config
        self._endpoints: list[EndpointState] = [
            EndpointState(url=ep, ema_exec_ms=config.estimated_base_ms)
            for ep in config.endpoints
        ]
        self._rr_cursor = 0

    @property
    def config(self) -> PoolConfig:
        return self._config

    @property
    def name(self) -> str:
        return self._config.name

    def reserve(
        self,
        *,
        estimated_exec_ms: float | None = None,
        remaining_budget_ms: float | None = None,
    ) -> StageReservation:
        """Select lowest-ETA healthy endpoint and reserve one execution slot."""
        best: EndpointState | None = None
        best_eta = float("inf")
        n = len(self._endpoints)
        for offset in range(n):
            idx = (self._rr_cursor + offset) % n
            ep = self._endpoints[idx]
            if not ep.healthy or ep.inflight >= self._config.max_inflight_per_endpoint:
                continue
            exec_est = (
                estimated_exec_ms if estimated_exec_ms is not None else ep.ema_exec_ms
            )
            eta = ep.queued_estimated_ms + exec_est
            if eta < best_eta:
                best = ep
                best_eta = eta

        if best is None:
            raise CapacityRejectedError(
                f"Pool {self._config.name!r} has no healthy endpoints with available "
                f"capacity (max_inflight_per_endpoint="
                f"{self._config.max_inflight_per_endpoint})."
            )

        slo_limit = float(self._config.slo_max_eta_ms)
        if remaining_budget_ms is not None:
            slo_limit = min(slo_limit, remaining_budget_ms)
        if best_eta > slo_limit:
            raise CapacityRejectedError(
                f"Pool {self._config.name!r} SLO admission rejected: "
                f"estimated_eta_ms={best_eta:.1f} > limit_ms={slo_limit:.1f}"
            )

        exec_est = (
            estimated_exec_ms if estimated_exec_ms is not None else best.ema_exec_ms
        )
        best.inflight += 1
        best.queued_estimated_ms += exec_est
        self._rr_cursor = (self._rr_cursor + 1) % n
        return StageReservation(
            pool_name=self._config.name,
            endpoint=best.url,
            attempt_id=uuid.uuid4().hex[:12],
            estimated_ms=exec_est,
        )

    def release(
        self,
        reservation: StageReservation,
        *,
        observed_exec_ms: float | None = None,
    ) -> None:
        """Release a reserved slot after terminal stage completion."""
        if reservation.released:
            return
        reservation.released = True
        for ep in self._endpoints:
            if ep.url == reservation.endpoint:
                ep.inflight = max(0, ep.inflight - 1)
                ep.queued_estimated_ms = max(
                    0.0, ep.queued_estimated_ms - reservation.estimated_ms
                )
                if observed_exec_ms is not None and observed_exec_ms > 0:
                    ep.ema_exec_ms = 0.7 * ep.ema_exec_ms + 0.3 * observed_exec_ms
                return

    def snapshot(self) -> dict[str, object]:
        """Return pool status metrics for /health and observability."""
        return {
            "name": self._config.name,
            "protocol": self._config.protocol,
            "endpoints": [
                {
                    "url": ep.url,
                    "healthy": ep.healthy,
                    "inflight": ep.inflight,
                    "queued_estimated_ms": round(ep.queued_estimated_ms, 1),
                    "ema_exec_ms": round(ep.ema_exec_ms, 1),
                }
                for ep in self._endpoints
            ],
        }
