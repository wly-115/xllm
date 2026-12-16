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
"""Stage-agnostic Conductor managing reservations, cancellation, and walks."""

from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass
from typing import Any

from scripts.logger import logger
from xllm.python.omni.backends.base import StageRequest, StageResponse, get_backend
from xllm.python.omni.config import OmniConfig, RouteConfig
from xllm.python.omni.transport.base import StageTransport

from .pool import ByteBudget, CapacityRejectedError, StagePool, StageReservation


class RequestValidationError(ValueError):
    """Raised when an incoming generation request fails walk validation."""


@dataclass(frozen=True)
class StageReservationPlan:
    """Walk-declared upfront capacity reservation for a bottleneck stage."""

    stage_role: str
    estimated_exec_ms: float | None = None
    hold_slot_on_cancel: bool = False


class WalkContext:
    """Stage-agnostic per-request execution context passed into StageWalk.run()."""

    def __init__(
        self,
        *,
        conductor: Conductor,
        route: RouteConfig,
        request_id: str,
        deadline_monotonic: float,
        pre_reservations: dict[str, tuple[StageReservation, bool]] | None = None,
    ) -> None:
        self._conductor = conductor
        self.route = route
        self.request_id = request_id
        self.deadline_monotonic = deadline_monotonic
        self._pre_reservations: dict[str, tuple[StageReservation, bool]] = dict(
            pre_reservations or {}
        )
        self._held_tensor_bytes = 0

    def remaining_timeout_s(self) -> float:
        remaining = self.deadline_monotonic - time.monotonic()
        if remaining <= 0.0:
            raise TimeoutError(f"Request {self.request_id} exceeded deadline")
        return remaining

    def resolve_pool(self, stage_role: str) -> StagePool:
        pool_name = self.route.stages.get(stage_role)
        if not pool_name:
            raise KeyError(
                f"Route {self.route.model_id!r} has no stage bound for role {stage_role!r}"
            )
        return self._conductor.get_pool(pool_name)

    def _track_tensor_bytes(self, num_bytes: int) -> None:
        self._conductor.byte_budget.acquire(num_bytes)
        self._held_tensor_bytes += num_bytes

    def release_held_bytes(self) -> None:
        if self._held_tensor_bytes > 0:
            self._conductor.byte_budget.release(self._held_tensor_bytes)
            self._held_tensor_bytes = 0

    async def call_stage(
        self,
        stage_role: str,
        request: StageRequest,
        *,
        hold_slot_on_cancel: bool | None = None,
        keep_reservation: bool = False,
        metric_stage: str | None = None,
    ) -> StageResponse:
        """Invoke any bound stage pool through its registered StageBackend plugin."""
        pool = self.resolve_pool(stage_role)
        backend = get_backend(pool.config.protocol)

        pre = self._pre_reservations.pop(stage_role, None)
        if pre is not None:
            reservation, planned_hold = pre
        else:
            reservation = pool.reserve(
                remaining_budget_ms=self.remaining_timeout_s() * 1000.0
            )
            planned_hold = False

        hold_on_cancel = (
            hold_slot_on_cancel if hold_slot_on_cancel is not None else planned_hold
        )
        start = time.monotonic()
        stage_label = metric_stage or stage_role
        attempt_req_id = f"{self.request_id}:{stage_label}:{reservation.attempt_id}"

        invoke_coro = backend.invoke(
            endpoint=reservation.endpoint,
            pool_config=pool.config,
            request=request,
            transport=self._conductor.transport,
            timeout_s=self.remaining_timeout_s(),
            request_id=attempt_req_id,
        )

        if hold_on_cancel:
            stage_task = asyncio.create_task(invoke_coro)
            try:
                response = await asyncio.shield(stage_task)
            except asyncio.CancelledError:
                logger.warning(
                    f"Client cancelled while stage={stage_label!r} executing; deferring "
                    f"slot release until terminal state: req={self.request_id} "
                    f"pool={pool.name} endpoint={reservation.endpoint}"
                )

                def _release_on_terminal(done_task: asyncio.Task[StageResponse]) -> None:
                    _ = done_task.exception() if not done_task.cancelled() else None
                    elapsed = (time.monotonic() - start) * 1000.0
                    pool.release(reservation, observed_exec_ms=elapsed)

                stage_task.add_done_callback(_release_on_terminal)
                raise
            except Exception as exc:
                elapsed_ms = (time.monotonic() - start) * 1000.0
                pool.release(reservation, observed_exec_ms=elapsed_ms)
                logger.error(
                    f"Stage call failed: req={self.request_id} stage={stage_label} "
                    f"pool={pool.name} endpoint={reservation.endpoint} err={exc}"
                )
                raise
        else:
            try:
                response = await invoke_coro
            except asyncio.CancelledError:
                pool.release(reservation)
                raise
            except Exception as exc:
                pool.release(reservation)
                logger.error(
                    f"Stage call failed: req={self.request_id} stage={stage_label} "
                    f"pool={pool.name} endpoint={reservation.endpoint} err={exc}"
                )
                raise

        for handle in response.tensors.values():
            if handle.is_inline:
                self._track_tensor_bytes(handle.byte_length)
            elif handle.is_remote:
                self._conductor.record_remote_ref_produced()

        elapsed_ms = (time.monotonic() - start) * 1000.0
        self._conductor.record_stage_call(stage_label, elapsed_ms)
        if keep_reservation:
            self._pre_reservations[stage_role] = (reservation, hold_on_cancel)
        else:
            pool.release(reservation, observed_exec_ms=elapsed_ms)
        return response

    def cleanup_unconsumed_reservations(self) -> None:
        for reservation, _ in self._pre_reservations.values():
            if not reservation.released:
                self._conductor.get_pool(reservation.pool_name).release(reservation)
        self._pre_reservations.clear()


class Conductor:
    """Central stage-agnostic control plane orchestrating walks across pools."""

    def __init__(self, config: OmniConfig, transport: StageTransport) -> None:
        self._config = config
        self._transport = transport
        self._pools: dict[str, StagePool] = {
            name: StagePool(pool_cfg) for name, pool_cfg in config.pools.items()
        }
        self._byte_budget = ByteBudget(
            config.server.max_inflight_tensor_mib * 1024 * 1024
        )
        self._metrics: dict[str, float] = {
            "requests_total": 0.0,
            "requests_succeeded": 0.0,
            "requests_rejected_slo": 0.0,
            "requests_failed": 0.0,
            "remote_refs_produced": 0.0,
        }
        self._stage_calls: dict[str, int] = {}
        self._stage_latency_ms_sum: dict[str, float] = {}

    @property
    def config(self) -> OmniConfig:
        return self._config

    @property
    def transport(self) -> StageTransport:
        return self._transport

    @property
    def byte_budget(self) -> ByteBudget:
        return self._byte_budget

    def get_pool(self, pool_name: str) -> StagePool:
        if pool_name not in self._pools:
            raise KeyError(f"Unknown stage pool: {pool_name!r}")
        return self._pools[pool_name]

    def resolve_route(self, model_id: str) -> RouteConfig:
        if model_id not in self._config.routes:
            raise RequestValidationError(
                f"Unknown model {model_id!r}; available models: "
                f"{sorted(self._config.routes.keys())}"
            )
        return self._config.routes[model_id]

    async def execute_walk(
        self,
        *,
        walk: Any,
        route: RouteConfig,
        request_json: dict[str, Any],
        request_binary: memoryview,
        request_id: str | None = None,
        timeout_ms: int | None = None,
    ) -> StageResponse:
        """Reserve walk-declared bottleneck stages upfront and execute the walk."""
        req_id = request_id or f"omni-{uuid.uuid4().hex[:12]}"
        budget_ms = (
            timeout_ms if timeout_ms is not None else self._config.server.default_timeout_ms
        )
        deadline = time.monotonic() + (budget_ms / 1000.0)

        self._metrics["requests_total"] += 1.0
        walk.validate_request(request_json, route)

        plans: list[StageReservationPlan] = walk.plan_reservations(
            request_json, route, self._config.pools
        )
        pre_reservations: dict[str, tuple[StageReservation, bool]] = {}
        try:
            for plan in plans:
                pool_name = route.stages.get(plan.stage_role)
                if not pool_name:
                    raise RequestValidationError(
                        f"Route {route.model_id!r} missing stage binding for "
                        f"planned reservation {plan.stage_role!r}"
                    )
                pool = self.get_pool(pool_name)
                reservation = pool.reserve(
                    estimated_exec_ms=plan.estimated_exec_ms,
                    remaining_budget_ms=float(budget_ms),
                )
                pre_reservations[plan.stage_role] = (
                    reservation,
                    plan.hold_slot_on_cancel,
                )
        except CapacityRejectedError:
            for reservation, _ in pre_reservations.values():
                self.get_pool(reservation.pool_name).release(reservation)
            self._metrics["requests_rejected_slo"] += 1.0
            raise
        except Exception:
            for reservation, _ in pre_reservations.values():
                self.get_pool(reservation.pool_name).release(reservation)
            raise

        ctx = WalkContext(
            conductor=self,
            route=route,
            request_id=req_id,
            deadline_monotonic=deadline,
            pre_reservations=pre_reservations,
        )
        try:
            resp = await walk.run(request_json, request_binary, ctx)
            self._metrics["requests_succeeded"] += 1.0
            return resp
        except Exception:
            self._metrics["requests_failed"] += 1.0
            raise
        finally:
            ctx.cleanup_unconsumed_reservations()
            ctx.release_held_bytes()

    def record_stage_call(self, stage_role: str, elapsed_ms: float) -> None:
        self._stage_calls[stage_role] = self._stage_calls.get(stage_role, 0) + 1
        self._stage_latency_ms_sum[stage_role] = (
            self._stage_latency_ms_sum.get(stage_role, 0.0) + elapsed_ms
        )

    def record_remote_ref_produced(self) -> None:
        self._metrics["remote_refs_produced"] += 1.0

    def metrics_snapshot(self) -> dict[str, object]:
        return {
            **{k: int(v) for k, v in self._metrics.items()},
            "stage_calls": dict(self._stage_calls),
            "stage_latency_ms_sum": {
                k: round(v, 2) for k, v in self._stage_latency_ms_sum.items()
            },
            "inflight_tensor_bytes": self._byte_budget.used_bytes,
            "max_inflight_tensor_bytes": self._byte_budget.max_bytes,
        }

    def prometheus_metrics(self) -> str:
        lines: list[str] = [f"xllm_omni_{k} {v:.2f}" for k, v in self._metrics.items()]
        for stage_role, count in sorted(self._stage_calls.items()):
            lines.append(
                f'xllm_omni_stage_calls_total{{stage="{stage_role}"}} {count}'
            )
            lat = self._stage_latency_ms_sum.get(stage_role, 0.0)
            lines.append(
                f'xllm_omni_stage_latency_ms_sum{{stage="{stage_role}"}} {lat:.2f}'
            )
        lines.append(f"xllm_omni_inflight_tensor_bytes {self._byte_budget.used_bytes}")
        lines.append(
            f"xllm_omni_max_inflight_tensor_bytes {self._byte_budget.max_bytes}"
        )
        for name, pool in self._pools.items():
            for ep in pool.snapshot()["endpoints"]:
                lines.append(
                    f'xllm_omni_pool_endpoint_healthy{{pool="{name}",endpoint="{ep["url"]}"}} '
                    f'{1 if ep["healthy"] else 0}'
                )
                lines.append(
                    f'xllm_omni_pool_endpoint_inflight{{pool="{name}",endpoint="{ep["url"]}"}} '
                    f'{ep["inflight"]}'
                )
        return "\n".join(lines) + "\n"

    def health_snapshot(self) -> dict[str, object]:
        return {
            "status": "ok",
            "transport_mode": self._config.transport.mode,
            "inflight_tensor_bytes": self._byte_budget.used_bytes,
            "max_inflight_tensor_bytes": self._byte_budget.max_bytes,
            "routes": sorted(self._config.routes.keys()),
            "pools": {name: pool.snapshot() for name, pool in self._pools.items()},
        }

    async def close(self) -> None:
        await self._transport.close()
