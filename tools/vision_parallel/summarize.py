# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize rank-synchronized encoder durations and request completion records."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def _distribution(values: list[float]) -> dict:
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        **{f"p{k}": float(np.percentile(values, k)) for k in (50, 95, 99)},
    }


def _fixed(raw: dict) -> dict:
    result = {"cases": {}, "bursts": {}}
    for name, case in raw["cases"].items():
        patches = sum(t * h * w for t, h, w in case["grid"])
        stats = {}
        result["cases"][name] = stats
        for mode, row in case["modes"].items():
            duration = _distribution(row["ms"])
            numbers = [s for item in row["vs_packed"] for s in item]
            stats[mode] = dict(
                ms=duration,
                patches_s=1000 * patches / duration["mean"],
                max_rel_l2=max(s["relative_l2"] for s in numbers),
                min_row_cos=min(s["min_row_cos"] for s in numbers),
            )
    rounds = {}
    for mode, rows in raw["bursts"].items():
        durations = {}
        total_requests = 0
        buckets = defaultdict(lambda: defaultdict(list))
        for row in rows:
            durations[row["round"]] = row["completion_ms"]
            case = raw["cases"].get(row["case"])
            if case is None:
                raise ValueError("include all three hold_* cases to summarize burst size bins")
            for t, h, w in case["grid"]:
                total_requests += 1
                bucket = "small" if t * h * w <= 576 else "medium" if t * h * w <= 2048 else "large"
                for k in ("queue_ms", "service_ms", "completion_ms"):
                    buckets[bucket][k].append(row[k])
        times = list(durations.values())
        rounds[mode] = np.array(times)
        result["bursts"][mode] = dict(
            req_s=1000 * total_requests / sum(times),
            makespan_ms=_distribution(times),
            buckets={b: {k: _distribution(v) for k, v in m.items()} for b, m in buckets.items()},
        )
    if rounds:
        fixed = min(("sp", "tp", "image_dp", "request_dp"), key=lambda m: rounds[m].mean())
        rng = np.random.default_rng(773)
        n = len(rounds["adaptive"])
        indices = rng.integers(n, size=(10000, n))
        gain = rounds[fixed][indices].sum(axis=1) / rounds["adaptive"][indices].sum(axis=1) - 1
        result["paired_throughput_gain"] = dict(
            baseline=fixed,
            estimate=rounds[fixed].sum() / rounds["adaptive"].sum() - 1,
            ci95=np.percentile(gain, [2.5, 97.5]).tolist(),
        )
    return result


def _replay(traces: list[dict]) -> dict:
    """Pool request percentiles and divide completed requests by total elapsed time."""
    result = {}
    rates = traces[0]["rates"]
    for rate, first_phase in rates.items():
        modes = {}
        result[rate] = modes
        for mode in first_phase["modes"]:
            latencies, waits, service = [], [], []
            by_size = defaultdict(list)
            elapsed_ms = 0.0
            n_batches = 0
            for trace in traces:
                phase = trace["rates"][rate]
                arrivals = phase["arrival_ms"]
                batches = phase["modes"][mode]
                if batches[-1]["end"] != len(arrivals):
                    raise ValueError(f"incomplete replay for {mode} at {rate}")
                elapsed_ms += batches[-1]["finish_ms"]
                n_batches += len(batches)
                for batch in batches:
                    for i in range(batch["first"], batch["end"]):
                        end = batch["finish_ms"] - arrivals[i]
                        latencies.append(end)
                        by_size[trace["request_cases"][i]].append(end)
                        waits.append(batch["start_ms"] - arrivals[i])
                        service.append(batch["finish_ms"] - batch["start_ms"])
            modes[mode] = dict(
                n_batches=n_batches,
                req_s=1000 * len(latencies) / elapsed_ms,
                latency_ms=_distribution(latencies),
                queue_ms=_distribution(waits),
                service_ms=_distribution(service),
                buckets={k: _distribution(v) for k, v in by_size.items()},
            )
    return result


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--pool-replays", nargs="+", type=Path, default=[], help="Identically configured held-out traces"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = {}
    pool = []
    for path in [*args.files, *args.pool_replays]:
        raw = json.loads(path.read_text())
        result[path.stem] = _fixed(raw) if "cases" in raw else _replay([raw])
        if path in args.pool_replays:
            pool.append(raw)
    if pool:
        result["pooled_replays"] = _replay(pool)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    _main()
