# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarize same-input scaling and independent open-loop request streams."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def fixed_results(paths):
    data = {}
    for path in paths:
        raw = json.loads(path.read_text())
        world = raw["world"]
        for name, case in raw["cases"].items():
            row = data.setdefault(
                name,
                dict(
                    hw=case["hw"],
                    request_images=case["request_images"],
                    pixels_sha256=case["pixels_sha256"],
                    by_world={},
                ),
            )
            if row["pixels_sha256"] != case["pixels_sha256"] or row["request_images"] != case["request_images"]:
                raise ValueError(f"unmatched inputs in {path}: {name}")
            modes = row["by_world"].setdefault(world, {})
            expected = set(raw["mode_order"][0])
            if set(case["modes"]) != expected:
                raise ValueError(f"incomplete modes in {path}: {name}")
            for mode, blocks in case["modes"].items():
                if mode in modes:
                    raise ValueError(f"duplicate {world}-rank {mode} measurement: {name}")
                if any(len(b["ranks"]) != world for b in blocks):
                    raise ValueError(f"missing ranks in {path}: {name} {mode}")
                if len(blocks) != raw["blocks"]:
                    raise ValueError(f"incomplete blocks in {path}: {name} {mode}")
                slow = [max(t) for b in blocks for t in zip(*(r["ms"] for r in b["ranks"]))]
                if len(slow) != raw["blocks"] * raw["samples_per_block"]:
                    raise ValueError(f"incomplete samples in {path}")
                modes[mode] = dict(
                    p50=float(np.median(slow)),
                    p95=float(np.percentile(slow, 95)),
                    images_s=1000 * len(row["hw"]) / float(np.mean(slow)),
                    peak_mib=[max(b["ranks"][i]["peak_allocated_bytes"] for b in blocks) / 2**20 for i in range(world)],
                    reserved_mib=[
                        max(b["ranks"][i]["peak_reserved_bytes"] for b in blocks) / 2**20 for i in range(world)
                    ],
                )
    for row in data.values():
        ref = row["by_world"][1]["replicated"]["p50"]
        for w, modes in row["by_world"].items():
            for v in modes.values():
                v["speedup"] = ref / v["p50"]
                v["efficiency"] = v["speedup"] / w
    return data


def replay_results(paths, *, candidate="adaptive", reference=None):
    bins = defaultdict(lambda: defaultdict(list))
    for path in paths:
        trace = json.loads(path.read_text())
        for rate, phase in trace["rates"].items():
            arrivals = np.array(phase["arrival_ms"])
            for mode, batches in phase["modes"].items():
                if not batches or batches[-1]["end"] != len(arrivals):
                    raise ValueError(f"incomplete trace {path} {mode} {rate}")
                sample = dict(
                    latency=[],
                    queue=[],
                    encoder=[],
                    batch_service=[],
                    duration=batches[-1]["finish_ms"],
                    seed=trace["seed"],
                )
                for b in batches:
                    first, end = b["first"], b["end"]
                    n = end - first
                    sample["latency"].extend(b["finish_ms"] - arrivals[first:end])
                    sample["queue"].extend(b["start_ms"] - arrivals[first:end])
                    sample["encoder"].extend([max(b["encoder_rank_ms"])] * n)
                    sample["batch_service"].extend([b["finish_ms"] - b["start_ms"]] * n)
                bins[rate][mode].append(sample)
    summary = {}
    for rate, modes in bins.items():
        result = summary[rate] = {}
        for mode, runs in modes.items():
            by_seed = {}
            for r in runs:
                by_seed[r["seed"]] = dict(
                    req_s=1000 * len(r["latency"]) / r["duration"], p95=float(np.percentile(r["latency"], 95))
                )
            result[mode] = dict(
                req_s=1000 * sum(len(r["latency"]) for r in runs) / sum(r["duration"] for r in runs), by_seed=by_seed
            )
            for key in ("queue", "encoder", "batch_service", "latency"):
                values = np.concatenate([r[key] for r in runs])
                result[mode][key] = dict(p50=float(np.median(values)), p95=float(np.percentile(values, 95)))
        base = reference or max((m for m in modes if m != candidate), key=lambda m: result[m]["req_s"])
        a, b = result[candidate]["by_seed"], result[base]["by_seed"]
        seeds = sorted(a)
        gains = np.array([100 * (a[s]["req_s"] / b[s]["req_s"] - 1) for s in seeds])
        tails = np.array([a[s]["p95"] - b[s]["p95"] for s in seeds])
        idx = np.random.default_rng(3411).integers(len(seeds), size=(20000, len(seeds)))
        result["paired"] = dict(
            baseline=base,
            seeds=seeds,
            throughput_difference_pct=gains.tolist(),
            p95_difference_ms=tails.tolist(),
            mean_gain_ci95=np.percentile(gains[idx].mean(axis=1), [2.5, 97.5]).tolist(),
            mean_p95_delta_ci95=np.percentile(tails[idx].mean(axis=1), [2.5, 97.5]).tolist(),
        )
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixed", nargs="+", type=Path, required=True)
    ap.add_argument("--fifo", nargs="+", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = dict(fixed=fixed_results(args.fixed), fifo=replay_results(args.fifo))
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
