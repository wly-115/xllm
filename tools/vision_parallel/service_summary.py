# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate xLLM HTTP samples and emit one row per mode, degree and input."""

import argparse
import csv
import json
import math
import re
import statistics
from collections import Counter
from collections.abc import Iterator
from pathlib import Path


def percentile(values: list[float], probability: float) -> float:
    values = sorted(values)
    position = (len(values) - 1) * probability
    lo = math.floor(position)
    hi = math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def _verify_shm(directory: Path, degree: int) -> None:
    records = [json.loads(line) for line in (directory / "shm-counters.jsonl").read_text().splitlines()]
    assert len(records) >= 2, f"insufficient SHM samples in {directory}"
    first = records[0]["segments"]
    assert len(first) == degree + 1
    for name in first:
        versions = [r["segments"][name]["version"] for r in records]
        assert versions == sorted(versions) and versions[0] < versions[-1]
        assert all(r["segments"][name]["cancelled"] == 0 for r in records)
    for rank in range(degree):
        log = (directory / f"server-{rank}.log").read_text()
        assert "Create input shared memory manager with name:" in log
        assert f"_rank_{rank}_output" in log
    master = (directory / "server-0.log").read_text()
    assert master.count("and size: 1073741824") >= degree


def rows(directory: Path, require_shm: bool = False) -> Iterator[dict]:
    reference = None
    cpu_reference = None
    usage_by_case = {}
    outputs = {}
    for path in sorted(directory.glob("serve[248]-*/requests.json")):
        if not re.fullmatch(r"serve[248]-(dp|sp|sp_kv|tp)", path.parent.name):
            continue
        data = json.loads(path.read_text())
        degree, mode = data["degree"], data["mode"]
        samples, warmup = data["samples"], data["warmup"]
        assert path.parent.name == f"serve{degree}-{mode}"
        assert samples > 0 and warmup >= 0
        if require_shm:
            _verify_shm(path.parent, degree)
        rounds = data["rounds"]
        seq = [(r["iteration"], r["case"]) for r in rounds]
        expected = [(i, k) for i in range(-warmup, samples) for k in data["cases"]]
        suite = data.get("suite", "area")
        assert Counter(seq) == Counter(expected)
        if suite == "sizes":
            for side in (512, 1024, 2048):
                same_size = sorted(
                    (len(v["hw"]), k, v) for k, v in data["cases"].items()
                    if v["hw"][0] == [side, side]
                )
                for n, k, info in same_size:
                    assert k == f"s{side}_n{n}"
                    assert n in (1, 2, 4, 8, 16) and info["hw"] == [[side, side]] * n
                    assert info["jpeg_sha256"] == same_size[-1][2]["jpeg_sha256"][:n]
        elif suite == "imbalance":
            for name, info in data["cases"].items():
                family, size = name.split("_")
                count = int(size)
                assert len(info["hw"]) == len(info["jpeg_sha256"]) == count
                assert sum(h * w for h, w in info["hw"]) == count * 1024**2
                if family == "uniform":
                    assert info["hw"] == [[1024, 1024]] * count
                elif family == "mixed2":
                    assert info["hw"] == [[512, 1024], [1024, 2048], [512, 1024]] + [[1024, 1024]] * (count - 3)
                else:
                    assert family == "mixed4"
                    assert info["hw"] == [[512, 512], [2048, 2048]] + [[512, 512]] * 3 + [[1024, 1024]] * (count - 5)
        elif suite in ("sp", "sp_transfer"):
            from tools.vision_parallel.serving_benchmark import SP_CASES, SP_TRANSFER_CASES

            expected_shapes = SP_CASES if suite == "sp" else SP_TRANSFER_CASES

            for name, info in data["cases"].items():
                assert info["hw"] == [list(hw) for hw in expected_shapes[name]]
                assert len(info["jpeg_sha256"]) == len(info["hw"])
        else:
            assert suite == "area" and len(data["cases"]) == 4
        inputs = data["cases"], seq
        if reference is None:
            reference = inputs
        assert reference == inputs, f"input, JPEG bytes or request order changed in {path}"
        ids = list(map(int, data["physical_ids"].split(",")))
        assert ids == sorted(set(ids)) and len(ids) == degree
        for rank in range(degree):
            lines = (path.parent / f"encoder-rank{rank}.jsonl").read_text().splitlines()
            init, *trace = map(json.loads, lines)
            assert (init["mode"], init["degree"], init["rank"]) == (mode, degree, rank)
            cpu_settings = (init["cpus"], init["omp"])
            if cpu_reference is None:
                cpu_reference = cpu_settings
            assert cpu_settings == cpu_reference
            assert trace == [r["ranks"][rank] for r in rounds]
        for r in rounds:
            case = r["case"]
            assert r["request_id"] and len(r["ranks"]) == degree
            assert r["usage"]["completion_tokens"] == 1
            assert r["usage"]["prompt_tokens_details"]["cached_tokens"] == 0
            assert usage_by_case.setdefault(case, r["usage"]) == r["usage"]
            assert r["encoder_ms"] == max(z["ms"] for z in r["ranks"])
            for z in r["ranks"]:
                assert z["hw"] == data["cases"][case]["hw"] and z["event"] == "forward"
                assert z["output"] == outputs.setdefault(case, z["output"])
                assert z["ms"] > 0 and math.isclose(z["ms"], (z["end_ns"] - z["start_ns"]) * 1e-6)
        for case, info in data["cases"].items():
            valid = [r for r in rounds if r["iteration"] >= 0 and r["case"] == case]
            enc = [r["encoder_ms"] for r in valid]
            result = dict(
                degree=degree, mode=mode, case=case, suite=suite,
                images=len(info["hw"]), height=info["hw"][0][0], width=info["hw"][0][1],
                physical_ids=data["physical_ids"], samples=samples, encoder_p50_ms=percentile(enc, .5),
                encoder_min_ms=min(enc), encoder_max_ms=max(enc),
            )
            if suite in ("imbalance", "sp", "sp_transfer"):
                # The first image alone does not describe a heterogeneous request.
                del result["height"], result["width"]
                counts = Counter(tuple(hw) for hw in info["hw"])
                result["input_shapes"] = " + ".join(
                    f"{count} x ({h}, {w})" for (h, w), count in sorted(counts.items(), reverse=True)
                )
                result["image_pixels"] = sum(h * w for h, w in info["hw"])
            if suite == "area":
                http = [r["http_ms"] for r in valid]
                result.update(
                    encoder_p95_ms=percentile(enc, .95), http_p50_ms=percentile(http, .5),
                    http_p95_ms=percentile(http, .95), http_min_ms=min(http), http_max_ms=max(http),
                    encoder_images_per_s=1000 * len(info["hw"]) / statistics.mean(enc),
                    http_images_per_s=1000 * len(info["hw"]) / statistics.mean(http),
                )
            yield result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--require-shm", action="store_true")
    args = parser.parse_args()
    results = list(rows(args.directory, args.require_shm))
    if not results:
        parser.error("no completed service measurements")
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
