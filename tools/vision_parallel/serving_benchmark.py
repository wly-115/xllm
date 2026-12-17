# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure serialized, image-bearing chat requests to a running instrumented xLLM server."""

import argparse
import base64
import hashlib
import io
import json
import random
import time
from pathlib import Path

import requests
from PIL import Image

# Deterministic local source pictures, encoded once and reused across configurations.
_IMAGES = (
    "assets/xllm_arch.png",
    "docs/src/content/docs/assets/async_schedule_architecture.jpg",
    "assets/logo_with_llm.png",
    "docs/src/content/docs/assets/pd_architecture.jpg",
)

CASES = {
    "one_large": [(1024, 1024)],
    "four_uniform": [(512, 512)] * 4,
    "four_mixed": [(256, 320), (896, 896), (256, 320), (256, 320)],
    "sixteen_small": [(256, 256)] * 16,
}


SIZE_CASES = {
    f"s{side}_n{n}": [(side, side)] * n
    for side in (512, 1024, 2048)
    for n in (1, 2, 4, 8, 16)
}


# All three layouts have the same image count and total input area at each n.
_IMBALANCE_COUNTS = (3, 4, 5, 7, 8, 9, 15, 16)
IMBALANCE_CASES = {f"uniform_{n}": [(1024, 1024)] * n for n in _IMBALANCE_COUNTS}
for _n in (3, 5, 8, 9, 15):
    IMBALANCE_CASES[f"mixed2_{_n}"] = [
        (512, 1024), (1024, 2048), (512, 1024), *([(1024, 1024)] * (_n - 3))
    ]
for _n in (5, 7, 8, 9, 15, 16):
    IMBALANCE_CASES[f"mixed4_{_n}"] = [
        (512, 512), (2048, 2048), *([(512, 512)] * 3), *([(1024, 1024)] * (_n - 5))
    ]


SP_CASES = {
    "s512_n1": SIZE_CASES["s512_n1"],
    "s1024_n1": SIZE_CASES["s1024_n1"],
    "s2048_n1": SIZE_CASES["s2048_n1"],
    "uniform_3": IMBALANCE_CASES["uniform_3"],
    "mixed4_5": IMBALANCE_CASES["mixed4_5"],
}


SP_TRANSFER_CASES = {
    "three_small": [(512, 512)] * 3,
    "two_mixed": [(512, 1024), (512, 512)],
    "five_small": [(512, 512)] * 5,
}


def prepare(shapes: list[tuple[int, int]]) -> tuple[dict, list[str]]:
    images = []
    hashes = []
    for index, (height, width) in enumerate(shapes):
        with Image.open(_IMAGES[index % len(_IMAGES)]) as source:
            img = source.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
        if index // len(_IMAGES) % 2:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if index // len(_IMAGES) >= 2:
            img = img.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=88)
        body = out.getvalue()
        hashes.append(hashlib.sha256(body).hexdigest())
        images.append(
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(body).decode()}}
        )
    content = [*images, {"type": "text", "text": "Describe these images briefly."}]
    return {
        "model": "vision-study",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 1,
        "temperature": 0,
        "stream": False,
    }, hashes


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--port", type=int, default=48520)
    p.add_argument("--degree", type=int, required=True)
    p.add_argument("--mode", choices=["dp", "sp", "sp_kv", "tp"], required=True)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--suite", choices=("area", "sizes", "imbalance", "sp", "sp_transfer"), default="area")
    p.add_argument("--cases", nargs="+", help="named inputs in this suite")
    p.add_argument("--pilot", action="store_true", help="send one request per input in size order")
    args = p.parse_args()
    suites = {
        "area": CASES,
        "sizes": SIZE_CASES,
        "imbalance": IMBALANCE_CASES,
        "sp": SP_CASES,
        "sp_transfer": SP_TRANSFER_CASES,
    }
    cases = suites[args.suite]
    if args.cases:
        cases = {k: cases[k] for k in args.cases}
    if args.pilot:
        args.warmup, args.samples = 0, 1
    base = f"http://127.0.0.1:{args.port}/v1"
    traces = [args.directory / f"encoder-rank{r}.jsonl" for r in range(args.degree)]
    for r, path in enumerate(traces):
        init = json.loads(path.read_text().splitlines()[0])
        if (init["mode"], init["degree"], init["rank"]) != (args.mode, args.degree, r):
            raise RuntimeError(f"wrong server topology at rank {r}")
    payloads = {name: prepare(shapes) for name, shapes in cases.items()}
    data = {
        "physical_ids": (args.directory / "physical-ids.txt").read_text().strip(),
        "suite": args.suite,
        "degree": args.degree,
        "mode": args.mode,
        "warmup": args.warmup,
        "samples": args.samples,
        "cases": {k: {"hw": v, "jpeg_sha256": payloads[k][1]} for k, v in cases.items()},
        "rounds": [],
    }
    output = args.directory / "requests.json"
    rng = random.Random(67129)
    with requests.Session() as client:
        positions = [f.stat().st_size for f in traces]
        for iteration in range(-args.warmup, args.samples):
            order = list(cases)
            if not args.pilot:
                rng.shuffle(order)
            for name in order:
                start = time.perf_counter_ns() if args.suite == "area" else None
                response = client.post(base + "/chat/completions", json=payloads[name][0], timeout=300)
                elapsed = (time.perf_counter_ns() - start) * 1e-6 if start is not None else None
                if response.status_code != 200:
                    raise RuntimeError(f"{response.status_code}: {response.text[:800]}")
                result = response.json()
                if not result.get("choices") or "error" in result:
                    raise RuntimeError(str(result)[:800])
                ranks = []
                for i, path in enumerate(traces):
                    with path.open("rb") as f:
                        f.seek(positions[i])
                        records = [json.loads(line) for line in f]
                        positions[i] = f.tell()
                    if (
                        len(records) != 1
                        or records[0]["event"] != "forward"
                        or records[0]["hw"] != [list(s) for s in cases[name]]
                    ):
                        raise RuntimeError(f"{name}: unexpected encoder call(s) on rank {i}: {records}")
                    ranks.append(records[0])
                data["rounds"].append(
                    dict(
                        iteration=iteration,
                        case=name,
                        **({"http_ms": elapsed} if elapsed is not None else {}),
                        encoder_ms=max(z["ms"] for z in ranks),
                        ranks=ranks,
                        usage=result.get("usage"),
                        request_id=result.get("id"),
                    )
                )
                if args.pilot:
                    print(f"{name} encoder {max(z['ms'] for z in ranks):.2f} ms", flush=True)
                    output.write_text(json.dumps(data))
            output.write_text(json.dumps(data))
            print(f"{args.mode}{args.degree} iteration {iteration} complete", flush=True)


if __name__ == "__main__":
    main()
