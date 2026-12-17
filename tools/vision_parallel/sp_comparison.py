# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare serial encoder timings across staged SP implementations on the same chips."""

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from tools.vision_parallel.service_summary import percentile, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", metavar="NAME=RUN_DIR", help="supply the baseline first")
    args = parser.parse_args()
    samples = defaultdict(list)
    launches = Counter()
    reference = None
    shapes = {}
    for spec in args.runs:
        variant, directory = spec.split("=", 1)
        root = Path(directory)
        request_file, = root.glob("serve[248]-sp*/requests.json")
        data = json.loads(request_file.read_text())
        validated = list(rows(root, require_shm=True))
        assert len(validated) == len(data["cases"]) and data["suite"] in ("sp", "sp_transfer")
        rounds = data["rounds"]
        signature = (data["physical_ids"], data["cases"], [
            (r["case"], r["iteration"], r["usage"], [rank["output"] for rank in r["ranks"]])
            for r in rounds
        ])
        if reference is None:
            reference = signature
            baseline = variant
        assert reference == signature, f"unmatched devices, inputs, order or output shapes in {root}"
        launches[variant] += 1
        for row in validated:
            shapes[row["case"]] = row["input_shapes"]
        for item in rounds:
            if item["iteration"] >= 0:
                samples[variant, item["case"]].append(item["encoder_ms"])
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "input_hw", "service_launches", "samples", "encoder_p50_ms",
                         "encoder_p95_ms", "p50_reduction_percent"])
        for variant in launches:
            for case, label in shapes.items():
                values = samples[variant, case]
                median = statistics.median(values)
                reduction = 100 * (1 - median / statistics.median(samples[baseline, case]))
                writer.writerow([variant, label, launches[variant], len(values), round(median, 3),
                                 round(percentile(values, .95), 3), round(reduction, 2)])


if __name__ == "__main__":
    main()
