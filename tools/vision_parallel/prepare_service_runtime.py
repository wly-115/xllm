# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stage the measured Python vision code alongside the Python decoder matching the ELF."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OVERLAY = (
    "models/qwen3_vl_vision.py",
    "models/qwen3_vl_vision_parallel.py",
    "models/vision_parallel.py",
    "kernels_npu/vision.py",
    "distributed/__init__.py",
    "distributed/collectives.py",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--companion", type=Path, default=ROOT.parent / "xllm-cp-review-build")
    parser.add_argument("--output", type=Path, default=ROOT / "build/vision-serving/runtime-reviewed")
    parser.add_argument("--patch", type=Path, help="use the model.patch supplied with the measurements")
    args = parser.parse_args()
    dst = args.output.resolve()
    if dst.exists():
        parser.error(f"destination already exists: {dst}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / "runtime"
        package = stage / "xllm"
        package.mkdir(parents=True)
        source = args.companion / "xllm"
        shutil.copy2(source / "__init__.py", package)
        shutil.copytree(source / "python", package / "python", ignore=shutil.ignore_patterns("__pycache__"))
        model_patch = args.patch.read_bytes() if args.patch else subprocess.check_output(
            ["git", "diff", "HEAD", "--", "xllm/python/models/qwen3_vl.py"], cwd=ROOT
        )
        if not model_patch:
            parser.error("missing Qwen3-VL integration patch; use --patch with the archived model.patch")
        subprocess.run(
            ["patch", "--batch", "--forward", "--fuzz=0", "-p1"],
            input=model_patch, cwd=stage, check=True,
        )
        for rel in OVERLAY:
            shutil.copy2(ROOT / "xllm/python" / rel, package / "python" / rel)
        model = package / "python/models/qwen3_vl.py"
        body = model.read_text()
        anchor = "        # LLM (self.model is required by PyModelBase / the executor runner)"
        if body.count(anchor) != 1:
            raise RuntimeError("could not locate benchmark hook after vision model construction")
        hook = (
            "        from tools.vision_parallel.service_timing import record_encoder_calls\n"
            '        record_encoder_calls(self.vision_model, os.environ["XLLM_VISION_TRACE_DIR"])\n\n'
        )
        model.write_text(body.replace(anchor, hook + anchor))
        stage.rename(dst)


if __name__ == "__main__":
    main()
