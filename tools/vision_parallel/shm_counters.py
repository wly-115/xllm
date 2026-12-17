# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the layout-v3 forward counters of this benchmark's master process."""

import json
import os
import struct
import sys
import time
from pathlib import Path


def capture(directory: Path) -> None:
    with (directory / "encoder-rank0.jsonl").open() as trace:
        init = json.loads(trace.readline())
    proc = Path("/proc") / str(init["pid"])
    args = (proc / "cmdline").read_bytes().split(b"\0")
    if b"--model_id=vision-study" not in args or b"--enable_shm=true" not in args:
        return
    master = next(a for a in args if a.startswith(b"--master_node_addr="))
    port = master.rsplit(b":", 1)[1].decode()
    sizes = {f"xllm_{port}_dpg_0_input": 1024**3}
    sizes.update({f"xllm_{port}_rank_{r}_output": 128*1024**2 for r in range(init["degree"])})
    counters = {}
    for fd in (proc / "fd").iterdir():
        try:
            name = Path(os.readlink(fd)).name.removesuffix(" (deleted)")
            if name not in sizes or name in counters:
                continue
            with fd.open("rb", buffering=0) as stream:
                buf = os.pread(stream.fileno(), 80, 0)
            layout, header, payload = struct.unpack_from("<IIQ", buf, 8)
            if (layout, header, payload) != (3, 64, sizes[name]):
                raise ValueError(f"unexpected shared memory layout for {name}")
            ver, cancelled = struct.unpack_from("<QQ", buf, header)
            counters[name] = {"version": ver, "cancelled": cancelled}
        except FileNotFoundError:
            continue
    if len(counters) == len(sizes):
        with (directory / "shm-counters.jsonl").open("a") as out:
            out.write(json.dumps(dict(time_ns=time.time_ns(), pid=init["pid"], segments=counters)) + "\n")


if __name__ == "__main__":
    capture(Path(sys.argv[1]))
