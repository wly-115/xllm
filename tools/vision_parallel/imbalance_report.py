# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Report equal-area, unequal-image-count experiments through the xLLM service."""

import argparse
import base64
import csv
import io
import json
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tools.vision_parallel.service_summary import _verify_shm
from tools.vision_parallel.single_request_report import CSS, _table


def _shape_label(shapes: list) -> str:
    counts = Counter(map(tuple, shapes))
    return " + ".join(
        f"{n} × ({h}, {w})"
        for (h, w), n in sorted(counts.items(), key=lambda x: -x[0][0] * x[0][1])
    ) or "空"


def _profile(directory: Path, target: Path) -> list[dict]:
    raw = json.loads((directory / "requests.json").read_text())
    assert (raw["mode"], raw["degree"], raw["samples"]) == ("dp", 8, 5)
    _verify_shm(directory, 8)
    durations = defaultdict(list)
    shape_by_rank = {}
    for rank in range(8):
        logs = (directory / f"encoder-rank{rank}.jsonl").read_text().splitlines()
        assert [json.loads(s) for s in logs[1:]] == [r["ranks"][rank] for r in raw["rounds"]]
    for row in raw["rounds"]:
        case = row["case"]
        expected = raw["cases"][case]["hw"]
        # The production scheduler distributes whole images largest first, then
        # executes the selected items in their original order on each rank.
        loads, assigned = [0] * 8, [[] for _ in range(8)]
        for i in sorted(range(len(expected)), key=lambda j: -expected[j][0] * expected[j][1]):
            rank = min(range(8), key=loads.__getitem__)
            assigned[rank].append(i)
            loads[rank] += expected[i][0] * expected[i][1]
        for rank, record in enumerate(row["ranks"]):
            shapes = record["local_hw"]
            assert shapes == [expected[i] for i in sorted(assigned[rank])]
            assert (record["local_ms"] > 0) == bool(shapes)
            assert record["local_ms"] <= record["ms"]
            if row["iteration"] >= 0:
                durations[case, rank].append(record["local_ms"])
                shape_by_rank[case, rank] = _shape_label(shapes)
    results = []
    for (case, rank), values in durations.items():
        assert len(values) == raw["samples"]
        results.append(dict(case=case, rank=rank, request=_shape_label(raw["cases"][case]["hw"]),
                            rank_input=shape_by_rank[case, rank], local_p50_ms=statistics.median(values),
                            local_min_ms=min(values), local_max_ms=max(values)))
    with target.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    return results


def _audit(directory: Path, profile: Path) -> tuple[int, list[str]]:
    runs = [*sorted(directory.glob("serve[248]-??")), profile]
    rows = []
    for run in runs:
        ids = set(map(int, (run / "physical-ids.txt").read_text().split(",")))
        shared = set()
        snapshots = (run / "occupancy.txt").read_text().split("Process id")[1:]
        for snapshot in snapshots:
            by_chip = Counter(
                2 * int(a) + int(b) for a, b in
                re.findall(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*\d+\s*\|", snapshot, re.M)
            )
            shared.update(i for i in ids if by_chip[i] > 1)
        label = "local-profile" if run == profile else run.name
        rows.append(dict(run=label, chips=",".join(map(str,sorted(ids))),
                         snapshots=len(snapshots), shared=",".join(map(str,sorted(shared)))))
    with (directory / "device-audit.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return sum(r["snapshots"] for r in rows), [r["run"] + " 芯片 " + r["shared"] for r in rows if r["shared"]]


def _figure(values: dict) -> str:
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(8.6, 2.75))
    for ax, p in zip(axes, (2, 4, 8)):
        for family, label, color, marker in [
            ("uniform", "Equal size", "#195c91", "o"),
            ("mixed2", "Largest area 2x mean", "#b2621f", "s"),
            ("mixed4", "Largest area 4x mean", "#307c61", "^"),
        ]:
            counts = sorted(int(case.split("_")[1]) for (n, mode, case) in values
                            if n == p and mode == "dp" and case.startswith(family + "_"))
            ratio = [values[p, "dp", f"{family}_{k}"] / values[p, "sp", f"{family}_{k}"] for k in counts]
            ax.plot(counts, ratio, marker=marker, ms=4, lw=1.6, color=color, label=label)
        ax.axhline(1, color="#777777", ls="--", lw=.8)
        ax.set_title(f"{p} NPU chips", fontsize=10)
        ax.set_xlabel("Images per request", fontsize=9)
        ax.set_xticks([3, 5, 8, 9, 12, 16])
        ax.set_yscale("log", base=2)
        ax.set_yticks([.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("DP / SP latency")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=[0, 0, 1, .91])
    buf=io.BytesIO()
    fig.savefig(buf, format="svg")
    plt.close(fig)
    return '<img alt="不同芯片数下 DP 与 SP 的编码时延比" src="data:image/svg+xml;base64,'+base64.b64encode(buf.getvalue()).decode()+'"/>'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("profile", type=Path)
    args = parser.parse_args()
    with (args.directory / "encoder.csv").open() as f:
        data = list(csv.DictReader(f))
    assert len(data) == 171 and all(r["suite"] == "imbalance" and r["samples"] == "5" for r in data)
    values = {(int(r["degree"]), r["mode"], r["case"]): float(r["encoder_p50_ms"]) for r in data}
    raw = json.loads((args.directory / "serve8-dp/requests.json").read_text())
    shapes = {k: _shape_label(v["hw"]) for k,v in raw["cases"].items()}
    profile = _profile(args.profile, args.directory / "local-shards.csv")
    def table(cases: list[str]) -> str:
        rows = [[shapes[k]]+[" / ".join(f"{values[p,m,k]:.1f}" for m in ("dp","tp","sp"))
                            for p in (2,4,8)] for k in cases]
        return _table(["一条请求的实际输入","2 路","4 路","8 路"],rows)

    pages = []
    def page(title: str, s: str) -> None:
        pages.append(f'<section><header>xLLM 视觉编码器实验补充 <span>Ascend · 2026-12-01</span></header><h1>{title}</h1>{s}<footer>Qwen3-VL-32B-Instruct · 单请求编码时间 <span>{len(pages)+1} / 4</span></footer></section>')

    first = '<p>对于整图 DP，整个请求要等负载最重的 rank 完成。上一轮等大图只取了 1、2、4、8、16 张，跳过了刚超过芯片数的负载。本轮在整除点两侧补采样，单独观察最重 rank 多做一张图的代价。各图尺寸不同时，一张难以分割的大图也可以单独决定完成时间。</p>'
    first += '<h2>8 路，跨过整组边界会发生什么</h2>'
    examples=["uniform_7","uniform_8","uniform_9","uniform_15","uniform_16","mixed2_9","mixed4_9"]
    first += _table(["实际输入","图像 DP","视觉 TP","视觉 SP","最低中位数"],
        [[shapes[k],*[f"{values[8,m,k]:.1f}" for m in ("dp","tp","sp")],
          min(("dp","tp","sp"),key=lambda m:values[8,m,k]).upper()] for k in examples])
    first += '<p class="caption">整批视觉编码器时间（ms），每条件预热一次，正式采五次取中位数。各模式同一批图片、同一顺序。</p>'
    first += '<h2>数量余数的代价</h2><p>若每张图成本相同且可相加，N 张图分到 P 个 rank，最重 rank 接收 ⌈N/P⌉ 张。理想模型中的负载均衡效率为 N / (P × ⌈N/P⌉)。对 8 路，9 张图的分配为 2、1、1、1、1、1、1、1，效率为 56.25%；15 张的分配为 2、2、2、2、2、2、2、1，效率为 93.75%。算子批处理效率和通信会改变实测值。</p>'
    first += '<h2>同张数、同总面积的对照</h2><p>每条请求的总像素固定为图片张数乘以 1024²。每张同尺寸时最大图面积等于均值；中等差异组将三张等大图换成 1 × (1024, 2048) + 2 × (512, 1024)，最大图为均值的两倍；较大差异组将五张等大图换成 1 × (2048, 2048) + 4 × (512, 512)，最大图为均值的四倍。两组其余图片均为 (1024, 1024)，大图在输入中排第二。</p>'
    first += f'<div class="finding">8 路下，9 × (1024, 1024) 的 DP / SP 为 {values[8,"dp","uniform_9"]:.1f} / {values[8,"sp","uniform_9"]:.1f} ms。同张数与总面积，最大图增至均值四倍后，DP / SP 变为 {values[8,"dp","mixed4_9"]:.1f} / {values[8,"sp","mixed4_9"]:.1f} ms。</div>'
    page("图片张数有余数，图片大小有差异", first)

    uniform = [k for k in shapes if k.startswith("uniform_")]
    second = '<p>每张图为 (1024, 1024)，每格按 <b>DP / TP / SP</b> 顺序给出毫秒数。看同一列的相邻行，可以观察张数跨过芯片数时的变化。</p>' + table(uniform)
    second += '<h2>数量与尺寸变化如何改变 DP 与 SP 的相对时延</h2>'+_figure(values)
    second += '<p class="caption">三幅图分别对应 2、4、8 路，纵轴使用共同的对数刻度，数值为 DP 中位数除以 SP 中位数。低于 1 时 DP 更快，高于 1 时 SP 更快。点为实测条件，线连接相邻采样点。各组图片尺寸定义见第一页。</p>'
    second += '<h2>按图分配的实现</h2><p>xLLM 将图片按面积从大到小排列，每张交给当前累计面积最小的 rank。每个 rank 在本地按原输入次序编码整图，再将本地特征按全组最大输出行数补齐，执行 all-gather，去掉填充并恢复整批图序。序列并行能把同一张大图分给多个 rank，每层注意力需进行两次 all-to-all。</p>'
    page("同尺寸图片：整除点前后",second)

    third = '<p>每格为整批编码器 <b>DP / TP / SP</b> 中位数（ms）。每一行都能与上一页相同图片张数的输入配对；三种模式使用完全相同的形状和图片内容。</p>'
    third += '<h2>最大图面积为均值两倍</h2>'+table([k for k in shapes if k.startswith("mixed2_")])
    third += '<h2>最大图面积为均值四倍</h2>'+table([k for k in shapes if k.startswith("mixed4_")])
    third += '<p>注意力保留原图的帧边界，计算量含逐图面积平方和。以九张图为例，总像素保持不变，较大差异组的面积平方和是均匀组的 2.25 倍。因此跨输入的时间差同时反映总计算量与 DP 分配偏斜，比较并行策略应看同一行。</p>'
    page("混合尺寸：相同张数与像素面积",third)

    fourth = '<p>在另一轮 8 路 DP 服务中，对本地视觉计算单独加前后 NPU 同步。下表按 rank 的实际输入分组，显示每个 rank 五次本地编码的中位数，再取组内最小至最大值。计时区间从本地视觉塔开始至本地特征就绪，位于跨 rank 收集之前。主表使用没有这层额外同步的独立运行。</p>'
    rows=[]
    for case in ("uniform_9","mixed2_9","mixed4_9"):
        groups=defaultdict(list)
        for record in profile:
            if record["case"]==case:
                groups[record["rank_input"]].append(record["local_p50_ms"])
        for i,(s,ts) in enumerate(sorted(groups.items(),key=lambda g:-max(g[1]))):
            rows.append([shapes[case] if i==0 else "",s,len(ts),
                         f"{min(ts):.1f}–{max(ts):.1f}" if len(ts)>1 else f"{ts[0]:.1f}"])
    fourth+=_table(["单个请求的输入","单个 rank 实际输入","rank 数","本地计算（ms）"],rows)
    fourth+='<h2>测量与解释范围</h2><p>SSH 100 / wyl-xllm-v11；本机 xLLM 服务，Qwen3-VL-32B-Instruct BF16，TORCH NPU 后端、HCCL、共享内存。每次只发一个请求并等其完成。视觉塔入口同步后起表，返回后同步停表，单次整批时间取组内各 rank 的最大耗时，包含视觉通信和输出收集。HTTP、图像预处理和语言模型均在区间外。</p><p>固定方案共 19 种输入 × 3 个芯片数 × 3 种模式。每组在一个服务进程组中完成 19 个预热请求及 95 个正式请求。原始文件保留 JPEG 摘要、顺序、各 rank 记录、SHM 版本计数与占用快照。每个芯片数组内固定芯片 ID；CPU 保留 640 个可调度逻辑 CPU。单轮服务启动与五次重复适合判断明显差距，小幅排序可能随再次运行而变动。</p><p>当前测量给出固定模式的选择依据。按请求动态切换的实际收益还取决于选择误差、切换开销和真实输入分布。</p>'
    snapshots, shared = _audit(args.directory, args.profile)
    fourth += f'<p class="caption">主测与本地分析共 {snapshots} 份服务运行中设备快照。'
    fourth += ('观测到目标芯片多进程共用的配置为 ' + '、'.join(shared)) if shared else '所有快照中目标芯片均未同时出现第二个进程'
    fourth += '。一次 8 路 DP 启动在服务就绪前超时，主表使用后续成功启动的完整数据。</p>'
    page("实测各 rank 的本地编码时间",fourth)
    css=CSS+'table{font-size:10.7px}td:first-child{max-width:238px}h2{margin-top:4mm}td,th{padding:1.25mm 1mm}'
    (args.directory/"imbalance.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>xLLM 非均匀图片并行实验</title><style>'+css+'</style>'+''.join(pages)+'</html>')


if __name__=="__main__":
    main()
