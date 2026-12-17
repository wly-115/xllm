# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render the xLLM HTTP performance appendix from verified raw samples."""

import argparse
import base64
import csv
import io
import json
import re
from html import escape
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES = {
    "one_large": "1 × (1024, 1024)",
    "four_uniform": "4 × (512, 512)",
    "four_mixed": "1 × (896, 896) + 3 × (256, 320)",
    "sixteen_small": "16 × (256, 256)",
}
MODES = ("dp", "tp", "sp")
DEGREES = (2, 4, 8)
COLORS = ("#185994", "#ab512a", "#19836c")


def _chart(values: dict) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.4), sharex=True, sharey=True)
    for ax, (case, label) in zip(axes.flat, CASES.items()):
        for mode, color in zip(MODES, COLORS):
            ranks = [n for n in DEGREES if (n, mode, case) in values]
            ax.plot(ranks, [float(values[n, mode, case]["encoder_p50_ms"]) for n in ranks],
                    marker="o", color=color, lw=1.9, ms=5, label=mode.upper())
        ax.set_title(label, fontsize=11, loc="left")
        ax.set_xticks(DEGREES)
        ax.grid(axis="y", alpha=.22)
        ax.spines[["right", "top"]].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Encoder P50 (ms)")
    for ax in axes[-1]:
        ax.set_xlabel("NPU chips")
    axes[0, 0].legend(frameon=False, ncol=3, fontsize=8, loc="best")
    fig.tight_layout(pad=1.2)
    buf = io.BytesIO()
    fig.savefig(buf, format="svg")
    plt.close(fig)
    return '<img alt="四种输入的编码器 P50 随芯片数变化" src="data:image/svg+xml;base64,' + base64.b64encode(buf.getvalue()).decode() + '"/>'


def _table(values: dict, metrics: tuple, digits: int = 1) -> str:
    header = "<tr><th>芯片</th><th>模式</th>" + "".join(f"<th>{label}</th>" for label in CASES.values()) + "</tr>"
    body = []
    for n in DEGREES:
        for mode in MODES:
            cells = []
            for case in CASES:
                row = values.get((n, mode, case))
                value = "未测" if row is None else " / ".join(f"{float(row[m]):.{digits}f}" for m in metrics)
                cells.append(f"<td>{value}</td>")
            body.append(f"<tr><td>{n}</td><td>{mode.upper()}</td>{''.join(cells)}</tr>")
    return "<table>" + header + "".join(body) + "</table>"


def _memory(directory: Path, values: dict) -> str:
    body = []
    pat = re.compile(r"^\|\s*\d+\s+(\d+)\s*\|\s*0000:[^|]+\|\s*\d+\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*\d+", re.M)
    for n in DEGREES:
        for mode in MODES:
            if (n, mode, "one_large") not in values:
                continue
            d = directory / f"serve{n}-{mode}"
            ids = (d / "physical-ids.txt").read_text().strip()
            peaks = {}
            for f in sorted(d.glob("*occupancy.txt")):
                if f.name == "before-occupancy.txt":
                    continue
                for i, mb in pat.findall(f.read_text()):
                    peaks[int(i)] = max(peaks.get(int(i), 0), int(mb))
            mib = [peaks[int(i)] for i in ids.split(",")]
            body.append(f"<tr><td>{n}</td><td>{mode.upper()}</td><td>{ids}</td><td>{'，'.join(f'{x / 1024:.1f}' for x in mib)}</td></tr>")
    return "<table><tr><th>芯片</th><th>模式</th><th>物理芯片 ID</th><th>按左列顺序，各芯片 HBM 采样最高值（GiB）</th></tr>" + "".join(body) + "</table>"


def _page(title: str, number: int, content: str) -> str:
    return f'<section><header>xLLM 视觉编码器并行实验 <span>2026-11-30 · Ascend</span></header><h1>{title}</h1>{content}<footer>Qwen3-VL-32B-Instruct · 系统测量附录 <span>{number} / 4</span></footer></section>'


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("csv_file", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    with args.csv_file.open() as f:
        values = {(int(r["degree"]), r["mode"], r["case"]): r for r in csv.DictReader(f)}
    def metric(n: int, mode: str, case: str, key: str) -> float:
        return float(values[n, mode, case][key])
    css = """@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#182732;font:13px/1.56 'PingFang SC','Noto Sans CJK SC',sans-serif}section{padding:15mm 16mm 16mm;position:relative;width:210mm;height:296mm;break-after:page}section:last-child{break-after:auto}header,footer{font-size:10px;color:#546779;border-top:1px solid #9aa7b1;padding-top:2mm;letter-spacing:.04em}header span,footer span{float:right}footer{position:absolute;bottom:9mm;left:16mm;right:16mm}h1{font-size:27px;line-height:1.25;margin:6mm 0 4mm;color:#163752}h2{font-size:16px;color:#163752;margin:5mm 0 1.5mm}p{margin:1.8mm 0}table{width:100%;table-layout:auto;border-collapse:collapse;font-size:10.4px;text-align:right;font-variant-numeric:tabular-nums;line-height:1.5}th{color:#163752;background:#eff4f5;border-top:1px solid #54778b;font-weight:600}th,td{padding:1.1mm 1.4mm;border-bottom:1px solid #dce3e8}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}img{width:100%;display:block;margin:1mm auto}code{font:10px monospace;word-break:break-all}.caption{color:#435966;font-size:11px}.lead{font-size:14px}.results{padding:2mm 3mm;background:#f3f7f7}"""
    coverage = len(values) // 4
    total = coverage * 76
    summary = f'<p class="lead">真实 HTTP 请求经过默认图像处理器、视觉塔、语言模型和响应序列化。共完成 {coverage} 个配置、{total} 个请求；每个配置使用同一批 JPEG 和同一请求顺序。</p>'
    best = []
    for n in DEGREES:
        if not all((n, m, c) in values for m in MODES for c in CASES):
            continue
        winners = []
        for c in CASES:
            m = min(MODES, key=lambda m: metric(n,m,c,"encoder_p50_ms"))
            winners.append(f'{m.upper()} {metric(n,m,c,"encoder_p50_ms"):.1f}')
        best.append(f"{n} 路按表列顺序的最低 P50（ms）依次为 " + "、".join(winners) + "。")
    first = summary + '<h2>表 1　整批视觉编码时间（P50 / P95，ms）</h2>' + _table(values, ("encoder_p50_ms", "encoder_p95_ms")) + '<p class="caption">每格 16 次正式请求。每次取组内耗时最长的视觉塔调用，含模式所需的输出收集。每行输入形状为预处理后实际 (H, W)。</p><h2>图 1　同一负载增加芯片数后的编码时间</h2>' + _chart(values) + '<div class="results">' + "".join(f"<p>{s}</p>" for s in best) + "</div>"
    second = '<p>每个请求包含表头所列全部图片，生成一步后返回。客户端串行发下一条请求。单请求口径同时包含本机 HTTP、CPU 预处理、语言模型与编码器；跨并行度时，语言模型的 TP 路数也随组宽改变。</p><h2>表 2　HTTP 完成时间（P50 / P95，ms）</h2>' + _table(values, ("http_p50_ms","http_p95_ms")) + '<h2>表 3　串行 HTTP 图片吞吐（图片/秒）</h2>' + _table(values, ("http_images_per_s",)) + '<p class="caption">按同配置、同输入的图片总数除以 16 次请求的 HTTP 时间总和。跨负载比较图片/秒时，应同时查看图片尺寸与请求内图片数。</p>'
    if all((8, m, c) in values for m in MODES for c in CASES):
        for c in ("one_large","four_mixed","sixteen_small"):
            enc = min(MODES,key=lambda m:metric(8,m,c,"encoder_p50_ms"))
            http = min(MODES,key=lambda m:metric(8,m,c,"http_p50_ms"))
            second += f'<p>8 路 {CASES[c]} 的编码器 P50 最低为 {enc.upper()} {metric(8,enc,c,"encoder_p50_ms"):.1f} ms，HTTP P50 最低为 {http.upper()} {metric(8,http,c,"http_p50_ms"):.1f} ms。</p>'
    third = '<h2>相同像素面积下的负载均衡</h2><p>四组输入均为 1,048,576 像素。四张等大图与四张混合图同时控制了图片张数和总面积。混合图中大图排第二，一张图占 76.6% 的总面积。图像 DP 无法继续拆这张图，即使有空闲芯片也要等处理大图的 rank。注意力按图像帧隔离，面积集中也会提高注意力计算量，因此该对比不能单独量化负载不均的因果贡献。</p>'
    for n in DEGREES:
        if all((n,"dp",c) in values for c in CASES):
            a,b=[metric(n,"dp",c,"encoder_p50_ms") for c in ("four_uniform","four_mixed")]
            third += f'<p>{n} 路 DP 处理 4 × (512, 512) 为 {a:.1f} ms，处理 1 × (896, 896) + 3 × (256, 320) 为 {b:.1f} ms，后者是前者的 {b/a:.2f} 倍。</p>'
    third += '<h2>三种执行方式</h2><p><b>图像 DP。</b>按图片面积从大到小分配给当前负载最小的 rank。各 rank 用完整视觉塔编码分配到的图，组内收集特征并恢复输入图序。所有请求使用共同的 worker 组；服务副本各自排队、独立完成的部署需另测。</p><p><b>视觉 SP。</b>沿视觉序列分片，按合并窗口对齐。每个 attention 层在序列分片和头分片间执行两次 all-to-all，按原帧边界计算注意力，然后回到本地序列。此路径能让一张大图使用多颗芯片，也为小图引入固定通信代价。</p><p><b>视觉 TP。</b>各 rank 持有完整视觉序列；注意力投影、头和 MLP 中间维分片，行并行投影后归约。小矩阵和多次归约都可能改变扩展效率。主输出在前，随后按层次拼接 DeepStack 特征。三个模式均向组内各 rank 交付相同形状的完整视觉特征。</p><h2>动态切换的证据边界</h2><p>表 1 的最快模式可作为按输入尺寸选模式的候选。独立启动的固定配置不包含运行时切换、重排队列或额外驻留权重的开销。服务中按到达请求在线切换的吞吐与尾延迟，还需要同到达时间的配对请求流测量。先导论文已有独立视觉塔上的队列实验，两套入口的时延应分别使用。</p>'
    fourth = '<h2>服务、硬件与计时</h2><p>SSH 100，wyl-xllm-v11，xLLM 0.12.0，Qwen3-VL-32B-Instruct，BF16，TORCH NPU 后端与 HCCL。每路对应一颗 Ascend910 物理芯片。芯片配对内为 SIO，跨卡为 HCCS_SW；完整拓扑在证据包。容器可调度全部 640 个逻辑 CPU（320 个物理核），CPU quota 为 -1，OMP_NUM_THREADS=12，启动命令未绑定 CPU。</p><p>每配置独立启动服务，关闭图、调度重叠、前缀与图像缓存。每种输入预热 3 次、采样 16 次，随机种子固定，每轮打乱四种输入。HTTP 从客户端发 POST 前计至完整响应返回，视觉计时在 forward 前同步后起表、返回后同步停表。rank 各自计时，无额外起跑屏障。采样 P95 使用线性插值；16 次串行测量不足以刻画生产流量的尾部。</p><h2>表 4　服务进程运行期间的芯片 HBM 占用</h2>' + _memory(args.directory,values) + '<p class="caption">每芯片系统级采样高水位，含驱动等背景占用。DP2 仅在开始及结束采样，其余配置在就绪后及客户端运行期间约每 4 秒加一次查询采样。瞬时分配峰值可高于表值。</p><h2>构建与数据出处</h2><p>视觉开发基线 <code>184cfdbcb3b5</code>，配套 decoder Python 源自 <code>a2382d584791</code> 工作树。实测复用已有 ELF，将视觉变更应用到与 ELF 兼容的 Python 模型，保留 decoder，并注册计时钩子。归档记录 ELF 的 SHA-256、每个 Python 源文件摘要及完整原始运行脚本。</p><p>对每条请求核对 JPEG 摘要、实际图片形状与顺序、各 rank 的一次 forward、返回特征形状及生成一步。此次只评估性能。每种模式在各路数均为一轮服务启动；调度器启动波动和同时运行的其他作业可能影响差值。单卡整服无法直接容纳相同的 32B BF16 全模型及运行空间，附录不使用离线单卡时间计算整服加速比。</p>'
    pages = [_page("xLLM 整服上的视觉编码器并行",1,first), _page("从视觉塔到 HTTP 响应",2,second), _page("输入形状与并行粒度",3,third), _page("测量方法与复现边界",4,fourth)]
    args.output.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>xLLM 视觉编码器服务实测</title><style>'+css+'</style>'+''.join(pages)+'</html>')


if __name__ == "__main__":
    main()
