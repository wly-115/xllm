# Copyright 2026 The xLLM Authors. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot encoder latency by image count for one xLLM request at a time."""

import argparse
import base64
import csv
import io
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SIZES = (512, 1024, 2048)
COUNTS = (1, 2, 4, 8, 16)
DEGREES = (2, 4, 8)
MODES = ("dp", "tp", "sp")
COLORS = ("#185994", "#ab512a", "#19836c")
CSS = """
@page{size:A4;margin:0}*{box-sizing:border-box}body{margin:0;color:#182732;font:13px/1.6 'PingFang SC','Noto Sans CJK SC',sans-serif}
section{width:210mm;height:296mm;position:relative;padding:14mm 16mm 15mm;break-after:page}section:last-child{break-after:auto}
header,footer{font-size:10px;color:#546779;border-top:1px solid #9aa7b1;padding-top:2mm}header span,footer span{float:right}
footer{position:absolute;bottom:9mm;left:16mm;right:16mm}h1{font-size:27px;color:#163752;margin:6mm 0 3mm;line-height:1.25}
h2{font-size:16px;color:#163752;margin:5mm 0 1.3mm}p{margin:2mm 0}
table{width:100%;border-collapse:collapse;font-size:11px;line-height:1.5;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:1.3mm;border-bottom:1px solid #dce3e8}th{background:#edf3f4;color:#163752;border-top:1px solid #54778b}
th:first-child,td:first-child{text-align:left}.caption{font-size:11px;color:#435966}img{display:block;width:100%}
.finding{background:#f2f6f7;border-left:3px solid #287869;padding:2.2mm 3.2mm;margin:3mm 0}
code{font:10.6px monospace;overflow-wrap:anywhere}pre{font:10px/1.5 monospace;color:#21394a;background:#f1f5f7;padding:3mm;white-space:pre-wrap}
"""


def _page(n: int, title: str, body: str) -> str:
    return (f'<section><header>xLLM 单请求视觉推理 <span>Ascend · 2026-11-30 至 12-01</span></header>'
            f'<h1>{title}</h1>{body}<footer>同一请求内的图片张数与分辨率 <span>{n} / 6</span></footer></section>')


def _chart(data: dict, side: int) -> str:
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(8.7, 3.15))
    for ax, n in zip(axes, DEGREES):
        ax.set_title(f"{n} NPU chips", fontsize=10)
        for mode, color in zip(MODES, COLORS):
            values = [data[n,mode,side,k] for k in COUNTS]
            ax.plot(COUNTS, [float(r["encoder_p50_ms"]) for r in values], label=mode.upper(),
                    color=color, marker="o", lw=1.6, ms=4)
            ax.vlines(COUNTS, [float(r["encoder_min_ms"]) for r in values],
                      [float(r["encoder_max_ms"]) for r in values], color=color, alpha=.5, lw=1.2)
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(COUNTS, [str(k) for k in COUNTS])
        ax.grid(axis="y", alpha=.23)
        ax.set_xlabel("Images per request", fontsize=9)
    axes[0].set_ylabel("Encoder P50 (ms)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,1.02), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0,0,1,.94], pad=.8)
    buf=io.BytesIO()
    fig.savefig(buf,format="svg")
    plt.close(fig)
    return '<img alt="不同张数的单请求中位时延曲线" src="data:image/svg+xml;base64,'+base64.b64encode(buf.getvalue()).decode()+'"/>'


def _table(header: list, rows: list) -> str:
    return ("<table><tr>"+"".join(f"<th>{h}</th>" for h in header)+"</tr>"
            +"".join("<tr>"+"".join(f"<td>{v}</td>" for v in row)+"</tr>" for row in rows)+"</table>")


def _winners(data: dict, side: int, n: int, k: int, key: str) -> tuple[str,float]:
    m=min(MODES,key=lambda m:float(data[n,m,side,k][key]))
    return m.upper(),float(data[n,m,side,k][key])


def _size_page(data: dict, side: int, page: int) -> str:
    rows=[]
    for n in DEGREES:
        for mode in MODES:
            values=[data[n,mode,side,k] for k in COUNTS]
            rows.append([f"{n} 路 {mode.upper()}"]+
                        [f'{float(r["encoder_p50_ms"]):,.1f}' for r in values])
    table=_table(["芯片 / 模式"]+[f"{k} ×<br>({side}, {side})" for k in COUNTS],rows)
    body='<p>每一列代表一个请求。单元格为<b>整批视觉编码器时间</b>，单位毫秒。每格取三次正式请求的中位数。</p>'+table
    body+='<h2>同一配置从一张扩展到十六张</h2>'+_chart(data,side)
    body+='<p class="caption">三列从左至右为 2、4、8 路，纵轴为对数毫秒。圆点为中位数，竖线表示三次正式测量的最小至最大范围。曲线连接离散实测点。</p>'
    e,v=_winners(data,side,8,1,"encoder_p50_ms")
    e16,v16=_winners(data,side,8,16,"encoder_p50_ms")

    body+=f'<div class="finding">8 路处理 1 × ({side}, {side}) 时，编码器中位数最低的是 {e}（{v:,.1f} ms）。同一请求放入 16 × ({side}, {side}) 时，编码器最低为 {e16}（{v16:,.1f} ms）。</div>'
    body+='<h2>相同输入下的 SP 与 TP</h2>'
    delta=[]
    for n in DEGREES:
        sp=float(data[n,"sp",side,1]["encoder_p50_ms"])
        tp=float(data[n,"tp",side,1]["encoder_p50_ms"])
        delta.append(f"{n} 路 {sp:.1f} / {tp:.1f} ms")
    body+=f'<p>1 × ({side}, {side}) 的 SP / TP 编码中位数分别为 '+ '，'.join(delta)+'。SP 交换序列与头分片，TP 对行并行投影归约。该计时覆盖整个视觉塔，未拆分每个算子和通信操作的耗时。</p>'
    return _page(page,f'单请求，每张输入 ({side}, {side})',body)


def _hardware(directory: Path) -> str:
    records=[]
    for n in DEGREES:
        for mode in MODES:
            d=directory/f"serve{n}-{mode}"
            ids=[int(x) for x in (d/"physical-ids.txt").read_text().split(",")]
            snap=(d/"occupancy.txt").read_text()
            pat=r"^\|\s*\d+\s+(\d+)\s*\|\s*0000:[^|]+\|\s*\d+\s+\d+\s*/\s*\d+\s+(\d+)\s*/\s*\d+"
            per_chip={i:0 for i in ids}
            for i,mb in re.findall(pat,snap,re.M):
                if int(i) in per_chip:
                    per_chip[int(i)]=max(per_chip[int(i)],int(mb))
            shared=set()
            for block in snap.split("Process id")[1:]:
                seen=set()
                for a,b in re.findall(r"^\|\s*(\d+)\s+(\d+)\s*\|\s*\d+\s*\|",block,re.M):
                    i=int(a)*2+int(b)
                    if i in seen and i in ids:shared.add(i)
                    seen.add(i)
            records.append([f"{n} 路 {mode.upper()}",", ".join(map(str,ids)),", ".join(f"{per_chip[i]/1024:.1f}" for i in ids),
                            ", ".join(map(str,sorted(shared))) if shared else "无"])
    return _table(["配置","物理芯片 ID","各芯片 HBM 采样高水位（GiB）","同芯片多 PID"],records)


def main() -> None:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("csv",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    with args.csv.open() as f:
        data={(int(r["degree"]),r["mode"],int(r["height"]),int(r["images"])):r for r in csv.DictReader(f)}
    assert len(data)==135
    for r in data.values():
        assert r["suite"]=="sizes" and int(r["samples"])==3
    pages=[]
    body='<p>在 xLLM 真实服务上，每次只发送一个包含图片的请求，生成一步后等候响应。固定每张图的输入尺寸，比较同一请求内 1、2、4、8、16 张图在视觉 DP、TP、SP 下的编码时间。三种尺寸与三种并行度共形成 135 个测量条件。</p>'
    body+='<h2>表 1　哪种模式让视觉编码最快</h2><p class="caption">每格列出该输入、该芯片数下编码器 P50 最低的模式与毫秒数。下三页给出三个并行度、三种并行模式和五种图片张数的完整编码时间。</p>'
    rows=[]
    for side in SIZES:
        for k in (1,4,16):
            results=[_winners(data,side,n,k,"encoder_p50_ms") for n in DEGREES]
            rows.append([f"{k} × ({side}, {side})"]+[f"{m}　{v:,.1f}" for m,v in results])
    body+=_table(["一条请求的实际输入","2 路","4 路","8 路"],rows)
    body+='<h2>测量边界</h2><p>每个 rank 在视觉塔 forward 入口先同步 NPU，再读取单调时钟；完成 forward 后同步设备再停表。每条请求取本次各 rank 耗时的最大值。同一条件下预热一次、正式测三次，表中取三次的中位数。该区间包含视觉塔内的算子、跨芯片通信与最终特征收集。图像预处理、本机共享内存传输、语言模型生成均在区间外。</p>'
    vals=[_winners(data,2048,n,16,"encoder_p50_ms") for n in DEGREES]
    body+='<div class="finding">每个请求包含 16 × (2048, 2048) 时，2、4、8 路的最快视觉编码依次为 '+ '、'.join(f"{m} {v/1000:.3f} 秒" for m,v in vals)+'。每个时间对应同一请求的全部十六张图。</div>'
    body+='<p>模式之间使用相同 JPEG、文本、输出要求及图片顺序。每个尺寸内，较小张数使用十六张输入的相同前缀。因此表中张数变化不会同时改变每张图的实际面积。</p>'
    pages.append(_page(1,"分辨率、图片张数与单请求延迟",body))
    for i,side in enumerate(SIZES,2):
        pages.append(_size_page(data,side,i))
    body='<h2>按图片划分的工作量</h2><p>图像 DP 把完整图片分给组内 rank，视觉塔参数复制，各 rank 收集并按图序恢复特征。一张图片只能用一个 rank；同尺寸、同成本的多图可以分摊到不同芯片。每条请求等全组交付后再进入后续计算。</p><h2>单张大图的分片</h2><p>SP 沿视觉序列分片，按合并窗口对齐；每层注意力经过两次 all-to-all，在各自的帧边界内计算。TP 分割注意力头、投影与 MLP 中间维，每个 rank 看完整序列，通过归约组合投影结果。三个模式采用相同的主 merger 与 DeepStack 输出顺序。</p>'
    body+='<h2>增加芯片数能缩短多少编码时间</h2><p>表内给出同一模式从 2 路扩至 8 路的编码加速比，计算为 2 路中位数除以 8 路中位数。小于 1 表示在这次运行中增加芯片后变慢。</p>'
    ratios=[]
    for side in SIZES:
        for k in (1,4,16):
            ratios.append([f"{k} × ({side}, {side})"]+[
                f'{float(data[2,m,side,k]["encoder_p50_ms"])/float(data[8,m,side,k]["encoder_p50_ms"]):.2f}×'
                for m in MODES])
    body+=_table(["单请求输入","DP","TP","SP"],ratios)
    body+='<h2>动态选择的解释范围</h2><p>这些测量可比较已选定模式完成一条请求的时间。DP 和 SP 能使用复制的视觉权重，逐请求选择两条路径有实现基础；切换视觉 TP 涉及不同权重布局。这里未计入热切换和额外权重驻留成本。等总面积混合图片、单请求多个尺寸的结果另见同机整服附录。</p>'
    matched=sum(
        _winners(data,side,n,k,"encoder_p50_ms")[0] == ("DP" if k >= n else "SP")
        for side in (1024,2048) for n in DEGREES for k in COUNTS
    )
    body+=f'<div class="finding">对每张 (1024, 1024) 和 (2048, 2048) 的 30 个条件，用“张数小于芯片数选 SP，达到芯片数选图像 DP”回看表内结果，命中 {matched}/30 个最低中位数。此规则由当前固定实验归纳，尚未在独立输入或运行时热切换下验证。</div>'
    pages.append(_page(5,"并行粒度与单请求执行",body))
    body='<p>SSH 100，容器 wyl-xllm-v11。每路为一颗 Ascend910 芯片，组内包含 SIO 和 HCCS_SW 链路，完整拓扑在证据包。Qwen3-VL-32B-Instruct、BF16、Python 视觉塔、HCCL。启动使用容器的全部 640 个可调度逻辑 CPU（320 个物理核），无 CPU quota，OMP_NUM_THREADS=12。</p>'
    body+='<h2>固定调用与传输配置</h2><p>同机环回 POST /v1/chat/completions；每次只发一个请求，关闭图、调度重叠、分块 prefill 与图像缓存。最大单批长度设为 67,584，KV 缓存上限每卡 9 GiB。启用本机 SHM，共享输入段 1 GiB，每 rank 输出段 128 MiB；BRPC 消息上限保留 1 GiB。逐 rank 日志和共享段读写版本计数证实使用了 SHM。此前关闭 SHM 时，默认 BRPC 64 MiB 在 2 × (2048, 2048) 上返回 HTTP 400。三档尺寸均在每个 rank 的视觉塔入口逐图核实。</p>'
    body+='<p>每种尺寸和张数组合预热一次、正式重复三次。连续四轮各遍历十五种输入，按同一随机种子洗牌。每条请求只生成一步。三次中位数刻画单请求典型延迟，逐次值及最小、最大值保存在 JSON 和 CSV。测量集中于性能，未评估数值误差和生成质量。</p>'
    body+='<h2>设备与采样占用</h2>'+_hardware(args.directory)
    body+='<p class="caption">每芯片系统总 HBM 占用，约每 4 秒加查询耗时采样一次。末列列出观测到同时有多个进程的目标芯片。采样间隔内的瞬时占用可能漏记。4 路首次启动后芯片 1 出现额外进程并耗尽 HBM，正式数据改在芯片 2、3、6、10 上采集。</p>'
    body+='<h2>源码与再现</h2><p>xLLM 0.12.0 服务复用同容器已有 ELF；语言模型 Python 源来自 <code>a2382d584791</code> 配套工作树，视觉塔取自 <code>184cfdbcb3b5</code> 基线上的开发改动。证据包附 ELF 摘要、已执行的 Python 源码、逐请求与逐 rank 时间、服务日志、设备快照、汇总与绘图程序。跨卡数时语言模型 TP 也改变。</p>'
    pages.append(_page(6,"测量条件与复现",body))
    args.output.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>xLLM 单请求图像数量与分辨率</title><style>'+CSS+'</style>'+''.join(pages)+'</html>')


if __name__ == "__main__":
    main()
