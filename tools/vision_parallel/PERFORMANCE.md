# Qwen3-VL 视觉编码器性能实验

从 SSH 100、容器 `wyl-xllm-v11` 的开发树运行。Python 入口调用完整 Qwen3-VL-32B-Instruct 视觉塔并向组内每个 rank 交付完整合并输出。组内图像 DP 的多个 rank 协作完成同一批请求，具有公共完成时刻。独立 DP 服务副本各有独立队列及完成时刻，本实验没有测量该部署。

## 固定输入与单卡基准

下列尺寸均按默认处理器之后的编码器输入顺序 (H, W) 给出。受控尺寸通过确定性预缩放得到，照片使用原模型 processor 的默认 resize。四组等总面积负载为 1 × (1024, 1024)，4 × (512, 512)，1 × (896, 896) + 3 × (256, 320)，以及 16 × (256, 256)。四图混合输入在原始批次中大图排第二。每个模式复用相同张量和图序；运行 JSON 记录预处理张量的 SHA-256 和请求边界。十六图额外比较一个请求与十六个请求。独立请求流另行运行。

```bash
cd /export/home/wangyunlong.115/workspace/dev/xllm-vision-encoder-parallelism
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2
export HCCL_IF_BASE_PORT=45520 HCCL_NPU_SOCKET_PORT_RANGE=45550,45650
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=180
model=/export/home/models/Qwen3-VL-32B-Instruct
out=build/vision-study
ws=/export/home/wangyunlong.115/workspace
mkdir -p "$out"
photos=("$ws/transformers/tests/fixtures/tests_samples/COCO/000000004016.png"
        "$ws/transformers/tests/fixtures/tests_samples/COCO/apple.jpg"
        "$ws/sglang/examples/frontend_language/quick_start/images/cat.jpeg")
# 先用 npu-smi info 和 npu-smi info -t topo 核实设备、占用、拓扑和剩余 HBM。
# 将 VISION_DEVICES_1/2/4/8 设置为已确认的逗号分隔物理 ID。
for p in 1 2 4 8; do
  v=VISION_DEVICES_$p
  export ASCEND_RT_VISIBLE_DEVICES="${!v:?set available physical device IDs first}"
  IFS=, read -ra ids <<< "$ASCEND_RT_VISIBLE_DEVICES"
  [[ ${#ids[@]} == "$p" ]] || exit 1
  taskset -c 32-39,136-143 python3 -m torch.distributed.run --standalone \
    --nproc-per-node="$p" --module tools.vision_parallel.performance \
    --model "$model" --output "$out/fixed-pinned-$p.json" --images "${photos[@]}" || exit 1
done
```

固定输入每模式分两块，一块内每个输入预热 4 次，正式采样 12 次。确定性洗牌决定模式块顺序及块内输入顺序。每次设备同步，计时前在 CPU 控制组对齐 rank，逐轮取最慢 rank。计时包括特征还原；预处理、传入 NPU、结果拷回 CPU 与模型装载均在计时外。正式计时期间每个 rank 只保留当前模式的权重。每种形状和每个 rank 记录 PyTorch NPU allocator 的分配峰值及保留峰值。占用快照用于核对外部进程及整次运行的采样 HBM 高水位。完整固定实验在无 host affinity 约束下也进行了一遍，见 raw fixed-1 / fixed-2。

## 在线组批与 profiling

固定规则在先导数据上校准，此轮留出五个新种子共用同一选择函数。仅静态图片批次，当最大图片面积至少 524288 像素且不小于批内总像素面积的三分之二时选 SP，其余选图像 DP。到达时刻和输入字节在各模式相同。FIFO 每批至多 8 个请求和 2097152 总像素面积；按实际已到请求立即发批。以下命令中的设备列表应指向已经核实的两颗芯片。

```bash
export ASCEND_RT_VISIBLE_DEVICES="$VISION_DEVICES_2"
launch=(python3 -m torch.distributed.run --standalone --nproc-per-node=2 --module)
"${launch[@]}" tools.vision_parallel.replay --model "$model" \
  --output "$out/fifo-{seed}.json" --requests 120 --rates 20 50 80 \
  --seeds 91201 91202 91203 91204 91205 \
  --modes image_dp request_dp sp tp adaptive --share-replicated-weights
"${launch[@]}" tools.vision_parallel.profile_encoder --model "$model" \
  --output "$out/profile.json" --repeats 6 --trace-dir "$out/traces"
python3 -m tools.vision_parallel.study_summary --fixed "$out"/fixed-pinned-{1,2}.json \
  --fifo "$out"/fifo-9120{1,2,3,4,5}.json --output "$out/study.json"
```

开放队列的服务耗时从收到分批指令计到全 rank 完成栅栏；组批和同步在内。另记录调用编码器至各 rank 设备同步的时长，该时间可能包含尚未完成的异步输入拼接。吞吐用完成请求数除以从到达原点到最后一批返回的时长。各 seed 是不确定性的统计单位。预组突发的成员和次序由先导实验固定，原始数据见 `build/vision-benchmark/fixed-and-switch.json`。

Profiler 对 1 × (256, 256)、16 × (256, 256)、1 × (896, 896) + 3 × (256, 320) 各做 6 次 NPU stream event 计时。独立的一遍在首个相应 collective 前 drain 本地 stream，以同宿主 monotonic 时钟测量各 rank 到达时刻差。该探针会改变同步行为。原生 torch_npu CPU/NPU trace 另外录制，不进入性能分位数。

## 四路、八路与混合分组

工作树的 Python 模型配置 `vision_parallel_mode` 接受 `dp`、`sp`、`tp`、`adaptive`。环境变量为 `XLLM_QWEN3_VL_VISION_PARALLEL`；配置项优先。请求 DP 使用 `model.encode(..., request_sizes=[...])`。四路固定基准用物理芯片 1、2、3、8。八路主比较用 1、2、3、4、10、11、12、14，物理 ID 升序传给 ACL。四路和八路每颗芯片一个 rank。独立控制组使用 Gloo，视觉集合通信使用 HCCL。八路分组对照在 benchmark 入口实现，所有 rank 先构造相同的两组四路 SP 与四组两路收集组。计时包括每组 SP 收集及跨组完整输出收集。

从归档解压带占用采样的 `build/vision-study/run.sh` 到工作树同一相对位置后，仍使用前文的 CANN 和 Python 环境。以下为论文主实验命令，设备空闲时运行。首次带芯片 8 的八路记录命名为 fixed-pinned-8，换组复测命名为 fixed-pinned-clean8。run.sh 会记录启动前及运行中的占用。

```bash
chips=1,2,3,4,10,11,12,14
bash "$out/run.sh" fixed-pinned-4 1,2,3,8
bash "$out/run.sh" fixed-pinned-clean8 "$chips"
bash "$out/run.sh" hybrid-clean8 "$chips" performance --output "$out/hybrid-clean8.json" \
  --modes hybrid --cases large uniform4 mixed_requests small16_requests skew16 small medium hold_large xlarge large2 large4
bash "$out/run.sh" extra-pinned-clean8 "$chips" performance --output "$out/extra-pinned-clean8.json" \
  --modes image_dp sp tp request_dp --cases large2 large4
bash "$out/run.sh" extra-pinned-1 8 performance --output "$out/extra-pinned-1.json" \
  --modes replicated --cases large2 large4
bash "$out/run.sh" fifo8 "$chips" replay --output "$out/fifo8-{seed}.json" \
  --requests 120 --rates 20 50 80 --seeds 91201 91202 91203 91204 91205 \
  --modes image_dp request_dp sp tp adaptive --share-replicated-weights
taskset -c 32-63,136-167 bash "$out/run.sh" affinity8 "$chips" performance \
  --output "$out/affinity8.json" --modes image_dp sp tp \
  --cases small large uniform4 mixed_requests small16_requests xlarge
python3 -m tools.vision_parallel.study_summary \
  --fixed "$out"/fixed-pinned-{1,2,4,clean8}.json "$out"/extra-pinned-{1,clean8}.json "$out/hybrid-clean8.json" \
  --fifo "$out"/fifo-9120{1,2,3,4,5}.json --output "$out/study.json"
python3 "$out/paper/occupancy.py"
python3 "$out/paper/profile_summary.py"
PYTHONPATH="$PWD" python3 "$out/paper/plot.py"
PYTHONPATH="$PWD" python3 "$out/paper/render.py"
```

混合运行与八路四种纯模式使用相同的物理芯片、CPU 约束与交付方式。补充输入包括 2 × (1024, 1024) 与 4 × (1024, 1024)，各图独占一个请求。固定输入主曲线给整个作业相同的 16 个逻辑 CPU（8 个物理核）。八路主机资源敏感性实验把同一作业扩展至 64 个逻辑 CPU（32 个物理核），两次均跨两个 NUMA 节点。

## 在线分组选择的独立留出实验

完成八路固定输入后冻结混合分组条件。一次达到两个条件便使用 DP=2 × SP=4：批内至少两张图片且每张面积至少 1,048,576 像素，最大面积不超过最小面积的 1.25 倍。其余批次沿用 DP/SP 规则。三个布局共享全量视觉塔参数，初始化时预建组；计时中实际执行所选布局。原 DP/SP 选择器和全程固定混合分组均在同一可切换的运行时内作对照。每条请求序列在三个策略间共享，每个模式按自身实际完成时间独立组批。

```bash
taskset -c 32-39,136-143 bash "$out/run.sh" groups8 "$chips" replay \
  --output "$out/groups8-{seed}.json" --requests 80 --rates 10 25 50 \
  --seeds 92401 92402 92403 92404 92405 --modes adaptive hybrid group_adaptive \
  --share-replicated-weights --traffic large_pairs
```

四类请求输入为 1 × (256, 256)、1 × (1024, 1024)、1 × (896, 896) + 3 × (256, 320) 与 2 × (1024, 1024)，抽样概率分别为 30%、25%、20%、25%。原始 JSON 保存每批的选路、各 rank 时间、精确到达时刻、图像哈希和实际批边界。`groups8-paired.csv` 的统计单位是一条完整留出序列。

同一选择条件下另作消融，仅改变命中后的执行方式，并加入固定 SP。在同一批五条到达序列上重新运行三种模式：

```bash
taskset -c 32-39,136-143 bash "$out/run.sh" gate8 "$chips" replay \
  --output "$out/gate8-{seed}.json" --requests 80 --rates 10 25 50 \
  --seeds 92401 92402 92403 92404 92405 --modes pair_sp group_adaptive sp \
  --share-replicated-weights --traffic large_pairs
```
