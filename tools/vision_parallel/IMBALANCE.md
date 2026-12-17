# 单请求内图片张数有余数、图片大小有差异时的编码实验

工作树位于 SSH 100 / wyl-xllm-v11 的 `/export/home/wangyunlong.115/workspace/dev/xllm-vision-encoder-parallelism`。服务、模型、精度、worker 传输及计时边界沿用前一轮。按芯片数固定设备，在每个芯片数内轮换模式启动顺序。每个输入预热一次，按相同的确定性顺序测五次。编码时间是各 rank 同步的视觉塔 forward 耗时最大值，报告五次中位数。全程串行 HTTP，语言模型输出一步。

## 输入

- 等尺寸组为 N × (1024, 1024)，N 为 3、4、5、7、8、9、15、16。
- 中等面积差异组为 1 × (1024, 2048) + 2 × (512, 1024) + (N−3) × (1024, 1024)，N 为 3、5、8、9、15。
- 较大面积差异组为 1 × (2048, 2048) + 4 × (512, 512) + (N−5) × (1024, 1024)，N 为 5、7、8、9、15、16。

最大图在混合组排第二。所有尺寸均在 worker 入口读取并与预期逐图比对。各模式的 JPEG 字节和提交顺序完全相同。相同 N 下的总面积均为 N × 1024²，帧内注意力计算量随形状分布而变化。

## 复现

下列命令在容器内执行，使用前一轮的 `build/vision-serving/runtime-reviewed`。证据包也包含该运行时 Python 源。全新环境所需 ELF 路径与指纹列在 `build/vision-serving/provenance/runtime.json`。同一 ELF 用于九个配置，语言模型使用配套 Python 源，视觉层使用本工作树的实现。CANN、HCCL、Python、CPU 线程数取自容器默认环境。

```bash
cd /export/home/wangyunlong.115/workspace/dev/xllm-vision-encoder-parallelism
ulimit -c 0
npu-smi info
out=build/vision-serving/imbalance-repeat
args=(--suite imbalance --shm --batch-limit 67584 --kv-gib 9 --rpc-body-mib 1024 --warmup 1 --samples 5)
python3 -m tools.vision_parallel.run_service 1,2,3,4,6,8,10,11 sp dp tp --output "$out" "${args[@]}"
python3 -m tools.vision_parallel.run_service 2,3,6,10 tp sp dp --output "$out" "${args[@]}"
python3 -m tools.vision_parallel.run_service 3,6 dp tp sp --output "$out" "${args[@]}"
python3 tools/vision_parallel/service_summary.py "$out" "$out/encoder.csv" --require-shm

prof=build/vision-serving/imbalance-local-repeat
XLLM_VISION_TIME_DP_SHARDS=1 python3 -m tools.vision_parallel.run_service 1,2,3,4,6,8,10,11 dp \
  --output "$prof" "${args[@]}" --cases uniform_8 mixed4_8 uniform_9 mixed2_9 mixed4_9 uniform_15 mixed4_15
python3 -m tools.vision_parallel.imbalance_report "$out" "$prof/serve8-dp"
```

额外的 DP 运行仅对本地视觉塔加同步探针。探针记录每个 rank 实际处理的图片尺寸与本地计算耗时；此组数据只用于本地阶段分析。脚本将实际本地输入与生产分配规则逐条核对。主实验的 `requests.json` 与 `encoder-rank*.jsonl` 可独立复算 CSV。对每种配置，`shm-counters.jsonl` 记录共享段读写版本，`occupancy.txt` 记录定期采样的目标芯片占用。
