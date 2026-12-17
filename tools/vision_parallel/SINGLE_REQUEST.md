# xLLM 单请求视觉编码器测量

## 实验条件

在 SSH 100 的 `wyl-xllm-v11` 容器运行完整 Qwen3-VL-32B-Instruct 服务。客户端每次提交一个带 JPEG 的请求，等待完成后再发下一条。每个请求内的全部图片取同一尺寸，每张为 (512, 512)、(1024, 1024) 或 (2048, 2048)。每档分别输入 1、2、4、8、16 张。较小张数使用相同十六张 JPEG 的前缀。客户端记录实际发送的 JPEG 内容摘要及提交顺序。真实 worker 的视觉塔钩子检查默认 processor 处理后的逐图尺寸、每个 rank 的一次调用和返回形状。数值精度与输出特征的逐图身份不在本轮验证范围内。

对每个固定输入预热一次，正式测三次。每轮按固定种子打乱十五种输入。每个 rank 在视觉塔入口完成设备同步后记录单调时钟，在视觉塔退出时完成设备同步后再记录时钟。单次编码时间取各 rank 耗时的最大值，包含并行模式内部的数据交换和完整特征收集。汇总表对单次编码时间取中位数，另存最小与最大值。输入图像传输、CPU 预处理、模型加载、语言模型及响应序列化在计时区间外。所有视觉模式都返回主 merger 和 DeepStack 的完整拼接结果。

`--shm` 为本机 worker 开启共享内存，输入段 1024 MiB，各 rank 输出段 128 MiB。`--rpc-body-mib 1024` 将 BRPC 消息上限设为 1 GiB。rank 日志和 `shm-counters.jsonl` 可以核实共享段使用情况。工作组使用 Python 视觉塔和 TORCH NPU 后端；模型精度 BF16，语言模型 TP 与视觉组使用相同芯片。CPU 使用容器原始 affinity，实测每个 rank 均可调度 640 个逻辑 CPU，容器默认 OMP_NUM_THREADS=12，CPU quota 为 -1。

## 运行

```bash
cd /export/home/wangyunlong.115/workspace/dev/xllm-vision-encoder-parallelism
ulimit -c 0
# v11 的 docker exec 环境已包含匹配的 CANN、Python 及 HCCL。
# 既有 runtime-reviewed 目录可直接使用。全新工作树运行下列命令准备匹配的运行时。
# python3 tools/vision_parallel/prepare_service_runtime.py --patch build/vision-serving/model.patch
out=build/vision-serving/sizes-shm-repeat
npu-smi info
# 下列物理 ID 为本次实测组；重跑时先核对健康、空闲状态和剩余 HBM。
for devices in 3,6 2,3,6,10 1,2,3,4,6,8,10,11; do
  python3 -m tools.vision_parallel.run_service "$devices" dp tp sp \
    --output "$out" --suite sizes --shm --rpc-body-mib 1024 \
    --batch-limit 67584 --kv-gib 9 --warmup 1 --samples 3 || break
done
python3 tools/vision_parallel/service_summary.py "$out" "$out/encoder.csv" --require-shm
python3 tools/vision_parallel/single_request_report.py "$out" "$out/encoder.csv" "$out/encoder.html"
```

每个模式对应单独的服务进程组。每组端口从 48520 开始，主节点监听 48521，所有模式依次运行。输出路径使用新目录以保留既有数据。服务运行期间需要读取 NPU 的权限；本次用容器默认用户启动。运行器按传入 ID 检查健康、进程及 HBM，不会为复现实验终止外部进程。

## 源码与文件

- `xllm/python/models/qwen3_vl_vision.py`、`qwen3_vl_vision_parallel.py` 实现视觉塔及 DP、TP、SP 路径。`xllm/python/models/qwen3_vl.py` 在服务模型中选择视觉模式。
- `tools/vision_parallel/run_service.py` 启动原生 xLLM ELF 并管理进程、设备和采样。`serving_benchmark.py` 从 HTTP 入口发送单请求。`service_timing.py` 提供嵌入式 Python worker 的视觉塔钩子。
- `build/vision-serving/sizes-shm/serve{2,4,8}-{dp,tp,sp}/requests.json` 保存原始轮次、JPEG 摘要、请求响应信息和各 rank 的计时。`encoder-rank*.jsonl` 由 worker 直接写出。`occupancy.txt` 保存运行期间的芯片快照。
- `build/vision-serving/provenance/runtime.json` 记录 ELF 的绝对路径和 SHA-256、模型配置及每个运行时 Python 文件的摘要。`topology.txt` 来自 npu-smi。
- 实验分支基线为 `184cfdbcb3b5aad96fe4cc27d19eb1e33a442d14`，用于配合既有 ELF 的 Python 源来自相邻 `xllm-cp-review-build` 工作树 `a2382d58479171da7d12763ed4d424d79c9d8cdd`。在配套 decoder 上应用视觉变更和计时钩子，归档包含实测 Python 源。全树同版本重编的二进制性能仍需另测。
- 证据包可解压到新的同基线工作树。包内含本次工作树的视觉源码、基线差异、启动客户端、资产和运行时副本。若直接使用归档中的 `runtime-reviewed` 可跳过准备步骤。模型权重和 xLLM ELF 使用容器现有文件。
