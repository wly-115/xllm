# xLLM VLM Minimal RSI Framework (`tools/rsi_vlm`)

面向 xLLM 上游 `main` 通用 VLM（Vision-Language Model）的 Autoresearch 风格性能自演进（RSI）框架，复刻并扩展自 `tools/rsi_dit`。内置 `Qwen3-VL`（Native C++/ATB、Python Executor、视频理解、Warm Cache、HTTP Online Serving）、`Qwen3.5-VL` 与 `GLM5-Next-VL` 开箱配置，并支持通过 `custom_cmd` 无缝接入单模块 ViT / Processor Tensor Replay。

## 目录结构

```text
tools/rsi_vlm/
├── eval.py                              # 不可变评测器（防篡改哈希门禁 + 确定性合成媒体 + 隔离进程组测速 + Logprob/Token/Tensor 精度门禁 + TSV 账本）
├── build_fast.py                        # 增量 CMake/Ninja 构建器（支持 --python-only 秒级同步纯 Python VLM 改动）
├── program.md                           # 单 Agent 自主循环协议与上游 main VLM 性能优化手册
└── workloads/
    ├── qwen3_vl_prefill.json            # Qwen3-VL Native 多分辨率图像批 Prefill/TTFT（cold cache, max_tokens=1）
    ├── qwen3_vl_python_e2e.json         # Qwen3-VL Python Executor 图像批 E2E（cold cache, max_tokens=32）
    ├── qwen3_vl_video.json              # Qwen3-VL 合成视频理解（32 帧 8fps, 覆盖视频解码/抽帧/ViT/Prefill）
    ├── qwen3_vl_cache_warm.json         # Qwen3-VL 重复媒体 Warm Cache 路径（processor + encoder cache 命中优化）
    ├── glm5_next_vl.json                # GLM5-Next-VL (model_type=glm5_next, model_impl=python) 图像批负载
    ├── qwen3_5_vl.json                  # Qwen3.5-VL (model_type=qwen3_5/qwen3_5_moe, model_impl=python) 图像批负载
    ├── qwen3_vl_http_serving.json       # 在线服务模式 (xllm_vlm_http)：拉起 xllm server + 并发流式 TTFT + enable_mm_encoder_dp
    └── template_custom_vlm.json         # 自定义命令 / 单模块 ViT `.pt` Tensor Replay 扩展模板
```

## 核心防作弊与精度门禁设计

1. **四重防篡改哈希锁定**：`baseline` 阶段将 `eval.py`、当前 workload JSON、规范化输入媒体文件（`inputs_sha256`）与冻结 Golden 输出写入 `.state/<workload>/baseline/manifest.json`，每轮 `run` 严格校验，任何篡改直接返回 `RSI_VERDICT=VIOLATION`（退出码 `2`）。
2. **Cold / Warm Cache 严格隔离**：
   - `cache_mode="cold"` 强制校验 `enable_prefix_cache=false`、`max_encoder_cache_size=0`、`max_processor_cache_items=0`，且每轮 warmup/benchmark 自动使用不同确定性种子与同长 prompt tag 防秘密跨请求记忆化，同时断言 `cached_tokens == 0`（发现泄露立刻判 `CACHE_LEAK_VIOLATION`）。
   - `cache_mode="warm"` 保留媒体字节不变并轮换同长问题 tag，专门用于优化 processor/encoder cache 命中与 cache-aware admission 路径。
3. **VLM 数值与结构精度门禁（`text_logprobs`）**：
   - 强制贪婪确定性解码（`temperature=0.0`, `top_k=1`, `top_logprobs=5`）。
   - **视觉 Token 数精确锁定**：每条请求的 `prompt_tokens` 必须与 Golden 完全相等，彻底堵死偷降分辨率、丢帧、裁 patch 的作弊路径。
   - **Token + Logprob 联合校验**：校验 `tok_match`、`lp_mae`、首 token `lp0_max`（对 ViT 数值误差极度敏感）以及 step-0 `top_logprobs` 重合率。
4. **开箱即用的确定性合成媒体**：内置纯 Python 确定性多尺度几何/网格/棋盘格 PNG 与动态 MP4 生成器，无需额外准备测试图片即可启动；也支持在 workload JSON 中直接填写本地真实 `image`/`video`/`audio` 路径。

## 快速开始

### 1. 准备分支与环境变量
在目标 NPU / GPU / MLU 容器内基于上游 `main` 切出独立实验分支（工作区保持干净）：

```bash
git checkout -b rsi/vlm-qwen3-perf
export XLLM_VLM_MODEL=/path/to/Qwen3-VL
```

> 如需修改并行度（`tp_size`/`dp_size`/`cp_size`）、分辨率或真实测试媒体路径，**请在执行 `baseline` 前**修改对应 workload JSON。

### 2. 离线自检（无需 GPU/NPU）

```bash
python3 tools/rsi_vlm/eval.py selftest
```

### 3. 冻结 Golden 基线（仅执行一次）

```bash
python3 tools/rsi_vlm/eval.py baseline --config tools/rsi_vlm/workloads/qwen3_vl_prefill.json
```

该步骤会生成：
- `tools/rsi_vlm/.state/<workload>/inputs/`（冻结的确定性输入媒体）
- `tools/rsi_vlm/.state/<workload>/baseline/golden.json` 与 `manifest.json`
- `tools/rsi_vlm/results_<workload>.tsv` 第 `0` 行基线记录

### 4. 启动 Agent 自主 RSI 循环
将 `tools/rsi_vlm/program.md` 作为提示词交给编码 Agent（如 Claude Code、Codex 或 Antigravity `/goal`）：

> 请阅读并严格遵循 `tools/rsi_vlm/program.md`，以 `tools/rsi_vlm/workloads/qwen3_vl_prefill.json` 为目标配置持续执行 VLM 性能优化循环。

手工验证单轮优化（纯 Python 模型改动可加 `--python-only` 跳过 CMake/Ninja 秒级同步；可选 `--max-iters N` 设置迭代上限）：

```bash
python3 tools/rsi_vlm/eval.py run \
  --config tools/rsi_vlm/workloads/qwen3_vl_python_e2e.json \
  --python-only \
  --hypothesis "hoist static vision rotary embedding tables across forward calls"
```

## 适配其他 VLM 模型

- **任意已注册的 xLLM VLM**（如 `qwen2_5_vl`、`qwen2_vl`、`glm4v`、`minicpmv`、`mistral3`、`kimi_k25`、`oxygenvlm`、`qwen3_omni_moe` 等）：复制任意 `workloads/*.json`，修改 `constraints.allowed_model_types`、`engine.model_impl`（`native` 或 `python`）及 `requests` 即可。
- **在线服务 / Server 专属参数**（如 `--enable_mm_encoder_dp`、并发 batching、流式 TTFT）：参考 `workloads/qwen3_vl_http_serving.json`，设置 `"runner": "xllm_vlm_http"`。
- **单模块 ViT / Processor Tensor Replay**：参考 `workloads/template_custom_vlm.json`，设置 `"runner": "custom_cmd"` 与 `"modality": "tensor"`，输出 `.pt` 张量自动走 Cosine / MAE / Relative-L2 门禁。
