# xLLM DiT Minimal RSI Framework (`tools/rsi_dit`)

面向 xLLM 通用 DiT（Diffusion Transformer）模型的极简 Autoresearch 风格性能自演进（RSI）框架，内置 `MiniMax-H3` 与 `MiniMax-H3-Image` 开箱配置，并可通过 JSON 无缝扩展至任意 DiT Pipeline 或单模块 Latent Replay。

## 目录结构

```text
tools/rsi_dit/
├── eval.py                          # 不可变评测器（防篡改哈希门禁 + 增量编译 + 进程组隔离测速 + 精度门禁 + TSV 账本）
├── program.md                       # 单 Agent 自主循环协议与 DiT / MiniMax-H3 优化手册
└── workloads/
    ├── minimax_h3.json              # MiniMax-H3 音视频生成 (MiniMaxH3ModularPipeline) 负载与门禁
    ├── minimax_h3_image.json        # MiniMax-H3-Image 图像生成 (MiniMaxH3ImagePipeline) 负载与门禁
    └── template_custom_dit.json     # 自定义命令 / 模块级 Tensor (.pt) Replay 扩展模板
```

## 快速开始（以 MiniMax-H3 为例）

### 1. 准备分支与首次全量编译
在目标 NPU / GPU / MLU 容器内切出独立实验分支（确保工作区干净），并确保已完成过一次开发态构建：

```bash
git checkout -b rsi/minimax-h3-perf
export XLLM_DIT_MODEL=/path/to/MiniMax-H3
```

> 如需调整并行度（`sp_size` / `vae_size` / `text_encoder_tp_size`）或分辨率/步数，**请在执行 `baseline` 前**修改 `tools/rsi_dit/workloads/minimax_h3.json`。一旦冻结基线，`eval.py` 会锁定 `eval.py`、配置 JSON 与 Golden 输出的 SHA256。

### 2. 冻结 Golden 基线（仅执行一次）

```bash
python3 tools/rsi_dit/eval.py baseline --config tools/rsi_dit/workloads/minimax_h3.json
```

该步骤会生成：
- `.state/minimax_h3/baseline/golden.mp4` 与 `manifest.json`（锁定哈希与基线 `P50_MS`）
- `results_minimax_h3.tsv` 第 `0` 行基线记录

### 3. 启动 Agent 自主 RSI 循环
将 `tools/rsi_dit/program.md` 作为提示词交给编码 Agent（如 Claude Code、Codex 或 Antigravity `/goal`）：

> 请阅读并严格遵循 `tools/rsi_dit/program.md`，以 `tools/rsi_dit/workloads/minimax_h3.json` 为目标配置持续执行 DiT 性能优化循环。

你也可以在手工验证某个优化点时直接调用单轮评测：

```bash
python3 tools/rsi_dit/eval.py run \
  --config tools/rsi_dit/workloads/minimax_h3.json \
  --hypothesis "hoist step-invariant timestep layout buffer"
```

## 适配其他 DiT 模型或单模块评测

- **任意已注册的 xLLM 图像/视频 DiT 模型**（如 `QwenImage21Pipeline`、`QwenImageEditPlusPipeline`、`Flux2Pipeline`、`JoyOV2Pipeline`、`WanImageToVideoPipeline` 等）：复制 `workloads/minimax_h3_image.json` 或 `minimax_h3.json`，设置 `"runner": "xllm_dit"` 与 `"modality": "image" | "video"` 即可，`eval.py` 直接驱动底层 `xllm_export.DiTMaster`。
- **单模块 Latent Replay / 多机或自定义压测脚本**：参考 `workloads/template_custom_dit.json`，设置 `"runner": "custom_cmd"`；若输出为中间 Latent / Hidden States（`.pt`），将 `"modality"` 设为 `"tensor"`，`eval.py` 会自动执行 Tensor Cosine / MAE / Relative-L2 精度门禁。
