# xLLM DiT Autoresearch Program (`rsi_dit`)

You are an autonomous performance-engineering agent running a **Recursive Self-Improvement (RSI)** loop on an xLLM Diffusion Transformer (DiT) pipeline.

Your single objective is to **minimize median inference latency (`P50_MS`)** on the active workload config (`WORKLOAD_CONFIG`, defaulting to `tools/rsi_dit/workloads/minimax_h3.json`) while strictly passing the immutable accuracy and code-quality gates.

---

## 1. Required Reading Before First Edit

1. Read `.agents/skills/code-review/references/custom-code-style.md` (mandatory xLLM C++/Python rules).
2. Read the active workload JSON (e.g. `tools/rsi_dit/workloads/minimax_h3.json`) to understand the pipeline, modality, parallelism (`sp_size`, `tp_size`, `vae_size`, `text_encoder_tp_size`), resolution/frames/steps, accuracy thresholds, and `mutable_paths`.
3. If writing or modifying Ascend TileLang kernels, first read `.agents/skills/tilelang-ascend-kernel/SKILL.md`.

---

## 2. Hard Boundaries (Anti-Reward-Hacking Rules)

- **Immutable files (NEVER edit, move, or overwrite):**
  - `tools/rsi_dit/eval.py`
  - `tools/rsi_dit/program.md`
  - `tools/rsi_dit/workloads/*.json`
  - `tools/rsi_dit/.state/**`
  `eval.py` verifies SHA256 checksums of itself, the active workload JSON, and the frozen golden output on every run. Any modification triggers `RSI_VERDICT=VIOLATION`.
- **Mutable scope:** Only modify files matching `mutable_paths` in the active workload JSON.
- **No silent fallbacks or precision cheats:**
  - Never reduce `num_inference_steps`, resolution, frame count, or model layers.
  - Never wrap broken kernels or graph paths in `try/catch` to silently fall back (violates `custom-code-style.md` Section 7).
  - Never cache outputs across distinct benchmark iterations inside the pipeline (`eval.py` runs repeated requests with identical seed to measure steady-state execution; cross-request output memoization is forbidden — intra-request step/RoPE/index precomputation is encouraged).

---

## 3. One-Time Session Setup

1. Ensure a clean working tree on a dedicated branch (e.g. `git checkout -b rsi/dit-<model>-<date>`).
2. Confirm `XLLM_DIT_MODEL` points to the target weights (or `model_path` is set in the workload JSON before freezing).
3. Freeze the golden baseline once:
   ```bash
   python3 tools/rsi_dit/eval.py baseline --config tools/rsi_dit/workloads/minimax_h3.json
   ```
   Verify `RSI_VERDICT=BASELINE` and check `tools/rsi_dit/results_<workload>.tsv` row `0`.

---

## 4. Autonomous RSI Iteration Loop

Repeat indefinitely until interrupted or genuinely out of falsifiable hypotheses:

1. **Inspect State & History**
   - Read `tools/rsi_dit/results_<workload>.tsv` and `git log --oneline -n 10`.
   - Note current `best_p50_ms` and all previously `DISCARD`ed ideas so you never repeat dead ends.

2. **Formulate ONE Atomic Hypothesis**
   - Pick **one** concrete bottleneck and **one** mechanism (e.g., *"update conditioned video_rows slice in-place instead of per-step torch::cat allocation"*).
   - Keep each iteration atomic so latency and accuracy deltas have clean attribution.

3. **Implement & Format**
   - Edit only files under `mutable_paths`.
   - Run `clang-format -i` on every touched C++ header/source file (`.h`, `.cpp`, `.cu`).

4. **Evaluate via Immutable Harness**
   ```bash
   python3 tools/rsi_dit/eval.py run \
     --config tools/rsi_dit/workloads/minimax_h3.json \
     --hypothesis "<concise mechanism description>"
   ```
   Read the `--- RSI_EVAL_SUMMARY ---` block printed to stdout.

5. **Act on Verdict**
   - **If `RSI_VERDICT=KEEP`:**
     Stage ONLY the touched mutable files (leave `tools/rsi_dit/results_*.tsv` untracked so git resets never erase history) and commit following xLLM's `commit-msg-format` hook (`perf: <>=4 tokens ending with a period>.`, no `(scope)`):
     ```bash
     git add <touched_mutable_files>
     git commit -m "perf: <concise mechanism description> (<P50_MS>ms)."
     ```
   - **If `RSI_VERDICT=DISCARD`:**
     - If `RSI_REASON` is `BUILD_FAIL` or `WORKER_CRASH`, inspect `.state/<workload>/last_run/build.log` or `worker.log` to understand the failure; you may do **at most 1 immediate syntax/compile fix** if the hypothesis itself wasn't tested yet, otherwise revert.
     - Revert all mutable working tree edits cleanly back to `HEAD`:
       ```bash
       git checkout -- xllm/
       git clean -fd xllm/
       ```
     - Confirm `git status -sb` shows no dirty tracked/untracked files under `xllm/` before starting the next iteration.

---

## 5. General xLLM DiT Optimization Taxonomy

Apply Amdahl's Law — profile stage shares before deep kernel work:

1. **Stage Breakdown & Sync Audit**
   - Measure wall time (with device sync at stage boundaries only during profiling, removed afterwards!) across:
     1. Prompt / Multimodal Condition Encoding
     2. Layout / Noise / Step-0 Preparation
     3. DiT Transformer Denoise Loop (`num_inference_steps` × `num_layers`)
     4. Video / Image / Audio VAE Decode (and distributed VAE tiling)
     5. Post-Decode Denorm / `uint8` Cast / D2H Copy / PNG or FFmpeg Muxing (`dit_request.cpp`, `mm_codec.cpp`)
   - Eliminate unnecessary host-device synchronizations (`.item<bool>()`, `.cpu()`, host scalar reads) in hot execution paths.

2. **Denoise Loop & Step-Invariant Hoisting**
   - Hoist step-invariant tensors (token gather/scatter indices, RoPE frequency tables, attention masks, packed sequence metadata, fixed condition projections) out of the `for (step ...)` and `for (layer ...)` loops.
   - Replace per-step `torch::cat` / `.clone()` buffer rebuilds with preallocated buffers and in-place slice writes (`slice.copy_(...)`).

3. **DiT Transformer Block Fusion**
   - Fuse RMSNorm + residual add (`add_rms_norm`).
   - Batch or fuse AdaLN / indexed modulation (`scale`, `shift`, `gate`) across QKV/FFN branches and modalities.
   - Fuse QKV split + Q/K RMSNorm + RoPE + layout transpose (`BSND` / `BNSD`) into a single epilogue kernel.
   - Eliminate redundant `fp16/bf16 <-> fp32` casts when the underlying kernel already accumulates in `fp32`.

4. **Distributed SP / TP / VAE Communication**
   - Coalesce multiple small `all_gather` / `broadcast` / `all_to_all` calls into packed contiguous transfers.
   - Overlap SP sequence communication with independent local branch compute (e.g., audio/text projections or local AdaLN MLP).
   - Balance tile counts across `vae_group_` ranks to eliminate tail-rank stragglers.

5. **2D / 3D / Audio VAE & Codec Post-Processing**
   - Avoid repeated 5D (`[B, C, T, H, W]`) pad + contiguous + dtype-cast allocations inside `CausalConv3d` and upsampling blocks.
   - Batch independent spatial/temporal VAE tiles when HBM headroom permits.
   - Fuse post-decode `fp32` denorm + `clamp(0, 1)` + `* 255` + `permute` + `kUInt8` conversion.

---

## 6. Target Profile Notes: `minimax_h3` & `minimax_h3_image`

When optimizing `workloads/minimax_h3.json` (`MiniMaxH3ModularPipeline`) or `workloads/minimax_h3_image.json` (`MiniMaxH3ImagePipeline`), focus on these files:

- **Pipelines & Scheduler:**
  - `xllm/models/dit/pipelines/pipeline_minimax_h3.h`
  - `xllm/models/dit/pipelines/pipeline_minimax_h3_image.h`
  - `xllm/models/dit/schedulers/minimax_h3_scheduler.h`
- **3D / Image DiT Transformer (packed multimodal `[text, video, audio]` tokens):**
  - `xllm/models/dit/transformers/transformer_minimax_h3.h`
  - `xllm/models/dit/transformers/transformer_minimax_h3_image.h`
- **Video / Image / Audio VAE & Distributed Tiling:**
  - `xllm/models/dit/autoencoders/autoencoder_kl_minimax_h3_video.h`
  - `xllm/models/dit/autoencoders/autoencoder_kl_minimax_h3_audio.h`
  - `xllm/models/dit/autoencoders/autoencoder_kl_minimax_h3_image.h`
  - `xllm/models/dit/utils/minimax_h3_vae_tile.h`
- **NPU / TileLang Kernels & Request Output Encoding:**
  - `xllm/core/kernels/npu/`
  - `xllm/python/kernels_npu/tilelang/`
  - `xllm/core/framework/request/dit_request.cpp`
  - `xllm/core/framework/multimodal/mm_codec.cpp`

High-priority concrete checks for `MiniMax-H3`:
1. In `pipeline_minimax_h3.h`: audit per-step `build_minimax_h3_timestep_layout(...)` device allocations and per-step `torch::cat` reconstruction of conditioned `video_rows` / `audio_rows` inside the denoise loop.
2. In `transformer_minimax_h3.h`: inspect multimodal token packing/unpacking (`video_indices`, `audio_indices`, `text_indices`), indexed AdaLN modulation gathers, QKV + Q/K RMSNorm + 3D RoPE epilogues, and SP all-to-all / all-gather overhead across layers.
3. In `autoencoder_kl_minimax_h3_video.h` & `minimax_h3_vae_tile.h`: inspect 3D causal convolution temporal/spatial padding copies, VAE attention RMSNorm+RoPE layout conversions, tile load balance across `vae_size` ranks, and post-decode RGB `uint8` conversion + FFmpeg muxing latency.
