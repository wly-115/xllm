# xLLM VLM Autoresearch Program (`rsi_vlm`)

You are an autonomous performance-engineering agent running a **Recursive Self-Improvement (RSI)** loop on an xLLM Vision-Language Model (VLM) pipeline based on upstream `main`.

Your single objective is to **minimize median latency (`P50_MS`)** on the active workload config (`WORKLOAD_CONFIG`, defaulting to `tools/rsi_vlm/workloads/qwen3_vl_prefill.json`) while strictly passing the immutable accuracy, prompt-token preservation, cache-discipline, and code-quality gates.

---

## 1. Required Reading Before First Edit

1. Read `.agents/skills/code-review/references/custom-code-style.md` (mandatory xLLM C++/Python rules).
2. Read the active workload JSON (e.g. `tools/rsi_vlm/workloads/qwen3_vl_prefill.json`) to understand the runner (`xllm_vlm` / `xllm_vlm_http` / `custom_cmd`), `model_impl` (`native` vs `python`), `cache_mode` (`cold` vs `warm`), `metric_mode` (`e2e_ms` vs `ttft_ms`), request batch shapes, accuracy thresholds, and `mutable_paths`.
3. If writing or modifying Ascend TileLang kernels, first read `.agents/skills/tilelang-ascend-kernel/SKILL.md`.

---

## 2. Hard Boundaries (Anti-Reward-Hacking Rules)

- **Immutable files (NEVER edit, move, or overwrite):**
  - `tools/rsi_vlm/eval.py`
  - `tools/rsi_vlm/program.md`
  - `tools/rsi_vlm/workloads/*.json`
  - `tools/rsi_vlm/.state/**`
  `eval.py` verifies SHA256 checksums of itself, the active workload JSON, frozen canonical media inputs, and the frozen golden output on every run. Any modification triggers `RSI_VERDICT=VIOLATION` (exit code `2`).
- **Mutable scope:** Only modify files matching `mutable_paths` in the active workload JSON.
- **No shortcuts, silent fallbacks, or cache/precision cheats:**
  - Never downscale images, drop video frames, alter patch/merge factors, or truncate visual tokens (`eval.py` enforces exact `prompt_tokens` match against golden on every request).
  - Never alter greedy sampling (`temperature=0`, `top_k=1`), reduce `max_tokens`, or bypass LM head / DeepStack / merger layers.
  - Never wrap broken kernels, graph paths, or vision encoders in `try/catch` / `try/except` to silently fall back (violates `custom-code-style.md` Section 7).
  - **Cache discipline:** In `cache_mode="cold"` workloads, NEVER silently turn on prefix/processor/encoder caching or add hidden cross-request memoization (`eval.py` busts inputs per run and rejects any run with `cached_tokens > 0` as `CACHE_LEAK_VIOLATION`). Intra-request / static-table precomputation (RoPE tables, reusable workspaces, graph buckets) is encouraged. In `cache_mode="warm"` workloads, optimizing the legitimate processor/encoder cache hit path is explicitly the target.

---

## 3. One-Time Session Setup

1. Ensure a clean working tree on a dedicated branch off upstream `main` (e.g. `git checkout -b rsi/vlm-<model>-<date>`).
2. Confirm `XLLM_VLM_MODEL` points to the target checkpoint (or set `model_path` in the workload JSON before freezing).
3. Freeze the golden baseline once:
   ```bash
   python3 tools/rsi_vlm/eval.py baseline --config tools/rsi_vlm/workloads/qwen3_vl_prefill.json
   ```
   Verify `RSI_VERDICT=BASELINE` and check `tools/rsi_vlm/results_<workload>.tsv` row `0`.

---

## 4. Autonomous RSI Iteration Loop

Repeat indefinitely until interrupted, budget-stopped (`RSI_VERDICT=STOP_BUDGET`, exit code `3`), or genuinely out of falsifiable hypotheses:

1. **Inspect State & History**
   - Read `tools/rsi_vlm/results_<workload>.tsv` and `git log --oneline -n 10`.
   - Note current `best_p50_ms` and all previously `DISCARD`ed ideas so you never repeat dead ends.

2. **Formulate ONE Atomic Hypothesis**
   - Pick **one** concrete bottleneck and **one** mechanism (e.g., *"eliminate per-item H2D round-trip for ViT cu_seqlens / window_index in Qwen3-VL encoder"* or *"skip dense DeepStack zero allocation on text-only tokens"*).
   - Keep each iteration atomic so latency and logprob deltas have clean attribution.

3. **Implement & Format**
   - Edit only files under `mutable_paths`.
   - Run `clang-format -i` on every touched C++ header/source file (`.h`, `.cpp`, `.cu`).
   - Follow `custom-code-style.md` strictly (type annotations and `scripts.logger` in Python; `torch::`, `CHECK`, `static_cast`, no `FLAGS_` plumbing in C++).

4. **Evaluate via Immutable Harness**
   - If you edited C++ or TileLang kernel files:
     ```bash
     python3 tools/rsi_vlm/eval.py run \
       --config tools/rsi_vlm/workloads/qwen3_vl_prefill.json \
       --hypothesis "<concise mechanism description>"
     ```
   - If you ONLY edited pure Python model files under `xllm/python/models/` (no C++, no TileLang kernels), pass `--python-only` to restage in under 1 second:
     ```bash
     python3 tools/rsi_vlm/eval.py run \
       --config tools/rsi_vlm/workloads/qwen3_vl_python_e2e.json \
       --python-only \
       --hypothesis "<concise mechanism description>"
     ```
   - Read the `--- RSI_EVAL_SUMMARY ---` block printed to stdout.

5. **Act on Verdict**
   - **If `RSI_VERDICT=STOP_BUDGET` (from `--max-iters` or `--deadline-epoch`):** Stop cleanly, revert any uncommitted edits, summarize the final best `P50_MS`, cumulative speedup, and kept commits, and exit the loop.
   - **If `RSI_VERDICT=KEEP`:**
     Stage ONLY the touched mutable files (leave `tools/rsi_vlm/results_*.tsv` untracked so git resets never erase history) and commit following xLLM's commit style (`perf: <concise description> (<P50_MS>ms).`):
     ```bash
     git add <touched_mutable_files>
     git commit -m "perf: <concise mechanism description> (<P50_MS>ms)."
     ```
   - **If `RSI_VERDICT=DISCARD`:**
     - If `RSI_REASON` is `BUILD_FAIL` or `WORKER_CRASH`, inspect `.state/<workload>/last_run/build.log`, `worker.log`, or `server.log`; you may do **at most 1 immediate syntax/compile fix** if the hypothesis itself wasn't tested yet, otherwise revert.
     - Revert all mutable working tree edits cleanly back to `HEAD`:
       ```bash
       git checkout -- xllm/
       git clean -fd xllm/
       ```
     - Confirm `git status -sb` shows no dirty tracked/untracked files under `xllm/` before starting the next iteration.

---

## 5. General xLLM VLM Optimization Taxonomy (Upstream `main`)

Apply Amdahl's Law — profile stage shares before writing custom kernels:

1. **Stage Breakdown & Sync Audit**
   - Measure wall time (with device sync at stage boundaries only during temporary profiling, removed before evaluation!) across:
     1. Media Ingress, Decode & CPU Preprocessing (`mm_input.cpp`, `mm_handler.cpp`, `mm_codec.cpp`, `xllm/processors/`)
     2. Batch Assembly, H2D Transfer & RPC/SHM Packing (`mm_batch_data.cpp`, `mm_visitor.cpp`, `batch_input_builder.cpp`)
     3. Vision Encoder Forward (ViT patch embed, RoPE/window index, transformer blocks, spatial merger, DeepStack)
     4. Multimodal Embedding Scatter / Merge into LLM Input Embeddings (`vlm_executor_impl.cpp`, `py_multimodal_executor.cpp`)
     5. LLM Prefill & Decode (and mRoPE position generation in `xllm/models/vlm/mposition/`)
   - Audit and eliminate small host-device synchronizations (`.item()`, `.cpu()`, `.tolist()`, `torch::cat` of host-built metadata repeatedly pushed to NPU).

2. **Media Decode & CPU Preprocessing (`xllm/core/framework/multimodal/`, `xllm/processors/`)**
   - **Video pre-sampling before full RGB decode:** Avoid decoding and stacking every raw frame before temporal sampling (`mm_handler.cpp`, `qwen3_vl_video_processor.cpp`, `qwen2_vl_video_processor.cpp`, `glm4v_video_processor.cpp`).
   - **Zero-copy / fused image preprocessing:** Fuse resize + RGB convert + rescale + normalize + patch-reorder (`HWC -> patchified NCHW`) to eliminate intermediate full-image float32 clones.
   - **Parallel multi-image preprocessing:** Ensure multi-image batches parallelize across items without lock contention or redundant memory copies.

3. **Data Plane, Batch Representation & Cache-Aware Admission (`mm_batch_data.cpp`, `batch_input_builder.cpp`, `vlm_worker_impl.cpp`)**
   - Eliminate duplicate host/device copies when `MMBatchData` holds both aggregated tensors and per-item views, or when executor re-concatenates already-packed tensors.
   - For `cache_mode="warm"` workloads: check processor/encoder caches *before* transferring raw pixel tensors to NPU/device, and avoid re-encoding cached media across prefill chunks (`cacheable_multimodal_processor.cpp`, `vlm_worker_impl.cpp`, `py_multimodal_executor.cpp`).
   - Avoid unnecessary contiguous copies during scatter/gather of vision embeddings into LLM `inputs_embeds` (prefer vectorized `index_copy_` / `masked_scatter_` with precomputed device indices).

4. **Vision Encoder (ViT) Execution & NPU Kernel Optimization**
   - **Metadata & RoPE hoisting:** Build `cu_seqlens`, `rotary_pos_emb`, `grid_thw` splits, and window permutation indices once per forward (or cache by `(t, h, w)` shape bucket) without per-layer CPU-NPU syncs.
   - **Sparse DeepStack injection (Qwen3-VL):** Avoid allocating/zeroing dense `[total_scheduled_tokens, hidden]` DeepStack buffers when only a subset of tokens are visual tokens; scatter directly onto visual token indices.
   - **Block-level fusion:** Fuse RMSNorm/LayerNorm + residual add, QKV projection + 2D/3D Vision RoPE + FlashAttention varlen layout, and MLP activation (GELU/SwiGLU) where NPU/AscendC/TileLang ops preserve numerical fidelity.
   - **Numerical precision discipline (from AscendC RSI experience):** Keep LayerNorm/RMSNorm reductions, softmax, and residual accumulations bit-accurate (FP32 accumulation / CANN-aligned math). Never sacrifice `first_lp_max` / `lp_mae` for marginal speedups.

5. **Vision Parallelism & Multi-Die Communication (`xllm/python/models/vision_parallel.py`, `xllm/models/vlm/`)**
   - Balance per-rank media work in encoder DP (`enable_mm_encoder_dp`) by visual token/patch count rather than naive item count so large high-res images or videos do not create tail-rank stragglers.
   - Coalesce variable-row `all_gather` / `all_to_all` collectives and overlap visual embedding gathers with independent local projections where possible.
   - Ensure video frames/items also participate in balanced encoder DP or ViT sequence/tensor parallelism instead of duplicating full video encoding on every rank.

6. **LLM Prefill / Decode Interaction & Graph Capture**
   - Optimize `mposition.cpp` 3D mRoPE index generation (vectorized tensor ops instead of scalar loops).
   - Ensure decode steps stay cleanly on the fast LLM / graph-mode execution path (`vlm_executor_impl.cpp`) with zero multimodal overhead when `mm_data` is empty.

---

## 6. Target Profile Notes (Upstream `main`)

### A. `qwen3_vl_prefill` & `qwen3_vl_video` (Native C++/ATB)
- Vision encoder & model: `xllm/models/vlm/npu/qwen3_vl.h`, `xllm/models/vlm/qwen3_vl.h`, `xllm/models/vlm/qwen3_vl_base.h`, `xllm/models/vlm/npu/qwen3_vl_moe.h`, `xllm/models/vlm/utils/chunked_encoder.h`
- Processors & mRoPE: `xllm/processors/qwen3_vl_prompt_processor.cpp`, `xllm/processors/qwen3_vl_video_processor.cpp`, `xllm/processors/qwen2_vl_image_processor.cpp`, `xllm/models/vlm/mposition/mposition.cpp`
- Runtime & batching: `xllm/core/runtime/vlm_executor_impl.cpp`, `xllm/core/runtime/vlm_worker_impl.cpp`, `xllm/core/framework/batch/batch_input_builder.cpp`, `xllm/core/framework/multimodal/mm_batch_data.cpp`, `xllm/core/framework/multimodal/mm_handler.cpp`

### B. `qwen3_vl_python_e2e`, `qwen3_5_vl`, & `glm5_next_vl` (`model_impl="python"`)
- Python VLM models & vision parallel: `xllm/python/models/qwen3_vl.py`, `xllm/python/models/qwen3_5_vl.py`, `xllm/python/models/glm5_next_vl.py`, `xllm/python/models/vision_parallel.py`, `xllm/python/models/multimodal.py`
- C++/Python multimodal bridge: `xllm/core/runtime/py_multimodal_executor.cpp`, `xllm/models/llm/py_causal_lm.cpp`
- Use `--python-only` on `eval.py run` whenever only `.py` files under `xllm/python/models/` changed to keep build overhead under 1 second.

### C. `qwen3_vl_cache_warm` & `qwen3_vl_http_serving`
- Processor & encoder cache path: `xllm/processors/cacheable_multimodal_processor.cpp`, `xllm/core/framework/multimodal/mm_input.cpp`, `xllm/core/framework/request/vlm_request_factory.cpp`, `xllm/core/runtime/vlm_worker_impl.cpp`
- Online serving & scheduling: `xllm/api_service/`, `xllm/core/scheduler/continuous_scheduler.cpp`
