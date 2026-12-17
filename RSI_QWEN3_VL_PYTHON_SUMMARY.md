# Qwen3-VL Python Direct NPU Performance Optimization Report (RSI Rounds 1 & 2)

- **Repository**: `/export/home/wangyunlong.115/workspace/xllm-rsi-qwen3vl-python`
- **Branch**: `rsi/qwen3-vl-python-20261215` (base tag `upstream-main` at `origin/main` `314ea76553`, benchmark commit `3abfc84`, Round 1 end `a0c1e34`, final `HEAD` `258809e`)
- **Container & Hardware**: `wyl-xllm-v11` on server `100`, 4x Ascend 910B (`Ascend910_9382`, primary `ASCEND_RT_VISIBLE_DEVICES=10,11,12,13`, fallback idle `12,13,14,15` after chips `10,11` were claimed externally near end of Round 2), CANN `9.0.0`, Python `3.11.15`
- **Workload & Immutable Gate**: `tools/rsi_vlm/workloads/qwen3_vl_python_npu_direct.json` driving `tools/rsi_vlm/bench_qwen3_vl_python_npu.py` with real `/mnt/cfs/9n-das-admin/llm_models/Qwen3-VL-8B-Instruct` weights across 4 deterministic scenarios (`hd_image`, `skew_multi_image`, `balanced_multi_image`, `video_clips` — ViT encoding + multimodal/DeepStack merge + LLM prefill + 3-step decode)
- **Accuracy Gate**: `min_tensor_cosine >= 0.9995`, `max_tensor_mae <= 0.01`, `max_tensor_rel_l2 <= 0.02` across all saved ViT main embeddings, DeepStack features, prefill logits, and decode logits
- **Time Budgets**:
  - **Round 1**: `2026-12-15 04:09:40 CST` – `08:39:40 CST` (4h30m, Iters 0–22, `1316.00 ms -> 584.64 ms`, `2.2509x`)
  - **Round 2**: `2026-12-15 10:32:57 CST` – `13:32:57 CST` (`deadline_epoch=1797312777`, 3h00m, Iters 23–47, `584.64 ms -> 545.33 ms`, `2.4132x`, cleanly stopped with `RSI_VERDICT=STOP_BUDGET`)

---

## 1. End-to-End Summary

| Metric | Golden Baseline (`3abfc84`, Iter 0) | Round 1 Best (`a0c1e34`, Iter 22) | Round 2 Final (`258809e`, Iter 39) | Total Improvement |
| --- | --- | --- | --- | --- |
| **Median Latency (`P50_MS`)** | `1316.00 ms` | `584.64 ms` (`2.2509x`) | **`545.33 ms`** | **`-770.67 ms` (`-58.56%`)** |
| **End-to-End Speedup** | `1.0000x` | `2.2509x` | **`2.4132x`** | **`2.41x` faster** |
| **Round 2 Additional Gain** | - | `584.64 ms` | **`545.33 ms`** | **`-39.31 ms` (`-6.72%` on top of R1)** |
| **Accuracy vs Golden `.pt`** | `cos=1.000000`, `mae=0.000000`, `rel_l2=0.000000` | `EXACT_MATCH=true` | **`cos=1.000000`, `mae=0.000000`, `rel_l2=0.000000`** | **`EXACT_MATCH=true` (18/18 KEEPs bit-exact!)** |

### Stage Breakdown Evolution (Synchronized `--profile-stages` Pass)

| Stage (4-scenario total) | Round 1 Final (`a0c1e34`, `P50=584.64ms`) | Round 2 Final (`258809e`, `P50=545.33ms`) | Round 2 Delta |
| --- | --- | --- | --- |
| **`vit`** | `225.20 ms` | **`194.42 ms`** | **`-30.78 ms` (`-13.67%`)** |
| **`merge`** | `9.67 ms` | **`2.92 ms`** | **`-6.75 ms` (`-69.80%`)** |
| **`prefill`** | `287.12 ms` | **`272.99 ms`** | **`-14.13 ms` (`-4.92%`)** |
| **`decode` (12 steps total)** | `98.22 ms` | **`98.09 ms`** (unprofiled steady-state ~90.6 ms) | `-0.13 ms` (profiled) / `-3.4 ms` (steady-state) |

### Per-Scenario Breakdown at Final `HEAD` (`258809e`)

- Unprofiled end-to-end runs: `[545.33, 545.07, 545.53, 544.68, 545.82] ms` (**`P50 = 545.33 ms`**)
- `STAGE[hd_image]`: `vit=54.86ms`, `merge=0.66ms`, `prefill=61.59ms`, `decode3=24.16ms` (`sum=141.26ms`)
- `STAGE[skew_multi_image]`: `vit=59.98ms`, `merge=0.88ms`, `prefill=66.77ms`, `decode3=24.50ms` (`sum=152.13ms`)
- `STAGE[balanced_multi_image]`: `vit=28.10ms`, `merge=0.63ms`, `prefill=61.40ms`, `decode3=24.02ms` (`sum=114.15ms`)
- `STAGE[video_clips]`: `vit=51.49ms`, `merge=0.74ms`, `prefill=83.23ms`, `decode3=25.42ms` (`sum=160.88ms`)

---

## 2. All 18 KEEP Commits (`upstream-main..HEAD`)

Every single KEEP commit passed the immutable accuracy gate with **`EXACT_MATCH=true`** (`cos=1.000000`, `mae=0.000000`, `rel_l2=0.000000`):

| Round | Iter | Commit | `P50_MS` | Step Gain | Cumulative Speedup | Summary of Optimization |
| --- | --- | --- | --- | --- | --- | --- |
| Base | 0 | `3abfc84` | `1316.00` | - | `1.0000x` | Baseline benchmark (`bench_qwen3_vl_python_npu.py`) & immutable workload gate |
| R1 | 2 | `bbfd4a8` | `1047.39` | `+20.41%` | `1.2565x` | ViT head-sharded QKV + `vision_fusion_attention` across TP ranks (`4` heads/rank), `all_gather_into_tensor`, host `actual_seq` reuse |
| R1 | 4 | `3b0ec25` | `1021.51` | `+2.47%` | `1.2883x` | ViT `_geom_cache` keyed by geometry, packed QK rotary, `FRACTAL_NZ` weights on ViT linears, `npu_gelu(approximate="tanh")` |
| R1 | 5 | `e4c8932` | `979.06` | `+4.16%` | `1.3442x` | Cast LLM `qkv_proj`, `gate_up_proj`, and `lm_head` weights to `FRACTAL_NZ` |
| R1 | 6 | `4e09608` | `755.22` | `+22.86%` | `1.7425x` | Self-contained `NPUGraph` capture & replay (`_SelfDecodeGraphEntry`, `_run_decode_graph`) for LLM decode |
| R1 | 8 | `75dc50e` | `708.29` | `+6.21%` | `1.8580x` | Vectorized 3D interleaved mRoPE pre-gather + fused Triton `split_qkv_rmsnorm_rope` in LLM prefill |
| R1 | 9 | `b1b907b` | `694.88` | `+1.89%` | `1.8939x` | Fused Triton `vision_qkv_rotary_pad` (`xllm/python/kernels_npu/triton/vision_rotary_pad.py`) eliminating ViT QK copies and 3x `F.pad` |
| R1 | 14 | `4ec149f` | `690.17` | `+0.68%` | `1.9068x` | Triton `gather_interleaved_mrope`, sequential prefill `split_qkv`, Triton `merge_multimodal_deepstack3`, `M=1` `all_gather_into_tensor` in `compute_logits` |
| R1 | 17 | `17bfde2` | `601.76` | `+12.81%` | `2.1869x` | Sequence-parallel (`S/4`) ViT `norm2 + MLP` across TP ranks + dual-stream async ViT DeepStack merger overlap (`_ds_stream`) |
| R1 | 18 | `7460c3a` | `592.17` | `+1.59%` | `2.2223x` | Full-block ViT SP4 (`norm1 + qkv_nd` on `S/4` + `all_to_all_single` QKV, `4` token gathers at DeepStack/final layers only), `_embed_tokens_fast`, in-place DeepStack residual add |
| R1 | 19 | `7b26421` | `587.85` | `+0.73%` | `2.2387x` | `vision_rotary_pad` 128-wide V store with `block_s=48`, ViT pre-bound `npu_gelu`, in-place SP4 residuals, skip redundant `.contiguous()`, skip unused decode `static_res.clone()` |
| R1 | 22 | `a0c1e34` | `584.64` | `+0.55%` | `2.2509x` | 1-core `M=1` Triton decode `split_qkv_rmsnorm_rope`, native `torch_npu.npu_swiglu`/`npu_add_rms_norm`/`npu_rms_norm`, ViT SP4 scratch buffer reuse, in-place `pos_embeds`, 1D `block_table` copy |
| **R2** | **29** | **`89c547e`** | **`574.18`** | **`+1.79%`** | **`2.2920x`** | **ViT SP4 `all_to_all_single` + bit-exact `+16`-row-aligned `S/4` `blk.attn.proj` (`2304->2320`, `2496->2512`), eliminating Cube Split-K drift while cutting `proj` comm & GEMM by 4x** |
| **R2** | **30** | **`37eb319`** | **`570.85`** | **`+0.58%`** | **`2.3053x`** | **Persistent 48-core head-sharded Triton prefill `split_qkv_rmsnorm_rope` (`block_n=32`, hoisted FP32 `qw/kw`)** |
| **R2** | **32** | **`aa49ff2`** | **`562.50`** | **`+1.46%`** | **`2.3396x`** | **Shard ViT SP4 `main` and 3 `deepstack` `PatchMerger`s onto `S/4` with `min_rows=1024` alignment, eliminating all 4 mid-ViT full-`S` `all_gather` collectives in favor of 1 final sharded `all_gather`** |
| **R2** | **33** | **`7995234`** | **`555.56`** | **`+1.23%`** | **`2.3688x`** | **Zero-collective ViT DP4 (`forward_dp_chunk`) for balanced frame-aligned batches + dynamic-head Triton `_vision_rotary_pad_dyn_bf16_kernel` (`balanced_multi_image` ViT `34.50ms -> 27.95ms`)** |
| **R2** | **36** | **`cd36dff`** | **`552.53`** | **`+0.55%`** | **`2.3818x`** | **Keep LLM `gate_up_proj` & ViT `blk.attn.proj` in `ND` (faster on Ascend910_93 than `FRACTAL_NZ`), eliminate `grid_thw` H2D sync in `encode()`, add 1-core `M=1` Triton `decode_swiglu_1core`** |
| **R2** | **38** | **`43d9f8f`** | **`548.50`** | **`+0.73%`** | **`2.3993x`** | **Fuse Prefill (contiguous-page affine store) and Decode (1-core scalar slot) paged KV cache writes directly into Triton `split_qkv_rmsnorm_rope`, skipping redundant `reshape_paged_cache`** |
| **R2** | **39** | **`258809e`** | **`545.33`** | **`+0.58%`** | **`2.4132x`** | **Capture & replay single-sequence Prefill `NPUGraph` (`_SelfPrefillGraphEntry`, `_run_prefill_graph`) in `Qwen3VLModel` with shared graph pool & stream** |

---

## 3. Key Hardware Laws & DISCARD Lessons (Ascend 910B `Ascend910_9382`, CANN 9.0.0)

### Breakthrough Hardware Laws Discovered in Round 2
1. **Cube Split-K `M`-Alignment Law (Unlocked Iters 29, 32, 33!)**:
   - In Round 1, sharding ViT `blk.attn.proj` (`1152->1152`) and `PatchMerger` (`4608->4608->4096`) onto `S/4` failed accuracy (`mae=0.03–0.04`) due to 1-ULP BF16 drift compounding across 27 ViT + 36 LLM layers.
   - Root-cause probing in Round 2 revealed that CANN triggers Split-K on `M = 2304`/`2496` for `blk.attn.proj` and on `M < 1024` for `PatchMerger`. Simply zero-padding `proj` by `+16` rows (`2304->2320`, `2496->2512`) and `PatchMerger` to `min_rows=1024` disables Split-K and restores **`0.000000` BIT-EXACT** parity with full-`S` execution, unlocking **`-25.75 ms`** across Iters 29, 32, and 33!
   - Conversely, for `video_clips` (`S=13312`), CANN uses uneven per-core tiling *within the same matmul* (`rows 0..1535` differ from `rows 1536..13311` by `0.0625`), so `S > 10240` `proj` stays full-`S` (`Iter 31` isolated and proved this).
2. **Triton-Ascend `bishengir-compile` Patterns**:
   - Indirect 2D scatter (`slots[:, None] * kv_hidden`) and static loop unrolling `tl.static_range(16)` both hang `bishengir-compile`.
   - Using scalar tile-base affine stores (`s0 = tl.load(slot_ptr + t_start); (s0 + tl.arange(0, 32))[:, None] * kv_hidden`) for contiguous-page Prefill and dynamic `tl.range(0, num_heads)` for 16-head DP4 rotary compiles in ~4s and runs at peak HBM bandwidth (Iters 33 & 38).
   - Always pre-compile new Triton kernels on 1 NPU before 4-rank `mp.spawn` to avoid multi-rank Triton cache lock contention.
3. **ND vs `FRACTAL_NZ` Format Law on Ascend910_93**:
   - `F.linear(ND)` beats `FRACTAL_NZ` for LLM `gate_up_proj` (`4096->6144`) and ViT `blk.attn.proj` (`1152->1152`) with `0.000000` diff (Iter 36).
   - `tNZ` (`torch.matmul(x, wt_nz)`) introduces `0.002–0.008` diff on `M=1` `qkv_proj` and `lm_head` (causing Iter 35 `ACC_FAIL`), while remaining bit-exact on `o_proj` and `down_proj`.
   - `prepare_weights_nz()` mutates tensor storage in-place (`npu_format_cast_`); cloning before packing is mandatory if an ND view is retained (Iters 44–45).

### Key DISCARD Lessons (Proven Dead Ends)
- **HCCL `all_reduce` Chunking / Prefill Compute-Comm Overlap (Iters 25–28 + 4-rank probe)**: Even when every GEMM chunk (`gu`, `dn`, `qkv`, unsplit `o_proj`) is `0.000000` bit-exact (`N=3584` split `1792+1792`), `dist.all_reduce(slice)` changes HCCL's BF16 reduction tree/order relative to `dist.all_reduce(full)`, introducing `0.125` residual diff and `mae=0.0456 > 0.01`.
- **MC2 Fused Collectives (`npu_all_to_all_matmul`, `npu_mm_reduce_scatter_base`, `npu_matmul_all_to_all`)**: `npu_all_to_all_matmul` failed accuracy on `video_clips` (Iter 23–24, `mae=0.0453`); `npu_mm_reduce_scatter_base` rejects `FRACTAL_NZ` and ND MC2 loses to NZ+AR (`61.56ms vs 53.98ms`); `npu_matmul_all_to_all` loses to `F.linear + a2a` (`6.54–7.53ms vs 5.24ms`).
- **ViT `NPUGraph` (Iters 40–43)**: Standalone `all_to_all_single` and `all_gather_into_tensor` capture inside `NPUGraph`, but full ViT capture triggers CANN error `107025` (`capture model contains a stream that was not joined to the original stream`) on the trailing `all_gather_into_tensor` / stream boundary.
- **ViT `BNSD` Attention + `fc2 addmmND` (Iters 44–46)**: Microbenchmarks showed `+0.80ms` (`hd_image`) and `+1.08ms` (`skew_multi_image`) on `BNSD` (`diff=0.000000`), but allocating fresh pre-zeroed scratch tensors per call plus switching chips (`12,13,14,15`) regressed end-to-end (`551.64ms`, `EXACT_MATCH=true`).
- **Frame-DP4 for `video_clips` (Iter 34)**: Bit-exact (`554.69ms`, `+0.16%`), discarded because `DP4 FA (H=16, S=3328)` (`14.84ms`) is slower than `SP4 FA (H=4, S=13312)` (`12.33ms`).
- **Other Hardware Dead Ends Verified**: `npu_add_rms_norm_v2`, `npu_fusion_attention_v2/v3`, `FIAv2`, `FA TND D=72/80/96`, 1-core Triton `add_rms_norm` (`diff=0.03125`), hierarchical 2x2 decode `all_reduce`, `all_gather+sum` decode reduction, and 2-head-group async ViT `a2a` overlap.

---

## 4. Full Benchmark Ledger (`tools/rsi_vlm/results_qwen3_vl_python_npu_direct.tsv`)

| Iter | Verdict | Reason | `p50_ms` | `best_p50_ms` | Speedup | Gain | Quality (`cos` / `mae` / `rel_l2`) | Hypothesis |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | BASELINE | OK | 1316.00 | 1316.00 | 1.0000x | 0.00% | 1.000000 / 0.000000 / 0.000000 | golden baseline (qwen3_vl_python_npu_direct) |
| 1 | DISCARD | ACC_FAIL:cos(0.998349<0.9995),mae(0.042841>0.01),rel_l2(0.057468>0.02) | 886.32 | 1316.00 | 1.4848x | +32.65% | 0.998349 / 0.042841 / 0.057468 | vit ulysses sp4 + cpu actual_seq |
| 2 | KEEP | IMPROVED(+20.41%) | 1047.39 | 1047.39 | 1.2565x | +20.41% | 1.000000 / 0.000000 / 0.000000 | vit head-sharded qkv+attention + cpu actual_seq |
| 3 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 1047.39 | 0.0000x | 0.00% | - | vit geom cache + packed qk rotary + fractal_nz + npu_gelu |
| 4 | KEEP | IMPROVED(+2.47%) | 1021.51 | 1021.51 | 1.2883x | +2.47% | 1.000000 / 0.000000 / 0.000000 | vit geom cache + packed qk rotary + fractal_nz + npu_gelu |
| 5 | KEEP | IMPROVED(+4.16%) | 979.06 | 979.06 | 1.3442x | +4.16% | 1.000000 / 0.000000 / 0.000000 | llm qkv_proj gate_up_proj lm_head fractal_nz |
| 6 | KEEP | IMPROVED(+22.86%) | 755.22 | 755.22 | 1.7425x | +22.86% | 1.000000 / 0.000000 / 0.000000 | llm decode self-contained ACLGraph capture & replay |
| 7 | DISCARD | ACC_FAIL:cos(0.491368<0.9995),mae(3.048508>0.01),rel_l2(1.045418>0.02) | 730.60 | 755.22 | 1.8013x | +3.26% | 0.491368 / 3.048508 / 1.045418 | prefill pre-gathered mrope + triton split_qkv_rmsnorm_rope |
| 8 | KEEP | IMPROVED(+6.21%) | 708.29 | 708.29 | 1.8580x | +6.21% | 1.000000 / 0.000000 / 0.000000 | prefill interleaved mrope pre-gather + triton split_qkv_rmsnorm_rope |
| 9 | KEEP | IMPROVED(+1.89%) | 694.88 | 694.88 | 1.8939x | +1.89% | 1.000000 / 0.000000 / 0.000000 | fused triton vision_qkv_rotary_pad eliminating qk copy and 3x F.pad |
| 10 | DISCARD | NO_GAIN(+0.19%<0.50%) | 693.59 | 694.88 | 1.8974x | +0.19% | 1.000000 / 0.000000 / 0.000000 | fused triton gather_interleaved_mrope for prefill |
| 11 | DISCARD | ACC_FAIL:cos(0.996983<0.9995),mae(0.038330>0.01),rel_l2(0.077737>0.02) | 677.40 | 694.88 | 1.9427x | +2.52% | 0.996983 / 0.038330 / 0.077737 | fused triton vision_add_layer_norm for ViT residual add and LayerNorm |
| 12 | DISCARD | ACC_FAIL:mae(0.026841>0.01) | 691.02 | 694.88 | 1.9044x | +0.56% | 0.999960 / 0.026841 / 0.008962 | triton mrope burst gather + vectorized prefill seq split_qkv + 12-core decode split_qkv |
| 13 | DISCARD | ACC_FAIL:mae(0.026841>0.01) | 692.67 | 694.88 | 1.8999x | +0.32% | 0.999960 / 0.026841 / 0.008962 | triton mrope burst gather + vectorized seq prefill + exact 128-sum 12-core decode split_qkv |
| 14 | KEEP | IMPROVED(+0.68%) | 690.17 | 690.17 | 1.9068x | +0.68% | 1.000000 / 0.000000 / 0.000000 | verified 0-diff triton mrope gather + seq prefill split_qkv + ds3 merge + M=1 all_gather_into_tensor logits |
| 15 | DISCARD | NO_GAIN(+0.48%<0.50%) | 686.83 | 690.17 | 1.9160x | +0.48% | 1.000000 / 0.000000 / 0.000000 | dual-stream async ViT deepstack_merger overlap |
| 16 | DISCARD | NO_GAIN(+0.37%<0.50%) | 687.60 | 690.17 | 1.9139x | +0.37% | 1.000000 / 0.000000 / 0.000000 | dual-stream ViT deepstack overlap + all_gather_into_tensor embed_tokens |
| 17 | KEEP | IMPROVED(+12.81%) | 601.76 | 601.76 | 2.1869x | +12.81% | 1.000000 / 0.000000 / 0.000000 | sequence-parallel ViT norm2+MLP on head_world ranks + dual-stream deepstack overlap |
| 18 | KEEP | IMPROVED(+1.59%) | 592.17 | 592.17 | 2.2223x | +1.59% | 1.000000 / 0.000000 / 0.000000 | full-block ViT SP4 with all_to_all QKV + all_gather_into_tensor embed_tokens + inplace ds add |
| 19 | KEEP | IMPROVED(+0.73%) | 587.85 | 587.85 | 2.2387x | +0.73% | 1.000000 / 0.000000 / 0.000000 | v128 bs=48 vision_rotary_pad + ViT inplace/contiguous + skip unused decode static_res clone |
| 20 | DISCARD | NO_GAIN(+0.40%<0.50%) | 585.50 | 587.85 | 2.2477x | +0.40% | 1.000000 / 0.000000 / 0.000000 | 1-core M=1 Triton decode split_qkv_rmsnorm_rope (0.503ms -> 0.086ms) |
| 21 | DISCARD | NO_GAIN(+0.49%<0.50%) | 584.95 | 587.85 | 2.2498x | +0.49% | 1.000000 / 0.000000 / 0.000000 | 1-core M=1 Triton decode split_qkv + native npu_swiglu + ViT scratch reuse and inplace pos_add |
| 22 | KEEP | IMPROVED(+0.55%) | 584.64 | 584.64 | 2.2509x | +0.55% | 1.000000 / 0.000000 / 0.000000 | 1-core M=1 Triton decode split_qkv + native npu_swiglu/add_rms_norm + ViT scratch/inplace + 1D block_table copy |
| 23 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 584.64 | 0.0000x | 0.00% | - | Iter 23: Fuse ViT SP4 all_gather+permute+full-S proj into MC2 npu_all_to_all_matmul on S/4 with fp32 bias |
| 24 | DISCARD | ACC_FAIL:cos(0.998942<0.9995),mae(0.045349>0.01),rel_l2(0.046006>0.02) | 581.31 | 584.64 | 2.2639x | +0.57% | 0.998942 / 0.045349 / 0.046006 | Iter 24: Fuse ViT SP4 all_gather+permute+full-S proj into MC2 npu_all_to_all_matmul on S/4 with fp32 bias |
| 25 | DISCARD | NO_GAIN(-0.10%<0.50%) | 585.25 | 584.64 | 2.2486x | -0.10% | 1.000000 / 0.000000 / 0.000000 | Iter 25: Prefill 3-chunk async all-reduce compute overlap (512, N-1536, 1024) |
| 26 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 584.64 | 0.0000x | 0.00% | - | Iter 26: Prefill 3-chunk async all-reduce compute overlap (512, N-1536, 1024) |
| 27 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 584.64 | 0.0000x | 0.00% | - | Iter 27: Prefill 3-chunk async all-reduce compute overlap (512, N-1536, 1024) |
| 28 | DISCARD | ACC_FAIL:mae(0.045617>0.01) | 577.91 | 584.64 | 2.2772x | +1.15% | 0.999924 / 0.045617 / 0.012451 | Iter 28: Prefill 3-chunk async all-reduce compute overlap (512, N-1536, 1024) |
| 29 | KEEP | IMPROVED(+1.79%) | 574.18 | 574.18 | 2.2920x | +1.79% | 1.000000 / 0.000000 / 0.000000 | Iter 29: ViT SP4 all_to_all + bit-exact +16-aligned S/4 attn.proj (4x less comm and proj GEMM) |
| 30 | KEEP | IMPROVED(+0.58%) | 570.85 | 570.85 | 2.3053x | +0.58% | 1.000000 / 0.000000 / 0.000000 | Iter 30: Persistent head-sharded Triton prefill split_qkv_rmsnorm_rope (block_n=32) |
| 31 | DISCARD | ACC_FAIL:cos(0.998942<0.9995),mae(0.045349>0.01),rel_l2(0.046006>0.02) | 556.11 | 570.85 | 2.3664x | +2.58% | 0.998942 / 0.045349 / 0.046006 | Iter 31: Extend ViT SP4 a2a+proj to S=13312 (1536-chunked) and shard main/deepstack PatchMerger on S/4 with 1024-row alignment |
| 32 | KEEP | IMPROVED(+1.46%) | 562.50 | 562.50 | 2.3396x | +1.46% | 1.000000 / 0.000000 / 0.000000 | Iter 32: Shard ViT SP4 main and deepstack PatchMerger on S/4 with 1024-row alignment (zero mid-ViT all_gather) |
| 33 | KEEP | IMPROVED(+1.23%) | 555.56 | 555.56 | 2.3688x | +1.23% | 1.000000 / 0.000000 / 0.000000 | Iter 33: Zero-collective ViT DP4 for balanced frame-aligned batches with 16-head Triton rotary+pad and +16-aligned proj |
| 34 | DISCARD | NO_GAIN(+0.16%<0.50%) | 554.69 | 555.56 | 2.3725x | +0.16% | 1.000000 / 0.000000 / 0.000000 | Iter 34: Frame-DP4 attention (zero QKV all_to_all) with full-S exact proj for temporal-divisible multi-clip video |
| 35 | DISCARD | ACC_FAIL:mae(0.042890>0.01) | 597.48 | 555.56 | 2.2026x | -7.55% | 0.999947 / 0.042890 / 0.010481 | Iter 35: Optimal per-layer ND/tNZ weight formats (ND gate_up & ViT proj, tNZ qkv & lm_head) and avoid grid_thw H2D/D2H sync |
| 36 | KEEP | IMPROVED(+0.55%) | 552.53 | 552.53 | 2.3818x | +0.55% | 1.000000 / 0.000000 / 0.000000 | Iter 36: Keep gate_up_proj and ViT attn.proj in ND, remove grid_thw H2D sync, and add 1-core M=1 Triton SwiGLU |
| 37 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 552.53 | 0.0000x | 0.00% | - | Iter 37: Fuse Prefill (contiguous-page) and Decode (1-core) paged KV cache write into Triton split_qkv_rmsnorm_rope |
| 38 | KEEP | IMPROVED(+0.73%) | 548.50 | 548.50 | 2.3993x | +0.73% | 1.000000 / 0.000000 / 0.000000 | Iter 38: Fuse Prefill (contiguous-page) and Decode (1-core) paged KV cache write into Triton split_qkv_rmsnorm_rope |
| 39 | KEEP | IMPROVED(+0.58%) | 545.33 | 545.33 | 2.4132x | +0.58% | 1.000000 / 0.000000 / 0.000000 | Iter 39: Capture and replay single-sequence Prefill NPUGraph in Qwen3VLModel with shared graph pool |
| 40 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 545.33 | 0.0000x | 0.00% | - | Iter 40: Capture and replay ViT NPUGraph per grid_thw geometry with shared graph pool |
| 41 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 545.33 | 0.0000x | 0.00% | - | Iter 41: Capture and replay ViT NPUGraph per grid_thw geometry with shared graph pool |
| 42 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 545.33 | 0.0000x | 0.00% | - | Iter 42: Capture and replay multi-stream ViT NPUGraph per grid_thw geometry with kept fork/join events |
| 43 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 545.33 | 0.0000x | 0.00% | - | Iter 43: Capture and replay single-stream ViT NPUGraph per grid_thw geometry with shared graph pool |
| 44 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 545.33 | 0.0000x | 0.00% | - | Iter 44: Long-frame ViT BNSD FA with pre-zeroed Triton VRP_BNSD/unpad + bit-exact per-op ND/NZ GEMM formats for LLM and ViT |
| 45 | DISCARD | WORKER_CRASH(rc=1) | 0.00 | 545.33 | 0.0000x | 0.00% | - | Iter 45: Long-frame ViT BNSD FA with pre-zeroed Triton VRP_BNSD/unpad + bit-exact per-op ND/NZ GEMM formats for LLM and ViT |
| 46 | DISCARD | NO_GAIN(-1.16%<0.50%) | 551.64 | 545.33 | 2.3856x | -1.16% | 1.000000 / 0.000000 / 0.000000 | Iter 46: Long-frame ViT BNSD FA with pre-zeroed Triton VRP_BNSD/unpad + ViT fc2 addmmND + bit-exact LLM ND/NZ decode/prefill formats |
| 47 | DISCARD | NO_GAIN(-0.70%<0.50%) | 549.17 | 545.33 | 2.3963x | -0.70% | 1.000000 / 0.000000 / 0.000000 | Iter 47: Decode M=1 ND qkv_proj + NZ gate_up_proj + zero-copy graph static_out return |

---

## 5. Reproducible Commands

```bash
# Inside container wyl-xllm-v11 on server 100
cd /export/home/wangyunlong.115/workspace/xllm-rsi-qwen3vl-python
git status  # clean at HEAD=258809e on branch rsi/qwen3-vl-python-20261215

# Run standalone direct-NPU benchmark on 4 idle Ascend 910B chips (e.g., 10,11,12,13 or 12,13,14,15)
ASCEND_RT_VISIBLE_DEVICES=12,13,14,15 /usr/local/python3.11.15/bin/python3   tools/rsi_vlm/bench_qwen3_vl_python_npu.py   --model /mnt/cfs/9n-das-admin/llm_models/Qwen3-VL-8B-Instruct   --inputs-dir tools/rsi_vlm/.state/qwen3_vl_python_npu_direct/inputs   --output /tmp/qwen3_vl_verify.pt   --metrics-json /tmp/qwen3_vl_verify.json   --warmup 2 --runs 5

# Or verify via immutable RSI evaluation gate against frozen Golden baseline
ASCEND_RT_VISIBLE_DEVICES=12,13,14,15 /usr/local/python3.11.15/bin/python3   tools/rsi_vlm/eval.py run   --config tools/rsi_vlm/workloads/qwen3_vl_python_npu_direct.json   --hypothesis "repro check"
```
