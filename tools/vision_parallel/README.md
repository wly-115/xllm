# Qwen3-VL vision encoder parallelism on Ascend

Run from the xLLM source root in the v11 container. Select the same mode on every worker in the language TP group. For the Python model, set `vision_parallel_mode` in its constructor config or export `XLLM_QWEN3_VL_VISION_PARALLEL` before launching the Python executor. The existing `enable_mm_encoder_dp` flag selects `dp` and rejects conflicting choices. With no selection, the model keeps its previous replicated tower.

| Mode | Encoder execution |
|---|---|
| `dp` | Replicated weights. Assign whole grid rows by LPT patch count, gather merged features and restore item order. The direct Python `model.encode(pixels, grid, request_sizes=[...])` call groups consecutive images by request. Packed serving inputs supply item boundaries only. |
| `tp` | Shard Q/K/V heads and MLP channels at load. Reduce the attention output and MLP down-projection, then add each replicated bias once. Patch projection and mergers run on every rank. |
| `sp` | Replicate the stem. Split the packed patch axis on spatial-merge boundaries. Exchange QKV and attention outputs with two AllToAll calls per layer. Run each merger on its local rows, then gather the packed features. |
| `adaptive` | Reuse one full tower and one fixed group. Select SP for an image batch when its largest image has an area of at least 524,288 pixels and covers at least two thirds of the total input area. Select DP otherwise. This policy was calibrated on two Ascend chips. |

The benchmarks call the Python tower used by the model. Inputs are already preprocessed and resident on the NPU. Every mode returns the same full tensor on every rank. The standalone HCCL process group is registered via xLLM's Python TP API. In the embedded executor those same collectives prefer the native TP bridge. The experiment covers encoder eager execution.

The 1/2/4/8-chip fixed measurements and held-out replay use the commands in PERFORMANCE.md. The earlier pilot commands follow.

## Reproduce

In our container, Python and the device files are accessible to the default container user. Git and the checkout belong to UID 1045. The fixed-shape, burst and calibration experiments used physical IDs 1 and 10. The two completed held-out traces and original photos used 1 and 8. Both pairs traversed HCCS_SW. An earlier trace on 1 and 10 overlapped another process and is excluded from validation. A third seed (91026) encountered an AICPU error during warm-up. The selected pair became occupied before retry and that seed contributes no timing samples. Check current chip health, HBM usage and process occupancy before selecting devices.

```bash
cd /export/home/wangyunlong.115/workspace/dev/xllm-vision-encoder-parallelism
source /usr/local/Ascend/ascend-toolkit/set_env.sh
npu-smi info
export ASCEND_RT_VISIBLE_DEVICES=1,10 OMP_NUM_THREADS=2
export HCCL_IF_BASE_PORT=45340 HCCL_NPU_SOCKET_PORT_RANGE=45370,45419
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=180
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
model=/export/home/models/Qwen3-VL-32B-Instruct
out=build/vision-benchmark
mkdir -p "$out"
launch=(python3 -m torch.distributed.run --standalone --nproc-per-node=2 --module)

# Matched shapes. The ablation reproduces the original single-large-image rule.
"${launch[@]}" tools.vision_parallel.benchmark --model "$model" --output "$out/fixed-and-switch.json" \
  --samples 40 --warmup 6 --burst-rounds 60 --single-only

# Calibration trace (the archived JSON calls single_sp "adaptive").
"${launch[@]}" tools.vision_parallel.replay --model "$model" --seed 91023 \
  --modes image_dp request_dp sp tp single_sp replicated --output "$out/replay.json"

# Full FIFO replay. The dispatcher admits up to 8 requests and a total input area of 2,097,152 pixels.
export ASCEND_RT_VISIBLE_DEVICES=1,8
for seed in 91024 91025; do
  "${launch[@]}" tools.vision_parallel.replay --model "$model" --seed "$seed" \
    --modes image_dp sp tp single_sp adaptive --output "$out/val-$seed.json"
done

# Measure original images with the checkpoint processor's normal resize settings.
ws=/export/home/wangyunlong.115/workspace
"${launch[@]}" tools.vision_parallel.benchmark --model "$model" --cases mixed \
  --samples 16 --warmup 4 --output "$out/photos.json" --images \
  "$ws/transformers/tests/fixtures/tests_samples/COCO/000000004016.png" \
  "$ws/transformers/tests/fixtures/tests_samples/COCO/apple.jpg" \
  "$ws/sglang/examples/frontend_language/quick_start/images/cat.jpeg"

ASCEND_RT_VISIBLE_DEVICES=1 python3 -m tools.vision_parallel.numerics \
  --model "$model" --output "$out/numerics.json"
python3 -m tools.vision_parallel.summarize --output "$out/summary.json" \
  "$out/fixed-and-switch.json" "$out/replay.json" "$out/photos.json" \
  --pool-replays "$out"/val-9102{4,5}.json
```

The fixed-shape JSON includes raw slowest-rank wall times, input hashes, and per-image, per-stream feature comparisons. The numeric diagnostic follows one image through the original unsharded tower while varying position, peers, and batch shape. The replay JSON contains every requested arrival and every measured batch start and finish. Replay latency runs from scheduled arrival to the all-rank completion fence. It excludes HTTP, image decoding and the language model.

The original fixed-shape and calibration JSON predate the explicit policy label. Their `adaptive` entries use the single-image rule. In the held-out traces `single_sp` denotes that ablation and `adaptive` denotes the dominant-image rule. The validation summary pools request latencies and divides the total request count by summed run durations. The raw traces include the idle intervals before arrivals. For archival files, use fixed-and-switch.json for controlled timings and bursts, replay.json for calibration, and val-91024.json / val-91025.json for held-out evaluation.

## Strong and weak scaling on one host

Use a set of healthy chips with sufficient free HBM and no active workloads. Capture `npu-smi info` and `npu-smi info -t topo`. For strong scaling, use nested device sets on the same interconnect where practical. The matched strong-scaling cases each cover 1,048,576 pixels. The two 16-image inputs are 16 × (256, 256) and 1 × (896, 896) + 15 × (128, 128), with one request per image. For weak scaling, add 1 × (1024, 1024) per rank. Sizes are post-processor (H, W).

After setting up CANN, Python, HCCL and the model path as above, set `VISION_DEVICES_2`, `VISION_DEVICES_4` and `VISION_DEVICES_8` to the comma-separated physical IDs for the three runs. Check availability again before each launch. Each JSON records the physical IDs and world size. The adaptive gate in these runs still uses the two-chip calibration.

```bash
out=build/vision-scaling
mkdir -p "$out"
for p in 2 4 8; do
  devices_var=VISION_DEVICES_$p
  export ASCEND_RT_VISIBLE_DEVICES="${!devices_var:?set the available physical IDs first}"
  IFS=, read -ra ids <<< "$ASCEND_RT_VISIBLE_DEVICES"
  [[ ${#ids[@]} == "$p" ]] || exit 1
  npu-smi info > "$out/before-$p.txt"
  python3 -m torch.distributed.run --standalone --nproc-per-node="$p" --module \
    tools.vision_parallel.benchmark --model "$model" --output "$out/world-$p.json" \
    --warmup 6 --samples 40 --cases large uniform4 mixed_requests uniform8 \
    small16_requests skew16 "large$p" || exit 1
done
```

For a single-chip measurement of the DP computation alone, use the command below. It runs each distinct rank-local sub-batch on one physical chip using the production LPT assignment. It records original image IDs, patch loads, per-rank latency samples and the size of the padded output tensor that the production DP AllGather would materialize. `max_rank_median_ms` is the slowest rank-local median; communication, simultaneous execution, input partitioning and reassembly are excluded. The resulting values describe the compute distribution. Only the `world-$p.json` runs measure full encoder performance at degree `p`.

```bash
ASCEND_RT_VISIBLE_DEVICES="${VISION_DEVICE_1:?set one available physical ID}" \
  python3 -m torch.distributed.run --standalone --nproc-per-node=1 --module \
  tools.vision_parallel.profile_dp_shards --model "$model" --output "$out/shards.json"
```
