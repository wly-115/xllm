/* Copyright 2025-2026 The xLLM Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://github.com/xLLM-AI/xllm/blob/main/LICENSE

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "dit_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <memory>
#include <optional>
#include <utility>

#include "common/device_monitor.h"
#include "common/metrics.h"
#include "common/types.h"
#include "core/common/global_flags.h"
#include "core/framework/config/disagg_pd_config.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/dit_model_loader.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/stage_tensor_transfer/stage_tensor_service.h"
#include "core/framework/stage_tensor_transfer/stage_tensor_state.h"
#include "core/platform/device.h"
#include "core/runtime/py_dit_executor.h"
#include "framework/dit_cache/dit_cache.h"
#include "framework/lora/dit_lora_context.h"
#include "framework/lora/dit_lora_runtime.h"
#include "framework/lora/lora_runtime.h"
#include "framework/state_dict/state_dict.h"
#include "models/model_registry.h"
#include "util/threadpool.h"
#include "util/timer.h"
#include "util/utils.h"

namespace xllm {

namespace {
DiTCacheConfig parse_dit_cache_from_flags() {
  DiTCacheConfig cache_config;
  if (::xllm::DiTConfig::get_instance().dit_cache_policy() == "FBCache") {
    cache_config.selected_policy = PolicyType::FBCache;
    cache_config.fbcache.warmup_steps =
        ::xllm::DiTConfig::get_instance().dit_cache_warmup_steps();
    cache_config.fbcache.residual_diff_threshold =
        ::xllm::DiTConfig::get_instance().dit_cache_residual_diff_threshold();
  } else if (::xllm::DiTConfig::get_instance().dit_cache_policy() ==
             "TaylorSeer") {
    cache_config.selected_policy = PolicyType::TaylorSeer;
    cache_config.taylorseer.n_derivatives =
        ::xllm::DiTConfig::get_instance().dit_cache_n_derivatives();
    cache_config.taylorseer.skip_interval_steps =
        ::xllm::DiTConfig::get_instance().dit_cache_skip_interval_steps();
    cache_config.taylorseer.warmup_steps =
        ::xllm::DiTConfig::get_instance().dit_cache_warmup_steps();
  } else if (::xllm::DiTConfig::get_instance().dit_cache_policy() ==
             "FBCacheTaylorSeer") {
    cache_config.selected_policy = PolicyType::FBCacheTaylorSeer;
    cache_config.fbcachetaylorseer.n_derivatives =
        ::xllm::DiTConfig::get_instance().dit_cache_n_derivatives();
    cache_config.fbcachetaylorseer.warmup_steps =
        ::xllm::DiTConfig::get_instance().dit_cache_warmup_steps();
    cache_config.fbcachetaylorseer.residual_diff_threshold =
        ::xllm::DiTConfig::get_instance().dit_cache_residual_diff_threshold();
  } else if (::xllm::DiTConfig::get_instance().dit_cache_policy() ==
             "ResidualCache") {
    cache_config.selected_policy = PolicyType::ResidualCache;
    cache_config.residual_cache.dit_cache_start_steps =
        ::xllm::DiTConfig::get_instance().dit_cache_start_steps();
    cache_config.residual_cache.dit_cache_end_steps =
        ::xllm::DiTConfig::get_instance().dit_cache_end_steps();
    cache_config.residual_cache.dit_cache_start_blocks =
        ::xllm::DiTConfig::get_instance().dit_cache_start_blocks();
    cache_config.residual_cache.dit_cache_end_blocks =
        ::xllm::DiTConfig::get_instance().dit_cache_end_blocks();
    cache_config.residual_cache.skip_interval_steps =
        ::xllm::DiTConfig::get_instance().dit_cache_skip_interval_steps();
  } else if (::xllm::DiTConfig::get_instance().dit_cache_policy() == "None") {
    cache_config.selected_policy = PolicyType::None;
  }
  return cache_config;
}
}  // namespace

DiTWorkerImpl::DiTWorkerImpl(const ParallelArgs& parallel_args,
                             const torch::Device& device,
                             const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  device_.set_device();
}

bool DiTWorkerImpl::init_model(ModelContext& context) {
  LOG(ERROR)
      << "init model with model_context was not implemented for dit models";
  return false;
}

bool DiTWorkerImpl::init_model(const std::string& model_weights_path,
                               int32_t random_seed,
                               MasterStatus master_status) {
  CHECK(dit_model_ == nullptr && dit_model_executor_ == nullptr)
      << "Model is already initialized.";
  torch::DeviceGuard device_guard(device_);

  // set same random seed for all worker
  device_.set_seed(random_seed);

  auto loader = std::make_unique<DiTModelLoader>(model_weights_path);
  dtype_ = util::parse_dtype(loader->get_torch_dtype(), device_);

  auto tensor_options = torch::dtype(dtype_).device(device_);
  DiTCacheConfig cache_config = parse_dit_cache_from_flags();

  auto model_type = loader->get_model_type();

  if (!ModelRegistry::has_dit_model_factory(model_type)) {
    LOG(WARNING) << "could not find model_type: " << model_type
                 << ", using model_id: " << options_.model_id() << " instead.";
    model_type = options_.model_id();
  }

  dit_context_ = DiTModelContext(parallel_args_,
                                 std::move(loader->get_model_args()),
                                 std::move(loader->get_quant_args()),
                                 tensor_options,
                                 cache_config,
                                 model_type);

  const bool enable_lora = options_.enable_lora();
  const LoRAConfig lora_config = LoRAConfig::from_options(options_);
  std::vector<LoRARequest> adapters;
  if (enable_lora) {
    // Register in each rank process. The offline driver shares the registry.
    adapters = dit::DiTLoRARuntime::register_adapters(
        lora_config, options_.model_id(), LoRARuntime::instance().registry());
  }
  const bool use_python = ModelConfig::is_python_model_impl(
      ModelConfig::get_instance().model_impl());
  if (use_python) {
    CHECK(!enable_lora) << "Python Joyo V2 does not support LoRA";
    auto executor = std::make_unique<PyDiTExecutor>(dit_context_);
    executor->load_model(std::move(loader));
    dit_model_executor_ = std::move(executor);
  } else {
    dit_model_ = create_dit_model(dit_context_);
    CHECK(dit_model_ != nullptr) << "Failed to create model.";
    dit_model_->load_model(std::move(loader));
    if (enable_lora) {
      if (!dit_model_->load_lora_model(lora_config, adapters)) {
        LOG(ERROR) << "Failed to load DiT LoRA adapters for " << model_type;
        return false;
      }
      CHECK_EQ(device_.synchronize_default_stream(), 0);
    }

    dit_model_executor_ =
        std::make_unique<NativeDiTExecutor>(dit_model_.get(), options_);
  }

  DiTCache::get_instance().init(cache_config, parallel_args_);

  const auto& mm_cfg = ::xllm::MultimodalConfig::get_instance();
  if (is_driver() && mm_cfg.enable_stage_tensor_transfer()) {
    const int64_t pool_bytes =
        mm_cfg.stage_tensor_pool_size_mb() * 1024LL * 1024LL;
    const uint16_t transfer_port = static_cast<uint16_t>(
        DisaggPDConfig::get_instance().transfer_listen_port());
    stage_tensor_consumer_runtime_ = StageTensorConsumerRuntime::create(
        transfer_port,
        pool_bytes,
        device_,
        "dit_worker_" + std::to_string(parallel_args_.rank()));
    CHECK(stage_tensor_consumer_runtime_ != nullptr)
        << "Failed to initialize StageTensorConsumerRuntime on DiT driver";
  }

  return true;
}

folly::SemiFuture<bool> DiTWorkerImpl::init_model_async(
    const std::string& model_weights_path,
    int32_t random_seed,
    MasterStatus master_status) {
  auto promise = std::make_shared<folly::Promise<bool>>();
  auto future = promise->getSemiFuture();
  threadpool_.schedule([this,
                        model_weights_path,
                        random_seed,
                        master_status,
                        promise]() mutable {
    bool status =
        this->init_model(model_weights_path, random_seed, master_status);
    promise->setValue(status);
  });
  return future;
}

std::optional<ForwardOutput> DiTWorkerImpl::step(const ForwardInput& inputs) {
  torch::DeviceGuard device_guard(device_);
  Timer timer;
  ForwardInput input_on_device = inputs.to(device_, dtype_);
  CHECK(input_on_device.input_params.dit_forward_input.has_value());
  DiTForwardInput& dit_input = *input_on_device.input_params.dit_forward_input;
  std::vector<ConsumedRemoteTensor> consumed_remote_tensors;
  if (!resolve_remote_tensor_sources(dit_input, consumed_remote_tensors)) {
    LOG(ERROR) << "DiTWorkerImpl aborted step due to remote stage tensor "
                  "RDMA receive failure.";
    return std::nullopt;
  }
  const dit::DiTLoRAScope lora_scope(
      dit_input.generation_params.lora_adapter_ids);
  DiTForwardOutput output = dit_model_executor_->forward(dit_input);

  const int32_t ret = device_.synchronize_default_stream();
  CHECK_EQ(ret, 0) << "synchronize_default_stream failed";
  if (is_driver() && stage_tensor_consumer_runtime_ != nullptr) {
    for (const ConsumedRemoteTensor& consumed : consumed_remote_tensors) {
      ::xllm::Status release_status;
      stage_tensor_consumer_runtime_->store().release_slot(consumed.attach_id,
                                                           release_status);
      StageTensorRpcClient::release_tensor(consumed.control_endpoint,
                                           consumed.opaque_handle,
                                           consumed.producer_epoch,
                                           /*force_quarantine=*/false,
                                           /*fence_quarantined=*/false);
    }
  }
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  // DiT currently does not support DP, so is_driver() identifies global rank 0.
  if (!is_driver()) {
    return std::nullopt;
  }

  if (DiTConfig::get_instance().dit_enable_worker_video_encode() &&
      !output.tensors.empty() && output.tensors[0].defined() &&
      output.tensors[0].dim() == 5) {
    const DiTGenerationParams& gen = dit_input.generation_params;
    const int32_t videos_per_prompt =
        gen.num_videos_per_prompt > 0
            ? static_cast<int32_t>(gen.num_videos_per_prompt)
            : 1;
    std::vector<torch::Tensor> meta_tensors;
    meta_tensors.reserve(output.tensors.size());
    std::vector<std::string> encoded_videos;
    FFmpegVideoEncoder encoder;
    for (size_t req_idx = 0; req_idx < output.tensors.size(); ++req_idx) {
      std::vector<torch::Tensor> video_chunks =
          torch::chunk(output.tensors[req_idx], videos_per_prompt);
      std::vector<torch::Tensor> audio_chunks;
      if (req_idx < output.audio_tensors.size() &&
          output.audio_tensors[req_idx].defined()) {
        audio_chunks =
            torch::chunk(output.audio_tensors[req_idx], videos_per_prompt);
      }
      torch::Tensor meta = torch::zeros(
          {static_cast<int64_t>(video_chunks.size()), 3},
          torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
      auto meta_acc = meta.accessor<int64_t, 2>();
      for (size_t v_idx = 0; v_idx < video_chunks.size(); ++v_idx) {
        torch::Tensor video = video_chunks[v_idx].squeeze(0).cpu();
        if (video.scalar_type() != torch::kUInt8) {
          video = video.to(torch::kFloat32);
        }
        video = video.contiguous();
        CHECK_EQ(video.dim(), 4);
        meta_acc[static_cast<int64_t>(v_idx)][0] = video.size(0);
        meta_acc[static_cast<int64_t>(v_idx)][1] = video.size(2);
        meta_acc[static_cast<int64_t>(v_idx)][2] = video.size(3);
        std::string encoded;
        if (audio_chunks.empty()) {
          CHECK(encoder.encode(video, gen.video_fps, "mp4", encoded));
        } else {
          torch::Tensor audio = audio_chunks[v_idx]
                                    .squeeze(0)
                                    .cpu()
                                    .to(torch::kFloat32)
                                    .contiguous();
          CHECK(encoder.encode(video,
                               audio,
                               gen.video_fps,
                               gen.audio_sampling_rate,
                               "mp4",
                               encoded));
        }
        encoded_videos.emplace_back(std::move(encoded));
      }
      meta_tensors.emplace_back(std::move(meta));
    }
    output.tensors = std::move(meta_tensors);
    output.audio_tensors.clear();
    output.encoded_videos = std::move(encoded_videos);
  }

  ForwardOutput forward_output;
  forward_output.dit_forward_output = std::move(output);
  return forward_output;
}

folly::SemiFuture<std::optional<ForwardOutput>> DiTWorkerImpl::step_async(
    const ForwardInput& inputs) {
  folly::Promise<std::optional<ForwardOutput>> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this,
                        input = std::move(inputs),
                        promise = std::move(promise)]() mutable {
    auto output = this->step(input);
    promise.setValue(output);
  });
  return future;
}

void DiTWorkerImpl::process_group_test() {
  // create random tensors
  const auto options = torch::dtype(torch::kHalf).device(device_);
  torch::Tensor tensor = torch::randn({10, 10}, options);
  // There would be conflicts when using the DiT process group, as it doesn't
  // contain a HCCL/NCCL process_group, but uses HCCL communication functions
  // directly. In the new framework of DiT, this will be solved.
  // Temporarily, we won't call communication functions.
  // The following communication functions are temporarily disabled.

  // call allreduce
  // parallel_state::reduce(tensor,
  // context_.get_parallel_args().process_group_);
  // call allgather
  // parallel_state::gather(tensor,
  // context_.get_parallel_args().process_group_);
}

folly::SemiFuture<folly::Unit> DiTWorkerImpl::process_group_test_async() {
  folly::Promise<folly::Unit> promise;
  auto future = promise.getSemiFuture();
  threadpool_.schedule([this, promise = std::move(promise)]() mutable {
    this->process_group_test();
    promise.setValue();
  });
  return future;
}

// prepare input for execution
DiTForwardInput DiTWorkerImpl::prepare_inputs(DiTBatch& batch) {
  return dit_model_executor_->prepare_inputs(batch);
}

int64_t DiTWorkerImpl::get_active_activation_memory() {
  return DeviceMonitor::get_instance()
      .get_device_stats(device_.index())
      .active_activation_memory;
}

bool DiTWorkerImpl::resolve_remote_tensor_sources(
    DiTForwardInput& dit_input,
    std::vector<ConsumedRemoteTensor>& consumed_tensors) {
  bool has_remote = false;
  for (const NamedTensor& entry : dit_input.tensor_sources.entries()) {
    const bool* is_remote =
        get_tensor_parameter<bool>(entry.parameters, "is_remote_ref");
    if (is_remote != nullptr && *is_remote) {
      has_remote = true;
      break;
    }
  }
  if (!has_remote) {
    return true;
  }

  ProcessGroup* world_group = parallel_args_.process_group_;
  StageTensorConsumerStore* consumer_store =
      (is_driver() && stage_tensor_consumer_runtime_ != nullptr)
          ? &stage_tensor_consumer_runtime_->store()
          : nullptr;

  for (NamedTensor& entry : dit_input.tensor_sources.entries()) {
    const bool* is_remote =
        get_tensor_parameter<bool>(entry.parameters, "is_remote_ref");
    if (is_remote == nullptr || !(*is_remote)) {
      continue;
    }
    const std::string* ref_json = get_tensor_parameter<std::string>(
        entry.parameters, "remote_tensor_ref");
    const std::vector<int64_t>* remote_shape =
        get_tensor_parameter<std::vector<int64_t>>(entry.parameters,
                                                   "remote_shape");
    const std::string* remote_dtype =
        get_tensor_parameter<std::string>(entry.parameters, "remote_dtype");

    torch::Tensor status_flag = torch::zeros(
        {1}, torch::TensorOptions().dtype(torch::kInt64).device(device_));
    torch::Tensor meta_tensor = torch::zeros(
        {3}, torch::TensorOptions().dtype(torch::kInt64).device(device_));
    torch::Tensor materialized_2d;

    if (is_driver()) {
      bool ok = false;
      std::optional<StageTensorDescriptor> desc =
          ref_json != nullptr ? parse_stage_tensor_ref_json(*ref_json)
                              : std::nullopt;
      std::optional<torch::ScalarType> scalar_type =
          remote_dtype != nullptr
              ? stage_tensor_dtype_to_scalar_type(*remote_dtype)
              : std::nullopt;
      if (consumer_store == nullptr) {
        LOG(ERROR) << "Received remote_tensor_ref for " << entry.name
                   << " but StageTensorConsumerRuntime is not enabled "
                      "(--enable_stage_tensor_transfer=true)";
      } else if (desc.has_value() && scalar_type.has_value() &&
                 remote_shape != nullptr && remote_shape->size() == 2) {
        const uint64_t seq =
            remote_attach_counter_.fetch_add(1, std::memory_order_relaxed);
        const std::string attach_id =
            "dit_attach_" + std::to_string(seq) + "_" + desc->attempt_id;
        ::xllm::Status slot_status;
        std::optional<StageTensorConsumerStore::ReceiveSlot> slot =
            consumer_store->allocate_receive_slot(
                attach_id, *remote_shape, *scalar_type, slot_status);
        if (slot.has_value()) {
          bool outcome_unknown = false;
          const ::xllm::Status rpc_status =
              StageTensorRpcClient::accept_delivery(
                  *desc,
                  *slot,
                  consumer_store->data_endpoint(),
                  desc->lease_ttl_ms,
                  &outcome_unknown);
          if (rpc_status.ok()) {
            ::xllm::Status consume_status;
            std::optional<torch::Tensor> consumed =
                consumer_store->mark_delivered_and_consume(attach_id,
                                                           consume_status);
            if (consumed.has_value()) {
              materialized_2d = *consumed;
              consumed_tensors.emplace_back(ConsumedRemoteTensor{
                  attach_id,
                  desc->control_endpoint,
                  desc->opaque_handle,
                  desc->producer_epoch,
              });
              ok = true;
            }
          } else {
            LOG(ERROR) << "Remote stage tensor RDMA pull failed for "
                       << entry.name << ": " << rpc_status.message();
            consumer_store->quarantine_slot(attach_id);
            if (outcome_unknown) {
              StageTensorRpcClient::release_tensor(desc->control_endpoint,
                                                   desc->opaque_handle,
                                                   desc->producer_epoch,
                                                   /*force_quarantine=*/true,
                                                   /*fence_quarantined=*/false);
            } else {
              ::xllm::Status rel_status;
              consumer_store->fence_quarantined_slot(attach_id, rel_status);
            }
          }
        } else {
          LOG(ERROR) << "Failed to allocate DiT RDMA receive slot: "
                     << slot_status.message();
        }
      }
      if (ok) {
        status_flag.fill_(1);
        torch::Tensor meta_cpu = torch::tensor(
            {(*remote_shape)[0],
             (*remote_shape)[1],
             static_cast<int64_t>(*scalar_type)},
            torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
        meta_tensor.copy_(meta_cpu, /*non_blocking=*/false);
      }
    }

    // Status-first collective broadcast: if RDMA receive failed on rank 0,
    // all non-driver ranks abort cleanly instead of deadlocking.
    if (world_group != nullptr && world_group->world_size() > 1) {
      world_group->broadcast(status_flag, /*root_rank=*/0);
    }
    if (status_flag.cpu().item<int64_t>() == 0) {
      return false;
    }

    if (world_group != nullptr && world_group->world_size() > 1) {
      world_group->broadcast(meta_tensor, /*root_rank=*/0);
      torch::Tensor meta_cpu = meta_tensor.cpu();
      const int64_t rows = meta_cpu[0].item<int64_t>();
      const int64_t cols = meta_cpu[1].item<int64_t>();
      const torch::ScalarType bcast_dtype =
          static_cast<torch::ScalarType>(meta_cpu[2].item<int64_t>());
      if (!is_driver()) {
        materialized_2d = torch::empty(
            {rows, cols},
            torch::TensorOptions().dtype(bcast_dtype).device(device_));
      }
      world_group->broadcast(materialized_2d, /*root_rank=*/0);
    }

    // Restore [1, T, D] batch dimension matching DiTBatch::batch_tensors().
    entry.tensor = materialized_2d.to(device_, dtype_).unsqueeze(0);
    entry.parameters.erase("is_remote_ref");
  }
  return true;
}

}  // namespace xllm
