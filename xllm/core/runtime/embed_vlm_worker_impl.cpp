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

#include "embed_vlm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <folly/futures/Future.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <memory>
#include <optional>
#include <utility>

#include "common/metrics.h"
#include "core/framework/config/model_config.h"
#include "core/framework/config/multimodal_config.h"
#include "core/framework/stage_tensor_transfer/stage_tensor_state.h"
#include "framework/kv_cache/kv_cache.h"
#include "framework/model/model_input_params.h"
#include "framework/state_dict/state_dict.h"
#include "models/model_registry.h"
#include "options.h"
#include "util/timer.h"

namespace xllm {

EmbedVLMWorkerImpl::EmbedVLMWorkerImpl(const ParallelArgs& parallel_args,
                                       const torch::Device& device,
                                       const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {}

bool EmbedVLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  context.set_encoder_embedding_mode(false);
  model_ = create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(
      model_.get(), context.get_model_args(), device_, options_);

  const auto& mm_cfg = ::xllm::MultimodalConfig::get_instance();
  if (is_driver() && mm_cfg.enable_stage_tensor_transfer()) {
    const int64_t pool_bytes =
        mm_cfg.stage_tensor_pool_size_mb() * 1024LL * 1024LL;
    stage_tensor_producer_runtime_ = StageTensorProducerRuntime::create(
        static_cast<uint16_t>(options_.transfer_listen_port()),
        mm_cfg.stage_tensor_control_port(),
        pool_bytes,
        device_,
        "evlm_worker_" + std::to_string(parallel_args_.rank()));
    CHECK(stage_tensor_producer_runtime_ != nullptr)
        << "Failed to initialize StageTensorProducerRuntime on EVLM driver";
  }

  return true;
}

std::optional<ForwardOutput> EmbedVLMWorkerImpl::step(
    const ForwardInput& input) {
  torch::DeviceGuard device_guard(device_);
  auto ret = device_.synchronize_default_stream();

  Timer timer;

  // TODO to adapt multi stream parallel later, just use [0] temporarily
  // all tensors should be on the same device as model
  auto flatten_tokens = input.token_ids.to(device_);
  auto flatten_positions = input.positions.to(device_);
  auto params = input.input_params.to(device_);
  auto sampling_params = input.sampling_params.to(device_, dtype_);
  // call model executor forward to get hidden states
  auto model_output = model_executor_->forward(
      flatten_tokens, flatten_positions, kv_caches_, params);
  torch::Tensor hidden_states;
  if (ModelConfig::get_instance().capture_hidden_state_layer() >= 0) {
    CHECK(model_output.aux_hidden_states.defined())
        << "Captured hidden states are required but the model did not return "
           "aux_hidden_states";
    hidden_states = model_output.aux_hidden_states;
  } else {
    hidden_states = model_output.hidden_states;
  }
  ret = device_.synchronize_default_stream();
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());

  if (!is_driver()) {
    return std::nullopt;
  }

  // driver prepare model output
  Timer sampling_timer;
  ForwardOutput output;
  SampleOutput sample_output;
  if (sampling_params.selected_token_idxes.defined() &&
      input.sampling_params.is_embeddings) {
    // split full embeddings and add them to mm_embeddings
    // so that the user could receive embeddings of images and texts
    if (::xllm::MultimodalConfig::get_instance()
            .enable_return_mm_full_embeddings()) {
      const int32_t num_sequences = input.input_params.meta.num_sequences;
      const auto& trim_rows =
          input.sampling_params.stage_tensor_trim_prefix_rows;
      const bool has_rdma_refs = !trim_rows.empty();
      torch::Tensor embeddings = hidden_states;
      sample_output.mm_embeddings.reserve(static_cast<size_t>(num_sequences));
      if (has_rdma_refs) {
        sample_output.stage_tensor_refs.resize(
            static_cast<size_t>(num_sequences));
      }
      int32_t token_start_idx = 0;
      for (int32_t seq_idx = 0; seq_idx < num_sequences; ++seq_idx) {
        const int32_t seq_len = input.input_params.get_q_seq_len(seq_idx);
        CHECK_GT(seq_len, 0)
            << "Full-sequence embedding slice must be non-empty for seq_idx="
            << seq_idx;
        CHECK_LE(token_start_idx + seq_len, embeddings.size(0))
            << "Full-sequence embedding slice exceeds hidden_states rows.";
        torch::Tensor seq_embed =
            embeddings.slice(0, token_start_idx, token_start_idx + seq_len);
        const int64_t trim_prefix =
            has_rdma_refs && static_cast<size_t>(seq_idx) < trim_rows.size()
                ? trim_rows[static_cast<size_t>(seq_idx)]
                : -1;
        if (trim_prefix >= 0) {
          CHECK(stage_tensor_producer_runtime_ != nullptr)
              << "rdma_ref requested but StageTensorProducerRuntime is not "
                 "initialized";
          const uint64_t publish_seq =
              stage_tensor_publish_seq_.fetch_add(1, std::memory_order_relaxed);
          const std::string req_uid = "evlm_seq_" + std::to_string(publish_seq);
          const std::string attempt_id = std::to_string(publish_seq);
          ::xllm::Status pub_status;
          std::optional<StageTensorDescriptor> desc =
              stage_tensor_producer_runtime_->store().publish_tensor(
                  seq_embed,
                  trim_prefix,
                  req_uid,
                  attempt_id,
                  /*tensor_key=*/"prompt_embed",
                  /*lease_ttl_ms=*/60000U,
                  pub_status);
          CHECK(desc.has_value()) << "Failed to publish stage tensor for RDMA: "
                                  << pub_status.message();
          sample_output.stage_tensor_refs[static_cast<size_t>(seq_idx)]
              .emplace_back(serialize_stage_tensor_ref_json(*desc));
          sample_output.mm_embeddings.emplace_back();
        } else {
          sample_output.mm_embeddings.emplace_back(
              std::vector<torch::Tensor>{std::move(seq_embed)});
        }
        token_start_idx += seq_len;
      }
      CHECK_EQ(token_start_idx, embeddings.size(0))
          << "Full-sequence embedding slices did not cover all hidden_states "
             "rows.";
    } else {
      torch::Tensor embeddings =
          model_->pooler(hidden_states, sampling_params.selected_token_idxes);
      sample_output.embeddings = embeddings;
    }
    output.sample_output = sample_output;
  }
  ret = device_.synchronize_default_stream();
  if (sampling_params.selected_token_idxes.defined() &&
      input.sampling_params.is_embeddings) {
    COUNTER_ADD(execution_latency_seconds_sampling,
                sampling_timer.elapsed_seconds());
  }
  return output;
}

}  // namespace xllm
