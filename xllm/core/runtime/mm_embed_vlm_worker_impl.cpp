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

#include "core/runtime/mm_embed_vlm_worker_impl.h"

#include <c10/core/DeviceGuard.h>
#include <folly/Unit.h>
#include <glog/logging.h>
#include <torch/torch.h>

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "core/common/metrics.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_visitor.h"
#include "core/util/scope_guard.h"
#include "core/util/timer.h"
#include "models/model_registry.h"

namespace xllm {

namespace {

struct EmbeddingOutputRowMapping {
  size_t output_row_count = 0;
  std::vector<std::vector<size_t>> output_rows_by_input;
};

EmbeddingOutputRowMapping build_embedding_output_row_mapping(
    const ForwardInput& input) {
  const auto& mm_inputs = input.input_params.multimodal.mm_data.mm_data_vec();
  EmbeddingOutputRowMapping mapping;
  // MMData slots are compressed; item seq_index remains the original batch
  // sequence. Sampling rows select flattened token positions, and their order
  // is the order consumed by Batch::output_targets_. Keep all three distinct.
  mapping.output_rows_by_input.resize(mm_inputs.size());
  if (input.token_ids.defined()) {
    const auto& sampling = input.sampling_params;
    if (sampling.selected_token_idxes.defined() &&
        sampling.sample_idxes.defined()) {
      const auto selected =
          sampling.selected_token_idxes.to(torch::kCPU, torch::kInt32);
      const auto sampled = sampling.sample_idxes.to(torch::kCPU, torch::kInt32);
      const auto ends = input.input_params.attention.device.q_cu_seq_lens.to(
          torch::kCPU, torch::kInt32);
      const auto selected_indices = selected.accessor<int32_t, 1>();
      const auto sampled_indices = sampled.accessor<int32_t, 1>();
      const auto sequence_ends = ends.accessor<int32_t, 1>();
      mapping.output_row_count = sampled.numel();
      for (size_t input_index = 0; input_index < mm_inputs.size();
           ++input_index) {
        const auto& items = mm_inputs[input_index].items<MMItemVec>();
        CHECK(!items.empty());
        const int32_t original_sequence_index =
            items.front().state().seq_index();
        CHECK_GE(original_sequence_index, 0);
        CHECK_LT(original_sequence_index, ends.numel());
        const int32_t begin = original_sequence_index == 0
                                  ? 0
                                  : sequence_ends[original_sequence_index - 1];
        const int32_t end = sequence_ends[original_sequence_index];
        for (size_t output_row = 0; output_row < mapping.output_row_count;
             ++output_row) {
          const int32_t selected_index = sampled_indices[output_row];
          const int32_t token_index = selected_indices[selected_index];
          if (token_index >= begin && token_index < end) {
            mapping.output_rows_by_input[input_index].emplace_back(output_row);
          }
        }
      }
    }
  } else {
    // Preserve direct legacy worker callers without token/sampling metadata.
    mapping.output_row_count = mm_inputs.size();
    for (size_t input_index = 0; input_index < mm_inputs.size();
         ++input_index) {
      mapping.output_rows_by_input[input_index].emplace_back(input_index);
    }
  }
  return mapping;
}

}  // namespace

MMEmbedVLMWorkerImpl::MMEmbedVLMWorkerImpl(const ParallelArgs& parallel_args,
                                           const torch::Device& device,
                                           const runtime::Options& options)
    : WorkerImpl(parallel_args, device, options) {
  // Keep execution synchronous even when the worker is created without
  // Master, which also disables overlap for the mm_embed scheduler.
  options_.enable_schedule_overlap(false);
}

bool MMEmbedVLMWorkerImpl::init_model(ModelContext& context) {
  CHECK(model_ == nullptr) << "Model is already initialized.";

  context.set_encoder_embedding_mode(true);
  model_ = create_vlm_model(context);
  CHECK(model_ != nullptr) << "Failed to create model.";
  model_executor_ = std::make_unique<Executor>(
      model_.get(), context.get_model_args(), device_, options_);

  return true;
}

void MMEmbedVLMWorkerImpl::prepare_work_before_execute(
    const ForwardInput& input,
    ForwardInput& processed_input) {
  if (input.input_host_buffer_has_layout) {
    CHECK(detail::unpack_from_input_host_buffer(
        input,
        torch::Device(torch::kCPU),
        dtype_,
        processed_input,
        /*materialize_device_buffer=*/false));
    return;
  }
  processed_input = input;
}

std::optional<ForwardOutput> MMEmbedVLMWorkerImpl::step(
    const ForwardInput& input) {
  torch::DeviceGuard device_guard(device_);
  c10::StreamGuard compute_guard = compute_stream_->set_stream_guard();
  Timer timer;
  CHECK(input.metadata_ready_event == nullptr ||
        input.metadata_ready_event->synchronize());
  CHECK(input.sampling_params.is_embeddings)
      << "Only mm embedding is supported.";

  const auto& mm_inputs = input.input_params.multimodal.mm_data.mm_data_vec();
  const auto output_mapping = build_embedding_output_row_mapping(input);
  const auto& output_rows_by_input = output_mapping.output_rows_by_input;
  ForwardOutput output;
  output.sample_output.mm_embeddings.resize(output_mapping.output_row_count);
  if (mm_inputs.empty()) {
    return output;
  }

  ModelInputParams gathered = input.input_params;
  const auto wait_for_production = [&] {
    CHECK_EQ(compute_stream_->synchronize(), 0)
        << "Encoder completion is unknown";
  };
  ScopeGuard finish_gather_on_error(wait_for_production);
  gathered.meta.num_sequences = mm_inputs.size();
  auto& mm_data = gathered.multimodal.mm_data;
  std::vector<MMData> items_for_encode = std::move(mm_data).take_entries();
  size_t num_items = 0;
  for (const auto& entry : items_for_encode) {
    num_items += entry.items<MMItemVec>().size();
  }

  mm_data.batch(std::move(items_for_encode), /*materialize_tensors=*/false);
  EncoderInputGatherVisitor gather;
  CHECK(mm_data.foreach (gather));
  CHECK(gather.finish(mm_data));
  auto* model = dynamic_cast<CausalVLM*>(model_.get());
  CHECK(model != nullptr);
  ModelInputParams inputs;
  MMDict model_outputs;
  std::vector<torch::Tensor> embeddings;
  embeddings.reserve(num_items);
  // Finish device work before the inputs and outputs go out of scope on error.
  ScopeGuard complete(wait_for_production);
  finish_gather_on_error.dismiss();
  inputs = gathered.to(device_.unwrap());
  if (!gather.datas_.empty()) {
    model_outputs = model->encode(inputs);
  }
  EncoderOutputScatterVisitor scatter(model_outputs);
  auto& encoded = inputs.multimodal.mm_data;
  CHECK(encoded.foreach (scatter));
  CHECK(scatter.finish());

  for (const auto& mm_output : encoded.mm_data_vec()) {
    for (const auto& item : mm_output.items<MMItemVec>()) {
      const std::optional<torch::Tensor> tensor =
          item.get<torch::Tensor>(get_embedding_key(item.type()));
      CHECK(tensor && tensor->defined());
      embeddings.emplace_back(tensor->clone(torch::MemoryFormat::Contiguous));
    }
  }
  wait_for_production();
  complete.dismiss();
  if (!driver_) {
    return std::nullopt;
  }

  size_t embedding_index = 0;
  for (size_t input_index = 0; input_index < mm_inputs.size(); ++input_index) {
    const auto& items = mm_inputs[input_index].items<MMItemVec>();
    for (size_t item_index = 0; item_index < items.size(); ++item_index) {
      const auto& tensor = embeddings.at(embedding_index++);
      for (size_t row : output_rows_by_input[input_index]) {
        output.sample_output.mm_embeddings[row].emplace_back(tensor);
      }
    }
  }
  COUNTER_ADD(execution_latency_seconds_model, timer.elapsed_seconds());
  return output;
}

}  // namespace xllm
