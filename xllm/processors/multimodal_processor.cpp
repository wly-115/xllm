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

#include "processors/multimodal_processor.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>

#include "common/metrics.h"
#include "core/framework/config/dit_config.h"
#include "core/framework/model/model_args.h"
#include "core/framework/multimodal/mm_input.h"
#include "core/framework/tokenizer/tokenizer.h"
#include "models/model_registry.h"
#include "processors/cacheable_multimodal_processor.h"
#include "util/timer.h"

namespace xllm {

MultimodalProcessorBase::MultimodalProcessorBase(
    std::shared_ptr<Tokenizer> tokenizer,
    const TokenizerArgs& tokenizer_args)
    : tokenizer_(std::move(tokenizer)), tokenizer_args_(tokenizer_args) {}

MultimodalProcessorBase::~MultimodalProcessorBase() = default;

bool MultimodalProcessorBase::tokenize(const std::string& prompt,
                                       std::vector<int32_t>& token_ids) const {
  Timer timer;
  if (!tokenizer_->encode(prompt, &token_ids)) {
    LOG(ERROR) << "Failed to encode prompt: " + prompt;
    return false;
  }

  pad_to_max_length(token_ids);
  COUNTER_ADD(tokenization_latency_seconds, timer.elapsed_seconds());
  return true;
}

void MultimodalProcessorBase::assign_mm_hash_keys(const MMInput& mm_input,
                                                  MMData& mm_data) const {
  const std::vector<MMInputItem>& input_items = mm_input.items();
  MMItemVec& output_items = mm_data.items<MMItemVec>();
  CHECK_EQ(input_items.size(), output_items.size());
  for (size_t index = 0; index < input_items.size(); ++index) {
    const std::optional<XXH3Key>& hash_key = input_items[index].hash_key;
    if (hash_key.has_value()) {
      output_items[index].mutable_state().mutable_schedule_data().key =
          hash_key.value();
    }
  }
}

int64_t MultimodalProcessorBase::num_mm_tokens(const MMData& data) const {
  if (!data.hold<MMItemVec>()) {
    return 0;
  }
  int64_t num_tokens = 0;
  for (const MMDataItem& item : data.items<MMItemVec>()) {
    const std::optional<torch::Tensor> grid =
        item.type() == MMType::VIDEO
            ? item.get<torch::Tensor>("video_grid_thw")
            : item.get<torch::Tensor>("image_grid_thw");
    if (!grid.has_value() || !grid->defined() || grid->numel() == 0) {
      continue;
    }
    const torch::Tensor grid_i64 = grid->to(torch::kInt64);
    const int64_t patches =
        grid_i64.dim() >= 2 ? grid_i64.prod(/*dim=*/-1).sum().item<int64_t>()
                            : grid_i64.prod().item<int64_t>();
    num_tokens += patches / mm_merge_length_;
  }
  return num_tokens;
}

void MultimodalProcessorBase::pad_to_max_length(
    std::vector<int32_t>& token_ids) const {
  const int32_t max_sequence_length =
      DiTConfig::get_instance().max_sequence_length();
  if (max_sequence_length <= 0 || tokenizer_args_.pad_token().empty()) {
    return;
  }

  const auto pad_id = tokenizer_->token_to_id(tokenizer_args_.pad_token());
  if (!pad_id.has_value() ||
      static_cast<int32_t>(token_ids.size()) >= max_sequence_length) {
    return;
  }

  const int32_t pad_count =
      max_sequence_length - static_cast<int32_t>(token_ids.size());
  token_ids.insert(token_ids.begin(), pad_count, pad_id.value());
}

std::unique_ptr<MultimodalProcessorBase> create_multimodal_processor(
    const ModelArgs& model_args,
    std::shared_ptr<Tokenizer> tokenizer,
    int64_t max_cache_items,
    const TokenizerArgs& tokenizer_args) {
  const std::string& model_type = model_args.model_type();
  std::string resolved_name;
  std::string error_message;
  CHECK(resolve_model_registration_name(
      model_type, &resolved_name, &error_message))
      << error_message;

  MultimodalProcessorFactory multimodal_processor_factory =
      ModelRegistry::get_multimodal_processor_factory(resolved_name);
  CHECK(multimodal_processor_factory != nullptr)
      << "Missing multimodal processor for model type: " << model_type;
  std::unique_ptr<MultimodalProcessorBase> processor =
      multimodal_processor_factory(
          model_args, std::move(tokenizer), tokenizer_args);
  if (max_cache_items == 0) {
    return processor;
  }
  return std::make_unique<CacheableMultimodalProcessor>(std::move(processor),
                                                        max_cache_items);
}

}  // namespace xllm
