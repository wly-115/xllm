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

#include "processors/cacheable_multimodal_processor.h"

#include <glog/logging.h>

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "common/metrics.h"
#include "core/util/scope_guard.h"
#include "util/timer.h"

namespace xllm {

CacheableMultimodalProcessor::CacheableMultimodalProcessor(
    std::unique_ptr<MultimodalProcessorBase> inner,
    int64_t max_cache_items)
    : MultimodalProcessorBase(/*tokenizer=*/nullptr),
      inner_(std::move(inner)),
      cache_(std::make_unique<ProcessorCache>(max_cache_items)) {
  CHECK(inner_ != nullptr);
}

bool CacheableMultimodalProcessor::process_prompt(
    std::string& prompt,
    MMData& mm_data,
    std::vector<int32_t>& token_ids) {
  return inner_->process_prompt(prompt, mm_data, token_ids);
}

bool CacheableMultimodalProcessor::bind_prompt_tokens(
    const std::vector<int32_t>& token_ids,
    MMData& mm_data) const {
  return inner_->bind_prompt_tokens(token_ids, mm_data);
}

bool CacheableMultimodalProcessor::lookup_processed(const XXH3Key& key,
                                                    MMData& data) const {
  std::optional<MMDataItem> cached = cache_->lookup(key);
  if (!cached.has_value()) {
    return false;
  }
  const uint32_t type = cached->type();
  MMItemVec items;
  items.reserve(1);
  items.emplace_back(std::move(cached.value()));
  data.set(type, std::move(items));
  return true;
}

bool CacheableMultimodalProcessor::process_multimodal(const MMInput& inputs,
                                                      MMData& data) const {
  ProcessorCacheLookupVisitor cache_lookup_visitor(*cache_, inputs.size());
  CHECK(inputs.foreach (cache_lookup_visitor));

  MMItemVec miss_items;
  if (!process_misses(cache_lookup_visitor.miss_inputs_, miss_items)) {
    return false;
  }

  assemble(cache_lookup_visitor.cache_hits_, std::move(miss_items), data);
  return true;
}

bool CacheableMultimodalProcessor::process_misses(
    const std::vector<MMInputItem>& miss_inputs,
    MMItemVec& miss_items) const {
  if (miss_inputs.empty()) {
    return true;
  }

  MMInput inputs;
  inputs.insert(miss_inputs);
  MMData miss_data;
  if (!inner_->process_multimodal(inputs, miss_data)) {
    return false;
  }
  CHECK_EQ(miss_data.items<MMItemVec>().size(), miss_inputs.size())
      << "Multimodal processor returned mismatched item count.";
  ProcessorCacheInsertVisitor insert(*cache_);
  CHECK(miss_data.foreach (insert));
  miss_items = std::move(miss_data.items<MMItemVec>());
  return true;
}

void CacheableMultimodalProcessor::assemble(
    std::vector<std::optional<MMDataItem>>& cache_hits,
    MMItemVec miss_items,
    MMData& data) const {
  uint32_t full_type = MMType::NONE;
  MMItemVec full_items;
  full_items.reserve(cache_hits.size());

  size_t miss_index = 0;
  for (std::optional<MMDataItem>& cache_hit : cache_hits) {
    if (cache_hit.has_value()) {
      MMDataItem& item = cache_hit.value();
      full_type |= item.type();
      full_items.emplace_back(std::move(item));
      continue;
    }

    MMDataItem& produced = miss_items[miss_index++];
    full_type |= produced.type();
    full_items.emplace_back(std::move(produced));
  }
  CHECK_EQ(miss_index, miss_items.size());

  data.set(full_type, std::move(full_items));
}

Status CacheableMultimodalProcessor::process_mm_input(
    const std::vector<Message>& messages,
    BinaryPayload payload,
    MMData& out) {
  MMInput inputs(std::move(payload));
  Timer load_timer;
  const MMErrCode code = transfer_.trans(messages, inputs, *cache_);
  const bool has_mm_content =
      std::any_of(messages.begin(), messages.end(), [](const Message& message) {
        return message.has_mm_content();
      });
  if (has_mm_content) {
    HISTOGRAM_OBSERVE(mm_transfer_latency_milliseconds,
                      static_cast<int64_t>(load_timer.elapsed_milliseconds()));
    MULTI_COUNTER_ADD(mm_input_stage_failures_total,
                      "transfer",
                      code == MMErrCode::SUCCESS ? 0 : 1);
  }
  if (code != MMErrCode::SUCCESS) {
    LOG(ERROR) << MMErrToString(code);
    return {StatusCode::INVALID_ARGUMENT, MMErrToString(code)};
  }
  if (inputs.empty()) {
    return {};
  }

  Timer processor_timer;
  bool success = false;
  ScopeGuard metrics_guard([&] {
    HISTOGRAM_OBSERVE(
        mm_processor_latency_milliseconds,
        static_cast<int64_t>(processor_timer.elapsed_milliseconds()));
    MULTI_COUNTER_ADD(
        mm_input_stage_failures_total, "processor", success ? 0 : 1);
  });

  std::vector<MMInputItem>& items = inputs.mutable_items();
  const int32_t item_count = static_cast<int32_t>(items.size());
  std::vector<std::optional<MMDataItem>> slots(item_count);
  std::vector<int32_t> to_process;
  to_process.reserve(item_count);

  for (int32_t i = 0; i < item_count; ++i) {
    MMInputItem& item = items[i];
    if (!item.is_embedding() && item.hash_key.has_value()) {
      std::optional<MMDataItem> hit = cache_->lookup(item.hash_key.value());
      MULTI_COUNTER_ADD_2_LABELS(mm_cache_lookups_total,
                                 "processor",
                                 hit.has_value() ? "hit" : "miss",
                                 1);
      if (hit.has_value()) {
        slots[i] = std::move(hit.value());
        continue;
      }
      if (item.cache_hit) {
        // The uuid pre-filter already saw this entry and skipped its download,
        // so a miss here means the entry was concurrently evicted between the
        // pre-filter check and this fetch -- no raw data is left to recover
        // from. We fail the request outright rather than silently degrade.
        // Mitigation today is capacity (raise max_processor_cache_items); a
        // future option is to pin pre-filter-hit entries so they cannot be
        // evicted until the request has consumed them.
        COUNTER_ADD(mm_processor_cache_lookup_miss_after_hit, 1);
        LOG(ERROR) << "processor cache entry evicted between uuid pre-filter "
                      "and result fetch; raise max_processor_cache_items";
        return {StatusCode::INVALID_ARGUMENT,
                "Failed to process multimodal input."};
      }
    }
    to_process.push_back(i);
  }

  if (!to_process.empty()) {
    MMInput pending;
    for (int32_t i : to_process) {
      pending.insert(std::move(items[i]));
    }
    MMData produced;
    if (!inner_->process_multimodal(pending, produced)) {
      return {StatusCode::INVALID_ARGUMENT,
              "Failed to process multimodal input."};
    }
    MMItemVec& produced_items = produced.items<MMItemVec>();
    // One MMDataItem per input; audio-in-video (1->N) is not supported on this
    // cache path (see mm_visitor MMInputGatherVisitor).
    CHECK_EQ(produced_items.size(), to_process.size());
    ProcessorCacheInsertVisitor insert(*cache_);
    CHECK(produced.foreach (insert));
    for (size_t k = 0; k < to_process.size(); ++k) {
      slots[to_process[k]] = std::move(produced_items[k]);
    }
  }

  uint32_t full_type = MMType::NONE;
  MMItemVec out_items;
  out_items.reserve(item_count);
  for (std::optional<MMDataItem>& slot : slots) {
    full_type |= slot->type();
    out_items.emplace_back(std::move(*slot));
  }
  out = MMData(full_type, std::move(out_items));
  success = true;
  return {};
}

}  // namespace xllm
