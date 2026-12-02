/* Copyright 2026 The xLLM Authors.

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

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>

#include "core/framework/encoder_result.h"
#include "core/framework/multimodal/mm_data.h"
#include "core/util/hash_util.h"

namespace xllm {

class Call;
class RateLimiter;

// Service-level input of one Encode call, validated by EncoderServiceImpl.
struct EncodeInput {
  std::string image_url;
  std::string request_uid;
  uint32_t mm_item_index = 0;
  std::optional<XXH3Key> media_key;
};

// One multimodal item to encode on a disaggregated encoder. It owns no
// sequence, token, block or sampling state: the batch writes the encoder
// result back and the response pool delivers it through the callback.
class EncodeRequest final {
 public:
  using Callback = std::function<bool(const EncoderResult&)>;

  // item holds exactly one item whose EmbeddingTransferRole is ENCODE. A
  // non-null rate_limiter slot is owned by the request and released when it
  // is destroyed.
  EncodeRequest(MMData item,
                int64_t cost,
                Call* call,
                Callback callback,
                RateLimiter* rate_limiter);
  ~EncodeRequest();

  EncodeRequest(const EncodeRequest&) = delete;
  EncodeRequest& operator=(const EncodeRequest&) = delete;

  // Scheduler.
  void update_connection_status();
  bool cancelled() const { return cancelled_.load(std::memory_order_relaxed); }
  void set_cancel() { cancelled_.store(true, std::memory_order_relaxed); }

  // EncodeBatch.
  // Vision tokens of the item.
  int64_t cost() const { return cost_; }
  // The item stays owned by the request so a rejected forward input can be
  // rebuilt from smaller sub-batches.
  const MMData& item() const { return item_; }
  void set_result(EncoderResult result);

  // Response pool and VLMMaster. The callback runs at most once.
  void finish();
  void fail(Status status);

 private:
  void respond(const EncoderResult& result);

  const MMData item_;
  const int64_t cost_;
  Call* const call_;
  Callback callback_;
  RateLimiter* const rate_limiter_;
  EncoderResult result_;
  std::atomic<bool> cancelled_{false};
  std::atomic<bool> responded_{false};
};

}  // namespace xllm
