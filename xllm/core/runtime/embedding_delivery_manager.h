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

#include <torch/torch.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_send_pool.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/encoder_result.h"

namespace xllm {

namespace runtime {
struct Options;
}

// Encoder-side Pull manager: stages encoder outputs into RegisteredSlabPool,
// serves async batched AwaitEmbedding(identities[]) with read-only lease
// handles, and reclaims slabs on batched ReleaseEmbedding(lease_ids[]) or TTL.
class EmbeddingDeliveryManager final {
 public:
  EmbeddingDeliveryManager(
      size_t max_inflight_deliveries,
      std::unique_ptr<EmbeddingSendPool> pool,
      std::string mooncake_endpoint,
      std::chrono::milliseconds lease_ttl = kDefaultEmbeddingLeaseTtl);
  ~EmbeddingDeliveryManager();

  // Returns the manager and the resolved encoder cache budget in bytes.
  [[nodiscard]] static std::pair<std::unique_ptr<EmbeddingDeliveryManager>,
                                 int64_t>
  create(const torch::Device& device,
         const runtime::Options& options,
         size_t max_inflight_deliveries);

  struct StageOutcome {
    bool retains_producer_inputs = false;
    std::vector<EncoderResult> results;
  };

  [[nodiscard]] StageOutcome stage_and_publish(
      std::vector<EmbeddingDeliveryIdentity> delivery_ids,
      const std::vector<torch::Tensor>& tensors,
      const MMBatchData& cpu_inputs,
      const MMBatchData& device_inputs,
      StreamEventPtr producer_event);

  void await_embeddings(
      EmbeddingAwaitRequest request,
      std::function<void(std::vector<EmbeddingLeaseResult>)> done);
  void release_embeddings(std::span<const uint64_t> lease_ids);
  bool cancel_embedding_request(const std::string& uid,
                                int64_t deadline_unix_ms);
  bool shutdown(std::chrono::milliseconds timeout);

 private:
  using TimePoint = std::chrono::steady_clock::time_point;

  struct BatchWaiter {
    uint64_t waiter_id = 0;
    TimePoint deadline{};
    size_t remaining = 0;
    bool finished = false;
    std::vector<EmbeddingLeaseResult> results;
    std::function<void(std::vector<EmbeddingLeaseResult>)> done;
  };

  struct WaiterRef {
    std::shared_ptr<BatchWaiter> waiter;
    size_t index = 0;
  };

  struct StagedSlot {
    uint64_t lease_id = 0;
    torch::Tensor tensor;
    uint64_t address = 0;
    uint64_t nbytes = 0;
    int64_t rows = 0;
    TimePoint expires_at{};
  };

  struct Entry {
    bool staging_in_flight = false;
    std::optional<StagedSlot> staged;
    std::vector<WaiterRef> waiters;
  };

  class CallbackLink;

  void finish_waiter_locked(
      const std::shared_ptr<BatchWaiter>& waiter,
      const Status& fallback_error,
      std::vector<std::function<void()>>& deferred_callbacks);
  void resolve_waiter_item_locked(
      const std::shared_ptr<BatchWaiter>& waiter,
      size_t index,
      EmbeddingLeaseResult result,
      std::vector<std::function<void()>>& deferred_callbacks);
  void evict_expired_locked(
      TimePoint now,
      std::vector<std::function<void()>>& deferred_callbacks);
  void on_staged(std::vector<EmbeddingDeliveryIdentity> identities,
                 std::vector<torch::Tensor> staged_tensors);
  void on_waiter_timeout(uint64_t waiter_id);
  void on_lease_ttl(uint64_t lease_id);
  void schedule_at(TimePoint due, std::function<void()> task);
  EmbeddingLeaseHandle make_handle_locked(const StagedSlot& slot,
                                          TimePoint now) const;

  const size_t max_inflight_deliveries_;
  const std::string mooncake_endpoint_;
  const std::chrono::milliseconds lease_ttl_;
  std::unique_ptr<EmbeddingSendPool> pool_;
  std::shared_ptr<CallbackLink> callback_link_;

  std::mutex mutex_;
  bool stopping_ = false;
  uint64_t next_lease_id_ = 0;
  uint64_t next_waiter_id_ = 0;
  std::unordered_map<EmbeddingDeliveryIdentity,
                     Entry,
                     EmbeddingDeliveryIdentityHash>
      entries_;
  std::unordered_map<uint64_t, EmbeddingDeliveryIdentity> lease_index_;
  std::unordered_map<uint64_t, std::shared_ptr<BatchWaiter>> active_waiters_;
  std::unordered_set<std::string> cancelled_requests_;
};

}  // namespace xllm
