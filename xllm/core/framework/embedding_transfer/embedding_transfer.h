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

#include <absl/hash/hash.h>
#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <torch/torch.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/types.h"
#include "core/util/hash_util.h"
#include "embedding_transfer.pb.h"

namespace xllm {

// Pull-mode EPD embedding transfer protocol:
// 1. xllm-service routes Encode to Encoder(s) and sends EmbeddingReceiveSource
//    to Prefill without knowing Prefill's dp_rank.
// 2. Prefill selects dp_rank, groups items by Encoder endpoint, and sends
//    one async batched AwaitEmbedding per Encoder; Encoder waits until the
//    items finish staging and returns read-only lease handles.
// 3. As soon as an Encoder group's handles arrive, Prefill Master broadcasts
//    one batched PullEmbeddingItem to all ranks of the selected dp_rank. Each
//    worker pulls all items in that group via a single Mooncake read_batch()
//    guarded by local monotonic relative-lease fences before and after READ.
// 4. Once all ranks finish READ, Prefill marks those items ready (advancing
//    chunked prefill) and queues their lease_ids into a background per-Encoder
//    coalesced ReleaseEmbedding batcher (with Encoder TTL as fallback).

inline constexpr int32_t kEmbeddingRpcTimeoutMs = 8'000;
inline constexpr auto kEmbeddingShutdownTimeout = std::chrono::seconds(30);
inline constexpr int32_t kEmbeddingShutdownRpcTimeoutMs = static_cast<int32_t>(
    std::chrono::duration_cast<std::chrono::milliseconds>(
        kEmbeddingShutdownTimeout + std::chrono::seconds(5))
        .count());
inline constexpr auto kDefaultEmbeddingLeaseTtl = std::chrono::seconds(30);
inline constexpr auto kDefaultLeaseSafetyMargin =
    std::chrono::milliseconds(500);

inline int64_t unix_ms_now() { return absl::ToUnixMillis(absl::Now()); }

inline std::optional<std::chrono::milliseconds> remaining_wait_unix_ms(
    int64_t deadline_unix_ms) {
  const auto now = std::chrono::steady_clock::now();
  const int64_t wall_ms = unix_ms_now();
  if (deadline_unix_ms <= wall_ms) {
    return std::nullopt;
  }
  const int64_t max_wait_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::time_point::max() - now)
          .count();
  if (deadline_unix_ms - wall_ms > max_wait_ms) {
    return std::nullopt;
  }
  return std::chrono::milliseconds(deadline_unix_ms - wall_ms);
}

struct EmbeddingReceiveItem {
  uint32_t mm_item_index = 0;
  XXH3Key mm_hash;
  int64_t rows = 0;
};

struct EmbeddingReceiveSource {
  std::string endpoint;
  uint32_t mm_item_index = 0;
  XXH3Key mm_hash;
  int64_t rows = 0;
};

std::optional<int64_t> embedding_nbytes(torch::IntArrayRef shape,
                                        torch::ScalarType dtype);

struct EmbeddingDeliveryIdentity {
  std::string request_uid;
  uint32_t mm_item_index = 0;
  XXH3Key mm_hash;
};

inline bool operator==(const EmbeddingDeliveryIdentity& left,
                       const EmbeddingDeliveryIdentity& right) {
  return left.request_uid == right.request_uid &&
         left.mm_item_index == right.mm_item_index &&
         left.mm_hash == right.mm_hash;
}

class EmbeddingDeliveryIdentityHash final {
 public:
  size_t operator()(const EmbeddingDeliveryIdentity& identity) const {
    return absl::HashOf(
        identity.request_uid,
        identity.mm_item_index,
        std::string_view(reinterpret_cast<const char*>(identity.mm_hash.data),
                         sizeof(identity.mm_hash.data)));
  }
};

struct EmbeddingShardLayout {
  int64_t rows = 0;
  int64_t row_bytes = 0;
  int64_t slot_rows = 0;
  int64_t count = 0;
  int64_t source_offset = 0;
  int64_t length = 0;
};

EmbeddingShardLayout embedding_shard_layout(int64_t rows,
                                            int64_t row_bytes,
                                            uint32_t shard_index,
                                            uint32_t shard_count);

struct EmbeddingLeaseHandle {
  std::string mooncake_endpoint;
  uint64_t address = 0;
  uint64_t nbytes = 0;
  uint64_t lease_id = 0;
  uint32_t lease_ms = 0;
  int64_t rows = 0;
};

struct EmbeddingLeaseResult {
  Status status;
  std::optional<EmbeddingLeaseHandle> handle;
};

struct EmbeddingAwaitRequest {
  std::vector<EmbeddingDeliveryIdentity> identities;
  std::chrono::milliseconds remaining_budget{0};
};

struct EmbeddingPullItem {
  std::string request_uid;
  std::string attach_id;
  uint32_t mm_item_index = 0;
  EmbeddingLeaseHandle handle;
  std::chrono::milliseconds remaining_lease{0};
};

enum class EmbeddingReadState : int8_t {
  SUCCEEDED = 0,
  FAILED = 1,
  // Transport retirement could not be proven; destination must not be reused.
  UNSAFE = 2,
};

struct EmbeddingRead {
  std::string endpoint;
  uint64_t remote_address = 0;
  uint64_t length = 0;
  // Caller keeps the destination tensor alive until read_batch completes.
  torch::Tensor destination;
  uint64_t destination_offset = 0;
};

class EmbeddingReader {
 public:
  using ReadCompletion = std::function<void(size_t, EmbeddingReadState)>;

  virtual ~EmbeddingReader() = default;
  virtual void read_batch(std::span<const EmbeddingRead> reads,
                          const ReadCompletion& complete) = 0;
};

bool is_valid_embedding_lease_handle(const EmbeddingLeaseHandle& handle);

void embedding_await_request_to_proto(const EmbeddingAwaitRequest& request,
                                      proto::AwaitEmbeddingRequest* proto_req);
std::optional<EmbeddingAwaitRequest> proto_to_embedding_await_request(
    const proto::AwaitEmbeddingRequest& proto_req);

void embedding_lease_results_to_proto(
    std::span<const EmbeddingLeaseResult> results,
    proto::AwaitEmbeddingResponse* response);
std::vector<EmbeddingLeaseResult> proto_to_embedding_lease_results(
    const proto::AwaitEmbeddingResponse& response);

void embedding_pull_items_to_proto(std::span<const EmbeddingPullItem> items,
                                   proto::PullEmbeddingItemRequest* proto_req);
std::optional<std::vector<EmbeddingPullItem>> proto_to_embedding_pull_items(
    const proto::PullEmbeddingItemRequest& proto_req);

void embedding_pull_status_to_proto(const Status& status,
                                    proto::PullEmbeddingItemResponse* response);
Status proto_to_embedding_pull_status(
    const proto::PullEmbeddingItemResponse& response);

}  // namespace xllm
