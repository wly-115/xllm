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
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/common/types.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/platform/stream_event.h"
#include "core/util/registered_slab_pool.h"

namespace xllm {

class EmbeddingReceivePool final {
 public:
  using RecordReleaseEvent =
      std::function<std::function<StreamEventQueryStatus()>()>;

  struct Options {
    RegisteredSlabPool::Options slab;
    uint32_t rank = 0;
    // Required. Opens the transport reader and wires memory registration for
    // the local slab pool.
    std::function<bool(RegisteredSlabPool::Options&,
                       std::shared_ptr<EmbeddingReader>&)>
        open_memory;
    // Required. Called on the consumer's current stream when returning shards.
    RecordReleaseEvent record_release_event;
    // Safety margin subtracted from the remote lease before and after READ to
    // prevent reading overwritten remote memory.
    std::chrono::milliseconds lease_safety_margin = kDefaultLeaseSafetyMargin;
  };

  struct Acquisition {
    std::string attach_id;
    uint32_t mm_item_index = 0;
  };

  struct Shard {
    std::string request_uid;
    std::string attach_id;
    uint32_t mm_item_index = 0;
    torch::Tensor slot;
    int64_t rows = 0;
    int64_t slot_rows = 0;
    uint32_t shard_count = 1;
  };

  explicit EmbeddingReceivePool(Options options);
  ~EmbeddingReceivePool();

  bool init(int64_t columns, torch::ScalarType dtype, uint32_t shard_count);

  // Pulls this rank's shards for one or more multimodal items from remote
  // Encoder slab(s) into local registered memory via a single batched
  // read_batch(), fenced before and after READ by local monotonic lease
  // deadlines.
  Status pull_items(std::span<const EmbeddingPullItem> items);

  // Convenience wrapper for pulling a single item.
  Status pull_item(const EmbeddingPullItem& item) {
    return pull_items(std::span<const EmbeddingPullItem>(&item, 1));
  }

  // Drops all unacquired items for request_uid immediately. When attach_id
  // is non-null and the request was tracked, writes its attach id.
  void release_request(const std::string& request_uid,
                       std::string* attach_id = nullptr);

  std::vector<std::optional<Shard>> acquire_received_shards(
      std::span<const Acquisition> acquisitions);
  void release_received_shards(std::span<std::optional<Shard>> shards);
  void release_unconsumed_shards(const std::string& attach_id,
                                 uint32_t before_mm_item_index);
  void release_all_unconsumed_shards(const std::string& attach_id);
  void shutdown(std::chrono::milliseconds timeout);

 private:
  class State;
  const std::shared_ptr<State> state_;
};

std::vector<torch::Tensor> rebuild_received_embedding_shards(
    std::span<const EmbeddingReceivePool::Shard> shards,
    const std::function<torch::Tensor(const torch::Tensor&)>& allgather);

class ReceivedEmbeddingCache final {
 public:
  std::vector<EmbeddingReceivePool::Acquisition> collect_missing(
      std::span<const EmbeddingReceivePool::Acquisition> requested) const;

  void insert_batch(std::span<const EmbeddingReceivePool::Shard> shards,
                    std::vector<torch::Tensor> embeddings);

  std::optional<torch::Tensor> find(const std::string& attach_id,
                                    uint32_t mm_item_index) const;

  void retire(std::span<const std::pair<std::string, uint32_t>> completed,
              const std::unordered_map<std::string, uint32_t>& earliest_item);

  void erase_request(const std::string& attach_id);

 private:
  mutable std::mutex mutex_;
  std::unordered_map<std::string, std::unordered_map<uint32_t, torch::Tensor>>
      entries_;
};

}  // namespace xllm
