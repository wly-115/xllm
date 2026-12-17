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

#include <Mooncake/mooncake-transfer-engine/include/transfer_engine.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/kv_cache_transfer/mooncake_transfer_engine.h"
#include "core/util/registered_slab_pool.h"

namespace xllm {

namespace mooncake_embedding_internal {

enum class BatchFreeState : int8_t {
  FREED = 0,
  BUSY = 1,
  FAILED = 2,
};

using QueryTask =
    std::function<std::optional<mooncake::TransferStatusEnum>(size_t)>;
using FreeBatchState = std::function<BatchFreeState()>;

// Non-fatal wait and retirement helper for read_batch. Handles peer disconnect,
// TIMEOUT, and busy batch release without aborting the process.
void wait_for_reads(
    size_t task_count,
    bool submitted,
    const QueryTask& query_task,
    const EmbeddingReader::ReadCompletion& complete,
    const FreeBatchState& free_batch,
    std::chrono::milliseconds retirement_timeout = std::chrono::seconds(30));

}  // namespace mooncake_embedding_internal

class MooncakeEmbeddingTransfer final
    : public EmbeddingReader,
      public std::enable_shared_from_this<MooncakeEmbeddingTransfer> {
 public:
  static std::shared_ptr<MooncakeEmbeddingTransfer> open(
      uint16_t listen_port,
      const torch::Device& device);

  static RegisteredSlabPool::Options build_slab_options(
      const std::shared_ptr<MooncakeEmbeddingTransfer>& transfer,
      int64_t capacity_bytes,
      const torch::Device& device);

  const std::string& endpoint() const { return endpoint_; }

  RegisteredSlabPool::RegistrationResult register_memory(
      const torch::Tensor& storage);
  void read_batch(std::span<const EmbeddingRead> reads,
                  const ReadCompletion& complete) override;

 private:
  struct AddressRange {
    uintptr_t begin = 0;
    uintptr_t end = 0;
  };

  // Borrows the KV transfer engine, which outlives every embedding pool:
  // MooncakeTransferEngineCore shuts down only after the serving owners exit.
  MooncakeEmbeddingTransfer(TransferEngine* engine, std::string endpoint);

  bool is_registered_local_range(const void* data, uint64_t length);
  mooncake::SegmentHandle open_ascend_segment(const std::string& endpoint);
  void mark_endpoint_stale(const std::string& endpoint);

  TransferEngine* const engine_;
  const std::string endpoint_;
  // Registered storage stays pinned while peers may read from it.
  std::mutex mutex_;
  std::vector<torch::Tensor> registered_storage_;
  std::vector<AddressRange> registered_ranges_;
  // Endpoints whose previous transfer failed; force-refreshed on next open.
  std::unordered_set<std::string> stale_endpoints_;
};

}  // namespace xllm
