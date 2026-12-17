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

#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/framework/embedding_transfer/embedding_receive_request.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/runtime/worker_client.h"

namespace xllm {

class EmbeddingReceiveState;

// Prefill-master coordinator for Pull-mode EPD:
//   1. Fires async AwaitEmbedding per item in parallel to each item's Encoder.
//   2. As soon as an item's handle returns, broadcasts PullEmbeddingItem to
//      every rank in the pinned dp_rank (preserving per-item chunked prefill).
//   3. Marks the item ready on EmbeddingReceiveState once all ranks finish
//      READ, and sends fire-and-forget ReleaseEmbedding(lease_id) to Encoder.
class EmbeddingReceiveCoordinator final {
 public:
  EmbeddingReceiveCoordinator(
      uint32_t dp_size,
      uint32_t dp_group_size,
      std::vector<std::shared_ptr<WorkerClient>> workers,
      std::chrono::milliseconds receive_timeout,
      std::chrono::milliseconds shutdown_timeout);
  ~EmbeddingReceiveCoordinator();

  std::shared_ptr<EmbeddingReceiveState> start(
      std::string request_uid,
      std::string attach_id,
      int32_t dp_rank,
      const EmbeddingReceiveRequest& request);
  bool cancel_receive(std::string uid, int64_t deadline_unix_ms);
  void shutdown();

 private:
  class State;
  const std::shared_ptr<State> state_;
};

}  // namespace xllm
