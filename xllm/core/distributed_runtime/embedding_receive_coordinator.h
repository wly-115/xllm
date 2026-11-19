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
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/framework/multimodal/embedding_span.h"
#include "core/util/threadpool.h"

namespace xllm {

class EmbeddingReceiveState;
class WorkerClient;

// Runs the Prefill protocol from embedding_transfer.h on a single control
// queue. The scheduler sees readiness through EmbeddingReceiveState.
class EmbeddingReceiveCoordinator final {
 public:
  EmbeddingReceiveCoordinator(
      uint32_t dp_size,
      uint32_t local_tp_size,
      std::vector<std::shared_ptr<WorkerClient>> workers,
      std::chrono::milliseconds shutdown_timeout);
  ~EmbeddingReceiveCoordinator();

  void set_report_endpoint(std::string report_endpoint);
  // Starts a receive for a Service-assigned request UID. The DP rank must
  // be in [0, dp_size). Ingress validation guarantees unique mm_item_index
  // values across sources.
  std::shared_ptr<EmbeddingReceiveState> start(
      std::string request_uid,
      int32_t dp_rank,
      std::vector<EmbeddingReceiveSource> sources,
      std::optional<std::vector<EmbeddingSpan>> embedding_spans = std::nullopt);
  void shutdown();
  // Forwards each report to the worker of its rank and returns their acks.
  void report_async(std::vector<EmbeddingTargetReport> reports,
                    std::function<void(std::vector<EmbeddingTargetAck>)> done);

 private:
  using TimePoint = std::chrono::steady_clock::time_point;
  // PREPARING collects worker buffers before submitting any Accept.
  // DELIVERING submits Accepts and tracks per-rank write acknowledgements.
  // WAITING_TO_FINISH waits for outstanding RPCs and consumer release after
  // all items become readable or the receive fails.
  // FINISHING retries the same Finish until every worker that may hold memory
  // confirms its writes have drained.
  enum class Phase { PREPARING, DELIVERING, WAITING_TO_FINISH, FINISHING };

  struct ItemProgress {
    uint32_t mm_item_index = 0;
    std::string source_endpoint;
    EmbeddingTensorSpec tensor;
    std::vector<EmbeddingWriteTarget> targets;
    // Only definitive rejection lets Finish assert that a write never began.
    bool may_write = false;
    std::unordered_set<uint32_t> readable_global_ranks;
  };

  struct PendingReceive {
    Phase phase = Phase::PREPARING;
    std::shared_ptr<EmbeddingReceiveState> consumer_state;
    uint32_t first_global_rank = 0;
    int64_t prepare_deadline_unix_ms = 0;
    TimePoint expires_at;
    size_t pending_rpcs = 0;
    // Indexed by local rank within this DP group. True means the worker may
    // still hold an allocation and must acknowledge Finish.
    std::vector<bool> finish_pending_by_local_rank;
    std::vector<ItemProgress> items;
    std::unordered_map<uint32_t, size_t> item_positions;
    // Populated on entry to FINISHING and reused for retries.
    std::vector<uint32_t> not_written_mm_item_indices;
    std::chrono::milliseconds finish_backoff{100};
    bool retry_scheduled = false;
  };

  // The link gates posting by late callbacks without extending the lifetime
  // of the coordinator or letting its control thread destroy its own queue.
  class CallbackLink;
  using Event = folly::Function<void(EmbeddingReceiveCoordinator&)>;
  static void post(const std::weak_ptr<CallbackLink>& link, Event event);
  void schedule(TimePoint due, Event event);
  void start_on_control(std::vector<EmbeddingReceiveSource> sources,
                        uint32_t first_global_rank,
                        std::shared_ptr<EmbeddingReceiveState> consumer_state);
  PendingReceive* find_receive(const std::string& request_uid);
  PendingReceive& require_receive(const std::string& request_uid);
  void prepare(PendingReceive& receive);
  void complete_prepare(PendingReceive& receive,
                        uint32_t local_rank,
                        EmbeddingReceivePreparation preparation);
  void submit_accepts(PendingReceive& receive);
  void apply_ack(const EmbeddingTargetAck& ack);
  // May erase the receive if cleanup has already drained.
  void fail(PendingReceive& receive, Status status);
  void progress_finish(PendingReceive& receive);
  void complete_finish(const std::string& request_uid,
                       uint32_t local_rank,
                       bool writes_drained);
  // Erases the receive once no worker may still hold memory for it. Requires
  // no outstanding RPC or Finish retry.
  bool erase_if_finished(const PendingReceive& receive);

  const uint32_t dp_size_;
  const uint32_t local_tp_size_;
  const std::vector<std::shared_ptr<WorkerClient>> workers_;
  const std::chrono::milliseconds shutdown_timeout_;
  const std::shared_ptr<CallbackLink> callback_link_;
  std::atomic<bool> stopping_{false};
  std::mutex shutdown_mutex_;

  // Accessed only on control_.
  std::string report_endpoint_;
  std::unordered_map<std::string, PendingReceive> receives_;
  std::optional<std::promise<void>> drained_;
  ThreadPool control_{/*num_threads=*/1,
                      /*cpu_binding=*/false,
                      /*pool_name=*/"embedding-receive"};
};

}  // namespace xllm
