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

#include <absl/time/time.h>
#include <bvar/status.h>
#include <folly/MPMCQueue.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "core/common/macros.h"
#include "core/common/types.h"
#include "core/scheduler/scheduler.h"
#include "core/scheduler/service_load_reporter.h"
#include "core/util/threadpool.h"

namespace xllm {

class Engine;

// Per-request-type policy of DynamicBatchScheduler. Every specialization lives
// next to its request type's scheduler wiring (DiT:
// scheduler/dit_scheduler.h), so the generic scheduler never names a concrete
// request, batch or engine type.
//
// A specialization must provide:
//   using Batch = ...;   // add(const std::shared_ptr<RequestT>&), size(),
//                        // empty()
//   using Engine = ...;  // step(std::vector<Batch>&)
//   static bool compatible(const std::shared_ptr<RequestT>& batch_head,
//                          const std::shared_ptr<RequestT>& candidate);
//   static int64_t cost(const std::shared_ptr<RequestT>& request);
//   static void respond(const std::shared_ptr<RequestT>& request,
//                       bool disable_log_stats);
//   static void fail(const std::shared_ptr<RequestT>& request, Status status);
//   static void on_cancelled(const std::shared_ptr<RequestT>& request);
//   static constexpr std::string_view kDeferredQueueMetric;
template <typename RequestT>
class DynamicBatchTraits;

// Runs output generation and the terminal callback in one task per request.
template <typename RequestT>
class DynamicBatchResponseProcessor final {
 public:
  explicit DynamicBatchResponseProcessor(bool disable_log_stats = false);
  ~DynamicBatchResponseProcessor();

  void process_completed_request(std::shared_ptr<RequestT> request);
  void process_failed_request(std::shared_ptr<RequestT> request, Status status);
  void process_cancelled_request(std::shared_ptr<RequestT> request);

  void wait_completion();

 private:
  DISALLOW_COPY_AND_ASSIGN(DynamicBatchResponseProcessor);

  ThreadPool response_threadpool_;

  bool disable_log_stats_ = false;
};

// Request-level dynamic batching: one batch per step, never shared across
// request types.
template <typename RequestT>
class DynamicBatchScheduler : public SchedulerBase, public ServiceLoadReporter {
 public:
  struct Options {
    PROPERTY(int32_t, max_request_per_batch) = 4;
    // <= 0 disables cost bounding.
    PROPERTY(int64_t, max_cost_per_batch) = 0;
    PROPERTY(size_t, request_queue_size) = 100;
    PROPERTY(bool, disable_log_stats) = false;
    PROPERTY(int64_t, server_idx) = 0;
  };

  // engine is cast to DynamicBatchTraits<RequestT>::Engine.
  DynamicBatchScheduler(Engine* engine, const Options& options);
  ~DynamicBatchScheduler() override;

  bool add_request(std::shared_ptr<RequestT>& request);

  void step(const absl::Duration& timeout) override;
  void generate() override;
  void incr_pending_requests(size_t count) override;
  void decr_pending_requests() override;
  size_t num_pending_requests() override {
    return pending_requests_.load(std::memory_order_relaxed);
  }

  uint32_t get_waiting_requests_num() const override;
  // Dynamic batching keeps no per-token latency history.
  void get_latency_metrics(std::vector<int64_t>& ttft,
                           std::vector<int64_t>& tbt) override;

 protected:
  explicit DynamicBatchScheduler(const Options& options);

  void report_request_queue_metrics();

  const Options options_;

  typename DynamicBatchTraits<RequestT>::Engine* engine_ = nullptr;

  // The scheduler owns the queued requests.
  folly::MPMCQueue<std::shared_ptr<RequestT>> request_queue_;

  std::vector<std::shared_ptr<RequestT>> running_requests_;

  // Read first; batching stops at the first incompatible request, so at most
  // one request stays deferred.
  folly::MPMCQueue<std::shared_ptr<RequestT>> deferred_requests_;

  std::unique_ptr<DynamicBatchResponseProcessor<RequestT>> response_handler_;

  // the number of requests whose input-handling tasks have not finished
  std::atomic<size_t> pending_requests_{0};

  // build a batch of requests from the priority queue
  std::vector<typename DynamicBatchTraits<RequestT>::Batch> prepare_batch();

 private:
  const std::string server_label_;
  bvar::Status<double>* ingress_requests_metric_ = nullptr;
  bvar::Status<double>* deferred_requests_metric_ = nullptr;
  bvar::Status<double>* waiting_requests_metric_ = nullptr;

  std::vector<typename DynamicBatchTraits<RequestT>::Batch> schedule_request(
      const absl::Duration& timeout);

  // process the batch output
  void process_batch_output();

  // Cancel queued/deferred/running requests and notify their callbacks.
  void abort_all_requests();
};

}  // namespace xllm
