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

#include "core/distributed_runtime/embedding_receive_coordinator.h"

#include <brpc/channel.h>
#include <brpc/controller.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Future.h>
#include <folly/futures/ThreadWheelTimekeeper.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "core/framework/embedding_transfer/embedding_receive_state.h"

namespace xllm {
namespace {

constexpr size_t kMaxEarlyCancels = 4096;
constexpr size_t kReleaseBatchThreshold = 16;
constexpr auto kReleaseCoalesceWindow = std::chrono::milliseconds(25);

folly::ThreadWheelTimekeeper* release_coalesce_timekeeper() {
  static auto* timekeeper = new folly::ThreadWheelTimekeeper();
  return timekeeper;
}

std::shared_ptr<brpc::Channel> get_encoder_channel(
    const std::string& endpoint) {
  static std::mutex cache_mutex;
  static std::unordered_map<std::string, std::shared_ptr<brpc::Channel>>
      channel_cache;
  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    const auto it = channel_cache.find(endpoint);
    if (it != channel_cache.end()) {
      return it->second;
    }
  }
  auto channel = std::make_shared<brpc::Channel>();
  brpc::ChannelOptions options;
  options.connect_timeout_ms = kEmbeddingRpcTimeoutMs;
  options.timeout_ms = kEmbeddingRpcTimeoutMs;
  options.max_retry = 0;
  if (channel->Init(endpoint.c_str(), "", &options) != 0) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(cache_mutex);
  return channel_cache.try_emplace(endpoint, std::move(channel)).first->second;
}

class AwaitClosure final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<AwaitClosure> self(this);
    if (controller_.Failed()) {
      const StatusCode code = controller_.ErrorCode() == brpc::ERPCTIMEDOUT
                                  ? StatusCode::DEADLINE_EXCEEDED
                                  : (controller_.ErrorCode() == ECANCELED
                                         ? StatusCode::CANCELLED
                                         : StatusCode::UNAVAILABLE);
      std::vector<EmbeddingLeaseResult> failed;
      failed.reserve(expected_count_);
      for (size_t i = 0; i < expected_count_; ++i) {
        failed.emplace_back(EmbeddingLeaseResult{
            .status = {code, controller_.ErrorText()}, .handle = std::nullopt});
      }
      done_(std::move(failed));
      return;
    }
    done_(proto_to_embedding_lease_results(response_));
  }

  std::shared_ptr<brpc::Channel> channel_;
  brpc::Controller controller_;
  proto::AwaitEmbeddingRequest request_;
  proto::AwaitEmbeddingResponse response_;
  size_t expected_count_ = 0;
  std::function<void(std::vector<EmbeddingLeaseResult>)> done_;
};

class ReleaseClosure final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<ReleaseClosure> self(this);
    if (controller_.Failed()) {
      VLOG(1) << "Async ReleaseEmbedding batch failed (TTL will reclaim): "
              << controller_.ErrorText();
    }
  }

  std::shared_ptr<brpc::Channel> channel_;
  brpc::Controller controller_;
  proto::ReleaseEmbeddingRequest request_;
  proto::ReleaseEmbeddingResponse response_;
};

brpc::CallId send_await_embeddings(
    const std::string& endpoint,
    const EmbeddingAwaitRequest& request,
    std::function<void(std::vector<EmbeddingLeaseResult>)> done) {
  std::shared_ptr<brpc::Channel> channel = get_encoder_channel(endpoint);
  if (!channel) {
    std::vector<EmbeddingLeaseResult> failed;
    failed.reserve(request.identities.size());
    for (size_t i = 0; i < request.identities.size(); ++i) {
      failed.emplace_back(EmbeddingLeaseResult{
          .status = {StatusCode::UNAVAILABLE,
                     "failed to connect to encoder endpoint"},
          .handle = std::nullopt});
    }
    done(std::move(failed));
    return INVALID_BTHREAD_ID;
  }
  auto call = std::make_unique<AwaitClosure>();
  call->channel_ = channel;
  call->expected_count_ = request.identities.size();
  call->done_ = std::move(done);
  embedding_await_request_to_proto(request, &call->request_);
  const int64_t timeout_ms = std::clamp<int64_t>(
      request.remaining_budget.count() + 1000, 1000, 600'000);
  call->controller_.set_timeout_ms(timeout_ms);
  const brpc::CallId call_id = call->controller_.call_id();
  proto::EmbeddingControlService_Stub stub(channel.get());
  AwaitClosure* pending = call.release();
  stub.AwaitEmbedding(
      &pending->controller_, &pending->request_, &pending->response_, pending);
  return call_id;
}

void send_release_embeddings_async(const std::string& endpoint,
                                   const std::vector<uint64_t>& lease_ids) {
  if (lease_ids.empty()) {
    return;
  }
  std::shared_ptr<brpc::Channel> channel = get_encoder_channel(endpoint);
  if (!channel) {
    return;
  }
  auto call = std::make_unique<ReleaseClosure>();
  call->channel_ = channel;
  call->request_.mutable_lease_ids()->Reserve(
      static_cast<int32_t>(lease_ids.size()));
  for (uint64_t id : lease_ids) {
    if (id != 0) {
      call->request_.add_lease_ids(id);
    }
  }
  if (call->request_.lease_ids().empty()) {
    return;
  }
  call->controller_.set_timeout_ms(kEmbeddingRpcTimeoutMs);
  proto::EmbeddingControlService_Stub stub(channel.get());
  ReleaseClosure* pending = call.release();
  stub.ReleaseEmbedding(
      &pending->controller_, &pending->request_, &pending->response_, pending);
}

}  // namespace

class EmbeddingReceiveCoordinator::State final
    : public std::enable_shared_from_this<State> {
 public:
  State(uint32_t dp_size,
        uint32_t dp_group_size,
        std::vector<std::shared_ptr<WorkerClient>> workers,
        std::chrono::milliseconds receive_timeout)
      : dp_size_(dp_size),
        dp_group_size_(dp_group_size),
        workers_(std::move(workers)),
        receive_timeout_(receive_timeout) {
    CHECK_GT(dp_size_, 0u);
    CHECK_GT(dp_group_size_, 0u);
    CHECK_EQ(workers_.size(), static_cast<size_t>(dp_size_) * dp_group_size_);
    CHECK_GT(receive_timeout_.count(), 0);
  }

  std::shared_ptr<EmbeddingReceiveState> start(
      std::string request_uid,
      std::string attach_id,
      int32_t dp_rank,
      const EmbeddingReceiveRequest& request) {
    CHECK(!request_uid.empty());
    CHECK(request.sources != nullptr && !request.sources->empty());
    CHECK_GE(dp_rank, 0);
    CHECK_LT(static_cast<uint32_t>(dp_rank), dp_size_);

    auto session = std::make_shared<ReceiveSession>();
    session->request_uid = std::move(request_uid);
    session->attach_id = std::move(attach_id);
    session->first_global_rank =
        static_cast<uint32_t>(dp_rank) * dp_group_size_;
    session->deadline = std::chrono::steady_clock::now() + receive_timeout_;
    session->remaining_items = request.sources->size();

    std::weak_ptr<State> weak_self = weak_from_this();
    auto consumer_state = std::make_shared<EmbeddingReceiveState>(
        request.sources->size(),
        session->request_uid,
        [weak_self, uid = session->request_uid]() {
          if (std::shared_ptr<State> self = weak_self.lock()) {
            self->on_consumer_done(uid);
          }
        },
        request.spans);
    session->consumer_state = consumer_state;

    bool rejected = false;
    Status reject_status;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) {
        rejected = true;
        reject_status = {StatusCode::UNAVAILABLE,
                         "embedding receive coordinator is stopping"};
      } else if (early_cancels_.erase(session->request_uid) > 0) {
        rejected = true;
        reject_status = {StatusCode::CANCELLED, "embedding receive cancelled"};
      } else if (!sessions_.emplace(session->request_uid, session).second) {
        rejected = true;
        reject_status = {StatusCode::INVALID_ARGUMENT,
                         "duplicate embedding receive request"};
      }
    }
    if (rejected) {
      session->cancelled.store(true, std::memory_order_release);
      consumer_state->publish_failure(std::move(reject_status));
      return consumer_state;
    }

    // Group items by Encoder endpoint so each Encoder receives a single
    // batched AwaitEmbedding RPC and returns a batch ready for a single P
    // Worker PullEmbeddingItem -> read_batch() call.
    std::vector<std::pair<std::string, std::vector<EmbeddingReceiveSource>>>
        groups;
    std::unordered_map<std::string, size_t> group_index;
    groups.reserve(request.sources->size());
    for (const EmbeddingReceiveSource& source : *request.sources) {
      const auto [it, inserted] =
          group_index.try_emplace(source.endpoint, groups.size());
      if (inserted) {
        groups.emplace_back(source.endpoint,
                            std::vector<EmbeddingReceiveSource>{source});
      } else {
        groups[it->second].second.emplace_back(source);
      }
    }

    for (auto& [endpoint, group_sources] : groups) {
      EmbeddingAwaitRequest await_req;
      await_req.remaining_budget = receive_timeout_;
      await_req.identities.reserve(group_sources.size());
      for (const EmbeddingReceiveSource& src : group_sources) {
        await_req.identities.emplace_back(
            EmbeddingDeliveryIdentity{.request_uid = session->request_uid,
                                      .mm_item_index = src.mm_item_index,
                                      .mm_hash = src.mm_hash});
      }
      const std::string ep = endpoint;
      const brpc::CallId call_id = send_await_embeddings(
          ep,
          await_req,
          [weak_self, session, ep, group_sources = std::move(group_sources)](
              std::vector<EmbeddingLeaseResult> results) mutable {
            if (std::shared_ptr<State> self = weak_self.lock()) {
              self->on_await_batch_done(
                  session, ep, std::move(group_sources), std::move(results));
            }
          });
      if (call_id != INVALID_BTHREAD_ID) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (session->cancelled.load(std::memory_order_acquire)) {
          brpc::StartCancel(call_id);
        } else {
          session->inflight_awaits.emplace_back(call_id);
        }
      }
    }
    return consumer_state;
  }

  bool cancel_receive(std::string uid) {
    std::shared_ptr<ReceiveSession> session;
    std::vector<brpc::CallId> to_cancel;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) {
        return false;
      }
      const auto it = sessions_.find(uid);
      if (it == sessions_.end()) {
        if (early_cancels_.size() >= kMaxEarlyCancels) {
          early_cancels_.clear();
        }
        early_cancels_.insert(std::move(uid));
        return true;
      }
      session = std::move(it->second);
      sessions_.erase(it);
      session->cancelled.store(true, std::memory_order_release);
      to_cancel = std::move(session->inflight_awaits);
    }
    for (brpc::CallId call_id : to_cancel) {
      brpc::StartCancel(call_id);
    }
    session->consumer_state->publish_failure(
        {StatusCode::CANCELLED, "embedding receive cancelled"});
    release_workers_once(session);
    return true;
  }

  void shutdown() {
    std::vector<std::shared_ptr<ReceiveSession>> active;
    std::vector<brpc::CallId> to_cancel;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stopping_) {
        return;
      }
      stopping_ = true;
      active.reserve(sessions_.size());
      for (auto& [uid, session] : sessions_) {
        session->cancelled.store(true, std::memory_order_release);
        for (brpc::CallId id : session->inflight_awaits) {
          to_cancel.emplace_back(id);
        }
        session->inflight_awaits.clear();
        active.emplace_back(std::move(session));
      }
      sessions_.clear();
    }
    for (brpc::CallId call_id : to_cancel) {
      brpc::StartCancel(call_id);
    }
    for (const auto& session : active) {
      session->consumer_state->publish_failure(
          {StatusCode::UNAVAILABLE, "embedding receive coordinator stopped"});
      release_workers_once(session);
    }
    flush_all_pending_releases();
  }

 private:
  struct ReceiveSession {
    std::string request_uid;
    std::string attach_id;
    uint32_t first_global_rank = 0;
    std::shared_ptr<EmbeddingReceiveState> consumer_state;
    std::chrono::steady_clock::time_point deadline{};
    std::vector<brpc::CallId> inflight_awaits;
    std::atomic<bool> cancelled{false};
    std::atomic<bool> workers_released{false};
    size_t remaining_items = 0;
  };

  void enqueue_releases(const std::string& endpoint,
                        std::vector<uint64_t> lease_ids) {
    if (lease_ids.empty()) {
      return;
    }
    std::vector<uint64_t> immediate_batch;
    bool schedule_timer = false;
    {
      std::lock_guard<std::mutex> lock(release_mutex_);
      auto& bucket = pending_releases_[endpoint];
      bucket.insert(bucket.end(), lease_ids.begin(), lease_ids.end());
      if (bucket.size() >= kReleaseBatchThreshold) {
        immediate_batch.swap(bucket);
        pending_releases_.erase(endpoint);
      } else if (!release_flush_scheduled_) {
        release_flush_scheduled_ = true;
        schedule_timer = true;
      }
    }
    if (!immediate_batch.empty()) {
      send_release_embeddings_async(endpoint, immediate_batch);
    }
    if (schedule_timer) {
      std::weak_ptr<State> weak_self = weak_from_this();
      folly::futures::sleep(kReleaseCoalesceWindow,
                            release_coalesce_timekeeper())
          .via(&folly::InlineExecutor::instance())
          .thenValue([weak_self](folly::Unit /*unused*/) {
            if (std::shared_ptr<State> self = weak_self.lock()) {
              self->flush_all_pending_releases();
            }
          });
    }
  }

  void flush_all_pending_releases() {
    std::unordered_map<std::string, std::vector<uint64_t>> drained;
    {
      std::lock_guard<std::mutex> lock(release_mutex_);
      drained.swap(pending_releases_);
      release_flush_scheduled_ = false;
    }
    for (const auto& [endpoint, ids] : drained) {
      if (!ids.empty()) {
        send_release_embeddings_async(endpoint, ids);
      }
    }
  }

  void on_consumer_done(const std::string& uid) {
    std::shared_ptr<ReceiveSession> session;
    std::vector<brpc::CallId> to_cancel;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      const auto it = sessions_.find(uid);
      if (it == sessions_.end()) {
        return;
      }
      session = std::move(it->second);
      sessions_.erase(it);
      session->cancelled.store(true, std::memory_order_release);
      to_cancel = std::move(session->inflight_awaits);
    }
    for (brpc::CallId call_id : to_cancel) {
      brpc::StartCancel(call_id);
    }
    release_workers_once(session);
  }

  void on_await_batch_done(const std::shared_ptr<ReceiveSession>& session,
                           const std::string& endpoint,
                           std::vector<EmbeddingReceiveSource> sources,
                           std::vector<EmbeddingLeaseResult> results) {
    std::vector<uint64_t> lease_ids;
    lease_ids.reserve(results.size());
    for (const EmbeddingLeaseResult& r : results) {
      if (r.handle.has_value() && r.handle->lease_id != 0) {
        lease_ids.emplace_back(r.handle->lease_id);
      }
    }

    if (session->cancelled.load(std::memory_order_acquire)) {
      enqueue_releases(endpoint, std::move(lease_ids));
      return;
    }

    if (results.size() != sources.size()) {
      finish_batch(session,
                   endpoint,
                   {},
                   std::move(lease_ids),
                   {StatusCode::UNAVAILABLE,
                    "encoder returned mismatched batch lease count"});
      return;
    }

    const auto remaining_req =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            session->deadline - std::chrono::steady_clock::now());
    if (remaining_req.count() <= 0) {
      finish_batch(
          session,
          endpoint,
          {},
          std::move(lease_ids),
          {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
      return;
    }

    std::vector<EmbeddingPullItem> pull_items;
    std::vector<uint32_t> mm_item_indices;
    pull_items.reserve(sources.size());
    mm_item_indices.reserve(sources.size());

    for (size_t i = 0; i < sources.size(); ++i) {
      if (!results[i].status.ok() || !results[i].handle.has_value()) {
        finish_batch(session,
                     endpoint,
                     {},
                     std::move(lease_ids),
                     results[i].status.ok() ? Status{StatusCode::UNAVAILABLE,
                                                     "missing lease handle"}
                                            : std::move(results[i].status));
        return;
      }
      EmbeddingLeaseHandle handle = std::move(*results[i].handle);
      if (handle.rows != sources[i].rows) {
        finish_batch(
            session,
            endpoint,
            {},
            std::move(lease_ids),
            {StatusCode::INVALID_ARGUMENT, "embedding row count mismatch"});
        return;
      }
      const uint32_t lease_ms = handle.lease_ms;
      mm_item_indices.emplace_back(sources[i].mm_item_index);
      pull_items.emplace_back(EmbeddingPullItem{
          .request_uid = session->request_uid,
          .attach_id = session->attach_id,
          .mm_item_index = sources[i].mm_item_index,
          .handle = std::move(handle),
          .remaining_lease =
              std::min(std::chrono::milliseconds(lease_ms), remaining_req)});
    }

    struct PullFanoutState {
      std::atomic<uint32_t> remaining;
      std::mutex err_mutex;
      Status first_error;
    };
    auto fanout = std::make_shared<PullFanoutState>();
    fanout->remaining.store(dp_group_size_, std::memory_order_relaxed);

    std::weak_ptr<State> weak_self = weak_from_this();
    for (uint32_t local_rank = 0; local_rank < dp_group_size_; ++local_rank) {
      const uint32_t global_rank = session->first_global_rank + local_rank;
      workers_[global_rank]
          ->pull_embedding_items_async(pull_items)
          .via(&folly::InlineExecutor::instance())
          .thenTry([weak_self,
                    session,
                    fanout,
                    endpoint,
                    mm_item_indices,
                    lease_ids](folly::Try<Status> reply) mutable {
            Status st = reply.hasValue()
                            ? std::move(reply.value())
                            : Status{StatusCode::UNAVAILABLE,
                                     "worker pull_embedding_items RPC failed"};
            if (!st.ok()) {
              std::lock_guard<std::mutex> g(fanout->err_mutex);
              if (fanout->first_error.ok()) {
                fanout->first_error = std::move(st);
              }
            }
            if (fanout->remaining.fetch_sub(1, std::memory_order_acq_rel) ==
                1) {
              Status final_status;
              {
                std::lock_guard<std::mutex> g(fanout->err_mutex);
                final_status = std::move(fanout->first_error);
              }
              if (std::shared_ptr<State> self = weak_self.lock()) {
                self->finish_batch(session,
                                   endpoint,
                                   mm_item_indices,
                                   std::move(lease_ids),
                                   std::move(final_status));
              } else {
                send_release_embeddings_async(endpoint, lease_ids);
              }
            }
          });
    }
  }

  void finish_batch(const std::shared_ptr<ReceiveSession>& session,
                    const std::string& source_endpoint,
                    const std::vector<uint32_t>& mm_item_indices,
                    std::vector<uint64_t> lease_ids,
                    Status status) {
    enqueue_releases(source_endpoint, std::move(lease_ids));
    if (!status.ok()) {
      session->consumer_state->publish_failure(std::move(status));
      cancel_receive(session->request_uid);
      return;
    }
    if (session->cancelled.load(std::memory_order_acquire)) {
      for (uint32_t local_rank = 0; local_rank < dp_group_size_; ++local_rank) {
        const uint32_t global_rank = session->first_global_rank + local_rank;
        workers_[global_rank]->release_received_embedding_async(
            session->request_uid);
      }
      return;
    }
    for (uint32_t idx : mm_item_indices) {
      session->consumer_state->mark_item_ready(idx);
    }
  }

  void release_workers_once(const std::shared_ptr<ReceiveSession>& session) {
    if (session->workers_released.exchange(true, std::memory_order_acq_rel)) {
      return;
    }
    for (uint32_t local_rank = 0; local_rank < dp_group_size_; ++local_rank) {
      const uint32_t global_rank = session->first_global_rank + local_rank;
      workers_[global_rank]->release_received_embedding_async(
          session->request_uid);
    }
  }

  const uint32_t dp_size_;
  const uint32_t dp_group_size_;
  const std::vector<std::shared_ptr<WorkerClient>> workers_;
  const std::chrono::milliseconds receive_timeout_;

  std::mutex mutex_;
  bool stopping_ = false;
  std::unordered_set<std::string> early_cancels_;
  std::unordered_map<std::string, std::shared_ptr<ReceiveSession>> sessions_;

  std::mutex release_mutex_;
  bool release_flush_scheduled_ = false;
  std::unordered_map<std::string, std::vector<uint64_t>> pending_releases_;
};

EmbeddingReceiveCoordinator::EmbeddingReceiveCoordinator(
    uint32_t dp_size,
    uint32_t dp_group_size,
    std::vector<std::shared_ptr<WorkerClient>> workers,
    std::chrono::milliseconds receive_timeout,
    std::chrono::milliseconds /*shutdown_timeout*/)
    : state_(std::make_shared<State>(dp_size,
                                     dp_group_size,
                                     std::move(workers),
                                     receive_timeout)) {}

EmbeddingReceiveCoordinator::~EmbeddingReceiveCoordinator() { shutdown(); }

std::shared_ptr<EmbeddingReceiveState> EmbeddingReceiveCoordinator::start(
    std::string request_uid,
    std::string attach_id,
    int32_t dp_rank,
    const EmbeddingReceiveRequest& request) {
  return state_->start(
      std::move(request_uid), std::move(attach_id), dp_rank, request);
}

bool EmbeddingReceiveCoordinator::cancel_receive(std::string uid,
                                                 int64_t /*deadline_unix_ms*/) {
  return state_->cancel_receive(std::move(uid));
}

void EmbeddingReceiveCoordinator::shutdown() { state_->shutdown(); }

}  // namespace xllm
