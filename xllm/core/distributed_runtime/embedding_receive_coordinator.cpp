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

#include <absl/time/clock.h>
#include <absl/time/time.h>
#include <brpc/channel.h>
#include <brpc/controller.h>
#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Future.h>
#include <folly/futures/HeapTimekeeper.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <iterator>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_receive_state.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/runtime/worker_client.h"

namespace xllm {
namespace {

constexpr int32_t kDeliveryControlTimeoutMs = 12000;
constexpr int32_t kDeliveryConnectTimeoutMs = 1000;
constexpr std::chrono::milliseconds kMaxFinishRetryInterval{1000};

using ReportCallback = std::function<void(std::vector<EmbeddingTargetAck>)>;

// Receive timers must run without libevent.
folly::Timekeeper* embedding_receive_timekeeper() {
  static folly::HeapTimekeeper timekeeper;
  return &timekeeper;
}

std::shared_ptr<brpc::Channel> open_delivery_control_channel(
    const std::string& endpoint) {
  static std::mutex cache_mutex;
  static std::unordered_map<std::string, std::shared_ptr<brpc::Channel>>
      channel_cache;

  {
    std::lock_guard<std::mutex> lock(cache_mutex);
    auto it = channel_cache.find(endpoint);
    if (it != channel_cache.end()) {
      return it->second;
    }
  }

  auto channel = std::make_shared<brpc::Channel>();
  brpc::ChannelOptions options;
  options.timeout_ms = kDeliveryControlTimeoutMs;
  options.connect_timeout_ms = kDeliveryConnectTimeoutMs;
  options.max_retry = 0;
  if (channel->Init(endpoint.c_str(), "", &options) != 0) {
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(cache_mutex);
  return channel_cache.try_emplace(endpoint, std::move(channel)).first->second;
}

class DeliveryClosure final : public google::protobuf::Closure {
 public:
  void Run() override {
    std::unique_ptr<DeliveryClosure> owner(this);
    if (controller_.Failed()) {
      done_({EmbeddingAcceptCode::UNKNOWN, controller_.ErrorText()});
      return;
    }
    done_(proto_to_embedding_delivery_acceptance(std::move(response_)));
  }
  std::shared_ptr<brpc::Channel> channel_;
  brpc::Controller controller_;
  proto::AcceptEmbeddingDeliveryRequest request_;
  proto::AcceptEmbeddingDeliveryResponse response_;
  std::function<void(EmbeddingDeliveryAcceptance)> done_;
};

void accept_delivery_async(
    const std::string& endpoint,
    const EmbeddingDeliveryPlan& plan,
    std::function<void(EmbeddingDeliveryAcceptance)> done) {
  auto channel = open_delivery_control_channel(endpoint);
  if (!channel) {
    done({EmbeddingAcceptCode::REJECTED, "source endpoint is unavailable"});
    return;
  }
  auto call = std::make_unique<DeliveryClosure>();
  embedding_delivery_plan_to_proto(plan, call->request_.mutable_plan());
  call->channel_ = channel;
  call->done_ = std::move(done);
  proto::EmbeddingControlService_Stub stub(channel.get());
  auto* pending = call.release();
  stub.AcceptEmbeddingDelivery(
      &pending->controller_, &pending->request_, &pending->response_, pending);
}

void forward_reports(const std::vector<std::shared_ptr<WorkerClient>>& workers,
                     std::vector<EmbeddingTargetReport> reports,
                     ReportCallback done) {
  std::unordered_map<uint32_t, std::vector<EmbeddingTargetReport>> groups;
  groups.reserve(reports.size());
  for (auto& report : reports) {
    const uint32_t global_rank = report.rank;
    if (global_rank >= workers.size()) {
      LOG(ERROR) << "Invalid embedding report global_rank=" << global_rank;
      continue;
    }
    groups[global_rank].emplace_back(std::move(report));
  }
  std::vector<std::shared_ptr<WorkerClient>> targets;
  std::vector<folly::SemiFuture<std::vector<EmbeddingTargetAck>>> futures;
  targets.reserve(groups.size());
  futures.reserve(groups.size());
  for (const auto& [global_rank, rank_reports] : groups) {
    targets.emplace_back(workers[global_rank]);
    futures.emplace_back(
        targets.back()->report_embedding_delivery_async(rank_reports));
  }
  // The callback retains the workers through shutdown. It must not capture the
  // engine or master.
  folly::collectAll(std::move(futures))
      .via(&folly::InlineExecutor::instance())
      .thenValue([targets = std::move(targets), done = std::move(done)](
                     std::vector<folly::Try<std::vector<EmbeddingTargetAck>>>
                         results) {
        std::vector<EmbeddingTargetAck> acks;
        for (auto& result : results) {
          if (result.hasValue()) {
            acks.insert(acks.end(),
                        std::make_move_iterator(result->begin()),
                        std::make_move_iterator(result->end()));
          }
        }
        done(std::move(acks));
      });
}

}  // namespace

class EmbeddingReceiveCoordinator::CallbackLink final {
 public:
  explicit CallbackLink(EmbeddingReceiveCoordinator* coordinator)
      : coordinator_(coordinator) {}

  std::mutex mutex_;
  EmbeddingReceiveCoordinator* coordinator_;
};

EmbeddingReceiveCoordinator::EmbeddingReceiveCoordinator(
    uint32_t dp_size,
    uint32_t local_tp_size,
    std::vector<std::shared_ptr<WorkerClient>> workers,
    std::chrono::milliseconds shutdown_timeout)
    : dp_size_(dp_size),
      local_tp_size_(local_tp_size),
      workers_(std::move(workers)),
      shutdown_timeout_(shutdown_timeout),
      callback_link_(std::make_shared<CallbackLink>(this)) {
  CHECK_GT(dp_size_, 0u);
  CHECK_GT(local_tp_size_, 0u);
  const size_t required_workers =
      static_cast<size_t>(dp_size_) * local_tp_size_;
  CHECK_GE(workers_.size(), required_workers);
  CHECK(std::all_of(workers_.begin(), workers_.end(), [](const auto& worker) {
    return worker != nullptr;
  }));
}

EmbeddingReceiveCoordinator::~EmbeddingReceiveCoordinator() { shutdown(); }

void EmbeddingReceiveCoordinator::post(const std::weak_ptr<CallbackLink>& link,
                                       Event event) {
  if (const auto shared = link.lock()) {
    std::lock_guard<std::mutex> lock(shared->mutex_);
    if (auto* coordinator = shared->coordinator_) {
      coordinator->control_.schedule(
          [coordinator, event = std::move(event)]() mutable {
            event(*coordinator);
          });
    }
  }
}

void EmbeddingReceiveCoordinator::schedule(TimePoint due, Event event) {
  const auto delay = std::chrono::ceil<std::chrono::microseconds>(
      std::max(due - std::chrono::steady_clock::now(),
               std::chrono::steady_clock::duration::zero()));
  folly::futures::sleep(delay, embedding_receive_timekeeper())
      .via(&folly::InlineExecutor::instance())
      .thenValue([link = std::weak_ptr(callback_link_),
                  event = std::move(event)](folly::Unit /*unused*/) mutable {
        post(link, std::move(event));
      });
}

void EmbeddingReceiveCoordinator::set_report_endpoint(std::string endpoint) {
  post(callback_link_,
       [endpoint = std::move(endpoint)](auto& coordinator) mutable {
         coordinator.report_endpoint_ = std::move(endpoint);
       });
}

void EmbeddingReceiveCoordinator::shutdown() {
  std::lock_guard<std::mutex> shutdown_lock(shutdown_mutex_);
  if (stopping_.exchange(true)) {
    return;
  }
  std::promise<void> drained;
  auto future = drained.get_future();
  post(callback_link_,
       [drained = std::move(drained)](auto& coordinator) mutable {
         if (coordinator.receives_.empty()) {
           drained.set_value();
           return;
         }
         coordinator.drained_.emplace(std::move(drained));
         for (const auto& [request_uid, receive] : coordinator.receives_) {
           receive.consumer_state->request_release();
         }
       });
  if (future.wait_for(shutdown_timeout_) != std::future_status::ready) {
    LOG(WARNING) << "Embedding receive coordinator shutdown timed out";
  }

  // Reject new posts and clear state after events already on the queue.
  // This barrier does not wait for any external callback.
  std::promise<void> closed;
  auto closed_future = closed.get_future();
  {
    std::lock_guard<std::mutex> lock(callback_link_->mutex_);
    callback_link_->coordinator_ = nullptr;
    control_.schedule([this, closed = std::move(closed)]() mutable {
      receives_.clear();
      drained_.reset();
      closed.set_value();
    });
  }
  closed_future.wait();
}

std::shared_ptr<EmbeddingReceiveState> EmbeddingReceiveCoordinator::start(
    std::string request_uid,
    int32_t dp_rank,
    std::vector<EmbeddingReceiveSource> sources,
    std::optional<std::vector<EmbeddingSpan>> embedding_spans) {
  CHECK_GE(dp_rank, 0);
  CHECK_LT(static_cast<uint32_t>(dp_rank), dp_size_);
  CHECK(!request_uid.empty()) << "Embedding receive requires a request UID";
  CHECK(!sources.empty()) << "Embedding receive requires a source";
  // TODO: Account for context parallelism. Workers of a DP group span
  // cp_size * tp_size ranks, but this layout covers only the TP ranks.
  const uint32_t first_global_rank =
      static_cast<uint32_t>(dp_rank) * local_tp_size_;
  auto on_consumer_done = [link = std::weak_ptr(callback_link_),
                           request_uid]() mutable {
    post(link, [request_uid = std::move(request_uid)](auto& coordinator) {
      if (auto* receive = coordinator.find_receive(request_uid)) {
        coordinator.progress_finish(*receive);
      }
    });
  };
  auto consumer_state =
      std::make_shared<EmbeddingReceiveState>(sources.size(),
                                              std::move(request_uid),
                                              std::move(on_consumer_done),
                                              std::move(embedding_spans));
  {
    std::lock_guard<std::mutex> lock(callback_link_->mutex_);
    if (stopping_.load()) {
      consumer_state->publish_failure(
          {StatusCode::CANCELLED, "embedding receive stopped"});
      return consumer_state;
    }
    control_.schedule([this,
                       consumer_state,
                       first_global_rank,
                       sources = std::move(sources)]() mutable {
      start_on_control(
          std::move(sources), first_global_rank, std::move(consumer_state));
    });
  }
  return consumer_state;
}

void EmbeddingReceiveCoordinator::start_on_control(
    std::vector<EmbeddingReceiveSource> sources,
    uint32_t first_global_rank,
    std::shared_ptr<EmbeddingReceiveState> consumer_state) {
  const auto& request_uid = consumer_state->request_uid();
  if (stopping_.load() || consumer_state->can_finish()) {
    consumer_state->publish_failure(
        {StatusCode::CANCELLED, "embedding receive cancelled"});
    return;
  }
  CHECK(!report_endpoint_.empty())
      << "Embedding report endpoint must be set before any receive starts";
  auto [entry, inserted] = receives_.try_emplace(request_uid);
  if (!inserted) {
    consumer_state->publish_failure(
        {StatusCode::UNAVAILABLE, "embedding receive already active"});
    return;
  }
  auto& receive = entry->second;
  receive.consumer_state = std::move(consumer_state);
  receive.first_global_rank = first_global_rank;
  receive.expires_at =
      std::chrono::steady_clock::now() + kEmbeddingOperationTimeout;
  receive.prepare_deadline_unix_ms = absl::ToUnixMillis(
      absl::Now() + absl::FromChrono(kEmbeddingOperationTimeout));
  receive.items.reserve(sources.size());
  receive.item_positions.reserve(sources.size());
  for (auto& source : sources) {
    const bool inserted =
        receive.item_positions
            .emplace(source.item.mm_item_index, receive.items.size())
            .second;
    CHECK(inserted) << "Duplicate mm_item_index: " << source.item.mm_item_index;
    receive.items.emplace_back(ItemProgress{
        .mm_item_index = source.item.mm_item_index,
        .source_endpoint = std::move(source.endpoint),
        .tensor = std::move(source.item.tensor),
        .targets = std::vector<EmbeddingWriteTarget>(local_tp_size_)});
  }
  schedule(receive.expires_at, [request_uid](auto& coordinator) {
    auto* pending = coordinator.find_receive(request_uid);
    if (!pending || pending->phase == Phase::WAITING_TO_FINISH ||
        pending->phase == Phase::FINISHING) {
      return;
    }
    coordinator.fail(
        *pending,
        {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
  });
  prepare(receive);
}

EmbeddingReceiveCoordinator::PendingReceive*
EmbeddingReceiveCoordinator::find_receive(const std::string& request_uid) {
  const auto found = receives_.find(request_uid);
  return found == receives_.end() ? nullptr : &found->second;
}

EmbeddingReceiveCoordinator::PendingReceive&
EmbeddingReceiveCoordinator::require_receive(const std::string& request_uid) {
  auto* receive = find_receive(request_uid);
  CHECK(receive != nullptr)
      << "Missing embedding receive: request_uid=" << request_uid;
  return *receive;
}

void EmbeddingReceiveCoordinator::prepare(PendingReceive& receive) {
  const auto& request_uid = receive.consumer_state->request_uid();
  std::vector<EmbeddingItemDescriptor> items;
  items.reserve(receive.items.size());
  for (const auto& item : receive.items) {
    items.emplace_back(EmbeddingItemDescriptor{
        .tensor = item.tensor, .mm_item_index = item.mm_item_index});
  }
  const std::weak_ptr link = callback_link_;
  // TODO: Reserve and write only the driver rank of the DP group, then
  // broadcast the received embeddings to the other TP ranks on the device.
  // Each TP rank currently receives its own copy over the network.
  receive.finish_pending_by_local_rank.resize(local_tp_size_, true);
  for (uint32_t local_rank = 0; local_rank < local_tp_size_; ++local_rank) {
    ++receive.pending_rpcs;
    auto worker = workers_[receive.first_global_rank + local_rank];
    worker
        ->prepare_embedding_receive_async(
            request_uid, receive.prepare_deadline_unix_ms, items)
        .via(&folly::InlineExecutor::instance())
        .thenTry([link, request_uid = request_uid, local_rank, worker](
                     folly::Try<EmbeddingReceivePreparation> result) mutable {
          auto preparation =
              result.hasValue()
                  ? std::move(result).value()
                  : EmbeddingReceivePreparation{
                        {StatusCode::UNAVAILABLE,
                         "worker receive response is unavailable"}};
          post(link,
               [request_uid = std::move(request_uid),
                local_rank,
                preparation =
                    std::move(preparation)](auto& coordinator) mutable {
                 coordinator.complete_prepare(
                     coordinator.require_receive(request_uid),
                     local_rank,
                     std::move(preparation));
               });
        });
  }
}

void EmbeddingReceiveCoordinator::complete_prepare(
    PendingReceive& receive,
    uint32_t local_rank,
    EmbeddingReceivePreparation preparation) {
  --receive.pending_rpcs;
  const bool prepared = preparation.status.ok();
  if (!prepared && !preparation.may_hold_allocation) {
    receive.finish_pending_by_local_rank[local_rank] = false;
  }
  // Before Finish, pending Prepare replies tell us which workers may hold
  // memory.
  if (receive.phase == Phase::WAITING_TO_FINISH) {
    progress_finish(receive);
    return;
  }
  if (!prepared) {
    fail(receive, std::move(preparation.status));
    return;
  }
  constexpr char kInvalidResponse[] = "invalid embedding Prepare response";
  if (preparation.targets.size() != receive.items.size()) {
    fail(receive, {StatusCode::UNAVAILABLE, kInvalidResponse});
    return;
  }

  const uint32_t global_rank = receive.first_global_rank + local_rank;
  // Targets stay private to this receive until all Prepare replies succeed.
  for (size_t index = 0; index < receive.items.size(); ++index) {
    auto& item = receive.items[index];
    auto& target = preparation.targets[index];
    if (!is_valid_embedding_receive_target(target, item.tensor, global_rank)) {
      fail(receive, {StatusCode::UNAVAILABLE, kInvalidResponse});
      return;
    }
    item.targets[local_rank] = std::move(target);
  }
  if (receive.pending_rpcs == 0 && !receive.consumer_state->can_finish()) {
    submit_accepts(receive);
  }
  progress_finish(receive);
}

void EmbeddingReceiveCoordinator::submit_accepts(PendingReceive& receive) {
  const auto& request_uid = receive.consumer_state->request_uid();
  receive.phase = Phase::DELIVERING;
  const std::weak_ptr link = callback_link_;
  for (size_t index = 0; index < receive.items.size(); ++index) {
    if (receive.consumer_state->can_finish()) {
      return;
    }
    const auto remaining_budget =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            receive.expires_at - std::chrono::steady_clock::now());
    if (remaining_budget <= std::chrono::milliseconds::zero()) {
      fail(receive,
           {StatusCode::DEADLINE_EXCEEDED, "embedding receive timed out"});
      return;
    }
    auto& item = receive.items[index];
    item.may_write = true;
    ++receive.pending_rpcs;
    const std::string source_endpoint = std::move(item.source_endpoint);
    EmbeddingDeliveryPlan plan{.identity = {request_uid, item.mm_item_index},
                               .report_endpoint = report_endpoint_,
                               .targets = std::move(item.targets),
                               .tensor = item.tensor,
                               .remaining_budget = remaining_budget};
    accept_delivery_async(
        source_endpoint,
        plan,
        [link, request_uid = request_uid, index](
            EmbeddingDeliveryAcceptance acceptance) mutable {
          post(link,
               [request_uid = std::move(request_uid),
                index,
                acceptance = std::move(acceptance)](auto& coordinator) mutable {
                 auto& pending = coordinator.require_receive(request_uid);
                 --pending.pending_rpcs;
                 if (acceptance.code != EmbeddingAcceptCode::ACCEPTED) {
                   if (acceptance.code == EmbeddingAcceptCode::REJECTED) {
                     pending.items[index].may_write = false;
                   }
                   coordinator.fail(
                       pending,
                       {StatusCode::UNAVAILABLE, std::move(acceptance.detail)});
                   return;
                 }
                 coordinator.progress_finish(pending);
               });
        });
  }
}

void EmbeddingReceiveCoordinator::fail(PendingReceive& receive, Status status) {
  receive.phase = Phase::WAITING_TO_FINISH;
  receive.consumer_state->publish_failure(std::move(status));
  progress_finish(receive);
}

void EmbeddingReceiveCoordinator::apply_ack(const EmbeddingTargetAck& ack) {
  if (!ack.write_state) {
    return;
  }
  const auto& [request_uid, mm_item_index] = ack.identity;
  const auto found = receives_.find(request_uid);
  if (found == receives_.end()) {
    return;
  }
  auto& receive = found->second;
  const uint32_t global_rank = ack.rank;
  if (receive.phase != Phase::DELIVERING ||
      global_rank < receive.first_global_rank ||
      global_rank - receive.first_global_rank >= local_tp_size_) {
    return;
  }
  const auto position = receive.item_positions.find(mm_item_index);
  if (position == receive.item_positions.end()) {
    return;
  }
  auto& item = receive.items[position->second];
  if (!item.may_write) {
    return;
  }
  if (*ack.write_state != EmbeddingTargetWriteState::SUCCEEDED) {
    if (!item.readable_global_ranks.contains(global_rank)) {
      fail(receive,
           {StatusCode::UNAVAILABLE, "worker delivery did not succeed"});
    }
    return;
  }
  if (item.readable_global_ranks.insert(global_rank).second &&
      item.readable_global_ranks.size() == local_tp_size_) {
    if (receive.consumer_state->publish_ready_item(mm_item_index)) {
      receive.phase = Phase::WAITING_TO_FINISH;
    }
  }
}

void EmbeddingReceiveCoordinator::progress_finish(PendingReceive& receive) {
  if (receive.pending_rpcs != 0 || receive.retry_scheduled ||
      !receive.consumer_state->can_finish() || erase_if_finished(receive)) {
    return;
  }
  const auto& request_uid = receive.consumer_state->request_uid();
  if (receive.phase != Phase::FINISHING) {
    for (const auto& item : receive.items) {
      if (!item.may_write) {
        receive.not_written_mm_item_indices.emplace_back(item.mm_item_index);
      }
    }
    std::vector<ItemProgress>{}.swap(receive.items);
    decltype(receive.item_positions){}.swap(receive.item_positions);
    receive.phase = Phase::FINISHING;
  }
  const std::weak_ptr link = callback_link_;
  for (uint32_t local_rank = 0; local_rank < local_tp_size_; ++local_rank) {
    if (!receive.finish_pending_by_local_rank[local_rank]) {
      continue;
    }
    ++receive.pending_rpcs;
    auto worker = workers_[receive.first_global_rank + local_rank];
    worker
        ->finish_embedding_receive_async(request_uid,
                                         receive.prepare_deadline_unix_ms,
                                         receive.not_written_mm_item_indices)
        .via(&folly::InlineExecutor::instance())
        .thenTry([link, request_uid = request_uid, local_rank, worker](
                     folly::Try<bool> result) mutable {
          const bool writes_drained = result.hasValue() && result.value();
          post(link,
               [request_uid = std::move(request_uid),
                local_rank,
                writes_drained](auto& coordinator) {
                 coordinator.complete_finish(
                     request_uid, local_rank, writes_drained);
               });
        });
  }
}

void EmbeddingReceiveCoordinator::complete_finish(
    const std::string& request_uid,
    uint32_t local_rank,
    bool writes_drained) {
  auto& pending = require_receive(request_uid);
  CHECK(pending.phase == Phase::FINISHING);
  if (writes_drained) {
    pending.finish_pending_by_local_rank[local_rank] = false;
  }
  if (--pending.pending_rpcs != 0 || erase_if_finished(pending)) {
    return;
  }
  const auto due = std::chrono::steady_clock::now() + pending.finish_backoff;
  pending.finish_backoff =
      std::min(pending.finish_backoff * 2, kMaxFinishRetryInterval);
  pending.retry_scheduled = true;
  schedule(due, [request_uid](auto& coordinator) {
    auto& retry = coordinator.require_receive(request_uid);
    retry.retry_scheduled = false;
    coordinator.progress_finish(retry);
  });
}

bool EmbeddingReceiveCoordinator::erase_if_finished(
    const PendingReceive& receive) {
  if (std::ranges::find(receive.finish_pending_by_local_rank, true) !=
      receive.finish_pending_by_local_rank.end()) {
    return false;
  }
  // RPC completions and the Finish retry timer use this record.
  CHECK_EQ(receive.pending_rpcs, 0u);
  CHECK(!receive.retry_scheduled);
  const auto entry = receives_.find(receive.consumer_state->request_uid());
  CHECK(entry != receives_.end());
  receives_.erase(entry);
  if (drained_ && receives_.empty()) {
    drained_->set_value();
    drained_.reset();
  }
  return true;
}

void EmbeddingReceiveCoordinator::report_async(
    std::vector<EmbeddingTargetReport> reports,
    std::function<void(std::vector<EmbeddingTargetAck>)> done) {
  const std::weak_ptr link = callback_link_;
  forward_reports(
      workers_,
      std::move(reports),
      [link, done = std::move(done)](std::vector<EmbeddingTargetAck> acks) {
        if (!acks.empty()) {
          post(link, [observed = acks](auto& coordinator) {
            for (const auto& ack : observed) {
              coordinator.apply_ack(ack);
            }
          });
        }
        done(std::move(acks));
      });
}

}  // namespace xllm
