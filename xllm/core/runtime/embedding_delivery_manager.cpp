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

#include "core/runtime/embedding_delivery_manager.h"

#include <folly/executors/InlineExecutor.h>
#include <folly/futures/Future.h>
#include <folly/futures/ThreadWheelTimekeeper.h>
#include <glog/logging.h>

#include <algorithm>
#include <limits>
#include <utility>

#include "core/common/types.h"
#include "core/runtime/options.h"
#include "core/util/registered_slab_pool.h"
#if defined(USE_NPU)
#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"
#endif

namespace xllm {
namespace {

constexpr size_t kMaxCancelledTombstones = 4096;

folly::ThreadWheelTimekeeper* embedding_delivery_timekeeper() {
  static auto* timekeeper = new folly::ThreadWheelTimekeeper();
  return timekeeper;
}

void invoke_all(std::vector<std::function<void()>>& callbacks) {
  for (auto& cb : callbacks) {
    if (cb) {
      cb();
    }
  }
}

std::vector<EmbeddingLeaseResult> make_error_results(size_t count,
                                                     const Status& status) {
  std::vector<EmbeddingLeaseResult> out;
  out.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    out.emplace_back(
        EmbeddingLeaseResult{.status = status, .handle = std::nullopt});
  }
  return out;
}

}  // namespace

class EmbeddingDeliveryManager::CallbackLink final {
 public:
  explicit CallbackLink(EmbeddingDeliveryManager* manager)
      : manager_(manager) {}
  std::mutex mutex_;
  EmbeddingDeliveryManager* manager_;
};

EmbeddingDeliveryManager::EmbeddingDeliveryManager(
    size_t max_inflight_deliveries,
    std::unique_ptr<EmbeddingSendPool> pool,
    std::string mooncake_endpoint,
    std::chrono::milliseconds lease_ttl)
    : max_inflight_deliveries_(max_inflight_deliveries),
      mooncake_endpoint_(std::move(mooncake_endpoint)),
      lease_ttl_(lease_ttl),
      pool_(std::move(pool)),
      callback_link_(std::make_shared<CallbackLink>(this)) {
  CHECK_GT(max_inflight_deliveries_, 0u);
  CHECK(pool_ != nullptr);
  CHECK(!mooncake_endpoint_.empty());
  CHECK_GT(lease_ttl_.count(), 0);
}

EmbeddingDeliveryManager::~EmbeddingDeliveryManager() {
  shutdown(kEmbeddingShutdownTimeout);
}

std::pair<std::unique_ptr<EmbeddingDeliveryManager>, int64_t>
EmbeddingDeliveryManager::create(const torch::Device& device,
                                 const runtime::Options& options,
                                 size_t max_inflight_deliveries) {
  const int64_t configured_pool_bytes =
      options.embedding_send_pool_size() * kBytesPerMiB;
  const int64_t cache_bytes = options.encoder_cache_bytes();
  if (configured_pool_bytes <= 0) {
    LOG(ERROR) << "Encoder embedding_send_pool_size must be positive";
    return {nullptr, cache_bytes};
  }
#if defined(USE_NPU)
  auto transfer =
      MooncakeEmbeddingTransfer::open(options.transfer_listen_port(), device);
  if (!transfer) {
    LOG(ERROR) << "Failed to open MooncakeEmbeddingTransfer on encoder";
    return {nullptr, cache_bytes};
  }
  const std::string endpoint = transfer->endpoint();
  RegisteredSlabPool::Options slab_options =
      MooncakeEmbeddingTransfer::build_slab_options(
          std::move(transfer), configured_pool_bytes, device);
  auto pool = std::make_unique<EmbeddingSendPool>(std::move(slab_options));
  auto manager = std::make_unique<EmbeddingDeliveryManager>(
      max_inflight_deliveries, std::move(pool), endpoint);
  return {std::move(manager), cache_bytes};
#else
  (void)device;
  (void)max_inflight_deliveries;
  LOG(ERROR) << "EmbeddingDeliveryManager::create requires USE_NPU";
  return {nullptr, cache_bytes};
#endif
}

void EmbeddingDeliveryManager::schedule_at(TimePoint due,
                                           std::function<void()> task) {
  const auto delay = std::chrono::ceil<std::chrono::microseconds>(
      std::max(due - std::chrono::steady_clock::now(),
               std::chrono::steady_clock::duration::zero()));
  folly::futures::sleep(delay, embedding_delivery_timekeeper())
      .via(&folly::InlineExecutor::instance())
      .thenValue([link = std::weak_ptr<CallbackLink>(callback_link_),
                  task = std::move(task)](folly::Unit /*unused*/) mutable {
        std::shared_ptr<CallbackLink> shared = link.lock();
        if (!shared) {
          return;
        }
        std::lock_guard<std::mutex> link_lock(shared->mutex_);
        if (shared->manager_ != nullptr) {
          task();
        }
      });
}

EmbeddingLeaseHandle EmbeddingDeliveryManager::make_handle_locked(
    const StagedSlot& slot,
    TimePoint now) const {
  const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
      std::max(slot.expires_at - now, TimePoint::duration::zero()));
  const int64_t clamped_ms = std::clamp<int64_t>(
      remaining.count(), 1, std::numeric_limits<uint32_t>::max());
  return EmbeddingLeaseHandle{.mooncake_endpoint = mooncake_endpoint_,
                              .address = slot.address,
                              .nbytes = slot.nbytes,
                              .lease_id = slot.lease_id,
                              .lease_ms = static_cast<uint32_t>(clamped_ms),
                              .rows = slot.rows};
}

void EmbeddingDeliveryManager::finish_waiter_locked(
    const std::shared_ptr<BatchWaiter>& waiter,
    const Status& fallback_error,
    std::vector<std::function<void()>>& deferred_callbacks) {
  if (!waiter || waiter->finished) {
    return;
  }
  waiter->finished = true;
  active_waiters_.erase(waiter->waiter_id);
  if (!fallback_error.ok()) {
    for (EmbeddingLeaseResult& res : waiter->results) {
      if (res.status.ok() && !res.handle.has_value()) {
        res.status = fallback_error;
      }
    }
  }
  auto done = std::move(waiter->done);
  auto results = std::move(waiter->results);
  deferred_callbacks.emplace_back(
      [done = std::move(done), results = std::move(results)]() mutable {
        if (done) {
          done(std::move(results));
        }
      });
}

void EmbeddingDeliveryManager::resolve_waiter_item_locked(
    const std::shared_ptr<BatchWaiter>& waiter,
    size_t index,
    EmbeddingLeaseResult result,
    std::vector<std::function<void()>>& deferred_callbacks) {
  if (!waiter || waiter->finished) {
    return;
  }
  const bool item_failed = !result.status.ok();
  const Status err_status = item_failed ? result.status : Status{};
  waiter->results[index] = std::move(result);
  if (waiter->remaining > 0) {
    --waiter->remaining;
  }
  if (item_failed || waiter->remaining == 0) {
    finish_waiter_locked(waiter, err_status, deferred_callbacks);
  }
}

void EmbeddingDeliveryManager::evict_expired_locked(
    TimePoint now,
    std::vector<std::function<void()>>& deferred_callbacks) {
  std::vector<std::shared_ptr<BatchWaiter>> expired_waiters;
  for (auto it = active_waiters_.begin(); it != active_waiters_.end();) {
    if (it->second->deadline <= now) {
      expired_waiters.emplace_back(it->second);
      it = active_waiters_.erase(it);
    } else {
      ++it;
    }
  }
  for (const auto& waiter : expired_waiters) {
    finish_waiter_locked(
        waiter,
        {StatusCode::DEADLINE_EXCEEDED, "embedding await deadline exceeded"},
        deferred_callbacks);
  }

  for (auto it = entries_.begin(); it != entries_.end();) {
    Entry& entry = it->second;
    if (entry.staged.has_value() && entry.staged->expires_at <= now) {
      lease_index_.erase(entry.staged->lease_id);
      entry.staged.reset();
    }
    std::erase_if(entry.waiters,
                  [](const WaiterRef& ref) { return ref.waiter->finished; });
    if (!entry.staging_in_flight && !entry.staged.has_value() &&
        entry.waiters.empty()) {
      it = entries_.erase(it);
    } else {
      ++it;
    }
  }
}

EmbeddingDeliveryManager::StageOutcome
EmbeddingDeliveryManager::stage_and_publish(
    std::vector<EmbeddingDeliveryIdentity> delivery_ids,
    const std::vector<torch::Tensor>& tensors,
    const MMBatchData& cpu_inputs,
    const MMBatchData& device_inputs,
    StreamEventPtr producer_event) {
  CHECK_EQ(delivery_ids.size(), tensors.size());
  StageOutcome outcome;
  outcome.results.resize(tensors.size());
  if (tensors.empty()) {
    return outcome;
  }

  std::vector<size_t> output_indices;
  std::vector<EmbeddingDeliveryIdentity> staging_ids;
  output_indices.reserve(tensors.size());
  staging_ids.reserve(tensors.size());
  std::vector<std::function<void()>> deferred;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    evict_expired_locked(std::chrono::steady_clock::now(), deferred);
    if (stopping_) {
      for (size_t i = 0; i < tensors.size(); ++i) {
        outcome.results[i].status = {StatusCode::UNAVAILABLE,
                                     "encoder delivery is stopping"};
      }
    } else {
      for (size_t i = 0; i < tensors.size(); ++i) {
        const torch::Tensor& t = tensors[i];
        const auto bytes = (t.defined() && t.dim() == 2)
                               ? embedding_nbytes(t.sizes(), t.scalar_type())
                               : std::nullopt;
        if (!bytes.has_value()) {
          outcome.results[i].status = {StatusCode::INVALID_ARGUMENT,
                                       "encoder output must be a 2D tensor"};
          continue;
        }
        if (cancelled_requests_.contains(delivery_ids[i].request_uid)) {
          outcome.results[i].status = {StatusCode::CANCELLED,
                                       "embedding request was cancelled"};
          continue;
        }
        Entry& entry = entries_[delivery_ids[i]];
        entry.staging_in_flight = true;
        output_indices.emplace_back(i);
        staging_ids.emplace_back(delivery_ids[i]);
      }
    }
  }

  invoke_all(deferred);
  if (output_indices.empty()) {
    return outcome;
  }

  const Status stage_status = pool_->stage_async(
      tensors,
      output_indices,
      cpu_inputs,
      device_inputs,
      std::move(producer_event),
      [link = std::weak_ptr<CallbackLink>(callback_link_),
       ids =
           std::move(staging_ids)](std::vector<torch::Tensor> staged) mutable {
        std::shared_ptr<CallbackLink> shared = link.lock();
        if (!shared) {
          return;
        }
        std::lock_guard<std::mutex> link_lock(shared->mutex_);
        if (shared->manager_ != nullptr) {
          shared->manager_->on_staged(std::move(ids), std::move(staged));
        }
      });

  if (!stage_status.ok()) {
    std::vector<std::function<void()>> fail_cbs;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (size_t idx : output_indices) {
        outcome.results[idx].status = stage_status;
        const auto it = entries_.find(delivery_ids[idx]);
        if (it != entries_.end()) {
          it->second.staging_in_flight = false;
          for (const WaiterRef& ref : it->second.waiters) {
            resolve_waiter_item_locked(
                ref.waiter,
                ref.index,
                EmbeddingLeaseResult{.status = stage_status,
                                     .handle = std::nullopt},
                fail_cbs);
          }
          it->second.waiters.clear();
          if (!it->second.staged.has_value()) {
            entries_.erase(it);
          }
        }
      }
    }
    invoke_all(fail_cbs);
    return outcome;
  }

  outcome.retains_producer_inputs = true;
  return outcome;
}

void EmbeddingDeliveryManager::on_staged(
    std::vector<EmbeddingDeliveryIdentity> identities,
    std::vector<torch::Tensor> staged_tensors) {
  CHECK_EQ(identities.size(), staged_tensors.size());
  const TimePoint now = std::chrono::steady_clock::now();
  std::vector<std::function<void()>> callbacks;
  std::vector<std::pair<uint64_t, TimePoint>> ttl_timers;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    evict_expired_locked(now, callbacks);
    for (size_t i = 0; i < identities.size(); ++i) {
      const auto it = entries_.find(identities[i]);
      if (it == entries_.end()) {
        continue;
      }
      Entry& entry = it->second;
      entry.staging_in_flight = false;
      if (stopping_ ||
          cancelled_requests_.contains(identities[i].request_uid)) {
        const Status status =
            stopping_ ? Status{StatusCode::UNAVAILABLE, "encoder stopping"}
                      : Status{StatusCode::CANCELLED, "request cancelled"};
        for (const WaiterRef& ref : entry.waiters) {
          resolve_waiter_item_locked(
              ref.waiter,
              ref.index,
              EmbeddingLeaseResult{.status = status, .handle = std::nullopt},
              callbacks);
        }
        entry.waiters.clear();
        if (entry.staged.has_value()) {
          lease_index_.erase(entry.staged->lease_id);
          entry.staged.reset();
        }
        entries_.erase(it);
        continue;
      }

      torch::Tensor& tensor = staged_tensors[i];
      if (entry.staged.has_value()) {
        lease_index_.erase(entry.staged->lease_id);
      }
      const uint64_t lease_id = ++next_lease_id_;
      const TimePoint expires_at = now + lease_ttl_;
      const uint64_t address = reinterpret_cast<uint64_t>(tensor.data_ptr());
      const uint64_t nbytes = static_cast<uint64_t>(tensor.nbytes());
      const int64_t rows = tensor.size(0);
      StagedSlot slot{.lease_id = lease_id,
                      .tensor = std::move(tensor),
                      .address = address,
                      .nbytes = nbytes,
                      .rows = rows,
                      .expires_at = expires_at};

      const EmbeddingLeaseHandle handle = make_handle_locked(slot, now);
      entry.staged = std::move(slot);
      lease_index_[lease_id] = identities[i];
      ttl_timers.emplace_back(lease_id, expires_at);

      for (const WaiterRef& ref : entry.waiters) {
        resolve_waiter_item_locked(
            ref.waiter,
            ref.index,
            EmbeddingLeaseResult{.status = {}, .handle = handle},
            callbacks);
      }
      entry.waiters.clear();
    }
  }

  for (const auto& [lease_id, expires_at] : ttl_timers) {
    schedule_at(expires_at, [this, lease_id]() { on_lease_ttl(lease_id); });
  }
  invoke_all(callbacks);
}

void EmbeddingDeliveryManager::await_embeddings(
    EmbeddingAwaitRequest request,
    std::function<void(std::vector<EmbeddingLeaseResult>)> done) {
  const size_t count = request.identities.size();
  if (count == 0) {
    done({});
    return;
  }

  const TimePoint now = std::chrono::steady_clock::now();
  std::optional<std::vector<EmbeddingLeaseResult>> immediate;
  std::vector<std::function<void()>> deferred;
  std::optional<std::pair<TimePoint, uint64_t>> timer;

  {
    std::lock_guard<std::mutex> lock(mutex_);
    evict_expired_locked(now, deferred);
    if (stopping_) {
      immediate = make_error_results(
          count, {StatusCode::UNAVAILABLE, "encoder delivery is stopping"});
    } else if (request.remaining_budget.count() <= 0) {
      immediate = make_error_results(
          count,
          {StatusCode::DEADLINE_EXCEEDED, "embedding await budget expired"});
    } else {
      bool any_cancelled = false;
      for (const EmbeddingDeliveryIdentity& id : request.identities) {
        if (cancelled_requests_.contains(id.request_uid)) {
          any_cancelled = true;
          break;
        }
      }
      if (any_cancelled) {
        immediate = make_error_results(
            count, {StatusCode::CANCELLED, "embedding request was cancelled"});
      } else {
        auto waiter = std::make_shared<BatchWaiter>();
        waiter->results.resize(count);
        waiter->remaining = count;
        std::vector<size_t> pending_indices;
        pending_indices.reserve(count);

        for (size_t i = 0; i < count; ++i) {
          const auto it = entries_.find(request.identities[i]);
          if (it != entries_.end() && it->second.staged.has_value() &&
              it->second.staged->expires_at > now) {
            waiter->results[i] = EmbeddingLeaseResult{
                .status = {},
                .handle = make_handle_locked(*it->second.staged, now)};
            --waiter->remaining;
          } else {
            pending_indices.emplace_back(i);
          }
        }

        if (waiter->remaining == 0) {
          immediate = std::move(waiter->results);
        } else {
          waiter->waiter_id = ++next_waiter_id_;
          waiter->deadline = now + request.remaining_budget;
          waiter->done = std::move(done);
          active_waiters_[waiter->waiter_id] = waiter;
          for (size_t idx : pending_indices) {
            entries_[request.identities[idx]].waiters.emplace_back(
                WaiterRef{.waiter = waiter, .index = idx});
          }
          timer = {waiter->deadline, waiter->waiter_id};
        }
      }
    }
  }

  invoke_all(deferred);
  if (immediate.has_value()) {
    done(std::move(*immediate));
    return;
  }
  if (timer.has_value()) {
    const uint64_t waiter_id = timer->second;
    schedule_at(timer->first,
                [this, waiter_id]() { on_waiter_timeout(waiter_id); });
  }
}

void EmbeddingDeliveryManager::on_waiter_timeout(uint64_t waiter_id) {
  std::vector<std::function<void()>> deferred;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = active_waiters_.find(waiter_id);
    if (it != active_waiters_.end()) {
      std::shared_ptr<BatchWaiter> waiter = it->second;
      finish_waiter_locked(
          waiter,
          {StatusCode::DEADLINE_EXCEEDED, "embedding await deadline exceeded"},
          deferred);
    }
    evict_expired_locked(std::chrono::steady_clock::now(), deferred);
  }
  invoke_all(deferred);
}

void EmbeddingDeliveryManager::on_lease_ttl(uint64_t lease_id) {
  std::vector<std::function<void()>> deferred;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const TimePoint now = std::chrono::steady_clock::now();
    const auto lease_it = lease_index_.find(lease_id);
    if (lease_it != lease_index_.end()) {
      const auto entry_it = entries_.find(lease_it->second);
      if (entry_it != entries_.end() && entry_it->second.staged.has_value() &&
          entry_it->second.staged->lease_id == lease_id &&
          entry_it->second.staged->expires_at <= now) {
        entry_it->second.staged.reset();
        lease_index_.erase(lease_it);
        if (!entry_it->second.staging_in_flight &&
            entry_it->second.waiters.empty()) {
          entries_.erase(entry_it);
        }
      }
    }
    evict_expired_locked(now, deferred);
  }
  invoke_all(deferred);
}

void EmbeddingDeliveryManager::release_embeddings(
    std::span<const uint64_t> lease_ids) {
  if (lease_ids.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  for (uint64_t lease_id : lease_ids) {
    if (lease_id == 0) {
      continue;
    }
    const auto lease_it = lease_index_.find(lease_id);
    if (lease_it == lease_index_.end()) {
      continue;
    }
    const auto entry_it = entries_.find(lease_it->second);
    if (entry_it != entries_.end() && entry_it->second.staged.has_value() &&
        entry_it->second.staged->lease_id == lease_id) {
      entry_it->second.staged.reset();
      if (!entry_it->second.staging_in_flight &&
          entry_it->second.waiters.empty()) {
        entries_.erase(entry_it);
      }
    }
    lease_index_.erase(lease_it);
  }
}

bool EmbeddingDeliveryManager::cancel_embedding_request(
    const std::string& uid,
    int64_t /*deadline_unix_ms*/) {
  if (uid.empty()) {
    return false;
  }
  std::vector<std::function<void()>> deferred;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) {
      return false;
    }
    if (cancelled_requests_.size() >= kMaxCancelledTombstones) {
      cancelled_requests_.clear();
    }
    cancelled_requests_.insert(uid);

    for (auto it = entries_.begin(); it != entries_.end();) {
      if (it->first.request_uid != uid) {
        ++it;
        continue;
      }
      Entry& entry = it->second;
      for (const WaiterRef& ref : entry.waiters) {
        resolve_waiter_item_locked(
            ref.waiter,
            ref.index,
            EmbeddingLeaseResult{.status = {StatusCode::CANCELLED,
                                            "embedding request cancelled"},
                                 .handle = std::nullopt},
            deferred);
      }
      entry.waiters.clear();
      if (entry.staged.has_value()) {
        lease_index_.erase(entry.staged->lease_id);
        entry.staged.reset();
      }
      if (!entry.staging_in_flight) {
        it = entries_.erase(it);
      } else {
        ++it;
      }
    }
  }
  invoke_all(deferred);
  return true;
}

bool EmbeddingDeliveryManager::shutdown(std::chrono::milliseconds /*timeout*/) {
  std::vector<std::function<void()>> deferred;
  {
    std::lock_guard<std::mutex> link_lock(callback_link_->mutex_);
    callback_link_->manager_ = nullptr;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) {
      return true;
    }
    stopping_ = true;
    std::vector<std::shared_ptr<BatchWaiter>> waiters;
    waiters.reserve(active_waiters_.size());
    for (auto& [_, w] : active_waiters_) {
      waiters.emplace_back(std::move(w));
    }
    active_waiters_.clear();
    for (const auto& w : waiters) {
      finish_waiter_locked(
          w, {StatusCode::UNAVAILABLE, "encoder delivery stopped"}, deferred);
    }
    entries_.clear();
    lease_index_.clear();
  }
  invoke_all(deferred);
  if (pool_) {
    pool_->shutdown();
  }
  return true;
}

}  // namespace xllm
