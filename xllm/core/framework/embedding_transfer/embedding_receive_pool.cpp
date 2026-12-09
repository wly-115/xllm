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

#include "core/framework/embedding_transfer/embedding_receive_pool.h"

#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/util/registered_slab_pool.h"

namespace xllm {
namespace {

constexpr std::chrono::milliseconds kConsumerQueryInterval{10};
constexpr size_t kMaxReceiveRecords = 4096;

// Every rejected Prepare returns before allocating, so it holds no memory.
EmbeddingReceivePreparation reject_preparation(StatusCode code,
                                               std::string detail) {
  return {{code, std::move(detail)}, {}, /*may_hold_allocation=*/false};
}

}  // namespace

class EmbeddingReceivePool::State final
    : public std::enable_shared_from_this<State> {
 public:
  explicit State(Options options) : options_(std::move(options)) {}

  bool init(int64_t columns,
            torch::ScalarType dtype,
            uint32_t shard_index,
            uint32_t shard_count);
  EmbeddingReceivePreparation prepare(const std::string& request_uid,
                                      const std::string& attach_id,
                                      int64_t late_prepare_fence_unix_ms,
                                      std::vector<EmbeddingReceiveItem> items);
  bool finish(const std::string& request_uid,
              int64_t late_prepare_fence_unix_ms,
              std::span<const uint32_t> not_written_mm_item_indices);
  std::vector<std::optional<Shard>> acquire_received_shards(
      std::span<const Acquisition> acquisitions);
  void release_received_shards(std::span<std::optional<Shard>> shards);
  // A missing bound releases every item of the receive.
  void release_unconsumed_shards(const std::string& attach_id,
                                 std::optional<uint32_t> before_mm_item_index);
  std::vector<EmbeddingTargetAck> report_batch(
      std::span<const EmbeddingTargetReport> reports);
  void shutdown(std::chrono::milliseconds timeout);

 private:
  struct ReceiveItem {
    // Held until this rank's shard returns, so no tensor alias keeps the
    // range. Every drop below pairs with one return_shard.
    std::shared_ptr<RegisteredSlabPool::Allocation> allocation;
    // This rank's row block. Rows past `count` are padding that the gather
    // drops, so the transport writes only `count` of them.
    torch::Tensor slot;
    int64_t rows = 0;
    int64_t slot_rows = 0;
    uint32_t shard_index = 0;
    uint32_t shard_count = 1;
    EmbeddingTargetWriteState write_state = EmbeddingTargetWriteState::PENDING;
    bool acquired = false;
    bool released = false;
    // The receiver ran past this item, so its shard returns without a gather.
    bool abandoned = false;
  };

  struct Request {
    int64_t late_prepare_fence_unix_ms = 0;
    // Internal request id of the scheduled sequence that owns this receive.
    std::string attach_id;
    std::unordered_map<uint32_t, size_t> mm_item_positions;
    // Manifest positions also index items.
    std::vector<ReceiveItem> items;
    // Shards not yet returned to the pool.
    size_t live_allocations = 0;
    // Acquisition is closed; Finish has arrived.
    bool finished = false;
    // The request already waits in reap_candidates_. Several paths can observe
    // the same drained request, and one reap entry per request is required.
    bool reap_queued = false;
  };

  using Requests = std::unordered_map<std::string, Request>;
  using ClosedExpiry = std::pair<int64_t, std::string>;
  // Scheduled-sequence id -> receive request UID.
  using AttachIndex = std::unordered_map<std::string, std::string>;

  void remove_attach_ref(const std::string& request_uid,
                         const Request& request) {
    const auto found = attach_index_.find(request.attach_id);
    if (found != attach_index_.end() && found->second == request_uid) {
      attach_index_.erase(found);
    }
  }

  void record_closed_request(const std::string& request_uid,
                             int64_t late_prepare_fence_unix_ms) {
    const bool inserted = closed_requests_.insert(request_uid).second;
    CHECK(inserted);
    closed_expiries_.emplace(late_prepare_fence_unix_ms, request_uid);
  }

  bool has_capacity() const {
    return requests_.size() + closed_requests_.size() < kMaxReceiveRecords;
  }

  // Visits only expired fences and receives whose last shard was returned.
  void reap() {
    // A backwards clock adjustment must not reopen an expired Prepare.
    latest_unix_ms_ = std::max(latest_unix_ms_, unix_ms_now());
    while (!closed_expiries_.empty() &&
           closed_expiries_.top().first <= latest_unix_ms_) {
      // Each closed request has exactly one heap entry.
      const size_t erased =
          closed_requests_.erase(closed_expiries_.top().second);
      CHECK_EQ(erased, 1u);
      closed_expiries_.pop();
    }
    for (const auto& request_uid : reap_candidates_) {
      const auto entry = requests_.find(request_uid);
      CHECK(entry != requests_.end());
      const auto& request = entry->second;
      CHECK(request.finished && request.live_allocations == 0);
      CHECK(writes_drained(request));
      if (latest_unix_ms_ < request.late_prepare_fence_unix_ms) {
        record_closed_request(entry->first, request.late_prepare_fence_unix_ms);
      }
      remove_attach_ref(entry->first, request);
      requests_.erase(entry);
    }
    reap_candidates_.clear();
    live_requests_.store(requests_.size(), std::memory_order_release);
  }

  bool writes_drained(const Request& request) const {
    return std::none_of(
        request.items.begin(), request.items.end(), [](const auto& item) {
          return item.write_state == EmbeddingTargetWriteState::PENDING;
        });
  }

  // Both inputs run under mutex_. A receive becomes reapable once Finish has
  // arrived and every shard has returned.
  void note_drained_if_complete(const std::string& request_uid,
                                Request& request) {
    if (request.finished && request.live_allocations == 0 &&
        !request.reap_queued) {
      request.reap_queued = true;
      reap_candidates_.emplace_back(request_uid);
    }
  }

  // Releases one shard no consumer will read. Writes must have ended first so
  // no transport targets a reused range.
  void release_unconsumed_item(const std::string& request_uid,
                               const Request& request,
                               ReceiveItem& item) {
    if (item.acquired || item.released ||
        item.write_state == EmbeddingTargetWriteState::PENDING) {
      return;
    }
    if (!request.finished && !item.abandoned) {
      return;
    }
    item.released = true;
    item.slot.reset();
    return_shard(request_uid);
    item.allocation.reset();
  }

  void release_unconsumed(const std::string& request_uid, Request& request) {
    for (auto& item : request.items) {
      release_unconsumed_item(request_uid, request, item);
    }
  }

  // Called with mutex_ held when one shard range returns to the pool.
  void return_shard(const std::string& request_uid) {
    const auto found = requests_.find(request_uid);
    if (found == requests_.end()) {
      // Shutdown drops the records; late releases still return their ranges.
      CHECK(stopping_) << "Embedding receive shard has no owner: request_uid="
                       << request_uid;
      return;
    }
    auto& request = found->second;
    CHECK_GT(request.live_allocations, 0u);
    --request.live_allocations;
    note_drained_if_complete(request_uid, request);
  }

  void record_write_result(const std::string& request_uid,
                           uint32_t mm_item_index,
                           ReceiveItem& item,
                           EmbeddingTargetWriteState write_state) {
    // The first terminal write state wins, including NOT_WRITTEN.
    if (item.write_state != EmbeddingTargetWriteState::PENDING) {
      return;
    }
    CHECK(write_state != EmbeddingTargetWriteState::PENDING);
    item.write_state = write_state;
    if (write_state != EmbeddingTargetWriteState::SUCCEEDED) {
      LOG(WARNING) << "Embedding target failed: request_uid=" << request_uid
                   << ", mm_item_index=" << mm_item_index << ", detail="
                   << (write_state == EmbeddingTargetWriteState::NOT_WRITTEN
                           ? "write was not submitted"
                           : "write failed");
    }
  }

  void record_unwritten_items(const std::string& request_uid,
                              Request& request,
                              std::span<const uint32_t> mm_item_indices) {
    for (uint32_t mm_item_index : mm_item_indices) {
      const auto position = request.mm_item_positions.find(mm_item_index);
      if (position != request.mm_item_positions.end()) {
        record_write_result(request_uid,
                            mm_item_index,
                            request.items[position->second],
                            EmbeddingTargetWriteState::NOT_WRITTEN);
      }
    }
  }

  struct PendingShard {
    std::shared_ptr<RegisteredSlabPool::Allocation> allocation;
    std::function<StreamEventQueryStatus()> query;
    std::string request_uid;
  };

  // Called with mutex_ held. Event queries must not block or reenter the pool.
  void progress() {
    for (auto shard = pending_shards_.begin();
         shard != pending_shards_.end();) {
      const StreamEventQueryStatus status = shard->query();
      CHECK(status != StreamEventQueryStatus::ERROR)
          << "Receive consumer event completion is unknown";
      if (status != StreamEventQueryStatus::COMPLETE) {
        ++shard;
        continue;
      }
      return_shard(shard->request_uid);
      shard = pending_shards_.erase(shard);
    }
    reap();
  }

  // Destroys drained requests after dropping the lock.
  bool try_stop(Requests& stopped) {
    std::lock_guard<std::mutex> lock(mutex_);
    progress();
    const bool drained =
        pending_shards_.empty() &&
        std::all_of(
            requests_.begin(), requests_.end(), [this](const auto& entry) {
              return writes_drained(entry.second);
            });
    if (!drained) {
      return false;
    }
    stopping_ = true;
    stopped.swap(requests_);
    live_requests_.store(0, std::memory_order_release);
    attach_index_.clear();
    closed_requests_.clear();
    closed_expiries_ = {};
    reap_candidates_.clear();
    return true;
  }

  // Guards receive state. Backend registration during init and event queries
  // run under this lock. Drop tensor aliases after unlocking.
  std::mutex mutex_;
  std::once_flag shutdown_once_;
  std::vector<PendingShard> pending_shards_;
  std::shared_ptr<RegisteredSlabPool> pool_;
  Requests requests_;
  // requests_.size(), republished under mutex_ so the release entry points can
  // skip the lock when no receive is open. Zero is the only value they read.
  std::atomic<size_t> live_requests_{0};
  AttachIndex attach_index_;
  // Receives whose last shard returned, reaped on the next progress().
  std::vector<std::string> reap_candidates_;
  std::unordered_set<std::string> closed_requests_;
  // Min-heap of closed request deadlines.
  std::priority_queue<ClosedExpiry,
                      std::vector<ClosedExpiry>,
                      std::greater<ClosedExpiry>>
      closed_expiries_;
  int64_t latest_unix_ms_ = 0;
  // Fixed by the local model; every prepared row uses this shape and dtype.
  int64_t columns_ = 0;
  torch::ScalarType dtype_ = torch::ScalarType::Undefined;
  // This rank's row block of the receive group, fixed for the pool's lifetime.
  uint32_t shard_index_ = 0;
  uint32_t shard_count_ = 0;
  const Options options_;
  std::string endpoint_;
  bool stopping_ = false;
  bool accepting_ = true;
};

bool EmbeddingReceivePool::State::init(int64_t columns,
                                       torch::ScalarType dtype,
                                       uint32_t shard_index,
                                       uint32_t shard_count) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!accepting_) {
    return false;
  }
  if (pool_) {
    return true;
  }
  if (columns <= 0 || dtype == torch::ScalarType::Undefined) {
    LOG(ERROR) << "Embedding receive pool requires a known row layout";
    return false;
  }
  if (shard_count == 0 || shard_index >= shard_count) {
    LOG(ERROR) << "Embedding receive pool requires a valid shard position";
    return false;
  }
  // options_.rank is the process-wide rank the writer addresses, while
  // shard_index is this rank's slot inside its receive group. Groups are
  // contiguous runs of shard_count ranks, so the two agree once the global rank
  // is folded into its group.
  if (options_.rank % shard_count != shard_index) {
    LOG(ERROR) << "Embedding receive pool rank " << options_.rank
               << " is not in shard position " << shard_index << " of "
               << shard_count;
    return false;
  }
  columns_ = columns;
  dtype_ = dtype;
  shard_index_ = shard_index;
  shard_count_ = shard_count;
  CHECK_GT(options_.slab.capacity_bytes, 0)
      << "Embedding receive pool requires positive capacity";
  if (!options_.open_memory) {
    LOG(ERROR) << "Embedding receive pool requires a memory backend";
    return false;
  }
  if (!options_.record_release_event) {
    LOG(ERROR) << "Embedding receive pool requires a release event recorder";
    return false;
  }
  auto pool_options = options_.slab;
  std::string endpoint;
  if (!options_.open_memory(pool_options, endpoint)) {
    LOG(ERROR) << "Embedding receive memory backend failed";
    return false;
  }
  auto pool = std::make_shared<RegisteredSlabPool>(std::move(pool_options));
  endpoint_ = std::move(endpoint);
  pool_ = std::move(pool);
  return true;
}

EmbeddingReceivePreparation EmbeddingReceivePool::State::prepare(
    const std::string& request_uid,
    const std::string& attach_id,
    int64_t late_prepare_fence_unix_ms,
    std::vector<EmbeddingReceiveItem> items) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (!accepting_) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive pool is stopping");
  }
  // Reclaim finished receives first so their ranges can serve this Prepare.
  progress();
  CHECK(pool_) << "Embedding receive pool is not initialized";
  if (request_uid.empty()) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "missing receive request UID");
  }
  if (attach_id.empty()) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "missing receive attach id");
  }
  if (items.empty()) {
    return reject_preparation(StatusCode::INVALID_ARGUMENT,
                              "embedding receive requires at least one item");
  }
  if (late_prepare_fence_unix_ms <= latest_unix_ms_) {
    return reject_preparation(StatusCode::DEADLINE_EXCEEDED,
                              "receive Prepare deadline has expired");
  }
  // Finish can arrive before Prepare. Reject late Prepare calls for that UID.
  if (closed_requests_.contains(request_uid)) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive request already finished");
  }
  if (requests_.contains(request_uid)) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive request already prepared");
  }
  if (attach_index_.contains(attach_id)) {
    return reject_preparation(StatusCode::UNAVAILABLE,
                              "receive attach id already prepared");
  }
  if (!has_capacity()) {
    return reject_preparation(
        StatusCode::RESOURCE_EXHAUSTED,
        "receive records await completion acknowledgement");
  }
  std::vector<int64_t> lengths;
  lengths.reserve(items.size());
  std::vector<EmbeddingShardLayout> layouts;
  layouts.reserve(items.size());
  Request request;
  request.attach_id = attach_id;
  request.mm_item_positions.reserve(items.size());
  for (size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    if (!request.mm_item_positions.emplace(item.mm_item_index, index).second) {
      return reject_preparation(StatusCode::INVALID_ARGUMENT,
                                "preparation requires a unique index per item");
    }
    const auto nbytes = embedding_nbytes({item.rows, columns_}, dtype_);
    if (!nbytes || item.rows <= 0) {
      return reject_preparation(StatusCode::INVALID_ARGUMENT,
                                "invalid embedding row count");
    }
    const auto layout = embedding_shard_layout(
        item.rows, *nbytes / item.rows, shard_index_, shard_count_);
    lengths.emplace_back(layout.slot_rows * layout.row_bytes);
    layouts.emplace_back(layout);
  }
  const torch::DeviceGuard guard(options_.slab.device);
  const auto allocations = pool_->allocate(lengths);
  if (!allocations) {
    return reject_preparation(
        StatusCode::RESOURCE_EXHAUSTED,
        "fixed receive pool has no complete exclusive range plan");
  }
  request.late_prepare_fence_unix_ms = late_prepare_fence_unix_ms;
  request.live_allocations = items.size();
  request.items.reserve(items.size());
  std::vector<EmbeddingWriteTarget> targets;
  targets.reserve(items.size());
  for (size_t index = 0; index < items.size(); ++index) {
    const auto& descriptor = items[index];
    const auto& layout = layouts[index];
    const auto& allocation = (*allocations)[index];
    targets.emplace_back(
        EmbeddingWriteTarget{options_.rank,
                             allocation->address(),
                             static_cast<uint64_t>(layout.length),
                             endpoint_,
                             static_cast<uint64_t>(layout.source_offset)});
    ReceiveItem item;
    item.allocation = allocation;
    item.slot = allocation->tensor(
        {layout.slot_rows, columns_},
        torch::TensorOptions().dtype(dtype_).device(options_.slab.device));
    item.rows = layout.rows;
    item.slot_rows = layout.slot_rows;
    item.shard_index = shard_index_;
    item.shard_count = shard_count_;
    request.items.emplace_back(std::move(item));
  }
  const bool inserted =
      requests_.emplace(request_uid, std::move(request)).second;
  CHECK(inserted);
  live_requests_.store(requests_.size(), std::memory_order_release);
  const bool attach_inserted =
      attach_index_.emplace(attach_id, request_uid).second;
  CHECK(attach_inserted);
  return {{}, std::move(targets)};
}

bool EmbeddingReceivePool::State::finish(
    const std::string& request_uid,
    int64_t late_prepare_fence_unix_ms,
    std::span<const uint32_t> not_written_mm_item_indices) {
  if (request_uid.empty() || late_prepare_fence_unix_ms <= 0) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (stopping_) {
    return false;
  }
  progress();
  CHECK(pool_) << "Embedding receive pool is not initialized";
  const auto existing = requests_.find(request_uid);
  if (existing == requests_.end()) {
    if (!accepting_) {
      return false;
    }
    if (closed_requests_.contains(request_uid)) {
      return true;
    }
    if (latest_unix_ms_ < late_prepare_fence_unix_ms) {
      if (!has_capacity()) {
        return false;
      }
      record_closed_request(request_uid, late_prepare_fence_unix_ms);
    }
    return true;
  }
  auto& request = existing->second;
  record_unwritten_items(request_uid, request, not_written_mm_item_indices);
  request.finished = true;
  // Items this rank never acquired keep their shard until Finish, then return
  // as soon as their writes end.
  release_unconsumed(request_uid, request);
  note_drained_if_complete(request_uid, request);
  return writes_drained(request);
}

std::vector<std::optional<EmbeddingReceivePool::Shard>>
EmbeddingReceivePool::State::acquire_received_shards(
    std::span<const Acquisition> acquisitions) {
  std::vector<std::optional<Shard>> shards;
  shards.reserve(acquisitions.size());
  std::lock_guard<std::mutex> lock(mutex_);
  CHECK(!stopping_) << "Receive pool is stopped";
  for (const auto& acquisition : acquisitions) {
    const auto attach = attach_index_.find(acquisition.attach_id);
    if (attach == attach_index_.end()) {
      shards.emplace_back(std::nullopt);
      continue;
    }
    const auto request = requests_.find(attach->second);
    CHECK(request != requests_.end()) << "Unknown or retired receive: "
                                      << "request_uid=" << attach->second;
    const auto position =
        request->second.mm_item_positions.find(acquisition.mm_item_index);
    CHECK(position != request->second.mm_item_positions.end())
        << "Embedding item is not part of the receive: request_uid="
        << attach->second << ", mm_item_index=" << acquisition.mm_item_index;
    auto& item = request->second.items[position->second];
    // The scheduler keeps the receive open until every item it reads is
    // readable.
    CHECK(item.write_state == EmbeddingTargetWriteState::SUCCEEDED)
        << "Embedding is not readable: request_uid=" << attach->second
        << ", mm_item_index=" << acquisition.mm_item_index;
    CHECK(!item.acquired && !item.released)
        << "Embedding shard acquired twice: request_uid=" << attach->second
        << ", mm_item_index=" << acquisition.mm_item_index;
    item.acquired = true;
    shards.emplace_back(Shard{.request_uid = attach->second,
                              .attach_id = request->second.attach_id,
                              .mm_item_index = acquisition.mm_item_index,
                              .slot = item.slot,
                              .rows = item.rows,
                              .slot_rows = item.slot_rows,
                              .shard_index = item.shard_index,
                              .shard_count = item.shard_count});
  }
  return shards;
}

void EmbeddingReceivePool::State::release_received_shards(
    std::span<std::optional<Shard>> shards) {
  if (shards.empty()) {
    return;
  }
  std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>> returned;
  std::vector<std::string> owners;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    CHECK(!stopping_) << "Receive pool is stopped";
    returned.reserve(shards.size());
    owners.reserve(shards.size());
    for (auto& shard : shards) {
      if (!shard) {
        continue;
      }
      const auto found = requests_.find(shard->request_uid);
      CHECK(found != requests_.end())
          << "Unknown or retired receive: request_uid=" << shard->request_uid;
      const auto position =
          found->second.mm_item_positions.find(shard->mm_item_index);
      CHECK(position != found->second.mm_item_positions.end());
      auto& item = found->second.items[position->second];
      CHECK(item.acquired && !item.released)
          << "Embedding shard released twice or never acquired: request_uid="
          << shard->request_uid << ", mm_item_index=" << shard->mm_item_index;
      item.acquired = false;
      item.released = true;
      item.slot.reset();
      returned.emplace_back(std::move(item.allocation));
      owners.emplace_back(shard->request_uid);
      // The caller's copy outlives this call but not the range, so drop it
      // here instead of leaving a tensor that reads returned memory.
      shard->slot = torch::Tensor();
    }
  }
  // Record on the caller's current stream outside mutex_.
  std::function<StreamEventQueryStatus()> query;
  if (options_.record_release_event) {
    query = options_.record_release_event();
  }
  if (query) {
    const StreamEventQueryStatus status = query();
    CHECK(status != StreamEventQueryStatus::ERROR)
        << "Receive consumer event completion is unknown";
    if (status == StreamEventQueryStatus::COMPLETE) {
      query = nullptr;
    }
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (stopping_) {
    // The worker drains every pending release before shutting down its pool,
    // so no shard with unfinished consumers can reach a stopped receiver.
    LOG(FATAL) << "Embedding receive shard outlived its receiver";
  }
  for (size_t index = 0; index < returned.size(); ++index) {
    if (query) {
      pending_shards_.emplace_back(PendingShard{
          std::move(returned[index]), query, std::move(owners[index])});
      continue;
    }
    return_shard(owners[index]);
    returned[index].reset();
  }
}

void EmbeddingReceivePool::State::release_unconsumed_shards(
    const std::string& attach_id,
    std::optional<uint32_t> before_mm_item_index) {
  // The decode loop calls this for every non-prefilling sequence on every
  // step. With no open receive there is nothing to release, and taking mutex_
  // here would contend with Prepare and report on that same hot path.
  if (live_requests_.load(std::memory_order_acquire) == 0) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (stopping_) {
    return;
  }
  const auto attach = attach_index_.find(attach_id);
  if (attach == attach_index_.end()) {
    return;
  }
  const auto found = requests_.find(attach->second);
  if (found == requests_.end()) {
    return;
  }
  auto& request = found->second;
  for (const auto& [mm_item_index, position] : request.mm_item_positions) {
    if (before_mm_item_index.has_value() &&
        mm_item_index >= *before_mm_item_index) {
      continue;
    }
    auto& item = request.items[position];
    if (item.acquired || item.released) {
      continue;
    }
    item.abandoned = true;
  }
  release_unconsumed(attach->second, request);
  note_drained_if_complete(attach->second, request);
}

std::vector<EmbeddingTargetAck> EmbeddingReceivePool::State::report_batch(
    std::span<const EmbeddingTargetReport> reports) {
  std::vector<EmbeddingTargetAck> acks;
  acks.reserve(reports.size());
  std::lock_guard<std::mutex> lock(mutex_);
  // A stopping pool acknowledges every report so writers stop waiting.
  const bool accept_all = stopping_;
  if (!accept_all) {
    // Reaping once per batch is equivalent: record_write_result does not reap
    // and the lock keeps other reporters out.
    progress();
    CHECK(pool_) << "Embedding receive pool is not initialized";
  }
  for (const auto& report : reports) {
    const auto& request_uid = report.identity.request_uid;
    const uint32_t mm_item_index = report.identity.mm_item_index;
    if (!accept_all && report.rank != options_.rank) {
      LOG(ERROR) << "Embedding report reached the wrong rank: request_uid="
                 << request_uid << ", target_rank=" << report.rank
                 << ", local_rank=" << options_.rank;
      continue;
    }
    std::optional<EmbeddingTargetWriteState> write_state;
    if (!accept_all) {
      const auto found = requests_.find(request_uid);
      if (found == requests_.end()) {
        acks.push_back({.identity = report.identity, .rank = report.rank});
        continue;
      }
      auto& request = found->second;
      const auto position = request.mm_item_positions.find(mm_item_index);
      if (position == request.mm_item_positions.end()) {
        LOG(ERROR) << "Embedding report allocation mismatch: request_uid="
                   << request_uid << ", mm_item_index=" << mm_item_index;
        acks.push_back({.identity = report.identity, .rank = report.rank});
        continue;
      }
      auto& item = request.items[position->second];
      record_write_result(request_uid, mm_item_index, item, report.write_state);
      // An abandoned shard returns as soon as its write stops targeting it.
      // Only this item can have changed state, so the batch costs one release
      // per report instead of a scan of the receive.
      if (item.write_state != EmbeddingTargetWriteState::PENDING) {
        release_unconsumed_item(request_uid, request, item);
        note_drained_if_complete(request_uid, request);
      }
      write_state = item.write_state;
    }
    acks.push_back({.identity = report.identity,
                    .rank = report.rank,
                    .write_state = write_state});
  }
  return acks;
}

void EmbeddingReceivePool::State::shutdown(std::chrono::milliseconds timeout) {
  std::call_once(shutdown_once_, [&] {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      accepting_ = false;
    }
    // Poll unlocked between attempts so terminal reports and events can drain.
    Requests stopped;
    while (!try_stop(stopped)) {
      CHECK(std::chrono::steady_clock::now() < deadline)
          << "Embedding receive shutdown timed out with active memory access";
      std::this_thread::sleep_for(kConsumerQueryInterval);
    }
    pool_.reset();
  });
}

EmbeddingReceivePool::EmbeddingReceivePool(Options options)
    : state_(std::make_shared<State>(std::move(options))) {}

EmbeddingReceivePool::~EmbeddingReceivePool() {
  shutdown(std::chrono::milliseconds::zero());
}

bool EmbeddingReceivePool::init(int64_t columns,
                                torch::ScalarType dtype,
                                uint32_t shard_index,
                                uint32_t shard_count) {
  return state_->init(columns, dtype, shard_index, shard_count);
}

EmbeddingReceivePreparation EmbeddingReceivePool::prepare(
    const std::string& request_uid,
    const std::string& attach_id,
    int64_t late_prepare_fence_unix_ms,
    std::vector<EmbeddingReceiveItem> items) {
  return state_->prepare(
      request_uid, attach_id, late_prepare_fence_unix_ms, std::move(items));
}

bool EmbeddingReceivePool::finish(
    const std::string& request_uid,
    int64_t late_prepare_fence_unix_ms,
    std::span<const uint32_t> not_written_mm_item_indices) {
  return state_->finish(
      request_uid, late_prepare_fence_unix_ms, not_written_mm_item_indices);
}

std::vector<std::optional<EmbeddingReceivePool::Shard>>
EmbeddingReceivePool::acquire_received_shards(
    std::span<const Acquisition> acquisitions) {
  return state_->acquire_received_shards(acquisitions);
}

void EmbeddingReceivePool::release_received_shards(
    std::span<std::optional<Shard>> shards) {
  state_->release_received_shards(shards);
}

void EmbeddingReceivePool::release_unconsumed_shards(
    const std::string& attach_id,
    uint32_t before_mm_item_index) {
  state_->release_unconsumed_shards(attach_id, before_mm_item_index);
}

void EmbeddingReceivePool::release_all_unconsumed_shards(
    const std::string& attach_id) {
  state_->release_unconsumed_shards(attach_id, std::nullopt);
}

std::vector<EmbeddingTargetAck> EmbeddingReceivePool::report_batch(
    std::span<const EmbeddingTargetReport> reports) {
  return state_->report_batch(reports);
}

void EmbeddingReceivePool::shutdown(std::chrono::milliseconds timeout) {
  state_->shutdown(timeout);
}

}  // namespace xllm
