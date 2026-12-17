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
#include <array>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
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

}  // namespace

class EmbeddingReceivePool::State final {
 public:
  explicit State(Options options) : options_(std::move(options)) {}

  bool init(int64_t columns, torch::ScalarType dtype, uint32_t shard_count) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stopping_) {
      return false;
    }
    if (pool_) {
      return true;
    }
    if (columns <= 0 || dtype == torch::ScalarType::Undefined ||
        shard_count == 0) {
      LOG(ERROR) << "Embedding receive pool requires valid layout and shards";
      return false;
    }
    CHECK_GT(options_.slab.capacity_bytes, 0)
        << "Embedding receive pool requires positive capacity";
    if (!options_.open_memory || !options_.record_release_event) {
      LOG(ERROR) << "Embedding receive pool requires open_memory and "
                    "record_release_event callbacks";
      return false;
    }

    auto pool_options = options_.slab;
    std::shared_ptr<EmbeddingReader> reader;
    if (!options_.open_memory(pool_options, reader) || !reader) {
      LOG(ERROR) << "Embedding receive memory backend failed";
      return false;
    }
    auto pool = std::make_shared<RegisteredSlabPool>(std::move(pool_options));
    columns_ = columns;
    dtype_ = dtype;
    row_bytes_ = columns * static_cast<int64_t>(torch::elementSize(dtype));
    shard_index_ = options_.rank % shard_count;
    shard_count_ = shard_count;
    reader_ = std::move(reader);
    pool_ = std::move(pool);
    return true;
  }

  Status pull_items(std::span<const EmbeddingPullItem> items) {
    if (items.empty()) {
      return {StatusCode::INVALID_ARGUMENT, "empty embedding pull batch"};
    }

    int64_t columns = 0;
    torch::ScalarType dtype = torch::ScalarType::Undefined;
    uint32_t shard_count = 0;
    int64_t row_bytes = 0;
    std::shared_ptr<EmbeddingReader> reader;
    std::shared_ptr<RegisteredSlabPool> slab_pool;

    {
      std::lock_guard<std::mutex> lock(mutex_);
      reclaim_completed_consumers_locked();
      if (pool_ == nullptr || reader_ == nullptr || stopping_) {
        return {StatusCode::UNAVAILABLE, "receive pool is unavailable"};
      }
      for (const EmbeddingPullItem& item : items) {
        if (released_requests_.contains(item.request_uid)) {
          return {StatusCode::CANCELLED, "receive request already released"};
        }
      }
      columns = columns_;
      dtype = dtype_;
      shard_count = shard_count_;
      row_bytes = row_bytes_;
      reader = reader_;
      slab_pool = pool_;
      ++inflight_pulls_;
    }

    auto finish_pull = [this]() {
      std::lock_guard<std::mutex> lock(mutex_);
      --inflight_pulls_;
      if (stopping_ && inflight_pulls_ == 0) {
        shutdown_cv_.notify_all();
      }
    };

    const size_t n = items.size();
    const auto now = std::chrono::steady_clock::now();
    std::vector<std::chrono::steady_clock::time_point> lease_deadlines;
    std::vector<EmbeddingShardLayout> layouts;
    std::vector<int64_t> alloc_sizes;
    lease_deadlines.reserve(n);
    layouts.reserve(n);
    alloc_sizes.reserve(n);

    for (const EmbeddingPullItem& item : items) {
      if (item.request_uid.empty() || item.attach_id.empty() ||
          !is_valid_embedding_lease_handle(item.handle)) {
        finish_pull();
        return {StatusCode::INVALID_ARGUMENT, "invalid embedding pull item"};
      }
      if (item.remaining_lease <= options_.lease_safety_margin) {
        finish_pull();
        return {StatusCode::DEADLINE_EXCEEDED,
                "remote embedding lease expired before READ"};
      }
      const auto expected_nbytes =
          embedding_nbytes({item.handle.rows, columns}, dtype);
      if (!expected_nbytes.has_value() ||
          static_cast<uint64_t>(*expected_nbytes) != item.handle.nbytes) {
        finish_pull();
        return {StatusCode::INVALID_ARGUMENT,
                "remote embedding byte size mismatch"};
      }
      const uint32_t shard_index = options_.rank % shard_count;
      const EmbeddingShardLayout layout = embedding_shard_layout(
          item.handle.rows, row_bytes, shard_index, shard_count);
      const int64_t slot_bytes = layout.slot_rows * row_bytes;
      lease_deadlines.emplace_back(
          now + (item.remaining_lease - options_.lease_safety_margin));
      layouts.emplace_back(layout);
      alloc_sizes.emplace_back(slot_bytes);
    }

    auto allocated = slab_pool->allocate(alloc_sizes);
    if (!allocated.has_value()) {
      finish_pull();
      return {StatusCode::RESOURCE_EXHAUSTED,
              "embedding receive pool capacity exhausted"};
    }

    const torch::TensorOptions tensor_options =
        torch::TensorOptions().dtype(dtype).device(options_.slab.device);
    std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>> allocations =
        std::move(*allocated);
    std::vector<torch::Tensor> slots;
    slots.reserve(n);
    std::vector<EmbeddingRead> reads;
    std::vector<size_t> read_to_item;
    reads.reserve(n);
    read_to_item.reserve(n);

    for (size_t i = 0; i < n; ++i) {
      slots.emplace_back(allocations[i]->tensor({layouts[i].slot_rows, columns},
                                                tensor_options));
      if (layouts[i].length > 0) {
        if (std::chrono::steady_clock::now() >= lease_deadlines[i]) {
          slots.clear();
          allocations.clear();
          finish_pull();
          return {StatusCode::DEADLINE_EXCEEDED,
                  "remote embedding lease expired before READ"};
        }
        reads.emplace_back(EmbeddingRead{
            .endpoint = items[i].handle.mooncake_endpoint,
            .remote_address = items[i].handle.address +
                              static_cast<uint64_t>(layouts[i].source_offset),
            .length = static_cast<uint64_t>(layouts[i].length),
            .destination = slots[i],
            .destination_offset = 0});
        read_to_item.emplace_back(i);
      }
    }

    if (!reads.empty()) {
      std::vector<EmbeddingReadState> read_states(reads.size(),
                                                  EmbeddingReadState::FAILED);
      reader->read_batch(reads, [&](size_t read_idx, EmbeddingReadState state) {
        if (read_idx < read_states.size()) {
          read_states[read_idx] = state;
        }
      });

      const auto after_read = std::chrono::steady_clock::now();
      Status batch_error;
      std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>>
          unsafe_allocs;
      for (size_t r = 0; r < read_states.size(); ++r) {
        const size_t item_idx = read_to_item[r];
        if (read_states[r] == EmbeddingReadState::UNSAFE) {
          slots[item_idx].reset();
          unsafe_allocs.emplace_back(std::move(allocations[item_idx]));
          if (batch_error.ok()) {
            batch_error = {StatusCode::UNAVAILABLE,
                           "embedding READ retirement was unsafe"};
          }
        } else if (read_states[r] != EmbeddingReadState::SUCCEEDED) {
          if (batch_error.ok()) {
            batch_error = {StatusCode::UNAVAILABLE, "embedding READ failed"};
          }
        } else if (after_read >= lease_deadlines[item_idx]) {
          if (batch_error.ok()) {
            batch_error = {StatusCode::DEADLINE_EXCEEDED,
                           "remote embedding lease expired during READ"};
          }
        }
      }

      if (!batch_error.ok()) {
        slots.clear();
        allocations.clear();
        {
          std::lock_guard<std::mutex> lock(mutex_);
          for (auto& a : unsafe_allocs) {
            quarantined_allocations_.emplace_back(std::move(a));
          }
          --inflight_pulls_;
          if (stopping_ && inflight_pulls_ == 0) {
            shutdown_cv_.notify_all();
          }
        }
        return batch_error;
      }
    }

    std::lock_guard<std::mutex> lock(mutex_);
    bool cancelled = stopping_;
    if (!cancelled) {
      for (const EmbeddingPullItem& item : items) {
        if (released_requests_.contains(item.request_uid)) {
          cancelled = true;
          break;
        }
      }
    }
    if (cancelled) {
      slots.clear();
      allocations.clear();
      --inflight_pulls_;
      if (stopping_ && inflight_pulls_ == 0) {
        shutdown_cv_.notify_all();
      }
      return {StatusCode::CANCELLED, "receive request released during pull"};
    }

    for (size_t i = 0; i < n; ++i) {
      Request& req = requests_[items[i].request_uid];
      if (req.attach_id.empty()) {
        req.attach_id = items[i].attach_id;
        attach_index_[items[i].attach_id] = items[i].request_uid;
      }
      req.items.insert_or_assign(
          items[i].mm_item_index,
          ReceiveItem{.allocation = std::move(allocations[i]),
                      .slot = std::move(slots[i]),
                      .rows = items[i].handle.rows,
                      .slot_rows = layouts[i].slot_rows,
                      .acquired = false});
    }
    --inflight_pulls_;
    if (stopping_ && inflight_pulls_ == 0) {
      shutdown_cv_.notify_all();
    }
    return {};
  }

  void release_request(const std::string& request_uid, std::string* attach_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    reclaim_completed_consumers_locked();
    if (released_requests_.size() >= kMaxReleasedTombstones) {
      released_requests_.clear();
    }
    released_requests_.insert(request_uid);

    const auto it = requests_.find(request_uid);
    if (it == requests_.end()) {
      return;
    }
    if (attach_id != nullptr) {
      *attach_id = it->second.attach_id;
    }
    remove_attach_ref_locked(request_uid, it->second.attach_id);
    // Drop unacquired items right away; acquired items are already owned by
    // the consumer's Shard tensor and returned via release_received_shards().
    requests_.erase(it);
  }

  std::vector<std::optional<Shard>> acquire_received_shards(
      std::span<const Acquisition> acquisitions) {
    std::vector<std::optional<Shard>> result(acquisitions.size());
    if (acquisitions.empty()) {
      return result;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    reclaim_completed_consumers_locked();
    for (size_t idx = 0; idx < acquisitions.size(); ++idx) {
      const auto attach_it = attach_index_.find(acquisitions[idx].attach_id);
      if (attach_it == attach_index_.end()) {
        continue;
      }
      const auto req_it = requests_.find(attach_it->second);
      if (req_it == requests_.end()) {
        continue;
      }
      const auto item_it =
          req_it->second.items.find(acquisitions[idx].mm_item_index);
      if (item_it == req_it->second.items.end() || item_it->second.acquired) {
        continue;
      }
      item_it->second.acquired = true;
      result[idx] = Shard{.request_uid = req_it->first,
                          .attach_id = req_it->second.attach_id,
                          .mm_item_index = acquisitions[idx].mm_item_index,
                          .slot = item_it->second.slot,
                          .rows = item_it->second.rows,
                          .slot_rows = item_it->second.slot_rows,
                          .shard_count = shard_count_};
      // Move ownership of the slab allocation out of the map into pending
      // consumer release tracking once release_received_shards runs.
      in_use_shards_[ShardKey{req_it->first, acquisitions[idx].mm_item_index}] =
          std::move(item_it->second.allocation);
      item_it->second.slot.reset();
      req_it->second.items.erase(item_it);
    }
    return result;
  }

  void release_received_shards(std::span<std::optional<Shard>> shards) {
    std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>> releasing;
    releasing.reserve(shards.size());
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (std::optional<Shard>& shard : shards) {
        if (!shard.has_value()) {
          continue;
        }
        const ShardKey key{shard->request_uid, shard->mm_item_index};
        shard->slot.reset();
        const auto it = in_use_shards_.find(key);
        if (it != in_use_shards_.end()) {
          releasing.emplace_back(std::move(it->second));
          in_use_shards_.erase(it);
        }
      }
    }
    if (releasing.empty()) {
      return;
    }
    std::function<StreamEventQueryStatus()> query =
        options_.record_release_event();
    if (!query || query() == StreamEventQueryStatus::COMPLETE) {
      releasing.clear();
      return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    pending_consumers_.emplace_back(PendingConsumer{
        .query = std::move(query), .allocations = std::move(releasing)});
  }

  void release_unconsumed_shards(const std::string& attach_id,
                                 std::optional<uint32_t> before_mm_item_index) {
    std::lock_guard<std::mutex> lock(mutex_);
    reclaim_completed_consumers_locked();
    const auto attach_it = attach_index_.find(attach_id);
    if (attach_it == attach_index_.end()) {
      return;
    }
    const auto req_it = requests_.find(attach_it->second);
    if (req_it == requests_.end()) {
      return;
    }
    std::erase_if(req_it->second.items, [&](const auto& entry) {
      return !entry.second.acquired && (!before_mm_item_index.has_value() ||
                                        entry.first < *before_mm_item_index);
    });
  }

  void shutdown(std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      stopping_ = true;
      requests_.clear();
      attach_index_.clear();
      shutdown_cv_.wait_until(
          lock, deadline, [this] { return inflight_pulls_ == 0; });
    }
    while (true) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        reclaim_completed_consumers_locked();
        if (pending_consumers_.empty() && in_use_shards_.empty()) {
          break;
        }
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        LOG(WARNING) << "Embedding receive pool shutdown timed out waiting for "
                        "consumer releases";
        break;
      }
      std::this_thread::sleep_for(kConsumerQueryInterval);
    }
  }

 private:
  static constexpr size_t kMaxReleasedTombstones = 4096;

  struct ShardKey {
    std::string request_uid;
    uint32_t mm_item_index = 0;
    bool operator==(const ShardKey& other) const = default;
  };

  struct ShardKeyHash {
    size_t operator()(const ShardKey& k) const {
      return absl::HashOf(k.request_uid, k.mm_item_index);
    }
  };

  struct ReceiveItem {
    std::shared_ptr<RegisteredSlabPool::Allocation> allocation;
    torch::Tensor slot;
    int64_t rows = 0;
    int64_t slot_rows = 0;
    bool acquired = false;
  };

  struct Request {
    std::string attach_id;
    std::unordered_map<uint32_t, ReceiveItem> items;
  };

  struct PendingConsumer {
    std::function<StreamEventQueryStatus()> query;
    std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>> allocations;
  };

  void remove_attach_ref_locked(const std::string& request_uid,
                                const std::string& attach_id) {
    const auto found = attach_index_.find(attach_id);
    if (found != attach_index_.end() && found->second == request_uid) {
      attach_index_.erase(found);
    }
  }

  void reclaim_completed_consumers_locked() {
    for (size_t i = 0; i < pending_consumers_.size();) {
      const StreamEventQueryStatus status = pending_consumers_[i].query();
      CHECK(status != StreamEventQueryStatus::ERROR)
          << "Embedding receive consumer stream event query failed";
      if (status == StreamEventQueryStatus::COMPLETE) {
        pending_consumers_[i] = std::move(pending_consumers_.back());
        pending_consumers_.pop_back();
        continue;
      }
      ++i;
    }
  }

  const Options options_;
  mutable std::mutex mutex_;
  std::condition_variable shutdown_cv_;
  std::shared_ptr<EmbeddingReader> reader_;
  std::shared_ptr<RegisteredSlabPool> pool_;
  int64_t columns_ = 0;
  int64_t row_bytes_ = 0;
  torch::ScalarType dtype_ = torch::ScalarType::Undefined;
  uint32_t shard_index_ = 0;
  uint32_t shard_count_ = 1;
  bool stopping_ = false;
  size_t inflight_pulls_ = 0;
  std::unordered_map<std::string, Request> requests_;
  std::unordered_map<std::string, std::string> attach_index_;
  std::unordered_set<std::string> released_requests_;
  std::unordered_map<ShardKey,
                     std::shared_ptr<RegisteredSlabPool::Allocation>,
                     ShardKeyHash>
      in_use_shards_;
  std::vector<PendingConsumer> pending_consumers_;
  std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>>
      quarantined_allocations_;
};

EmbeddingReceivePool::EmbeddingReceivePool(Options options)
    : state_(std::make_shared<State>(std::move(options))) {}

EmbeddingReceivePool::~EmbeddingReceivePool() = default;

bool EmbeddingReceivePool::init(int64_t columns,
                                torch::ScalarType dtype,
                                uint32_t shard_count) {
  return state_->init(columns, dtype, shard_count);
}

Status EmbeddingReceivePool::pull_items(
    std::span<const EmbeddingPullItem> items) {
  return state_->pull_items(items);
}

void EmbeddingReceivePool::release_request(const std::string& request_uid,
                                           std::string* attach_id) {
  state_->release_request(request_uid, attach_id);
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

void EmbeddingReceivePool::shutdown(std::chrono::milliseconds timeout) {
  state_->shutdown(timeout);
}

std::vector<torch::Tensor> rebuild_received_embedding_shards(
    std::span<const EmbeddingReceivePool::Shard> shards,
    const std::function<torch::Tensor(const torch::Tensor&)>& allgather) {
  std::vector<torch::Tensor> rebuilt;
  if (shards.empty()) {
    return rebuilt;
  }
  rebuilt.reserve(shards.size());
  const uint32_t shard_count = shards.front().shard_count;
  CHECK_GE(shard_count, 1u);
  if (shard_count == 1u) {
    for (const auto& shard : shards) {
      CHECK_GE(shard.rows, 1);
      CHECK_EQ(shard.shard_count, shard_count)
          << "one batch must gather with a single shard layout";
      rebuilt.emplace_back(
          shard.slot.narrow(/*dim=*/0, /*start=*/0, /*length=*/shard.rows)
              .clone());
    }
    return rebuilt;
  }

  std::vector<torch::Tensor> slots;
  std::vector<int64_t> row_offsets;
  slots.reserve(shards.size());
  row_offsets.reserve(shards.size());
  int64_t packed_rows = 0;
  for (const auto& shard : shards) {
    CHECK_GE(shard.rows, 1);
    CHECK_EQ(shard.shard_count, shard_count)
        << "one batch must gather with a single shard layout";
    CHECK_EQ(shard.slot.size(0), shard.slot_rows);
    slots.emplace_back(shard.slot);
    row_offsets.emplace_back(packed_rows);
    packed_rows += shard.slot_rows;
  }

  torch::Tensor contribution =
      slots.size() == 1 ? slots.front() : torch::cat(slots, /*dim=*/0);
  const int64_t columns = contribution.size(1);
  CHECK(allgather) << "Embedding shard rebuild requires an allgather callback";
  const torch::Tensor gathered = allgather(contribution);
  CHECK_EQ(gathered.dim(), 3);
  CHECK_EQ(gathered.size(0), static_cast<int64_t>(shard_count));
  CHECK_EQ(gathered.size(1), packed_rows);
  CHECK_EQ(gathered.size(2), columns);

  if (shards.size() == 1) {
    rebuilt.emplace_back(
        gathered.contiguous()
            .reshape({-1, columns})
            .narrow(/*dim=*/0, /*start=*/0, /*length=*/shards.front().rows));
    return rebuilt;
  }

  for (size_t index = 0; index < shards.size(); ++index) {
    const auto& shard = shards[index];
    torch::Tensor out = torch::empty({shard.rows, columns}, gathered.options());
    const int64_t full_ranks = shard.rows / shard.slot_rows;
    const int64_t full_rows = full_ranks * shard.slot_rows;
    if (full_ranks > 0) {
      out.narrow(/*dim=*/0, /*start=*/0, /*length=*/full_rows)
          .view({full_ranks, shard.slot_rows, columns})
          .copy_(gathered.narrow(/*dim=*/0, /*start=*/0, /*length=*/full_ranks)
                     .narrow(/*dim=*/1,
                             /*start=*/row_offsets[index],
                             /*length=*/shard.slot_rows));
    }
    const int64_t tail_rows = shard.rows - full_rows;
    if (tail_rows > 0) {
      out.narrow(/*dim=*/0, /*start=*/full_rows, /*length=*/tail_rows)
          .copy_(gathered.select(/*dim=*/0, /*index=*/full_ranks)
                     .narrow(/*dim=*/0,
                             /*start=*/row_offsets[index],
                             /*length=*/tail_rows));
    }
    rebuilt.emplace_back(std::move(out));
  }
  return rebuilt;
}

std::vector<EmbeddingReceivePool::Acquisition>
ReceivedEmbeddingCache::collect_missing(
    std::span<const EmbeddingReceivePool::Acquisition> requested) const {
  std::vector<EmbeddingReceivePool::Acquisition> missing;
  if (requested.empty()) {
    return missing;
  }
  missing.reserve(requested.size());
  std::unordered_map<std::string_view, std::unordered_set<uint32_t>> seen;
  seen.reserve(requested.size());
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& acquisition : requested) {
    const auto cached = entries_.find(acquisition.attach_id);
    if (cached != entries_.end() &&
        cached->second.contains(acquisition.mm_item_index)) {
      continue;
    }
    if (!seen[acquisition.attach_id].insert(acquisition.mm_item_index).second) {
      continue;
    }
    missing.emplace_back(acquisition);
  }
  return missing;
}

void ReceivedEmbeddingCache::insert_batch(
    std::span<const EmbeddingReceivePool::Shard> shards,
    std::vector<torch::Tensor> embeddings) {
  CHECK_EQ(shards.size(), embeddings.size());
  std::lock_guard<std::mutex> lock(mutex_);
  for (size_t index = 0; index < shards.size(); ++index) {
    entries_[shards[index].attach_id].insert_or_assign(
        shards[index].mm_item_index, std::move(embeddings[index]));
  }
}

std::optional<torch::Tensor> ReceivedEmbeddingCache::find(
    const std::string& attach_id,
    uint32_t mm_item_index) const {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto cached = entries_.find(attach_id);
  if (cached == entries_.end()) {
    return std::nullopt;
  }
  const auto found = cached->second.find(mm_item_index);
  if (found == cached->second.end()) {
    return std::nullopt;
  }
  return found->second;
}

void ReceivedEmbeddingCache::retire(
    std::span<const std::pair<std::string, uint32_t>> completed,
    const std::unordered_map<std::string, uint32_t>& earliest_item) {
  if (completed.empty() && earliest_item.empty()) {
    return;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  for (const auto& [attach_id, mm_item_index] : completed) {
    const auto cached = entries_.find(attach_id);
    if (cached == entries_.end()) {
      continue;
    }
    cached->second.erase(mm_item_index);
    if (cached->second.empty()) {
      entries_.erase(cached);
    }
  }
  for (const auto& [attach_id, before] : earliest_item) {
    const auto cached = entries_.find(attach_id);
    if (cached == entries_.end()) {
      continue;
    }
    std::erase_if(cached->second,
                  [before](const auto& entry) { return entry.first < before; });
    if (cached->second.empty()) {
      entries_.erase(cached);
    }
  }
}

void ReceivedEmbeddingCache::erase_request(const std::string& attach_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  entries_.erase(attach_id);
}

}  // namespace xllm
