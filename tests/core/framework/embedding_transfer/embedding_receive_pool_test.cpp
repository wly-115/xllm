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

#include "framework/embedding_transfer/embedding_receive_pool.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "util/scope_guard.h"

namespace xllm {
namespace {

XXH3Key hash_key(uint8_t seed) {
  XXH3Key key;
  key.data[0] = seed;
  return key;
}

// Every fixture item is a single float32 column, so bytes determine rows.
constexpr int64_t kColumns = 1;
constexpr auto kDtype = torch::kFloat32;

EmbeddingReceiveItem embedding(int64_t bytes = 16, uint8_t seed = 0) {
  return {.mm_item_index = 0, .mm_hash = hash_key(seed), .rows = bytes / 4};
}

EmbeddingTargetReport succeeded(const std::string& request_uid,
                                uint32_t mm_item_index,
                                uint32_t rank = 0) {
  return {.identity = {request_uid, mm_item_index},
          .rank = rank,
          .write_state = EmbeddingTargetWriteState::SUCCEEDED};
}

EmbeddingTargetAck apply_report(EmbeddingReceivePool& receiver,
                                const EmbeddingTargetReport& report) {
  const std::span<const EmbeddingTargetReport> reports(&report, 1);
  return receiver.report_batch(reports).front();
}

class EmbeddingReceivePoolTest : public ::testing::Test {
 protected:
  // Any future wall-clock instant works: the pool only compares it against
  // "now" to decide whether a late Prepare is fenced.
  const int64_t deadline_ =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch() +
          std::chrono::seconds(15))
          .count();

  void prepare_readable(EmbeddingReceivePool& receiver,
                        const std::string& uid,
                        const std::vector<EmbeddingReceiveItem>& items,
                        EmbeddingReceivePreparation& prepared) {
    prepared = receiver.prepare(uid, /*attach_id=*/uid, deadline_, items);
    ASSERT_TRUE(prepared.status.ok());
    ASSERT_EQ(prepared.targets.size(), items.size());
    for (size_t index = 0; index < items.size(); ++index) {
      const uint32_t mm_item_index = items[index].mm_item_index;
      const auto source = torch::zeros({items[index].rows, kColumns}, kDtype);
      const auto& target = prepared.targets[index];
      // Each rank owns one row block of the source instead of a full copy.
      ASSERT_LE(target.source_offset + target.length,
                static_cast<uint64_t>(source.nbytes()));
      std::memcpy(
          reinterpret_cast<char*>(target.address),
          static_cast<const char*>(source.data_ptr()) + target.source_offset,
          target.length);
      const auto ack =
          apply_report(receiver, succeeded(uid, mm_item_index, target.rank));
      ASSERT_EQ(ack.write_state, EmbeddingTargetWriteState::SUCCEEDED);
    }
  }

  void expect_pool_full(EmbeddingReceivePool& receiver) {
    const auto rejected =
        receiver.prepare("probe", "probe", deadline_, {embedding(4)});
    EXPECT_EQ(rejected.status.code(), StatusCode::RESOURCE_EXHAUSTED);
    EXPECT_TRUE(rejected.targets.empty());
    if (rejected.status.ok()) {
      EXPECT_TRUE(
          receiver.finish("probe", deadline_, std::array<uint32_t, 1>{0}));
    }
  }
};

EmbeddingReceivePool::Options pool_options(int64_t bytes) {
  EmbeddingReceivePool::Options options;
  options.slab.capacity_bytes = bytes;
  options.open_memory = [](RegisteredSlabPool::Options& slab,
                           std::string& /*endpoint*/) {
    slab.register_memory = [](const torch::Tensor& storage) {
      return RegisteredSlabPool::RegistrationResult{
          .owner = std::make_shared<torch::Tensor>(storage)};
    };
    return true;
  };
  options.record_release_event = [] {
    return [] { return StreamEventQueryStatus::COMPLETE; };
  };
  return options;
}

TEST_F(EmbeddingReceivePoolTest, AcquiresBatchInRequestAndItemOrder) {
  EmbeddingReceivePool receiver(pool_options(256));
  ASSERT_TRUE(
      receiver.init(kColumns, kDtype, /*shard_index=*/0, /*shard_count=*/1));
  auto later_item = embedding(16, 2);
  later_item.mm_item_index = 7;
  const std::string first_uid = "prefill-request-17";
  const std::string second_uid = "prefill-request-18";
  EmbeddingReceivePreparation first, second;
  ASSERT_NO_FATAL_FAILURE(prepare_readable(
      receiver, first_uid, {embedding(16, 1), later_item}, first));
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, second_uid, {embedding(16, 3)}, second));
  EXPECT_NE(first.targets[0].address, second.targets[0].address);
  {
    const std::array acquisitions{
        EmbeddingReceivePool::Acquisition{second_uid, 0},
        EmbeddingReceivePool::Acquisition{first_uid, 7},
        EmbeddingReceivePool::Acquisition{first_uid, 0}};
    auto shards = receiver.acquire_received_shards(acquisitions);
    ASSERT_EQ(shards.size(), 3u);
    ASSERT_TRUE(shards[0].has_value() && shards[1].has_value() &&
                shards[2].has_value());
    EXPECT_EQ(shards[0]->request_uid, second_uid);
    EXPECT_EQ(shards[0]->mm_item_index, 0u);
    EXPECT_EQ(reinterpret_cast<uint64_t>(shards[0]->slot.data_ptr()),
              second.targets[0].address);
    EXPECT_EQ(reinterpret_cast<uint64_t>(shards[1]->slot.data_ptr()),
              first.targets[1].address);
    EXPECT_EQ(reinterpret_cast<uint64_t>(shards[2]->slot.data_ptr()),
              first.targets[0].address);
    EXPECT_EQ(shards[2]->shard_index, 0u);
    EXPECT_EQ(shards[2]->shard_count, 1u);
    EXPECT_EQ(shards[2]->slot_rows, 4);
    receiver.release_received_shards(shards);
  }
  EXPECT_TRUE(receiver.finish(first_uid, deadline_, {}));
  EXPECT_TRUE(receiver.finish(first_uid, deadline_, {}));
  EXPECT_TRUE(receiver.finish(second_uid, deadline_, {}));
  // Finished receives release their ranges, so a new request fits again.
  EmbeddingReceivePreparation reused;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, "reused-request", {embedding()}, reused));
  EXPECT_EQ(reused.targets.front().address, first.targets.front().address);
  EXPECT_TRUE(
      receiver.finish("reused-request", deadline_, std::array<uint32_t, 1>{0}));
}

TEST_F(EmbeddingReceivePoolTest,
       ReleasedShardsReuseRangeOnlyAfterConsumerEvent) {
  auto event_status = std::make_shared<std::atomic<StreamEventQueryStatus>>(
      StreamEventQueryStatus::PENDING);
  auto options = pool_options(16);
  options.record_release_event = [event_status] {
    return [event_status] { return event_status->load(); };
  };
  EmbeddingReceivePool receiver(std::move(options));
  ASSERT_TRUE(
      receiver.init(kColumns, kDtype, /*shard_index=*/0, /*shard_count=*/1));
  ScopeGuard complete(
      [&] { event_status->store(StreamEventQueryStatus::COMPLETE); });
  constexpr char kRequest[] = "prefill-request";
  EmbeddingReceivePreparation prepared;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, kRequest, {embedding()}, prepared));
  const std::array acquisition{EmbeddingReceivePool::Acquisition{kRequest, 0}};
  auto shards = receiver.acquire_received_shards(acquisition);
  ASSERT_EQ(shards.size(), 1u);
  ASSERT_TRUE(shards.front().has_value());
  EXPECT_EQ(reinterpret_cast<uint64_t>(shards.front()->slot.data_ptr()),
            prepared.targets.front().address);
  EXPECT_TRUE(receiver.finish(kRequest, deadline_, {}));
  // The slot returns only after the release event completes.
  receiver.release_received_shards(shards);
  shards.clear();
  expect_pool_full(receiver);
  event_status->store(StreamEventQueryStatus::COMPLETE);
  constexpr char kReused[] = "reused-prefill-request";
  EmbeddingReceivePreparation reused;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, kReused, {embedding()}, reused));
  EXPECT_EQ(reused.targets.front().address, prepared.targets.front().address);
  expect_pool_full(receiver);
  EXPECT_TRUE(receiver.finish(kReused, deadline_, {}));
  receiver.shutdown(std::chrono::seconds(3));
}

TEST_F(EmbeddingReceivePoolTest, ShardLayoutCoversEveryRowOnce) {
  // The last two cases leave ranks without rows: rows=3 over four ranks, and
  // rows=10 over eight, where the trailing padding spans more than one slot.
  const std::vector<std::pair<int64_t, uint32_t>> cases = {
      /*rows=*/{8, 4}, {10, 4}, {3, 4}, {10, 8}};
  constexpr int64_t kRowBytes = 16;
  for (const auto& [rows, tp] : cases) {
    const int64_t nbytes = rows * kRowBytes;
    const int64_t slot_rows = (rows + tp - 1) / tp;
    int64_t covered_rows = 0;
    int64_t covered_bytes = 0;
    for (uint32_t shard = 0; shard < tp; ++shard) {
      const auto layout = embedding_shard_layout(rows, kRowBytes, shard, tp);
      const int64_t begin = static_cast<int64_t>(shard) * slot_rows;
      EXPECT_EQ(layout.rows, rows);
      EXPECT_EQ(layout.slot_rows, slot_rows);
      EXPECT_EQ(layout.count, std::clamp<int64_t>(rows - begin, 0, slot_rows));
      EXPECT_EQ(layout.length, layout.count * kRowBytes);
      // A rank without rows addresses the end of the source, never past it.
      EXPECT_EQ(layout.source_offset, std::min(begin, rows) * kRowBytes);
      EXPECT_LE(layout.source_offset + layout.length, nbytes);
      if (layout.count > 0) {
        EXPECT_EQ(layout.source_offset, covered_bytes);
        covered_bytes += layout.length;
      }
      covered_rows += layout.count;
    }
    EXPECT_EQ(covered_rows, rows);
    EXPECT_EQ(covered_bytes, nbytes);
  }
}

TEST_F(EmbeddingReceivePoolTest, ShardedPrepareWritesOnlyOwnRows) {
  // Each TP rank owns its receive pool, so each shard prepares separately.
  const auto item = embedding(/*bytes=*/64);
  constexpr int64_t kRowBytes = sizeof(float);
  constexpr uint32_t kShards = 4;
  for (uint32_t shard = 0; shard < kShards; ++shard) {
    EmbeddingReceivePool::Options options = pool_options(16);
    options.rank = shard;
    EmbeddingReceivePool receiver(std::move(options));
    ASSERT_TRUE(receiver.init(kColumns, kDtype, shard, kShards));
    const auto layout =
        embedding_shard_layout(item.rows, kRowBytes, shard, kShards);
    EmbeddingReceivePreparation single;
    ASSERT_NO_FATAL_FAILURE(
        prepare_readable(receiver, "shared-request", {item}, single));
    EXPECT_EQ(single.targets.front().source_offset,
              static_cast<uint64_t>(layout.source_offset));
    EXPECT_EQ(single.targets.front().length,
              static_cast<uint64_t>(layout.length));
    const std::array acquisition{
        EmbeddingReceivePool::Acquisition{"shared-request", 0}};
    auto shards = receiver.acquire_received_shards(acquisition);
    ASSERT_EQ(shards.size(), 1u);
    ASSERT_TRUE(shards.front().has_value());
    EXPECT_EQ(shards.front()->rows, item.rows);
    // Every rank reserves the same block; the real rows stay at the front.
    EXPECT_EQ(shards.front()->slot_rows, 4);
    EXPECT_EQ(shards.front()->shard_index, shard);
    receiver.release_received_shards(shards);
    EXPECT_TRUE(receiver.finish("shared-request", deadline_, {}));
    receiver.shutdown(std::chrono::seconds(1));
  }
}

TEST_F(EmbeddingReceivePoolTest, AcquisitionWithoutReceiveYieldsNoShard) {
  EmbeddingReceivePool receiver(pool_options(64));
  ASSERT_TRUE(
      receiver.init(kColumns, kDtype, /*shard_index=*/0, /*shard_count=*/1));
  // Locally processed media never prepares a receive on this rank.
  const std::array acquisitions{
      EmbeddingReceivePool::Acquisition{"local-media", 0}};
  auto shards = receiver.acquire_received_shards(acquisitions);
  ASSERT_EQ(shards.size(), 1u);
  EXPECT_FALSE(shards.front().has_value());
  // Releasing an empty entry touches no range, so the whole slab stays free.
  receiver.release_received_shards(shards);
  EmbeddingReceivePreparation prepared;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, "local-media-next", {embedding()}, prepared));
  EXPECT_TRUE(receiver.finish(
      "local-media-next", deadline_, std::array<uint32_t, 1>{0}));
}

TEST_F(EmbeddingReceivePoolTest, FinishKeepsRangeUntilWriteEnds) {
  EmbeddingReceivePool receiver(pool_options(16));
  ASSERT_TRUE(
      receiver.init(kColumns, kDtype, /*shard_index=*/0, /*shard_count=*/1));
  const std::vector<EmbeddingReceiveItem> tensors = {
      {.mm_item_index = 0, .rows = 4}};
  const std::string first = "prefill-request-1";
  const std::string next = "prefill-request-2";

  ASSERT_TRUE(receiver.prepare(first, first, deadline_, tensors).status.ok());
  const bool pending = receiver.finish(first, deadline_, {});
  EXPECT_FALSE(pending);
  const auto rejected = receiver.prepare(next, next, deadline_, tensors);
  EXPECT_EQ(rejected.status.code(), StatusCode::RESOURCE_EXHAUSTED);
  EXPECT_FALSE(rejected.may_hold_allocation);

  const auto ack =
      apply_report(receiver, succeeded(first, /*mm_item_index=*/0));
  EXPECT_EQ(ack.write_state, EmbeddingTargetWriteState::SUCCEEDED);
  EXPECT_TRUE(receiver.finish(first, deadline_, {}));
  EXPECT_TRUE(receiver.prepare(next, next, deadline_, tensors).status.ok());
  EXPECT_TRUE(receiver.finish(next, deadline_, std::array<uint32_t, 1>{0}));
}

TEST_F(EmbeddingReceivePoolTest, AbandonedShardReturnsOnceItsWriteEnds) {
  // Ranges align to 64 bytes, so the slab needs room for two aligned blocks
  // and nothing more; the probe below then reports a full pool.
  EmbeddingReceivePool receiver(pool_options(96));
  ASSERT_TRUE(
      receiver.init(kColumns, kDtype, /*shard_index=*/0, /*shard_count=*/1));
  const std::string uid = "prefix-covered";
  EmbeddingReceiveItem first = embedding(16, 1);
  first.mm_item_index = 0;
  EmbeddingReceiveItem second = embedding(16, 2);
  second.mm_item_index = 1;
  const std::vector<EmbeddingReceiveItem> items = {first, second};
  const auto prepared = receiver.prepare(uid, uid, deadline_, items);
  ASSERT_TRUE(prepared.status.ok());
  // Only the item below the scheduled one is abandoned; the other stays open.
  receiver.release_unconsumed_shards(uid, /*before_mm_item_index=*/1);
  expect_pool_full(receiver);

  const auto abandoned =
      apply_report(receiver, succeeded(uid, /*mm_item_index=*/0));
  EXPECT_EQ(abandoned.write_state, EmbeddingTargetWriteState::SUCCEEDED);
  EmbeddingReceivePreparation reused;
  ASSERT_NO_FATAL_FAILURE(
      prepare_readable(receiver, "reused", {embedding(16)}, reused));
  EXPECT_EQ(reused.targets.front().address, prepared.targets.front().address);
  // The item above the cutoff still holds its slot until its write ends.
  expect_pool_full(receiver);
  EXPECT_EQ(
      apply_report(receiver, succeeded(uid, /*mm_item_index=*/1)).write_state,
      EmbeddingTargetWriteState::SUCCEEDED);
  receiver.release_all_unconsumed_shards(uid);
  EXPECT_TRUE(receiver.finish(uid, deadline_, {}));
  EXPECT_TRUE(receiver.finish("reused", deadline_, std::array<uint32_t, 1>{0}));
}

TEST_F(EmbeddingReceivePoolTest, InvalidManifestHoldsNoAllocation) {
  EmbeddingReceivePool receiver(pool_options(64));
  ASSERT_TRUE(
      receiver.init(kColumns, kDtype, /*shard_index=*/0, /*shard_count=*/1));
  const auto empty =
      receiver.prepare("empty-manifest", "empty-manifest", deadline_, {});
  EXPECT_EQ(empty.status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_FALSE(empty.may_hold_allocation);
  const auto duplicate = receiver.prepare("duplicate-index",
                                          "duplicate-index",
                                          deadline_,
                                          {embedding(), embedding()});
  EXPECT_EQ(duplicate.status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_FALSE(duplicate.may_hold_allocation);
  // A shard position outside the group is refused when the pool is built.
  EmbeddingReceivePool bad_shard(pool_options(64));
  EXPECT_FALSE(bad_shard.init(kColumns,
                              kDtype,
                              /*shard_index=*/2,
                              /*shard_count=*/2));
}

TEST_F(EmbeddingReceivePoolTest, ShardPositionFoldsTheGlobalRankIntoItsGroup) {
  // Rank 5 is the second slot of a four-rank group, so its shard position is
  // 1 even though it is not the process-wide rank.
  EmbeddingReceivePool::Options options = pool_options(64);
  options.rank = 5;
  EmbeddingReceivePool receiver(std::move(options));
  EXPECT_TRUE(
      receiver.init(kColumns, kDtype, /*shard_index=*/1, /*shard_count=*/4));
  EmbeddingReceivePool::Options mismatched = pool_options(64);
  mismatched.rank = 5;
  EmbeddingReceivePool other(std::move(mismatched));
  EXPECT_FALSE(
      other.init(kColumns, kDtype, /*shard_index=*/2, /*shard_count=*/4));
}

}  // namespace
}  // namespace xllm
