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

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace xllm {
namespace {

class FakeEmbeddingReader final : public EmbeddingReader {
 public:
  std::function<EmbeddingReadState(const EmbeddingRead&)> on_read;
  size_t batch_calls = 0;
  size_t last_batch_size = 0;

  void read_batch(std::span<const EmbeddingRead> reads,
                  const ReadCompletion& complete) override {
    ++batch_calls;
    last_batch_size = reads.size();
    for (size_t i = 0; i < reads.size(); ++i) {
      const EmbeddingReadState state =
          on_read ? on_read(reads[i]) : EmbeddingReadState::SUCCEEDED;
      complete(i, state);
    }
  }
};

std::unique_ptr<EmbeddingReceivePool> make_cpu_pool(
    uint32_t rank,
    size_t capacity_bytes,
    std::shared_ptr<FakeEmbeddingReader> reader,
    std::chrono::milliseconds safety_margin = std::chrono::milliseconds(50)) {
  EmbeddingReceivePool::Options opts;
  opts.slab.capacity_bytes = static_cast<int64_t>(capacity_bytes);
  opts.slab.device = torch::Device(torch::kCPU);
  opts.rank = rank;
  opts.lease_safety_margin = safety_margin;
  opts.open_memory = [reader = std::move(reader)](
                         RegisteredSlabPool::Options& slab,
                         std::shared_ptr<EmbeddingReader>& out_reader) {
    slab.register_memory = [](const torch::Tensor& /*backing*/) {
      return RegisteredSlabPool::RegistrationResult{0,
                                                    std::make_shared<int>(0)};
    };
    out_reader = reader;
    return true;
  };
  opts.record_release_event = []() {
    return []() { return StreamEventQueryStatus::COMPLETE; };
  };
  return std::make_unique<EmbeddingReceivePool>(std::move(opts));
}

TEST(EmbeddingReceivePoolTest, PullShardsAcquireRebuildAndRelease) {
  constexpr int64_t kRows = 5;
  constexpr int64_t kCols = 4;
  constexpr uint32_t kShards = 2;
  torch::Tensor source =
      torch::arange(kRows * kCols, torch::kFloat32).reshape({kRows, kCols});
  const uint64_t source_addr = reinterpret_cast<uint64_t>(source.data_ptr());
  const uint64_t source_bytes = static_cast<uint64_t>(source.nbytes());

  auto make_reader = []() {
    auto reader = std::make_shared<FakeEmbeddingReader>();
    reader->on_read = [](const EmbeddingRead& r) {
      const auto* src = reinterpret_cast<const uint8_t*>(r.remote_address);
      auto* dst = static_cast<uint8_t*>(r.destination.data_ptr()) +
                  r.destination_offset;
      std::memcpy(dst, src, static_cast<size_t>(r.length));
      return EmbeddingReadState::SUCCEEDED;
    };
    return reader;
  };

  auto reader0 = make_reader();
  auto reader1 = make_reader();
  auto pool0 = make_cpu_pool(0, 1024 * 1024, reader0);
  auto pool1 = make_cpu_pool(1, 1024 * 1024, reader1);
  ASSERT_TRUE(pool0->init(kCols, torch::kFloat32, kShards));
  ASSERT_TRUE(pool1->init(kCols, torch::kFloat32, kShards));

  const std::vector<EmbeddingPullItem> batch{
      EmbeddingPullItem{
          .request_uid = "req-1",
          .attach_id = "attach-1",
          .mm_item_index = 2,
          .handle = EmbeddingLeaseHandle{.mooncake_endpoint = "127.0.0.1:18000",
                                         .address = source_addr,
                                         .nbytes = source_bytes,
                                         .lease_id = 1,
                                         .lease_ms = 5000,
                                         .rows = kRows},
          .remaining_lease = std::chrono::milliseconds(5000)},
      EmbeddingPullItem{
          .request_uid = "req-1",
          .attach_id = "attach-1",
          .mm_item_index = 3,
          .handle = EmbeddingLeaseHandle{.mooncake_endpoint = "127.0.0.1:18000",
                                         .address = source_addr,
                                         .nbytes = source_bytes,
                                         .lease_id = 2,
                                         .lease_ms = 5000,
                                         .rows = kRows},
          .remaining_lease = std::chrono::milliseconds(5000)}};
  EXPECT_TRUE(pool0->pull_items(batch).ok());
  EXPECT_TRUE(pool1->pull_items(batch).ok());
  EXPECT_EQ(reader0->batch_calls, 1u);
  EXPECT_EQ(reader0->last_batch_size, 2u);
  EXPECT_EQ(reader1->batch_calls, 1u);
  EXPECT_EQ(reader1->last_batch_size, 2u);

  const std::vector<EmbeddingReceivePool::Acquisition> acq{{"attach-1", 2}};
  auto shards0 = pool0->acquire_received_shards(acq);
  auto shards1 = pool1->acquire_received_shards(acq);
  ASSERT_EQ(shards0.size(), 1u);
  ASSERT_EQ(shards1.size(), 1u);
  ASSERT_TRUE(shards0[0].has_value());
  ASSERT_TRUE(shards1[0].has_value());

  const std::vector<EmbeddingReceivePool::Shard> local_shards{*shards0[0]};
  const std::vector<torch::Tensor> rebuilt = rebuild_received_embedding_shards(
      local_shards, [&](const torch::Tensor& local_padded) {
        return torch::stack({local_padded, shards1[0]->slot}, /*dim=*/0);
      });
  ASSERT_EQ(rebuilt.size(), 1u);
  EXPECT_TRUE(torch::equal(rebuilt[0], source));

  ReceivedEmbeddingCache cache;
  cache.insert_batch(local_shards, rebuilt);
  ASSERT_TRUE(cache.find("attach-1", 2).has_value());
  cache.erase_request("attach-1");
  EXPECT_FALSE(cache.find("attach-1", 2).has_value());

  pool0->release_received_shards(shards0);
  pool1->release_received_shards(shards1);
  std::string released_attach;
  pool0->release_request("req-1", &released_attach);
  EXPECT_EQ(released_attach, "attach-1");
  pool1->release_request("req-1");
}

TEST(EmbeddingReceivePoolTest, LeaseFenceAndUnsafeReadQuarantine) {
  constexpr int64_t kRows = 4;
  constexpr int64_t kCols = 16;
  const size_t item_bytes =
      static_cast<size_t>(kRows * kCols * sizeof(float));  // 256 bytes

  auto reader = std::make_shared<FakeEmbeddingReader>();
  // Capacity fits exactly one 256-byte slab allocation so quarantine is
  // observable via exhaustion on the next pull.
  auto pool = make_cpu_pool(
      0, item_bytes, reader, /*safety_margin=*/std::chrono::milliseconds(40));
  ASSERT_TRUE(pool->init(kCols, torch::kFloat32, /*shard_count=*/1));

  EmbeddingPullItem item{
      .request_uid = "req-fence",
      .attach_id = "attach-fence",
      .mm_item_index = 0,
      .handle = EmbeddingLeaseHandle{.mooncake_endpoint = "127.0.0.1:18000",
                                     .address = 0x1000,
                                     .nbytes = item_bytes,
                                     .lease_id = 7,
                                     .lease_ms = 5000,
                                     .rows = kRows},
      .remaining_lease = std::chrono::milliseconds(30)};

  // 1. Pre-READ lease fence: remaining_lease <= safety_margin rejects before
  // touching reader.
  int read_calls = 0;
  reader->on_read = [&](const EmbeddingRead&) {
    ++read_calls;
    return EmbeddingReadState::SUCCEEDED;
  };
  const Status pre_expired = pool->pull_item(item);
  EXPECT_EQ(pre_expired.code(), StatusCode::DEADLINE_EXCEEDED);
  EXPECT_EQ(read_calls, 0);

  // 2. Post-READ lease fence: READ finishes after local monotonic lease window
  // expires -> rejected and slab released cleanly.
  item.remaining_lease = std::chrono::milliseconds(60);
  reader->on_read = [&](const EmbeddingRead&) {
    ++read_calls;
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
    return EmbeddingReadState::SUCCEEDED;
  };
  const Status post_expired = pool->pull_item(item);
  EXPECT_EQ(post_expired.code(), StatusCode::DEADLINE_EXCEEDED);
  EXPECT_EQ(read_calls, 1);

  // 3. UNSAFE read must quarantine the allocation so subsequent pulls cannot
  // reuse that memory.
  item.remaining_lease = std::chrono::milliseconds(5000);
  reader->on_read = [&](const EmbeddingRead&) {
    return EmbeddingReadState::UNSAFE;
  };
  const Status unsafe_status = pool->pull_item(item);
  EXPECT_EQ(unsafe_status.code(), StatusCode::UNAVAILABLE);

  reader->on_read = [&](const EmbeddingRead&) {
    return EmbeddingReadState::SUCCEEDED;
  };
  item.request_uid = "req-after-unsafe";
  item.attach_id = "attach-after-unsafe";
  const Status exhausted = pool->pull_item(item);
  EXPECT_EQ(exhausted.code(), StatusCode::RESOURCE_EXHAUSTED);
}

}  // namespace
}  // namespace xllm
