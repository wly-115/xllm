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

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <chrono>
#include <cstdint>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "core/util/registered_slab_pool.h"
#include "tests/core/framework/embedding_transfer/transfer_test_helpers.h"

namespace xllm {
namespace {

constexpr char kEndpoint[] = "127.0.0.1:18100";

EmbeddingDeliveryIdentity make_id(const std::string& uid,
                                  uint32_t idx,
                                  uint8_t hash_seed = 1) {
  XXH3Key hash{};
  hash.data[0] = hash_seed;
  return EmbeddingDeliveryIdentity{
      .request_uid = uid, .mm_item_index = idx, .mm_hash = hash};
}

std::unique_ptr<EmbeddingSendPool> make_cpu_send_pool(size_t capacity_bytes) {
  RegisteredSlabPool::Options slab;
  slab.capacity_bytes = static_cast<int64_t>(capacity_bytes);
  slab.device = torch::Device(torch::kCPU);
  slab.register_memory = [](const torch::Tensor& /*backing*/) {
    return RegisteredSlabPool::RegistrationResult{0, std::make_shared<int>(0)};
  };
  return std::make_unique<EmbeddingSendPool>(std::move(slab));
}

std::vector<EmbeddingLeaseResult> await_sync(
    EmbeddingDeliveryManager& manager,
    std::vector<EmbeddingDeliveryIdentity> ids,
    std::chrono::milliseconds budget) {
  auto promise =
      std::make_shared<std::promise<std::vector<EmbeddingLeaseResult>>>();
  auto future = promise->get_future();
  manager.await_embeddings(EmbeddingAwaitRequest{.identities = std::move(ids),
                                                 .remaining_budget = budget},
                           [promise](std::vector<EmbeddingLeaseResult> res) {
                             promise->set_value(std::move(res));
                           });
  return future.get();
}

TEST(EmbeddingDeliveryManagerTest,
     AwaitBatchBeforeAndAfterStageAndReleaseOrTtlReclaimsSlab) {
  const torch::Tensor t = torch::ones({4, 16}, torch::kFloat32);  // 256 bytes
  const size_t item_bytes = static_cast<size_t>(t.nbytes());
  EmbeddingDeliveryManager manager(
      /*max_inflight_deliveries=*/8,
      make_cpu_send_pool(item_bytes * 2),
      kEndpoint,
      /*lease_ttl=*/std::chrono::milliseconds(80));

  const auto id0 = make_id("req-0", 0, 1);
  const auto id1 = make_id("req-0", 1, 2);
  auto pending_promise =
      std::make_shared<std::promise<std::vector<EmbeddingLeaseResult>>>();
  auto pending_future = pending_promise->get_future();
  manager.await_embeddings(
      EmbeddingAwaitRequest{.identities = {id0, id1},
                            .remaining_budget = std::chrono::seconds(2)},
      [pending_promise](std::vector<EmbeddingLeaseResult> res) {
        pending_promise->set_value(std::move(res));
      });

  auto stage0 = manager.stage_and_publish({id0, id1}, {t, t}, {}, {}, nullptr);
  ASSERT_EQ(stage0.results.size(), 2u);
  EXPECT_TRUE(stage0.results[0].status.ok());
  EXPECT_TRUE(stage0.results[1].status.ok());

  const auto res0 = pending_future.get();
  ASSERT_EQ(res0.size(), 2u);
  ASSERT_TRUE(res0[0].status.ok() && res0[0].handle.has_value());
  ASSERT_TRUE(res0[1].status.ok() && res0[1].handle.has_value());
  EXPECT_EQ(res0[0].handle->mooncake_endpoint, kEndpoint);
  EXPECT_EQ(res0[0].handle->nbytes, item_bytes);
  EXPECT_NE(res0[0].handle->lease_id, res0[1].handle->lease_id);

  const std::vector<uint64_t> lease_ids{res0[0].handle->lease_id,
                                        res0[1].handle->lease_id};
  manager.release_embeddings(lease_ids);

  const auto id2 = make_id("req-1", 0, 3);
  const auto id3 = make_id("req-1", 1, 4);
  auto stage1 = manager.stage_and_publish({id2, id3}, {t, t}, {}, {}, nullptr);
  ASSERT_EQ(stage1.results.size(), 2u);
  EXPECT_TRUE(stage1.results[0].status.ok());
  EXPECT_TRUE(stage1.results[1].status.ok());

  const auto res1 = await_sync(manager, {id2, id3}, std::chrono::seconds(2));
  ASSERT_EQ(res1.size(), 2u);
  EXPECT_TRUE(res1[0].status.ok() && res1[1].status.ok());

  const auto id4 = make_id("req-2", 0, 5);
  EXPECT_TRUE(test::await_transfer([&]() {
    auto stage2 = manager.stage_and_publish({id4}, {t}, {}, {}, nullptr);
    return stage2.results.size() == 1u && stage2.results[0].status.ok();
  }));
  EXPECT_TRUE(manager.shutdown(std::chrono::seconds(2)));
}

TEST(EmbeddingDeliveryManagerTest, WaiterTimeoutAndCancelAndShutdown) {
  EmbeddingDeliveryManager manager(
      /*max_inflight_deliveries=*/8,
      make_cpu_send_pool(4096),
      kEndpoint,
      /*lease_ttl=*/std::chrono::seconds(5));

  const auto timed_out = await_sync(
      manager, {make_id("req-timeout", 0)}, std::chrono::milliseconds(40));
  ASSERT_EQ(timed_out.size(), 1u);
  EXPECT_EQ(timed_out[0].status.code(), StatusCode::DEADLINE_EXCEEDED);
  EXPECT_FALSE(timed_out[0].handle.has_value());

  auto cancel_promise =
      std::make_shared<std::promise<std::vector<EmbeddingLeaseResult>>>();
  auto cancel_future = cancel_promise->get_future();
  manager.await_embeddings(
      EmbeddingAwaitRequest{
          .identities = {make_id("req-cancel", 0), make_id("req-cancel", 1)},
          .remaining_budget = std::chrono::seconds(5)},
      [cancel_promise](std::vector<EmbeddingLeaseResult> res) {
        cancel_promise->set_value(std::move(res));
      });
  EXPECT_TRUE(manager.cancel_embedding_request("req-cancel", /*deadline=*/0));
  const auto cancelled = cancel_future.get();
  ASSERT_EQ(cancelled.size(), 2u);
  EXPECT_EQ(cancelled[0].status.code(), StatusCode::CANCELLED);
  EXPECT_EQ(cancelled[1].status.code(), StatusCode::CANCELLED);

  auto stop_promise =
      std::make_shared<std::promise<std::vector<EmbeddingLeaseResult>>>();
  auto stop_future = stop_promise->get_future();
  manager.await_embeddings(
      EmbeddingAwaitRequest{.identities = {make_id("req-stop", 0)},
                            .remaining_budget = std::chrono::seconds(5)},
      [stop_promise](std::vector<EmbeddingLeaseResult> res) {
        stop_promise->set_value(std::move(res));
      });
  EXPECT_TRUE(manager.shutdown(std::chrono::seconds(2)));
  const auto stopped = stop_future.get();
  ASSERT_EQ(stopped.size(), 1u);
  EXPECT_EQ(stopped[0].status.code(), StatusCode::UNAVAILABLE);
}

}  // namespace
}  // namespace xllm
