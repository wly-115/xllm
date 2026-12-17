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

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <vector>

#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "embedding_transfer.pb.h"

namespace xllm {
namespace {

XXH3Key make_hash(uint8_t fill) {
  XXH3Key hash{};
  for (size_t i = 0; i < sizeof(hash.data); ++i) {
    hash.data[i] = static_cast<uint8_t>(fill + i);
  }
  return hash;
}

TEST(EmbeddingTransferProtoTest, AwaitAndLeaseHandleRoundTripAndValidation) {
  const EmbeddingAwaitRequest await_req{
      .identities = {EmbeddingDeliveryIdentity{.request_uid = "req-1",
                                               .mm_item_index = 0,
                                               .mm_hash = make_hash(7)},
                     EmbeddingDeliveryIdentity{.request_uid = "req-1",
                                               .mm_item_index = 3,
                                               .mm_hash = make_hash(9)}},
      .remaining_budget = std::chrono::milliseconds(2500)};
  proto::AwaitEmbeddingRequest proto_await;
  embedding_await_request_to_proto(await_req, &proto_await);
  const auto decoded_await = proto_to_embedding_await_request(proto_await);
  ASSERT_TRUE(decoded_await.has_value());
  ASSERT_EQ(decoded_await->identities.size(), 2u);
  EXPECT_EQ(decoded_await->identities[0], await_req.identities[0]);
  EXPECT_EQ(decoded_await->identities[1], await_req.identities[1]);
  EXPECT_EQ(decoded_await->remaining_budget, await_req.remaining_budget);

  proto_await.mutable_identities(1)->set_mm_hash("too-short");
  EXPECT_FALSE(proto_to_embedding_await_request(proto_await).has_value());

  const EmbeddingLeaseHandle handle{.mooncake_endpoint = "10.0.0.1:18000",
                                    .address = 0x100000,
                                    .nbytes = 4096,
                                    .lease_id = 42,
                                    .lease_ms = 15000,
                                    .rows = 16};
  EXPECT_TRUE(is_valid_embedding_lease_handle(handle));

  const std::vector<EmbeddingLeaseResult> results{
      {.status = {StatusCode::OK, ""}, .handle = handle},
      {.status = {StatusCode::DEADLINE_EXCEEDED, "timeout"},
       .handle = std::nullopt}};
  proto::AwaitEmbeddingResponse proto_resp;
  embedding_lease_results_to_proto(results, &proto_resp);
  const auto decoded_resp = proto_to_embedding_lease_results(proto_resp);
  ASSERT_EQ(decoded_resp.size(), 2u);
  EXPECT_TRUE(decoded_resp[0].status.ok());
  ASSERT_TRUE(decoded_resp[0].handle.has_value());
  EXPECT_EQ(decoded_resp[0].handle->lease_id, handle.lease_id);
  EXPECT_EQ(decoded_resp[1].status.code(), StatusCode::DEADLINE_EXCEEDED);

  proto_resp.mutable_results(0)->mutable_handle()->set_lease_id(0);
  const auto invalid_resp = proto_to_embedding_lease_results(proto_resp);
  ASSERT_EQ(invalid_resp.size(), 2u);
  EXPECT_FALSE(invalid_resp[0].status.ok());
  EXPECT_FALSE(invalid_resp[0].handle.has_value());
}

TEST(EmbeddingTransferProtoTest, PullItemsRoundTripAndValidation) {
  const std::vector<EmbeddingPullItem> items{
      EmbeddingPullItem{
          .request_uid = "req-2",
          .attach_id = "attach-2",
          .mm_item_index = 0,
          .handle = EmbeddingLeaseHandle{.mooncake_endpoint = "10.0.0.2:18001",
                                         .address = 0x200000,
                                         .nbytes = 2048,
                                         .lease_id = 9,
                                         .lease_ms = 10000,
                                         .rows = 8},
          .remaining_lease = std::chrono::milliseconds(8000)},
      EmbeddingPullItem{
          .request_uid = "req-2",
          .attach_id = "attach-2",
          .mm_item_index = 1,
          .handle = EmbeddingLeaseHandle{.mooncake_endpoint = "10.0.0.2:18001",
                                         .address = 0x201000,
                                         .nbytes = 2048,
                                         .lease_id = 10,
                                         .lease_ms = 10000,
                                         .rows = 8},
          .remaining_lease = std::chrono::milliseconds(8000)}};
  proto::PullEmbeddingItemRequest proto_req;
  embedding_pull_items_to_proto(items, &proto_req);
  const auto decoded = proto_to_embedding_pull_items(proto_req);
  ASSERT_TRUE(decoded.has_value());
  ASSERT_EQ(decoded->size(), 2u);
  EXPECT_EQ((*decoded)[0].handle.lease_id, 9u);
  EXPECT_EQ((*decoded)[1].handle.lease_id, 10u);

  proto_req.mutable_items(1)->set_remaining_lease_ms(0);
  EXPECT_FALSE(proto_to_embedding_pull_items(proto_req).has_value());

  proto::PullEmbeddingItemResponse proto_status;
  embedding_pull_status_to_proto({StatusCode::DEADLINE_EXCEEDED, "expired"},
                                 &proto_status);
  const Status decoded_status = proto_to_embedding_pull_status(proto_status);
  EXPECT_EQ(decoded_status.code(), StatusCode::DEADLINE_EXCEEDED);
  EXPECT_EQ(decoded_status.message(), "expired");
}

}  // namespace
}  // namespace xllm
