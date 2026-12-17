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

#include <brpc/server.h>
#include <butil/endpoint.h>
#include <folly/futures/Future.h>
#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/framework/embedding_transfer/embedding_receive_state.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"
#include "core/runtime/worker_client.h"
#include "embedding_transfer.pb.h"
#include "tests/core/framework/embedding_transfer/transfer_test_helpers.h"

namespace xllm {
namespace {

class FakeEncoderControlService final : public proto::EmbeddingControlService {
 public:
  void AwaitEmbedding(google::protobuf::RpcController* /*controller*/,
                      const proto::AwaitEmbeddingRequest* request,
                      proto::AwaitEmbeddingResponse* response,
                      google::protobuf::Closure* done) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ++await_rpc_count_;
    std::vector<uint32_t> indices;
    indices.reserve(static_cast<size_t>(request->identities_size()));
    bool all_ready = true;
    for (const auto& id : request->identities()) {
      indices.emplace_back(id.mm_item_index());
      if (ready_handles_.find(id.mm_item_index()) == ready_handles_.end()) {
        all_ready = false;
      }
    }
    if (all_ready) {
      std::vector<EmbeddingLeaseResult> results;
      results.reserve(indices.size());
      for (uint32_t idx : indices) {
        results.emplace_back(EmbeddingLeaseResult{
            .status = {}, .handle = ready_handles_.at(idx)});
      }
      embedding_lease_results_to_proto(results, response);
      done->Run();
      return;
    }
    parked_.emplace_back(Parked{
        .indices = std::move(indices), .response = response, .done = done});
  }

  void ReleaseEmbedding(google::protobuf::RpcController* /*controller*/,
                        const proto::ReleaseEmbeddingRequest* request,
                        proto::ReleaseEmbeddingResponse* /*response*/,
                        google::protobuf::Closure* done) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++release_rpc_count_;
      for (uint64_t id : request->lease_ids()) {
        released_leases_.emplace_back(id);
      }
    }
    done->Run();
  }

  void publish_item(uint32_t mm_item_index, EmbeddingLeaseHandle handle) {
    std::vector<std::pair<Parked, std::vector<EmbeddingLeaseResult>>> ready;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ready_handles_[mm_item_index] = std::move(handle);
      for (auto it = parked_.begin(); it != parked_.end();) {
        bool all_ready = true;
        for (uint32_t idx : it->indices) {
          if (ready_handles_.find(idx) == ready_handles_.end()) {
            all_ready = false;
            break;
          }
        }
        if (all_ready) {
          std::vector<EmbeddingLeaseResult> results;
          results.reserve(it->indices.size());
          for (uint32_t idx : it->indices) {
            results.emplace_back(EmbeddingLeaseResult{
                .status = {}, .handle = ready_handles_.at(idx)});
          }
          ready.emplace_back(std::move(*it), std::move(results));
          it = parked_.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (auto& [p, results] : ready) {
      embedding_lease_results_to_proto(results, p.response);
      p.done->Run();
    }
  }

  void flush_parked_as_cancelled() {
    std::vector<Parked> to_finish;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      to_finish.swap(parked_);
    }
    for (Parked& p : to_finish) {
      std::vector<EmbeddingLeaseResult> results(
          p.indices.size(),
          EmbeddingLeaseResult{.status = {StatusCode::CANCELLED, "cancelled"},
                               .handle = std::nullopt});
      embedding_lease_results_to_proto(results, p.response);
      p.done->Run();
    }
  }

  size_t await_rpc_count() {
    std::lock_guard<std::mutex> lock(mutex_);
    return await_rpc_count_;
  }

  size_t release_rpc_count() {
    std::lock_guard<std::mutex> lock(mutex_);
    return release_rpc_count_;
  }

  std::vector<uint64_t> released_leases() {
    std::lock_guard<std::mutex> lock(mutex_);
    return released_leases_;
  }

 private:
  struct Parked {
    std::vector<uint32_t> indices;
    proto::AwaitEmbeddingResponse* response = nullptr;
    google::protobuf::Closure* done = nullptr;
  };

  std::mutex mutex_;
  size_t await_rpc_count_ = 0;
  size_t release_rpc_count_ = 0;
  std::unordered_map<uint32_t, EmbeddingLeaseHandle> ready_handles_;
  std::vector<Parked> parked_;
  std::vector<uint64_t> released_leases_;
};

class FakePullWorker final : public WorkerClient {
 public:
  explicit FakePullWorker(Status pull_status = Status())
      : pull_status_(std::move(pull_status)) {}

  folly::SemiFuture<Status> pull_embedding_items_async(
      const std::vector<EmbeddingPullItem>& items) override {
    std::lock_guard<std::mutex> lock(mutex_);
    ++pull_rpc_count_;
    for (const EmbeddingPullItem& item : items) {
      pulled_items_.emplace_back(item.mm_item_index);
    }
    return folly::makeSemiFuture(pull_status_);
  }

  folly::SemiFuture<bool> release_received_embedding_async(
      const std::string& request_uid) override {
    std::lock_guard<std::mutex> lock(mutex_);
    released_requests_.emplace_back(request_uid);
    return folly::makeSemiFuture(true);
  }

  size_t pull_rpc_count() {
    std::lock_guard<std::mutex> lock(mutex_);
    return pull_rpc_count_;
  }

  std::vector<uint32_t> pulled_items() {
    std::lock_guard<std::mutex> lock(mutex_);
    return pulled_items_;
  }

  std::vector<std::string> released_requests() {
    std::lock_guard<std::mutex> lock(mutex_);
    return released_requests_;
  }

 private:
  Status pull_status_;
  std::mutex mutex_;
  size_t pull_rpc_count_ = 0;
  std::vector<uint32_t> pulled_items_;
  std::vector<std::string> released_requests_;
};

class ScopedEncoderServer final {
 public:
  ScopedEncoderServer() {
    CHECK_EQ(server_.AddService(&service_, brpc::SERVER_DOESNT_OWN_SERVICE), 0);
    brpc::ServerOptions opts;
    CHECK_EQ(server_.Start("127.0.0.1:0", &opts), 0);
    endpoint_ = butil::endpoint2str(server_.listen_address()).c_str();
  }

  ~ScopedEncoderServer() {
    service_.flush_parked_as_cancelled();
    server_.Stop(0);
    server_.Join();
  }

  FakeEncoderControlService& service() { return service_; }
  const std::string& endpoint() const { return endpoint_; }

 private:
  FakeEncoderControlService service_;
  brpc::Server server_;
  std::string endpoint_;
};

TEST(EmbeddingReceiveCoordinatorTest,
     SameEncoderBatchingChunkedReadinessAndCoalescedRelease) {
  ScopedEncoderServer enc1;
  ScopedEncoderServer enc2;
  auto w0 = std::make_shared<FakePullWorker>();
  auto w1 = std::make_shared<FakePullWorker>();
  auto w2 = std::make_shared<FakePullWorker>();
  auto w3 = std::make_shared<FakePullWorker>();

  EmbeddingReceiveCoordinator coordinator(
      /*dp_size=*/2,
      /*dp_group_size=*/2,
      {w0, w1, w2, w3},
      std::chrono::seconds(5),
      std::chrono::seconds(2));

  auto sources = std::make_shared<std::vector<EmbeddingReceiveSource>>(
      std::vector<EmbeddingReceiveSource>{
          EmbeddingReceiveSource{
              .endpoint = enc1.endpoint(), .mm_item_index = 0, .rows = 16},
          EmbeddingReceiveSource{
              .endpoint = enc1.endpoint(), .mm_item_index = 1, .rows = 16},
          EmbeddingReceiveSource{
              .endpoint = enc2.endpoint(), .mm_item_index = 2, .rows = 16}});
  EmbeddingReceiveRequest req{
      .sources = sources,
      .spans = std::vector<EmbeddingSpan>{
          {.mm_item_index = 0, .first_token = 0, .end_token = 16},
          {.mm_item_index = 1, .first_token = 16, .end_token = 32},
          {.mm_item_index = 2, .first_token = 32, .end_token = 48}}};

  auto state = coordinator.start("req-batched", "attach-1", /*dp_rank=*/1, req);
  ASSERT_TRUE(test::await_transfer([&]() {
    return enc1.service().await_rpc_count() == 1u &&
           enc2.service().await_rpc_count() == 1u;
  }));
  EXPECT_EQ(state->ready_end(0, 48), 0u);

  enc1.service().publish_item(
      0,
      EmbeddingLeaseHandle{.mooncake_endpoint = "127.0.0.1:19000",
                           .address = 0x1000,
                           .nbytes = 1024,
                           .lease_id = 101,
                           .lease_ms = 5000,
                           .rows = 16});
  enc1.service().publish_item(
      1,
      EmbeddingLeaseHandle{.mooncake_endpoint = "127.0.0.1:19000",
                           .address = 0x2000,
                           .nbytes = 1024,
                           .lease_id = 102,
                           .lease_ms = 5000,
                           .rows = 16});
  ASSERT_TRUE(
      test::await_transfer([&]() { return state->ready_end(0, 48) == 32u; }));
  EXPECT_EQ(w2->pull_rpc_count(), 1u);
  EXPECT_EQ(w3->pull_rpc_count(), 1u);
  EXPECT_EQ(w2->pulled_items(), (std::vector<uint32_t>{0, 1}));
  ASSERT_TRUE(test::await_transfer([&]() {
    return enc1.service().released_leases() ==
           (std::vector<uint64_t>{101, 102});
  }));
  EXPECT_EQ(enc1.service().release_rpc_count(), 1u);

  enc2.service().publish_item(
      2,
      EmbeddingLeaseHandle{.mooncake_endpoint = "127.0.0.1:19001",
                           .address = 0x3000,
                           .nbytes = 1024,
                           .lease_id = 201,
                           .lease_ms = 5000,
                           .rows = 16});
  ASSERT_TRUE(
      test::await_transfer([&]() { return state->ready_end(0, 48) == 48u; }));
  ASSERT_TRUE(test::await_transfer([&]() {
    return enc2.service().released_leases() == (std::vector<uint64_t>{201});
  }));
  EXPECT_EQ(w2->pull_rpc_count(), 2u);
  EXPECT_FALSE(state->failure().has_value());

  state->request_release();
  ASSERT_TRUE(test::await_transfer([&]() {
    return w2->released_requests().size() == 1u &&
           w3->released_requests().size() == 1u;
  }));
}

TEST(EmbeddingReceiveCoordinatorTest,
     WorkerPullFailureAndCancelReleaseCleanly) {
  ScopedEncoderServer encoder;
  auto ok_worker = std::make_shared<FakePullWorker>();
  auto fail_worker = std::make_shared<FakePullWorker>(
      Status{StatusCode::DEADLINE_EXCEEDED, "lease expired"});

  EmbeddingReceiveCoordinator coordinator(
      /*dp_size=*/1,
      /*dp_group_size=*/2,
      {ok_worker, fail_worker},
      std::chrono::seconds(5),
      std::chrono::seconds(2));

  encoder.service().publish_item(
      0,
      EmbeddingLeaseHandle{.mooncake_endpoint = "127.0.0.1:19000",
                           .address = 0x3000,
                           .nbytes = 1024,
                           .lease_id = 301,
                           .lease_ms = 5000,
                           .rows = 8});
  auto sources = std::make_shared<std::vector<EmbeddingReceiveSource>>(
      std::vector<EmbeddingReceiveSource>{EmbeddingReceiveSource{
          .endpoint = encoder.endpoint(), .mm_item_index = 0, .rows = 8}});
  auto failed_state = coordinator.start(
      "req-fail", "attach-fail", /*dp_rank=*/0, {.sources = sources});
  ASSERT_TRUE(test::await_transfer(
      [&]() { return failed_state->failure().has_value(); }));
  EXPECT_EQ(failed_state->failure()->code(), StatusCode::DEADLINE_EXCEEDED);
  ASSERT_TRUE(test::await_transfer([&]() {
    return encoder.service().released_leases() ==
               (std::vector<uint64_t>{301}) &&
           ok_worker->released_requests().size() == 1u &&
           fail_worker->released_requests().size() == 1u;
  }));

  EXPECT_TRUE(coordinator.cancel_receive("req-early-cancel", 0));
  auto cancelled_state = coordinator.start(
      "req-early-cancel", "attach-early", /*dp_rank=*/0, {.sources = sources});
  ASSERT_TRUE(cancelled_state->failure().has_value());
  EXPECT_EQ(cancelled_state->failure()->code(), StatusCode::CANCELLED);
}

}  // namespace
}  // namespace xllm
