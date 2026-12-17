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

#include "core/distributed_runtime/embedding_control_service.h"

#include <brpc/closure_guard.h>

#include <utility>
#include <vector>

#include "core/distributed_runtime/engine.h"
#include "core/framework/embedding_transfer/embedding_transfer.h"

namespace xllm {

void EmbeddingControlService::AwaitEmbedding(
    google::protobuf::RpcController* /*controller*/,
    const proto::AwaitEmbeddingRequest* request,
    proto::AwaitEmbeddingResponse* response,
    google::protobuf::Closure* done) {
  auto await_req = proto_to_embedding_await_request(*request);
  if (!await_req) {
    brpc::ClosureGuard guard(done);
    const std::vector<EmbeddingLeaseResult> invalid{
        EmbeddingLeaseResult{.status = {StatusCode::INVALID_ARGUMENT,
                                        "invalid await embedding request"},
                             .handle = std::nullopt}};
    embedding_lease_results_to_proto(invalid, response);
    return;
  }
  engine_.await_embeddings_async(
      std::move(*await_req),
      [response, done](std::vector<EmbeddingLeaseResult> results) {
        brpc::ClosureGuard guard(done);
        embedding_lease_results_to_proto(results, response);
      });
}

void EmbeddingControlService::ReleaseEmbedding(
    google::protobuf::RpcController* /*controller*/,
    const proto::ReleaseEmbeddingRequest* request,
    proto::ReleaseEmbeddingResponse* /*response*/,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard guard(done);
  std::vector<uint64_t> lease_ids(request->lease_ids().begin(),
                                  request->lease_ids().end());
  engine_.release_embeddings(std::move(lease_ids));
}

}  // namespace xllm
