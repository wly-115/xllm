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

#include "core/framework/embedding_transfer/embedding_transfer.h"

#include <glog/logging.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <utility>

#include "core/util/registered_slab_pool.h"

namespace xllm {

std::optional<int64_t> embedding_nbytes(torch::IntArrayRef shape,
                                        torch::ScalarType dtype) {
  if (static_cast<uint32_t>(dtype) >=
          static_cast<uint32_t>(torch::ScalarType::Undefined) ||
      shape.empty()) {
    return std::nullopt;
  }
  int64_t bytes = static_cast<int64_t>(torch::elementSize(dtype));
  for (const int64_t size : shape) {
    if (size <= 0 || size > std::numeric_limits<int64_t>::max() / bytes) {
      return std::nullopt;
    }
    bytes *= size;
  }
  return bytes;
}

namespace {

void mm_hash_to_proto(const XXH3Key& hash, std::string* out) {
  out->assign(reinterpret_cast<const char*>(hash.data), sizeof(hash.data));
}

std::optional<XXH3Key> proto_to_mm_hash(const std::string& bytes) {
  if (bytes.size() != sizeof(XXH3Key::data)) {
    return std::nullopt;
  }
  XXH3Key key;
  std::memcpy(key.data, bytes.data(), sizeof(key.data));
  return key;
}

void identity_to_proto(const EmbeddingDeliveryIdentity& identity,
                       proto::EmbeddingDeliveryIdentity* out) {
  out->set_request_uid(identity.request_uid);
  out->set_mm_item_index(identity.mm_item_index);
  mm_hash_to_proto(identity.mm_hash, out->mutable_mm_hash());
}

std::optional<EmbeddingDeliveryIdentity> proto_to_identity(
    const proto::EmbeddingDeliveryIdentity& proto_id) {
  const auto mm_hash = proto_to_mm_hash(proto_id.mm_hash());
  if (proto_id.request_uid().empty() || !mm_hash) {
    return std::nullopt;
  }
  return EmbeddingDeliveryIdentity{.request_uid = proto_id.request_uid(),
                                   .mm_item_index = proto_id.mm_item_index(),
                                   .mm_hash = *mm_hash};
}

proto::EmbeddingLeaseCode status_code_to_proto(StatusCode code) {
  switch (code) {
    case StatusCode::OK:
      return proto::EMBEDDING_LEASE_CODE_OK;
    case StatusCode::INVALID_ARGUMENT:
      return proto::EMBEDDING_LEASE_CODE_INVALID;
    case StatusCode::DEADLINE_EXCEEDED:
      return proto::EMBEDDING_LEASE_CODE_DEADLINE_EXCEEDED;
    case StatusCode::CANCELLED:
      return proto::EMBEDDING_LEASE_CODE_CANCELLED;
    case StatusCode::RESOURCE_EXHAUSTED:
      return proto::EMBEDDING_LEASE_CODE_RESOURCE_EXHAUSTED;
    default:
      return proto::EMBEDDING_LEASE_CODE_UNAVAILABLE;
  }
}

Status proto_to_status(proto::EmbeddingLeaseCode code,
                       const std::string& detail) {
  switch (code) {
    case proto::EMBEDDING_LEASE_CODE_OK:
      return {};
    case proto::EMBEDDING_LEASE_CODE_INVALID:
      return {StatusCode::INVALID_ARGUMENT, detail};
    case proto::EMBEDDING_LEASE_CODE_DEADLINE_EXCEEDED:
      return {StatusCode::DEADLINE_EXCEEDED, detail};
    case proto::EMBEDDING_LEASE_CODE_CANCELLED:
      return {StatusCode::CANCELLED, detail};
    case proto::EMBEDDING_LEASE_CODE_RESOURCE_EXHAUSTED:
      return {StatusCode::RESOURCE_EXHAUSTED, detail};
    default:
      return {StatusCode::UNAVAILABLE,
              detail.empty() ? "embedding pull response unavailable" : detail};
  }
}

void lease_handle_to_proto(const EmbeddingLeaseHandle& handle,
                           proto::EmbeddingLeaseHandle* out) {
  out->set_mooncake_endpoint(handle.mooncake_endpoint);
  out->set_address(handle.address);
  out->set_nbytes(handle.nbytes);
  out->set_lease_id(handle.lease_id);
  out->set_lease_ms(handle.lease_ms);
  out->set_rows(handle.rows);
}

EmbeddingLeaseHandle proto_to_lease_handle(
    const proto::EmbeddingLeaseHandle& in) {
  return EmbeddingLeaseHandle{.mooncake_endpoint = in.mooncake_endpoint(),
                              .address = in.address(),
                              .nbytes = in.nbytes(),
                              .lease_id = in.lease_id(),
                              .lease_ms = in.lease_ms(),
                              .rows = in.rows()};
}

}  // namespace

EmbeddingShardLayout embedding_shard_layout(int64_t rows,
                                            int64_t row_bytes,
                                            uint32_t shard_index,
                                            uint32_t shard_count) {
  CHECK_GT(rows, 0);
  CHECK_GT(row_bytes, 0);
  CHECK_GT(shard_count, 0u);
  CHECK_LT(shard_index, shard_count);

  const int64_t shard_total = static_cast<int64_t>(shard_count);
  const int64_t slot_rows = (rows + shard_total - 1) / shard_total;
  const int64_t first = static_cast<int64_t>(shard_index) * slot_rows;
  const int64_t count = std::max<int64_t>(0, std::min(slot_rows, rows - first));
  CHECK_LE(first, std::numeric_limits<int64_t>::max() / row_bytes);
  CHECK_LE(count, std::numeric_limits<int64_t>::max() / row_bytes);
  return EmbeddingShardLayout{.rows = rows,
                              .row_bytes = row_bytes,
                              .slot_rows = slot_rows,
                              .count = count,
                              .source_offset = first * row_bytes,
                              .length = count * row_bytes};
}

bool is_valid_embedding_lease_handle(const EmbeddingLeaseHandle& handle) {
  return !handle.mooncake_endpoint.empty() && handle.address != 0 &&
         handle.address % RegisteredSlabPool::kAlignment == 0 &&
         handle.nbytes > 0 && handle.lease_id != 0 && handle.lease_ms > 0 &&
         handle.rows > 0;
}

void embedding_await_request_to_proto(const EmbeddingAwaitRequest& request,
                                      proto::AwaitEmbeddingRequest* proto_req) {
  proto_req->Clear();
  proto_req->mutable_identities()->Reserve(
      static_cast<int32_t>(request.identities.size()));
  for (const EmbeddingDeliveryIdentity& identity : request.identities) {
    identity_to_proto(identity, proto_req->add_identities());
  }
  const int64_t clamped =
      std::clamp<int64_t>(request.remaining_budget.count(),
                          0,
                          std::numeric_limits<uint32_t>::max());
  proto_req->set_remaining_budget_ms(static_cast<uint32_t>(clamped));
}

std::optional<EmbeddingAwaitRequest> proto_to_embedding_await_request(
    const proto::AwaitEmbeddingRequest& proto_req) {
  if (proto_req.identities().empty() || proto_req.remaining_budget_ms() == 0) {
    return std::nullopt;
  }
  EmbeddingAwaitRequest out;
  out.identities.reserve(static_cast<size_t>(proto_req.identities_size()));
  for (const auto& proto_id : proto_req.identities()) {
    auto id = proto_to_identity(proto_id);
    if (!id.has_value()) {
      return std::nullopt;
    }
    out.identities.emplace_back(std::move(*id));
  }
  out.remaining_budget =
      std::chrono::milliseconds(proto_req.remaining_budget_ms());
  return out;
}

void embedding_lease_results_to_proto(
    std::span<const EmbeddingLeaseResult> results,
    proto::AwaitEmbeddingResponse* response) {
  response->Clear();
  response->mutable_results()->Reserve(static_cast<int32_t>(results.size()));
  for (const EmbeddingLeaseResult& result : results) {
    auto* entry = response->add_results();
    entry->set_code(status_code_to_proto(result.status.code()));
    entry->set_detail(result.status.message());
    if (result.handle.has_value()) {
      lease_handle_to_proto(*result.handle, entry->mutable_handle());
    }
  }
}

std::vector<EmbeddingLeaseResult> proto_to_embedding_lease_results(
    const proto::AwaitEmbeddingResponse& response) {
  std::vector<EmbeddingLeaseResult> out;
  out.reserve(static_cast<size_t>(response.results_size()));
  for (const auto& entry : response.results()) {
    Status status = proto_to_status(entry.code(), entry.detail());
    if (!status.ok()) {
      out.emplace_back(EmbeddingLeaseResult{.status = std::move(status),
                                            .handle = std::nullopt});
      continue;
    }
    if (!entry.has_handle()) {
      out.emplace_back(EmbeddingLeaseResult{
          .status = {StatusCode::UNAVAILABLE, "missing embedding lease handle"},
          .handle = std::nullopt});
      continue;
    }
    EmbeddingLeaseHandle handle = proto_to_lease_handle(entry.handle());
    if (!is_valid_embedding_lease_handle(handle)) {
      out.emplace_back(
          EmbeddingLeaseResult{.status = {StatusCode::INVALID_ARGUMENT,
                                          "invalid embedding lease handle"},
                               .handle = std::nullopt});
      continue;
    }
    out.emplace_back(
        EmbeddingLeaseResult{.status = {}, .handle = std::move(handle)});
  }
  return out;
}

void embedding_pull_items_to_proto(std::span<const EmbeddingPullItem> items,
                                   proto::PullEmbeddingItemRequest* proto_req) {
  proto_req->Clear();
  proto_req->mutable_items()->Reserve(static_cast<int32_t>(items.size()));
  for (const EmbeddingPullItem& item : items) {
    auto* entry = proto_req->add_items();
    entry->set_request_uid(item.request_uid);
    entry->set_attach_id(item.attach_id);
    entry->set_mm_item_index(item.mm_item_index);
    lease_handle_to_proto(item.handle, entry->mutable_handle());
    const int64_t clamped = std::clamp<int64_t>(
        item.remaining_lease.count(), 0, std::numeric_limits<uint32_t>::max());
    entry->set_remaining_lease_ms(static_cast<uint32_t>(clamped));
  }
}

std::optional<std::vector<EmbeddingPullItem>> proto_to_embedding_pull_items(
    const proto::PullEmbeddingItemRequest& proto_req) {
  if (proto_req.items().empty()) {
    return std::nullopt;
  }
  std::vector<EmbeddingPullItem> out;
  out.reserve(static_cast<size_t>(proto_req.items_size()));
  for (const auto& entry : proto_req.items()) {
    if (entry.request_uid().empty() || entry.attach_id().empty() ||
        !entry.has_handle() || entry.remaining_lease_ms() == 0) {
      return std::nullopt;
    }
    EmbeddingLeaseHandle handle = proto_to_lease_handle(entry.handle());
    if (!is_valid_embedding_lease_handle(handle)) {
      return std::nullopt;
    }
    out.emplace_back(EmbeddingPullItem{
        .request_uid = entry.request_uid(),
        .attach_id = entry.attach_id(),
        .mm_item_index = entry.mm_item_index(),
        .handle = std::move(handle),
        .remaining_lease =
            std::chrono::milliseconds(entry.remaining_lease_ms())});
  }
  return out;
}

void embedding_pull_status_to_proto(
    const Status& status,
    proto::PullEmbeddingItemResponse* response) {
  response->set_code(status_code_to_proto(status.code()));
  response->set_detail(status.message());
}

Status proto_to_embedding_pull_status(
    const proto::PullEmbeddingItemResponse& response) {
  return proto_to_status(response.code(), response.detail());
}

}  // namespace xllm
