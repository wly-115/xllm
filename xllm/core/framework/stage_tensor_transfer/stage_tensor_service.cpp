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

#include "core/framework/stage_tensor_transfer/stage_tensor_service.h"

#include <brpc/channel.h>
#include <brpc/controller.h>

#include <utility>

namespace xllm {
namespace {

Status init_control_channel(const std::string& control_endpoint,
                            uint32_t timeout_ms,
                            uint32_t default_timeout_ms,
                            brpc::Channel& channel) {
  brpc::ChannelOptions opts;
  opts.timeout_ms =
      static_cast<int32_t>(timeout_ms > 0 ? timeout_ms : default_timeout_ms);
  opts.max_retry = 0;
  if (channel.Init(control_endpoint.c_str(), &opts) != 0) {
    return Status(StatusCode::UNAVAILABLE,
                  "Failed to connect to stage tensor control endpoint: " +
                      control_endpoint);
  }
  return Status(StatusCode::OK, "");
}

}  // namespace

StageTensorControlServiceImpl::StageTensorControlServiceImpl(
    StageTensorProducerStore& store,
    StageTensorWriteFn write_fn)
    : store_(store), write_fn_(std::move(write_fn)) {}

void StageTensorControlServiceImpl::AcceptStageTensorDelivery(
    google::protobuf::RpcController* /*controller*/,
    const proto::AcceptStageTensorDeliveryRequest* request,
    proto::AcceptStageTensorDeliveryResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);

  Status claim_status;
  std::optional<StageTensorProducerStore::ClaimedTensor> claimed =
      store_.claim_for_transfer(request->opaque_handle(),
                                request->producer_epoch(),
                                request->attempt_id(),
                                request->dst_length(),
                                claim_status);
  if (!claimed.has_value()) {
    response->set_code(proto::STAGE_TENSOR_REJECTED);
    std::optional<StageTensorLifecycleState> cur =
        store_.query_state(request->opaque_handle());
    response->set_state(cur.has_value() ? to_proto_stage_tensor_state(*cur)
                                        : proto::STAGE_TENSOR_RELEASED);
    response->set_detail(claim_status.message());
    return;
  }

  if (!write_fn_) {
    const StageTensorLifecycleState quarantined = store_.complete_transfer(
        request->opaque_handle(), request->attempt_id(), /*ok=*/false);
    response->set_code(proto::STAGE_TENSOR_REJECTED);
    response->set_state(to_proto_stage_tensor_state(quarantined));
    response->set_detail("No RDMA write backend configured on producer");
    return;
  }

  StageTensorWriteRequest write_req;
  write_req.source_tensor = claimed->tensor;
  write_req.dst_endpoint = request->dst_endpoint();
  write_req.dst_address = request->dst_address();
  write_req.dst_length = request->dst_length();
  write_req.opaque_handle = request->opaque_handle();
  write_req.timeout_ms =
      request->timeout_ms() > 0 ? request->timeout_ms() : 60000U;

  const Status write_status = write_fn_(write_req);
  const StageTensorLifecycleState next_state = store_.complete_transfer(
      request->opaque_handle(), request->attempt_id(), write_status.ok());

  response->set_state(to_proto_stage_tensor_state(next_state));
  if (write_status.ok()) {
    response->set_code(proto::STAGE_TENSOR_ACCEPTED);
  } else {
    response->set_code(proto::STAGE_TENSOR_UNKNOWN);
    response->set_detail(write_status.message());
  }
}

void StageTensorControlServiceImpl::ReleaseStageTensor(
    google::protobuf::RpcController* /*controller*/,
    const proto::ReleaseStageTensorRequest* request,
    proto::ReleaseStageTensorResponse* response,
    google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  Status status;
  if (request->fence_quarantined()) {
    const bool ok = store_.fence_quarantined(request->opaque_handle(), status);
    response->set_ok(ok);
    response->set_state(ok ? proto::STAGE_TENSOR_RELEASED
                           : proto::STAGE_TENSOR_QUARANTINED);
    response->set_detail(status.message());
    return;
  }
  const StageTensorLifecycleState state =
      store_.release(request->opaque_handle(),
                     request->producer_epoch(),
                     request->force_quarantine(),
                     status);
  response->set_ok(status.ok());
  response->set_state(to_proto_stage_tensor_state(state));
  response->set_detail(status.message());
}

Status StageTensorRpcClient::accept_delivery(
    const StageTensorDescriptor& ref,
    const StageTensorConsumerStore::ReceiveSlot& slot,
    const std::string& dst_endpoint,
    uint32_t timeout_ms,
    bool* outcome_unknown) {
  if (outcome_unknown != nullptr) {
    *outcome_unknown = false;
  }
  brpc::Channel channel;
  const Status init_status = init_control_channel(
      ref.control_endpoint, timeout_ms, /*default_timeout_ms=*/60000U, channel);
  if (!init_status.ok()) {
    return init_status;
  }
  proto::StageTensorControlService_Stub stub(&channel);
  proto::AcceptStageTensorDeliveryRequest req;
  req.set_opaque_handle(ref.opaque_handle);
  req.set_producer_epoch(ref.producer_epoch);
  req.set_attempt_id(ref.attempt_id);
  req.set_dst_endpoint(dst_endpoint);
  req.set_dst_address(slot.address);
  req.set_dst_length(slot.byte_length);
  req.set_timeout_ms(timeout_ms);

  proto::AcceptStageTensorDeliveryResponse resp;
  brpc::Controller cntl;
  stub.AcceptStageTensorDelivery(&cntl, &req, &resp, nullptr);
  if (cntl.Failed()) {
    if (outcome_unknown != nullptr) {
      *outcome_unknown = true;
    }
    return Status(StatusCode::DEADLINE_EXCEEDED,
                  "AcceptStageTensorDelivery RPC failed: " + cntl.ErrorText());
  }
  if (resp.code() == proto::STAGE_TENSOR_ACCEPTED) {
    return Status(StatusCode::OK, "");
  }
  if (resp.code() == proto::STAGE_TENSOR_UNKNOWN &&
      outcome_unknown != nullptr) {
    *outcome_unknown = true;
  }
  return Status(StatusCode::UNKNOWN,
                "AcceptStageTensorDelivery rejected/failed: " + resp.detail());
}

Status StageTensorRpcClient::release_tensor(const std::string& control_endpoint,
                                            const std::string& opaque_handle,
                                            uint64_t producer_epoch,
                                            bool force_quarantine,
                                            bool fence_quarantined,
                                            uint32_t timeout_ms) {
  brpc::Channel channel;
  const Status init_status = init_control_channel(
      control_endpoint, timeout_ms, /*default_timeout_ms=*/5000U, channel);
  if (!init_status.ok()) {
    return init_status;
  }
  proto::StageTensorControlService_Stub stub(&channel);
  proto::ReleaseStageTensorRequest req;
  req.set_opaque_handle(opaque_handle);
  req.set_producer_epoch(producer_epoch);
  req.set_force_quarantine(force_quarantine);
  req.set_fence_quarantined(fence_quarantined);
  proto::ReleaseStageTensorResponse resp;
  brpc::Controller cntl;
  stub.ReleaseStageTensor(&cntl, &req, &resp, nullptr);
  if (cntl.Failed()) {
    return Status(StatusCode::UNAVAILABLE, cntl.ErrorText());
  }
  return resp.ok() ? Status(StatusCode::OK, "")
                   : Status(StatusCode::INVALID_ARGUMENT, resp.detail());
}

}  // namespace xllm
