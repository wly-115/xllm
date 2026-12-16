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

#pragma once

#include <cstdint>
#include <string>

#include "core/common/types.h"
#include "core/framework/stage_tensor_transfer/stage_tensor_store.h"
#include "stage_tensor_transfer.pb.h"

namespace xllm {

class StageTensorControlServiceImpl final
    : public proto::StageTensorControlService {
 public:
  StageTensorControlServiceImpl(StageTensorProducerStore& store,
                                StageTensorWriteFn write_fn);

  void AcceptStageTensorDelivery(
      google::protobuf::RpcController* controller,
      const proto::AcceptStageTensorDeliveryRequest* request,
      proto::AcceptStageTensorDeliveryResponse* response,
      google::protobuf::Closure* done) override;

  void ReleaseStageTensor(google::protobuf::RpcController* controller,
                          const proto::ReleaseStageTensorRequest* request,
                          proto::ReleaseStageTensorResponse* response,
                          google::protobuf::Closure* done) override;

 private:
  StageTensorProducerStore& store_;
  StageTensorWriteFn write_fn_;
};

class StageTensorRpcClient final {
 public:
  static Status accept_delivery(
      const StageTensorDescriptor& ref,
      const StageTensorConsumerStore::ReceiveSlot& slot,
      const std::string& dst_endpoint,
      uint32_t timeout_ms,
      bool* outcome_unknown = nullptr);

  static Status release_tensor(const std::string& control_endpoint,
                               const std::string& opaque_handle,
                               uint64_t producer_epoch,
                               bool force_quarantine,
                               bool fence_quarantined,
                               uint32_t timeout_ms = 5000);
};

}  // namespace xllm
