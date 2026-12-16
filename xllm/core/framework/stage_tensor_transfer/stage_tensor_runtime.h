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

#include <brpc/server.h>
#include <torch/torch.h>

#include <cstdint>
#include <memory>
#include <string>

#include "core/framework/stage_tensor_transfer/stage_tensor_service.h"
#include "core/framework/stage_tensor_transfer/stage_tensor_store.h"

namespace xllm {

// Owns the EVLM driver worker's Phase-2 Stage Tensor RDMA runtime.
class StageTensorProducerRuntime final {
 public:
  static std::unique_ptr<StageTensorProducerRuntime> create(
      uint16_t transfer_listen_port,
      int32_t control_port,
      int64_t pool_size_bytes,
      const torch::Device& device,
      std::string instance_id);

  ~StageTensorProducerRuntime();

  StageTensorProducerRuntime(const StageTensorProducerRuntime&) = delete;
  StageTensorProducerRuntime& operator=(const StageTensorProducerRuntime&) =
      delete;

  StageTensorProducerStore& store() { return *store_; }

 private:
  StageTensorProducerRuntime() = default;

  std::unique_ptr<StageTensorProducerStore> store_;
  std::unique_ptr<StageTensorControlServiceImpl> service_;
  std::unique_ptr<brpc::Server> server_;
};

// Owns the DiT driver worker's Phase-2 Stage Tensor RDMA receive runtime.
class StageTensorConsumerRuntime final {
 public:
  static std::unique_ptr<StageTensorConsumerRuntime> create(
      uint16_t transfer_listen_port,
      int64_t pool_size_bytes,
      const torch::Device& device,
      std::string instance_id);

  ~StageTensorConsumerRuntime() = default;

  StageTensorConsumerRuntime(const StageTensorConsumerRuntime&) = delete;
  StageTensorConsumerRuntime& operator=(const StageTensorConsumerRuntime&) =
      delete;

  StageTensorConsumerStore& store() { return *store_; }

 private:
  StageTensorConsumerRuntime() = default;

  std::unique_ptr<StageTensorConsumerStore> store_;
};

}  // namespace xllm
