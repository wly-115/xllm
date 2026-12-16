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

#include <torch/torch.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "stage_tensor_transfer.pb.h"

namespace xllm {

enum class StageTensorLifecycleState : int32_t {
  kReady = 1,
  kTransferring = 2,
  kDelivered = 3,
  kConsuming = 4,
  kReleased = 5,
  kQuarantined = 6,
};

struct StageTensorDescriptor {
  std::string opaque_handle;
  std::string producer_instance_id;
  uint64_t producer_epoch = 0;
  std::string control_endpoint;
  std::string data_endpoint;
  std::string request_uid;
  std::string attempt_id;
  std::string tensor_key;
  std::string datatype;
  std::vector<int64_t> shape;
  uint64_t byte_length = 0;
  uint32_t lease_ttl_ms = 60000;
};

proto::StageTensorState to_proto_stage_tensor_state(
    StageTensorLifecycleState state);

std::optional<torch::ScalarType> stage_tensor_dtype_to_scalar_type(
    std::string_view datatype);

std::string scalar_type_to_stage_tensor_dtype(torch::ScalarType dtype);

std::optional<uint64_t> compute_stage_tensor_nbytes(
    const std::vector<int64_t>& shape,
    torch::ScalarType dtype);

std::string serialize_stage_tensor_ref_json(const StageTensorDescriptor& desc);

std::optional<StageTensorDescriptor> parse_stage_tensor_ref_json(
    std::string_view json_text);

}  // namespace xllm
