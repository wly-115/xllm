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

#include "core/framework/stage_tensor_transfer/stage_tensor_state.h"

#include <nlohmann/json.hpp>

namespace xllm {

proto::StageTensorState to_proto_stage_tensor_state(
    StageTensorLifecycleState state) {
  switch (state) {
    case StageTensorLifecycleState::kReady:
      return proto::STAGE_TENSOR_READY;
    case StageTensorLifecycleState::kTransferring:
      return proto::STAGE_TENSOR_TRANSFERRING;
    case StageTensorLifecycleState::kDelivered:
      return proto::STAGE_TENSOR_DELIVERED;
    case StageTensorLifecycleState::kConsuming:
      return proto::STAGE_TENSOR_CONSUMING;
    case StageTensorLifecycleState::kReleased:
      return proto::STAGE_TENSOR_RELEASED;
    case StageTensorLifecycleState::kQuarantined:
      return proto::STAGE_TENSOR_QUARANTINED;
  }
  return proto::STAGE_TENSOR_STATE_UNSPECIFIED;
}

std::optional<torch::ScalarType> stage_tensor_dtype_to_scalar_type(
    std::string_view datatype) {
  if (datatype == "BF16") {
    return torch::kBFloat16;
  }
  if (datatype == "FP16") {
    return torch::kFloat16;
  }
  if (datatype == "FP32") {
    return torch::kFloat32;
  }
  if (datatype == "INT64") {
    return torch::kInt64;
  }
  if (datatype == "INT32") {
    return torch::kInt32;
  }
  if (datatype == "UINT8") {
    return torch::kUInt8;
  }
  return std::nullopt;
}

std::string scalar_type_to_stage_tensor_dtype(torch::ScalarType dtype) {
  switch (dtype) {
    case torch::kBFloat16:
      return "BF16";
    case torch::kFloat16:
      return "FP16";
    case torch::kFloat32:
      return "FP32";
    case torch::kInt64:
      return "INT64";
    case torch::kInt32:
      return "INT32";
    case torch::kUInt8:
      return "UINT8";
    default:
      return "";
  }
}

std::optional<uint64_t> compute_stage_tensor_nbytes(
    const std::vector<int64_t>& shape,
    torch::ScalarType dtype) {
  if (shape.empty()) {
    return std::nullopt;
  }
  uint64_t numel = 1;
  for (int64_t dim : shape) {
    if (dim <= 0) {
      return std::nullopt;
    }
    numel *= static_cast<uint64_t>(dim);
  }
  return numel * static_cast<uint64_t>(torch::elementSize(dtype));
}

std::string serialize_stage_tensor_ref_json(const StageTensorDescriptor& desc) {
  nlohmann::json obj;
  obj["opaque_handle"] = desc.opaque_handle;
  obj["producer_instance_id"] = desc.producer_instance_id;
  obj["producer_epoch"] = desc.producer_epoch;
  obj["control_endpoint"] = desc.control_endpoint;
  obj["data_endpoint"] = desc.data_endpoint;
  obj["request_uid"] = desc.request_uid;
  obj["attempt_id"] = desc.attempt_id;
  obj["tensor_key"] = desc.tensor_key;
  obj["datatype"] = desc.datatype;
  obj["shape"] = desc.shape;
  obj["byte_length"] = desc.byte_length;
  obj["lease_ttl_ms"] = desc.lease_ttl_ms;
  return obj.dump();
}

std::optional<StageTensorDescriptor> parse_stage_tensor_ref_json(
    std::string_view json_text) {
  try {
    const nlohmann::json obj = nlohmann::json::parse(json_text);
    if (!obj.is_object()) {
      return std::nullopt;
    }
    StageTensorDescriptor desc;
    desc.opaque_handle = obj.value("opaque_handle", std::string());
    desc.producer_instance_id =
        obj.value("producer_instance_id", std::string());
    desc.producer_epoch = obj.value("producer_epoch", uint64_t{0});
    desc.control_endpoint = obj.value("control_endpoint", std::string());
    desc.data_endpoint = obj.value("data_endpoint", std::string());
    desc.request_uid = obj.value("request_uid", std::string());
    desc.attempt_id = obj.value("attempt_id", std::string());
    desc.tensor_key = obj.value("tensor_key", std::string());
    desc.datatype = obj.value("datatype", std::string());
    if (obj.contains("shape") && obj["shape"].is_array()) {
      desc.shape.reserve(obj["shape"].size());
      for (const nlohmann::json& dim : obj["shape"]) {
        if (!dim.is_number_integer()) {
          return std::nullopt;
        }
        desc.shape.emplace_back(dim.get<int64_t>());
      }
    }
    desc.byte_length = obj.value("byte_length", uint64_t{0});
    desc.lease_ttl_ms = obj.value("lease_ttl_ms", uint32_t{60000});
    if (desc.opaque_handle.empty() || desc.control_endpoint.empty() ||
        desc.byte_length == 0) {
      return std::nullopt;
    }
    return desc;
  } catch (...) {
    return std::nullopt;
  }
}

}  // namespace xllm
