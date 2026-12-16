# Copyright 2026 The xLLM Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/xLLM-AI/xllm/blob/main/LICENSE
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include(cc_library)

cc_library(
  NAME
    stage_tensor_transfer
  HDRS
    stage_tensor_state.h
    stage_tensor_store.h
    stage_tensor_service.h
  SRCS
    stage_tensor_state.cpp
    stage_tensor_store.cpp
    stage_tensor_service.cpp
  DEPS
    :common
    :platform
    :util
    proto::xllm_proto
    nlohmann_json::nlohmann_json
    brpc
    glog::glog
    torch
)

set(STAGE_TENSOR_RUNTIME_DEPS
  :stage_tensor_transfer
  :common
  :platform
  :util
  brpc
  glog::glog
  torch
)
if(USE_NPU)
  list(APPEND STAGE_TENSOR_RUNTIME_DEPS :mooncake_embedding_transfer)
endif()

cc_library(
  NAME
    stage_tensor_runtime
  HDRS
    stage_tensor_runtime.h
  SRCS
    stage_tensor_runtime.cpp
  DEPS
    ${STAGE_TENSOR_RUNTIME_DEPS}
)
