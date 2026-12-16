/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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
#include <string_view>

#include "core/common/types.h"
#include "core/framework/request/dit_request_params.h"

namespace xllm {

uint64_t estimate_minimax_h3_raw_video_output_bytes(
    const DiTGenerationParams& gen);

bool validate_dit_model_admission(std::string_view model_type,
                                  const DiTRequestParams& params,
                                  bool enable_text_encoder,
                                  Status& status,
                                  uint64_t max_raw_video_output_bytes = 0,
                                  bool enable_stage_tensor_transfer = true);

}  // namespace xllm
