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

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/framework/request/encode_request.h"
#include "core/runtime/forward_params.h"

namespace xllm {

// Requests encoded by one EncoderEngine step, in scheduling order.
class EncodeBatch final {
 public:
  void add(const std::shared_ptr<EncodeRequest>& request);
  size_t size() const { return requests_.size(); }
  bool empty() const { return requests_.empty(); }

  // Splits into consecutive sub-batches whose summed cost stays within
  // max_cost; an item larger than max_cost forms its own sub-batch.
  std::vector<EncodeBatch> split_by_cost(int64_t max_cost) const;
  // Splits into single-request sub-batches.
  std::vector<EncodeBatch> split_by_request() const;

  // Places each item into ForwardInput.input_params.multimodal.mm_data in
  // request order; token tensors stay empty. Item tensors are shared, not
  // copied, so a rejected input can be rebuilt from sub-batches.
  ForwardInput prepare_forward_input() const;
  // Writes outputs[i].encoder_result to the i-th request.
  void process_forward_output(const RawForwardOutput& output);
  // Fails every request in this batch.
  void fail(const Status& status);

 private:
  std::vector<std::shared_ptr<EncodeRequest>> requests_;
};

}  // namespace xllm
