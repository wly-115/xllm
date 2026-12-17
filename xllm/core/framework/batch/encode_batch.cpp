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

#include "core/framework/batch/encode_batch.h"

#include <glog/logging.h>

#include <utility>

#include "core/framework/multimodal/mm_batch_data.h"

namespace xllm {

void EncodeBatch::add(const std::shared_ptr<EncodeRequest>& request) {
  CHECK(request != nullptr);
  requests_.emplace_back(request);
}

std::vector<EncodeBatch> EncodeBatch::split_by_cost(int64_t max_cost) const {
  std::vector<EncodeBatch> batches;
  int64_t batch_cost = 0;
  for (const auto& request : requests_) {
    const int64_t cost = request->cost();
    if (batches.empty() || batch_cost + cost > max_cost) {
      batches.emplace_back();
      batch_cost = 0;
    }
    batches.back().add(request);
    batch_cost += cost;
  }
  return batches;
}

std::vector<EncodeBatch> EncodeBatch::split_by_request() const {
  std::vector<EncodeBatch> batches(requests_.size());
  for (size_t index = 0; index < requests_.size(); ++index) {
    batches[index].add(requests_[index]);
  }
  return batches;
}

ForwardInput EncodeBatch::prepare_forward_input() const {
  std::vector<MMData> items;
  items.reserve(requests_.size());
  for (const auto& request : requests_) {
    items.emplace_back(request->item());
  }
  ForwardInput input;
  // The master only serializes the entries; workers materialize tensors.
  input.input_params.multimodal.mm_data.batch(std::move(items),
                                              /*materialize_tensors=*/false);
  return input;
}

void EncodeBatch::process_forward_output(RawForwardOutput output) {
  CHECK_EQ(output.outputs.size(), requests_.size())
      << "Encoder output count differs from the batch";
  for (size_t index = 0; index < requests_.size(); ++index) {
    auto& result = output.outputs[index].encoder_result;
    CHECK(result.has_value()) << "Encoder output is missing its result";
    requests_[index]->set_result(std::move(*result));
  }
}

void EncodeBatch::fail(const Status& status) {
  for (const auto& request : requests_) {
    request->fail(status);
  }
}

}  // namespace xllm
