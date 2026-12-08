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

#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace xllm {
namespace {

std::shared_ptr<EncodeRequest> make_request(int64_t cost) {
  MMItemVec items;
  items.emplace_back(MMType::IMAGE);
  MMData item(MMType::IMAGE, std::move(items));
  item.items<MMItemVec>().front().mutable_state().mutable_mm_item_index() = 0;
  return std::make_shared<EncodeRequest>(
      std::move(item),
      "test-request",
      cost,
      /*call=*/nullptr,
      [](const EncoderResult& /*unused*/) { return true; },
      /*rate_limiter=*/nullptr);
}

TEST(EncodeBatchTest, SplitByCostRunsOverBudgetItemAlone) {
  EncodeBatch batch;
  for (const int64_t cost : {3, 4, 10, 2, 2}) {
    batch.add(make_request(cost));
  }

  const std::vector<EncodeBatch> parts = batch.split_by_cost(/*max_cost=*/8);

  std::vector<size_t> sizes;
  sizes.reserve(parts.size());
  for (const EncodeBatch& part : parts) {
    sizes.emplace_back(part.size());
  }
  EXPECT_EQ(sizes, (std::vector<size_t>{2, 1, 2}));
}

}  // namespace
}  // namespace xllm
