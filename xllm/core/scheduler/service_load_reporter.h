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
#include <vector>

namespace xllm {

// The load a serving instance reports to xllm-service. Only the values the
// heartbeat actually sends belong here, so a scheduler that owns no KV cache
// can report itself without being a Scheduler.
class ServiceLoadReporter {
 public:
  virtual ~ServiceLoadReporter() = default;

  virtual uint32_t get_waiting_requests_num() const = 0;

  virtual void get_latency_metrics(std::vector<int64_t>& ttft,
                                   std::vector<int64_t>& tbt) = 0;
};

}  // namespace xllm
