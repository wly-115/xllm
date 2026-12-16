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

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>

#include "core/common/types.h"
#include "core/framework/stage_tensor_transfer/stage_tensor_state.h"
#include "core/util/registered_slab_pool.h"

namespace xllm {

struct StageTensorWriteRequest {
  torch::Tensor source_tensor;
  std::string dst_endpoint;
  uint64_t dst_address = 0;
  uint64_t dst_length = 0;
  std::string opaque_handle;
  uint32_t timeout_ms = 60000;
};

using StageTensorWriteFn =
    std::function<Status(const StageTensorWriteRequest&)>;

// Producer-side staging store for EVLM driver workers.
class StageTensorProducerStore final {
 public:
  struct Options {
    std::string instance_id;
    uint64_t producer_epoch = 1;
    std::string control_endpoint;
    std::string data_endpoint;
    int64_t capacity_bytes = 256LL * 1024 * 1024;
    torch::Device device = torch::kCPU;
    RegisteredSlabPool::RegisterMemory register_memory;
    std::shared_ptr<const void> owner = nullptr;
  };

  struct ClaimedTensor {
    torch::Tensor tensor;
    std::shared_ptr<RegisteredSlabPool::Allocation> allocation;
  };

  explicit StageTensorProducerStore(Options options);

  std::optional<StageTensorDescriptor> publish_tensor(
      const torch::Tensor& source_2d,
      int64_t trim_prefix_rows,
      const std::string& request_uid,
      const std::string& attempt_id,
      const std::string& tensor_key,
      uint32_t lease_ttl_ms,
      Status& status);

  std::optional<ClaimedTensor> claim_for_transfer(
      const std::string& opaque_handle,
      uint64_t expected_producer_epoch,
      const std::string& attempt_id,
      uint64_t expected_byte_length,
      Status& status);

  StageTensorLifecycleState complete_transfer(const std::string& opaque_handle,
                                              const std::string& attempt_id,
                                              bool ok);

  StageTensorLifecycleState release(const std::string& opaque_handle,
                                    uint64_t expected_producer_epoch,
                                    bool force_quarantine,
                                    Status& status);

  void set_control_endpoint(std::string control_endpoint);

  bool fence_quarantined(const std::string& opaque_handle, Status& status);

  size_t sweep_expired_unclaimed();

  std::optional<StageTensorLifecycleState> query_state(
      const std::string& opaque_handle) const;

  size_t active_entry_count() const;

 private:
  struct Entry {
    StageTensorDescriptor descriptor;
    StageTensorLifecycleState state = StageTensorLifecycleState::kReady;
    torch::Tensor tensor;
    std::shared_ptr<RegisteredSlabPool::Allocation> allocation;
    std::chrono::steady_clock::time_point expires_at{};
  };

  std::string generate_opaque_handle();

  Options options_;
  RegisteredSlabPool pool_;
  mutable std::mutex mutex_;
  std::unordered_map<std::string, Entry> entries_;
  std::atomic<uint64_t> handle_counter_{0};
};

// Consumer-side receive slab manager for DiT driver workers.
class StageTensorConsumerStore final {
 public:
  struct Options {
    std::string data_endpoint;
    int64_t capacity_bytes = 256LL * 1024 * 1024;
    torch::Device device = torch::kCPU;
    RegisteredSlabPool::RegisterMemory register_memory;
    std::shared_ptr<const void> owner = nullptr;
  };

  struct ReceiveSlot {
    std::string attach_id;
    uint64_t address = 0;
    uint64_t byte_length = 0;
  };

  explicit StageTensorConsumerStore(Options options);

  std::optional<ReceiveSlot> allocate_receive_slot(
      const std::string& attach_id,
      const std::vector<int64_t>& shape,
      torch::ScalarType dtype,
      Status& status);

  std::optional<torch::Tensor> mark_delivered_and_consume(
      const std::string& attach_id,
      Status& status);

  void quarantine_slot(const std::string& attach_id);

  bool release_slot(const std::string& attach_id, Status& status);

  bool fence_quarantined_slot(const std::string& attach_id, Status& status);

  const std::string& data_endpoint() const { return options_.data_endpoint; }

 private:
  struct SlotEntry {
    std::shared_ptr<RegisteredSlabPool::Allocation> allocation;
    torch::Tensor tensor;
    StageTensorLifecycleState state = StageTensorLifecycleState::kTransferring;
  };

  const Options options_;
  RegisteredSlabPool pool_;
  mutable std::mutex mutex_;
  std::unordered_map<std::string, SlotEntry> slots_;
};

}  // namespace xllm
