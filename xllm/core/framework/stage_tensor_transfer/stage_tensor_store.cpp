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

#include "core/framework/stage_tensor_transfer/stage_tensor_store.h"

#include <glog/logging.h>

#include <iomanip>
#include <random>
#include <sstream>
#include <utility>
#include <vector>

#include "core/platform/device.h"

namespace xllm {
namespace {

RegisteredSlabPool::Options make_slab_options(
    int64_t capacity_bytes,
    const torch::Device& device,
    RegisteredSlabPool::RegisterMemory register_memory,
    std::shared_ptr<const void> owner) {
  RegisteredSlabPool::Options slab_opts;
  slab_opts.capacity_bytes = capacity_bytes;
  slab_opts.device = device;
  slab_opts.register_memory =
      register_memory ? std::move(register_memory) : [](const torch::Tensor&) {
        return RegisteredSlabPool::RegistrationResult{0,
                                                      std::make_shared<int>(0)};
      };
  slab_opts.owner = std::move(owner);
  return slab_opts;
}

}  // namespace

void StageTensorProducerStore::set_control_endpoint(
    std::string control_endpoint) {
  std::lock_guard<std::mutex> lock(mutex_);
  options_.control_endpoint = std::move(control_endpoint);
}

StageTensorProducerStore::StageTensorProducerStore(Options options)
    : options_(std::move(options)),
      pool_(make_slab_options(options_.capacity_bytes,
                              options_.device,
                              options_.register_memory,
                              options_.owner)) {}

std::string StageTensorProducerStore::generate_opaque_handle() {
  std::random_device rd;
  const uint64_t hi = (static_cast<uint64_t>(rd()) << 32) ^ rd();
  const uint64_t lo = (static_cast<uint64_t>(rd()) << 32) ^ rd();
  const uint64_t seq = handle_counter_.fetch_add(1, std::memory_order_relaxed);
  std::ostringstream oss;
  oss << "st_" << std::hex << std::setfill('0') << std::setw(16) << hi
      << std::setw(16) << lo << "_" << std::dec << options_.producer_epoch
      << "_" << seq;
  return oss.str();
}

std::optional<StageTensorDescriptor> StageTensorProducerStore::publish_tensor(
    const torch::Tensor& source_2d,
    int64_t trim_prefix_rows,
    const std::string& request_uid,
    const std::string& attempt_id,
    const std::string& tensor_key,
    uint32_t lease_ttl_ms,
    Status& status) {
  if (!source_2d.defined() || source_2d.dim() != 2 || trim_prefix_rows < 0 ||
      trim_prefix_rows >= source_2d.size(0)) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "Invalid source tensor or trim_prefix_rows for staging");
    return std::nullopt;
  }
  torch::Tensor trimmed =
      (trim_prefix_rows > 0 ? source_2d.slice(0, trim_prefix_rows) : source_2d)
          .contiguous();
  const std::string dtype_str =
      scalar_type_to_stage_tensor_dtype(trimmed.scalar_type());
  const std::vector<int64_t> shape = {trimmed.size(0), trimmed.size(1)};
  const std::optional<uint64_t> nbytes =
      compute_stage_tensor_nbytes(shape, trimmed.scalar_type());
  if (dtype_str.empty() || !nbytes.has_value() || *nbytes == 0) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "Unsupported dtype or empty tensor for staging");
    return std::nullopt;
  }

  std::optional<std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>>>
      allocs = pool_.allocate({static_cast<int64_t>(*nbytes)});
  if (!allocs.has_value() || allocs->empty()) {
    // Reclaim expired unclaimed entries once before failing on slab pressure.
    if (sweep_expired_unclaimed() > 0) {
      allocs = pool_.allocate({static_cast<int64_t>(*nbytes)});
    }
    if (!allocs.has_value() || allocs->empty()) {
      status = Status(StatusCode::RESOURCE_EXHAUSTED,
                      "Producer RegisteredSlabPool exhausted");
      return std::nullopt;
    }
  }
  std::shared_ptr<RegisteredSlabPool::Allocation> allocation =
      std::move((*allocs)[0]);
  torch::Tensor staged = allocation->tensor(shape,
                                            torch::TensorOptions()
                                                .dtype(trimmed.scalar_type())
                                                .device(options_.device));
  staged.copy_(trimmed, /*non_blocking=*/false);
#if defined(USE_NPU)
  if (options_.device.is_privateuseone()) {
    Device dev(options_.device);
    CHECK_EQ(dev.synchronize_default_stream(), 0)
        << "Failed to synchronize NPU default stream after stage tensor copy";
  }
#endif

  StageTensorDescriptor desc;
  desc.opaque_handle = generate_opaque_handle();
  desc.producer_instance_id = options_.instance_id;
  desc.producer_epoch = options_.producer_epoch;
  desc.data_endpoint = options_.data_endpoint;
  desc.request_uid = request_uid;
  desc.attempt_id = attempt_id;
  desc.tensor_key = tensor_key;
  desc.datatype = dtype_str;
  desc.shape = shape;
  desc.byte_length = *nbytes;
  desc.lease_ttl_ms = lease_ttl_ms > 0 ? lease_ttl_ms : 60000U;

  Entry entry;
  entry.state = StageTensorLifecycleState::kReady;
  entry.tensor = std::move(staged);
  entry.allocation = std::move(allocation);
  entry.expires_at = std::chrono::steady_clock::now() +
                     std::chrono::milliseconds(desc.lease_ttl_ms);

  {
    std::lock_guard<std::mutex> lock(mutex_);
    desc.control_endpoint = options_.control_endpoint;
    entry.descriptor = desc;
    entries_.emplace(desc.opaque_handle, std::move(entry));
  }
  return desc;
}

std::optional<StageTensorProducerStore::ClaimedTensor>
StageTensorProducerStore::claim_for_transfer(const std::string& opaque_handle,
                                             uint64_t expected_producer_epoch,
                                             const std::string& attempt_id,
                                             uint64_t expected_byte_length,
                                             Status& status) {
  if (expected_producer_epoch != options_.producer_epoch) {
    status = Status(StatusCode::INVALID_ARGUMENT, "Producer epoch mismatch");
    return std::nullopt;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = entries_.find(opaque_handle);
  if (it == entries_.end() ||
      it->second.state != StageTensorLifecycleState::kReady) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "Stage tensor handle missing or already claimed");
    return std::nullopt;
  }
  if (expected_byte_length != it->second.descriptor.byte_length) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "Stage tensor byte_length mismatch");
    return std::nullopt;
  }
  it->second.state = StageTensorLifecycleState::kTransferring;
  it->second.descriptor.attempt_id = attempt_id;
  return ClaimedTensor{it->second.tensor, it->second.allocation};
}

StageTensorLifecycleState StageTensorProducerStore::complete_transfer(
    const std::string& opaque_handle,
    const std::string& attempt_id,
    bool ok) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = entries_.find(opaque_handle);
  if (it == entries_.end()) {
    return StageTensorLifecycleState::kReleased;
  }
  Entry& entry = it->second;
  if (!attempt_id.empty() && entry.descriptor.attempt_id != attempt_id) {
    return entry.state;
  }
  entry.state = ok ? StageTensorLifecycleState::kDelivered
                   : StageTensorLifecycleState::kQuarantined;
  return entry.state;
}

StageTensorLifecycleState StageTensorProducerStore::release(
    const std::string& opaque_handle,
    uint64_t expected_producer_epoch,
    bool force_quarantine,
    Status& status) {
  if (expected_producer_epoch != 0 &&
      expected_producer_epoch != options_.producer_epoch) {
    status = Status(StatusCode::INVALID_ARGUMENT, "Producer epoch mismatch");
    return StageTensorLifecycleState::kQuarantined;
  }
  std::shared_ptr<RegisteredSlabPool::Allocation> released_alloc;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(opaque_handle);
    if (it == entries_.end()) {
      return StageTensorLifecycleState::kReleased;
    }
    Entry& entry = it->second;
    if (force_quarantine ||
        entry.state == StageTensorLifecycleState::kTransferring ||
        entry.state == StageTensorLifecycleState::kQuarantined) {
      entry.state = StageTensorLifecycleState::kQuarantined;
      return entry.state;
    }
    released_alloc = std::move(entry.allocation);
    entries_.erase(it);
  }
  return StageTensorLifecycleState::kReleased;
}

bool StageTensorProducerStore::fence_quarantined(
    const std::string& opaque_handle,
    Status& status) {
  std::shared_ptr<RegisteredSlabPool::Allocation> released_alloc;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(opaque_handle);
    if (it == entries_.end()) {
      return true;
    }
    if (it->second.state != StageTensorLifecycleState::kQuarantined) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "Cannot fence non-quarantined stage tensor");
      return false;
    }
    released_alloc = std::move(it->second.allocation);
    entries_.erase(it);
  }
  return true;
}

size_t StageTensorProducerStore::sweep_expired_unclaimed() {
  const auto now = std::chrono::steady_clock::now();
  std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>> to_free;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto it = entries_.begin(); it != entries_.end();) {
      if (it->second.expires_at <= now &&
          it->second.state == StageTensorLifecycleState::kReady) {
        to_free.emplace_back(std::move(it->second.allocation));
        it = entries_.erase(it);
      } else {
        ++it;
      }
    }
  }
  return to_free.size();
}

std::optional<StageTensorLifecycleState> StageTensorProducerStore::query_state(
    const std::string& opaque_handle) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = entries_.find(opaque_handle);
  if (it == entries_.end()) {
    return std::nullopt;
  }
  return it->second.state;
}

size_t StageTensorProducerStore::active_entry_count() const {
  std::lock_guard<std::mutex> lock(mutex_);
  return entries_.size();
}

StageTensorConsumerStore::StageTensorConsumerStore(Options options)
    : options_(std::move(options)),
      pool_(make_slab_options(options_.capacity_bytes,
                              options_.device,
                              options_.register_memory,
                              options_.owner)) {}

std::optional<StageTensorConsumerStore::ReceiveSlot>
StageTensorConsumerStore::allocate_receive_slot(
    const std::string& attach_id,
    const std::vector<int64_t>& shape,
    torch::ScalarType dtype,
    Status& status) {
  const std::optional<uint64_t> nbytes =
      compute_stage_tensor_nbytes(shape, dtype);
  if (attach_id.empty() || shape.size() != 2 || !nbytes.has_value() ||
      *nbytes == 0) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "Invalid consumer receive slot arguments");
    return std::nullopt;
  }
  std::optional<std::vector<std::shared_ptr<RegisteredSlabPool::Allocation>>>
      allocs = pool_.allocate({static_cast<int64_t>(*nbytes)});
  if (!allocs.has_value() || allocs->empty()) {
    status = Status(StatusCode::RESOURCE_EXHAUSTED,
                    "Consumer RegisteredSlabPool exhausted");
    return std::nullopt;
  }
  std::shared_ptr<RegisteredSlabPool::Allocation> allocation =
      std::move((*allocs)[0]);
  const uint64_t address = allocation->address();
  torch::Tensor tensor = allocation->tensor(
      shape, torch::TensorOptions().dtype(dtype).device(options_.device));

  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto [_, inserted] =
        slots_.emplace(attach_id,
                       SlotEntry{std::move(allocation),
                                 std::move(tensor),
                                 StageTensorLifecycleState::kTransferring});
    if (!inserted) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "Duplicate consumer receive attach_id");
      return std::nullopt;
    }
  }
  return ReceiveSlot{attach_id, address, *nbytes};
}

std::optional<torch::Tensor>
StageTensorConsumerStore::mark_delivered_and_consume(
    const std::string& attach_id,
    Status& status) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = slots_.find(attach_id);
  if (it == slots_.end() ||
      it->second.state != StageTensorLifecycleState::kTransferring) {
    status = Status(StatusCode::INVALID_ARGUMENT,
                    "Consumer receive slot missing or not TRANSFERRING");
    return std::nullopt;
  }
  it->second.state = StageTensorLifecycleState::kConsuming;
  return it->second.tensor;
}

void StageTensorConsumerStore::quarantine_slot(const std::string& attach_id) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto it = slots_.find(attach_id);
  if (it != slots_.end()) {
    it->second.state = StageTensorLifecycleState::kQuarantined;
  }
}

bool StageTensorConsumerStore::release_slot(const std::string& attach_id,
                                            Status& status) {
  std::shared_ptr<RegisteredSlabPool::Allocation> released_alloc;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = slots_.find(attach_id);
    if (it == slots_.end()) {
      return true;
    }
    if (it->second.state == StageTensorLifecycleState::kTransferring ||
        it->second.state == StageTensorLifecycleState::kQuarantined) {
      it->second.state = StageTensorLifecycleState::kQuarantined;
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "In-flight or quarantined receive slot requires fencing");
      return false;
    }
    released_alloc = std::move(it->second.allocation);
    slots_.erase(it);
  }
  return true;
}

bool StageTensorConsumerStore::fence_quarantined_slot(
    const std::string& attach_id,
    Status& status) {
  std::shared_ptr<RegisteredSlabPool::Allocation> released_alloc;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = slots_.find(attach_id);
    if (it == slots_.end()) {
      return true;
    }
    if (it->second.state != StageTensorLifecycleState::kQuarantined) {
      status = Status(StatusCode::INVALID_ARGUMENT,
                      "Cannot fence non-quarantined consumer receive slot");
      return false;
    }
    released_alloc = std::move(it->second.allocation);
    slots_.erase(it);
  }
  return true;
}

}  // namespace xllm
