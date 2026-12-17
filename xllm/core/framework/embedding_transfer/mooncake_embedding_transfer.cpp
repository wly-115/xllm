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

#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"

#include <Mooncake/mooncake-transfer-engine/include/transport/ascend_transport/ascend_direct_transport/ascend_direct_transport.h>
#include <c10/core/DeviceGuard.h>
#include <glog/logging.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

namespace xllm {
namespace {

constexpr mooncake::SegmentHandle kInvalidSegmentHandle =
    static_cast<mooncake::SegmentHandle>(-1);

bool is_valid_read(const EmbeddingRead& read) {
  if (read.endpoint.empty() || read.remote_address == 0 ||
      !read.destination.defined() || !read.destination.is_contiguous()) {
    return false;
  }
  const uint64_t dst_bytes = static_cast<uint64_t>(read.destination.nbytes());
  if (read.destination_offset > dst_bytes ||
      read.length > dst_bytes - read.destination_offset) {
    return false;
  }
  return true;
}

}  // namespace

namespace mooncake_embedding_internal {

void wait_for_reads(size_t task_count,
                    bool submitted,
                    const QueryTask& query_task,
                    const EmbeddingReader::ReadCompletion& complete,
                    const FreeBatchState& free_batch,
                    std::chrono::milliseconds retirement_timeout) {
  CHECK_GT(task_count, 0u);
  if (!submitted) {
    const BatchFreeState freed = free_batch();
    if (freed != BatchFreeState::FREED) {
      LOG(ERROR) << "Mooncake embedding read submit-failed batch cleanup "
                    "deferred, state="
                 << static_cast<int32_t>(freed);
    }
    for (size_t task_index = 0; task_index < task_count; ++task_index) {
      complete(task_index, EmbeddingReadState::FAILED);
    }
    return;
  }

  using State = mooncake::TransferStatusEnum;
  constexpr auto kMaxBackoff = std::chrono::microseconds(2000);
  auto backoff = std::chrono::microseconds(50);
  const auto started_at = std::chrono::steady_clock::now();

  std::vector<std::optional<EmbeddingReadState>> outcomes(task_count);
  std::vector<size_t> pending(task_count);
  std::iota(pending.begin(), pending.end(), size_t{0});

  while (!pending.empty()) {
    const size_t before = pending.size();
    for (size_t next = 0; next < pending.size();) {
      const size_t task_index = pending[next];
      const auto status = query_task(task_index);
      if (!status.has_value()) {
        outcomes[task_index] = EmbeddingReadState::UNSAFE;
        pending[next] = pending.back();
        pending.pop_back();
        continue;
      }
      if (*status == State::COMPLETED) {
        outcomes[task_index] = EmbeddingReadState::SUCCEEDED;
        pending[next] = pending.back();
        pending.pop_back();
        continue;
      }
      if (*status == State::FAILED) {
        outcomes[task_index] = EmbeddingReadState::FAILED;
        pending[next] = pending.back();
        pending.pop_back();
        continue;
      }
      if (*status == State::WAITING || *status == State::PENDING) {
        ++next;
        continue;
      }
      outcomes[task_index] = EmbeddingReadState::UNSAFE;
      pending[next] = pending.back();
      pending.pop_back();
    }
    if (pending.empty()) {
      break;
    }
    if (std::chrono::steady_clock::now() - started_at >= retirement_timeout) {
      for (size_t task_index : pending) {
        outcomes[task_index] = EmbeddingReadState::UNSAFE;
      }
      pending.clear();
      break;
    }
    if (pending.size() == before) {
      std::this_thread::sleep_for(backoff);
      backoff = std::min(backoff * 2, kMaxBackoff);
    }
  }

  bool batch_freed = false;
  auto free_backoff = std::chrono::microseconds(50);
  while (true) {
    const BatchFreeState freed = free_batch();
    if (freed == BatchFreeState::FREED) {
      batch_freed = true;
      break;
    }
    if (freed == BatchFreeState::FAILED ||
        std::chrono::steady_clock::now() - started_at >= retirement_timeout) {
      LOG(ERROR) << "Mooncake embedding read batch retirement failed, state="
                 << static_cast<int32_t>(freed);
      break;
    }
    std::this_thread::sleep_for(free_backoff);
    free_backoff = std::min(free_backoff * 2, kMaxBackoff);
  }

  for (size_t task_index = 0; task_index < task_count; ++task_index) {
    EmbeddingReadState state =
        outcomes[task_index].value_or(EmbeddingReadState::UNSAFE);
    if (!batch_freed) {
      state = EmbeddingReadState::UNSAFE;
    }
    complete(task_index, state);
  }
}

}  // namespace mooncake_embedding_internal

MooncakeEmbeddingTransfer::MooncakeEmbeddingTransfer(TransferEngine* engine,
                                                     std::string endpoint)
    : engine_(engine), endpoint_(std::move(endpoint)) {}

std::shared_ptr<MooncakeEmbeddingTransfer> MooncakeEmbeddingTransfer::open(
    uint16_t listen_port,
    const torch::Device& device) {
  if (device.type() != torch::kPrivateUse1) {
    LOG(ERROR) << "Embedding transfer requires an NPU device";
    return nullptr;
  }
  const torch::DeviceGuard guard(device);
  auto& core = MooncakeTransferEngineCore::get_instance();
  if (!core.initialize(listen_port, device)) {
    return nullptr;
  }
  TransferEngine* const engine = core.engine();
  if (engine == nullptr) {
    return nullptr;
  }
  if (engine->isUsingTent() || dynamic_cast<mooncake::AscendDirectTransport*>(
                                   engine->getTransport("ascend")) == nullptr) {
    LOG(ERROR) << "Embedding transfer requires AscendDirectTransport";
    return nullptr;
  }
  return std::shared_ptr<MooncakeEmbeddingTransfer>(
      new MooncakeEmbeddingTransfer(engine, core.addr()));
}

RegisteredSlabPool::Options MooncakeEmbeddingTransfer::build_slab_options(
    const std::shared_ptr<MooncakeEmbeddingTransfer>& transfer,
    int64_t capacity_bytes,
    const torch::Device& device) {
  return {.capacity_bytes = capacity_bytes,
          .device = device,
          .register_memory =
              [transfer](const torch::Tensor& storage) {
                return transfer->register_memory(storage);
              },
          .owner = transfer};
}

RegisteredSlabPool::RegistrationResult
MooncakeEmbeddingTransfer::register_memory(const torch::Tensor& storage) {
  const size_t storage_bytes = storage.nbytes();
  const torch::Device device = storage.device();
  const torch::DeviceGuard guard(device);
  void* const storage_address = storage.data_ptr();
  const uintptr_t original = reinterpret_cast<uintptr_t>(storage_address);
  const auto snapshot = c10_npu::NPUCachingAllocator::snapshot();
  const auto segment = std::find_if(
      snapshot.segments.begin(),
      snapshot.segments.end(),
      [&](const auto& candidate) {
        const uintptr_t base = static_cast<uintptr_t>(candidate.address);
        return candidate.device == device.index() && original >= base &&
               original - base <= candidate.total_size &&
               storage_bytes <= candidate.total_size - (original - base);
      });
  if (segment == snapshot.segments.end()) {
    return {.error_code = -EINVAL};
  }
  void* address =
      reinterpret_cast<void*>(static_cast<uintptr_t>(segment->address));
  const size_t bytes = segment->total_size;
  const int32_t error = engine_->registerLocalMemory(address,
                                                     bytes,
                                                     kNonKvNpuLocation,
                                                     /*remote_accessible=*/true,
                                                     /*update_metadata=*/true);
  if (error != 0) {
    return {.error_code = error};
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    registered_storage_.emplace_back(storage);
    const uintptr_t seg_begin = reinterpret_cast<uintptr_t>(address);
    registered_ranges_.emplace_back(
        AddressRange{.begin = seg_begin, .end = seg_begin + bytes});
  }
  return {.owner =
              std::shared_ptr<const void>(shared_from_this(), storage_address)};
}

bool MooncakeEmbeddingTransfer::is_registered_local_range(const void* data,
                                                          uint64_t length) {
  const uintptr_t begin = reinterpret_cast<uintptr_t>(data);
  if (length > std::numeric_limits<uintptr_t>::max() - begin) {
    return false;
  }
  const uintptr_t end = begin + static_cast<uintptr_t>(length);
  std::lock_guard<std::mutex> lock(mutex_);
  return std::any_of(registered_ranges_.begin(),
                     registered_ranges_.end(),
                     [begin, end](const AddressRange& range) {
                       return begin >= range.begin && end <= range.end;
                     });
}

mooncake::SegmentHandle MooncakeEmbeddingTransfer::open_ascend_segment(
    const std::string& endpoint) {
  bool force_refresh = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    force_refresh = stale_endpoints_.erase(endpoint) > 0;
  }
  const auto metadata = engine_->getMetadata();
  if (!metadata) {
    return kInvalidSegmentHandle;
  }
  auto try_open = [&](bool refresh) -> mooncake::SegmentHandle {
    if (refresh &&
        !metadata->getSegmentDescByName(endpoint, /*force_update=*/true)) {
      return kInvalidSegmentHandle;
    }
    const mooncake::SegmentHandle handle = engine_->openSegment(endpoint);
    if (handle == kInvalidSegmentHandle) {
      return kInvalidSegmentHandle;
    }
    const auto segment = metadata->getSegmentDescByID(handle);
    if (!segment || segment->protocol != "ascend") {
      return kInvalidSegmentHandle;
    }
    return handle;
  };

  mooncake::SegmentHandle handle = try_open(force_refresh);
  if (handle == kInvalidSegmentHandle && !force_refresh) {
    handle = try_open(/*refresh=*/true);
  }
  return handle;
}

void MooncakeEmbeddingTransfer::mark_endpoint_stale(
    const std::string& endpoint) {
  std::lock_guard<std::mutex> lock(mutex_);
  stale_endpoints_.insert(endpoint);
}

void MooncakeEmbeddingTransfer::read_batch(std::span<const EmbeddingRead> reads,
                                           const ReadCompletion& complete) {
  if (reads.empty()) {
    return;
  }
  std::optional<torch::DeviceGuard> guard;
  for (const EmbeddingRead& read : reads) {
    if (read.destination.defined()) {
      guard.emplace(read.destination.device());
      break;
    }
  }

  TransferEngine* const engine = engine_;
  std::vector<mooncake::TransferRequest> requests;
  requests.reserve(reads.size());
  std::vector<size_t> read_indices;
  read_indices.reserve(reads.size());

  for (size_t index = 0; index < reads.size(); ++index) {
    const EmbeddingRead& read = reads[index];
    if (!is_valid_read(read)) {
      complete(index, EmbeddingReadState::FAILED);
      continue;
    }
    if (read.length == 0) {
      complete(index, EmbeddingReadState::SUCCEEDED);
      continue;
    }
    char* const local_ptr = static_cast<char*>(read.destination.data_ptr()) +
                            read.destination_offset;
    if (!is_registered_local_range(local_ptr, read.length)) {
      LOG(ERROR) << "Mooncake embedding read destination is not registered";
      complete(index, EmbeddingReadState::FAILED);
      continue;
    }
    const mooncake::SegmentHandle handle = open_ascend_segment(read.endpoint);
    if (handle == kInvalidSegmentHandle) {
      mark_endpoint_stale(read.endpoint);
      complete(index, EmbeddingReadState::FAILED);
      continue;
    }
    mooncake::TransferRequest request;
    request.opcode = mooncake::TransferRequest::READ;
    request.source = local_ptr;
    request.target_id = handle;
    request.target_offset = read.remote_address;
    request.length = read.length;
    requests.emplace_back(request);
    read_indices.emplace_back(index);
  }
  if (requests.empty()) {
    return;
  }

  const mooncake::BatchID id = engine->allocateBatchID(requests.size());
  if (id == static_cast<mooncake::BatchID>(ERR_MEMORY) ||
      id == mooncake::INVALID_BATCH_ID) {
    for (size_t index : read_indices) {
      complete(index, EmbeddingReadState::FAILED);
    }
    return;
  }
  const auto submitted = engine->submitTransfer(id, requests);
  if (!submitted.ok()) {
    LOG(ERROR) << "Mooncake embedding read submit failed: "
               << submitted.message();
  }
  mooncake_embedding_internal::wait_for_reads(
      requests.size(),
      submitted.ok(),
      [&](size_t index) -> std::optional<mooncake::TransferStatusEnum> {
        mooncake::TransferStatus status;
        const auto queried = engine->getTransferStatus(id, index, status);
        if (!queried.ok()) {
          LOG(ERROR) << "Mooncake embedding read query failed: "
                     << queried.message();
          return std::nullopt;
        }
        return status.s;
      },
      [&](size_t index, EmbeddingReadState state) {
        const size_t read_index = read_indices[index];
        if (state != EmbeddingReadState::SUCCEEDED) {
          mark_endpoint_stale(reads[read_index].endpoint);
        }
        complete(read_index, state);
      },
      [&]() -> mooncake_embedding_internal::BatchFreeState {
        const auto released = engine->freeBatchID(id);
        if (released.ok()) {
          return mooncake_embedding_internal::BatchFreeState::FREED;
        }
        if (released.IsBatchBusy()) {
          return mooncake_embedding_internal::BatchFreeState::BUSY;
        }
        LOG(ERROR) << "Mooncake embedding read free failed: "
                   << released.message();
        return mooncake_embedding_internal::BatchFreeState::FAILED;
      });
}

}  // namespace xllm
