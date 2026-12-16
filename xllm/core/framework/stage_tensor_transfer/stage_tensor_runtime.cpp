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

#include "core/framework/stage_tensor_transfer/stage_tensor_runtime.h"

#include <glog/logging.h>

#include <chrono>
#include <utility>

#include "core/util/net.h"
#if defined(USE_NPU)
#include "core/framework/embedding_transfer/mooncake_embedding_transfer.h"
#endif

namespace xllm {
namespace {

uint64_t current_epoch_millis() {
  return static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
}

struct NpuTransferBinding {
  std::string data_endpoint;
  RegisteredSlabPool::RegisterMemory register_memory;
  std::shared_ptr<const void> owner;
  StageTensorWriteFn write_fn;
};

bool open_npu_transfer(uint16_t transfer_listen_port,
                       int64_t pool_size_bytes,
                       const torch::Device& device,
                       bool create_write_fn,
                       NpuTransferBinding& out) {
#if defined(USE_NPU)
  if (!device.is_privateuseone()) {
    return true;
  }
  std::shared_ptr<MooncakeEmbeddingTransfer> transfer =
      MooncakeEmbeddingTransfer::open(transfer_listen_port, device);
  if (!transfer) {
    LOG(ERROR) << "Failed to open MooncakeEmbeddingTransfer on " << device
               << " port=" << transfer_listen_port;
    return false;
  }
  RegisteredSlabPool::Options slab_opts =
      MooncakeEmbeddingTransfer::build_slab_options(
          transfer, pool_size_bytes, device);
  out.data_endpoint = transfer->endpoint();
  out.register_memory = std::move(slab_opts.register_memory);
  out.owner = std::move(slab_opts.owner);
  if (create_write_fn) {
    out.write_fn = [transfer](const StageTensorWriteRequest& req) -> Status {
      EmbeddingWrite write;
      write.source = &req.source_tensor;
      write.target.endpoint = req.dst_endpoint;
      write.target.address = req.dst_address;
      write.target.source_offset = 0;
      write.target.length = req.dst_length;
      write.deadline = std::chrono::steady_clock::now() +
                       std::chrono::milliseconds(req.timeout_ms);
      bool write_ok = false;
      transfer->write_batch({&write, 1},
                            [&](size_t /*index*/, bool ok) { write_ok = ok; });
      if (!write_ok) {
        return Status(StatusCode::UNKNOWN,
                      "Mooncake AscendDirectTransport RDMA write failed for "
                      "handle=" +
                          req.opaque_handle);
      }
      return Status();
    };
  }
#else
  (void)transfer_listen_port;
  (void)pool_size_bytes;
  (void)device;
  (void)create_write_fn;
  (void)out;
#endif
  return true;
}

}  // namespace

StageTensorProducerRuntime::~StageTensorProducerRuntime() {
  if (server_ != nullptr) {
    server_->Stop(/*closewait_ms=*/0);
    server_->Join();
  }
}

std::unique_ptr<StageTensorProducerRuntime> StageTensorProducerRuntime::create(
    uint16_t transfer_listen_port,
    int32_t control_port,
    int64_t pool_size_bytes,
    const torch::Device& device,
    std::string instance_id) {
  NpuTransferBinding binding;
  if (!open_npu_transfer(transfer_listen_port,
                         pool_size_bytes,
                         device,
                         /*create_write_fn=*/true,
                         binding)) {
    return nullptr;
  }

  StageTensorProducerStore::Options opts;
  opts.instance_id = std::move(instance_id);
  opts.producer_epoch = current_epoch_millis();
  opts.capacity_bytes = pool_size_bytes;
  opts.device = device;
  opts.data_endpoint =
      binding.data_endpoint.empty() ? opts.instance_id : binding.data_endpoint;
  opts.register_memory = std::move(binding.register_memory);
  opts.owner = std::move(binding.owner);
  const std::string data_endpoint = opts.data_endpoint;

  auto runtime = std::unique_ptr<StageTensorProducerRuntime>(
      new StageTensorProducerRuntime());
  runtime->store_ = std::make_unique<StageTensorProducerStore>(std::move(opts));
  runtime->service_ = std::make_unique<StageTensorControlServiceImpl>(
      *runtime->store_, std::move(binding.write_fn));
  runtime->server_ = std::make_unique<brpc::Server>();
  if (runtime->server_->AddService(runtime->service_.get(),
                                   brpc::SERVER_DOESNT_OWN_SERVICE) != 0) {
    LOG(ERROR) << "Failed to register StageTensorControlService on bRPC server";
    return nullptr;
  }
  brpc::ServerOptions server_opts;
  server_opts.idle_timeout_sec = -1;
  server_opts.num_threads = 4;
  if (runtime->server_->Start(control_port, &server_opts) != 0) {
    LOG(ERROR) << "Failed to start StageTensorControlService bRPC server on "
                  "port="
               << control_port;
    return nullptr;
  }
  const int32_t bound_port = runtime->server_->listen_address().port;
  const std::string control_endpoint =
      net::get_local_ip_addr() + ":" + std::to_string(bound_port);
  runtime->store_->set_control_endpoint(control_endpoint);
  LOG(INFO) << "StageTensorProducerRuntime started: control_endpoint="
            << control_endpoint << ", data_endpoint=" << data_endpoint
            << ", pool_bytes=" << pool_size_bytes;
  return runtime;
}

std::unique_ptr<StageTensorConsumerRuntime> StageTensorConsumerRuntime::create(
    uint16_t transfer_listen_port,
    int64_t pool_size_bytes,
    const torch::Device& device,
    std::string instance_id) {
  NpuTransferBinding binding;
  if (!open_npu_transfer(transfer_listen_port,
                         pool_size_bytes,
                         device,
                         /*create_write_fn=*/false,
                         binding)) {
    return nullptr;
  }

  StageTensorConsumerStore::Options opts;
  opts.capacity_bytes = pool_size_bytes;
  opts.device = device;
  opts.data_endpoint = binding.data_endpoint.empty() ? std::move(instance_id)
                                                     : binding.data_endpoint;
  opts.register_memory = std::move(binding.register_memory);
  opts.owner = std::move(binding.owner);

  auto runtime = std::unique_ptr<StageTensorConsumerRuntime>(
      new StageTensorConsumerRuntime());
  runtime->store_ = std::make_unique<StageTensorConsumerStore>(std::move(opts));
  LOG(INFO) << "StageTensorConsumerRuntime initialized: data_endpoint="
            << runtime->store_->data_endpoint()
            << ", pool_bytes=" << pool_size_bytes;
  return runtime;
}

}  // namespace xllm
