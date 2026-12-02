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

#include "core/distributed_runtime/encoder_engine.h"

#include <folly/executors/InlineExecutor.h>
#include <glog/logging.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <utility>

#include "core/common/global_flags.h"
#include "core/common/health_check_manager.h"
#include "core/common/metrics.h"
#include "core/framework/config/execution_config.h"
#include "core/framework/model_loader.h"
#include "core/runtime/forward_shared_memory_manager.h"
#include "core/util/timer.h"

namespace xllm {

EncoderEngine::EncoderEngine(const runtime::Options& options,
                             std::shared_ptr<DistManager> dist_manager)
    : options_(options), dist_manager_(std::move(dist_manager)) {
  CHECK(!options_.master_node_addr().value_or("").empty())
      << "Encoder needs --master_node_addr";
  const auto& devices = options_.devices();
  CHECK_GT(devices.size(), 0) << "At least one device is required";
  CHECK(!devices[0].is_cpu()) << "CPU device is not supported";
  for (const auto& device : devices) {
    CHECK_EQ(device.type(), devices[0].type())
        << "All devices should be the same type";
  }
  CHECK_GT(options_.max_tokens_per_batch(), 0);
#if defined(USE_NPU)
  FLAGS_enable_atb_comm_multiprocess =
      options_.enable_offline_inference() || (options_.nnodes() > 1);
#endif
  if (!dist_manager_) {
    dist_manager_ = std::make_shared<DistManager>(options_);
  }
  worker_clients_ = dist_manager_->get_worker_clients();
  // Non-driver engines have no worker clients and never dispatch batches.
  CHECK(!worker_clients_.empty() || options_.node_rank() > 0);
}

bool EncoderEngine::init(MasterStatus /*master_status*/) {
  if (!init_model()) {
    LOG(ERROR) << "Failed to init model from: " << options_.model_path();
    return false;
  }
  if (!init_embedding_resources()) {
    LOG(ERROR) << "Failed to initialize embedding resources";
    return false;
  }
  return true;
}

bool EncoderEngine::init_model() {
  const std::string& model_path = options_.model_path();
  auto model_loader = ModelLoader::create(model_path);
  LOG(INFO) << "Initializing encoder model from: " << model_path;

  // VLMMaster builds its processor and registration from these.
  tokenizer_ = model_loader->tokenizer();
  CHECK(tokenizer_ != nullptr);
  args_ = model_loader->model_args();
  tokenizer_args_ = model_loader->tokenizer_args();
  if (args_.vocab_size() <= 0) {
    args_.vocab_size(static_cast<int64_t>(tokenizer_->vocab_size()));
  }

  std::vector<folly::SemiFuture<bool>> futures;
  futures.reserve(worker_clients_.size());
  for (auto& worker : worker_clients_) {
    futures.emplace_back(
        worker->init_model_async(model_path,
                                 ExecutionConfig::get_instance().random_seed(),
                                 MasterStatus::WAKEUP));
  }
  const auto results = folly::collectAll(futures).get();
  return std::all_of(results.begin(), results.end(), [](const auto& result) {
    return result.hasValue() && result.value();
  });
}

bool EncoderEngine::init_embedding_resources() {
  CHECK(!worker_clients_.empty());
  // Only the driver owns the embedding send pool.
  const auto result =
      worker_clients_.front()->init_embedding_resources_async().getTry();
  if (!result.hasValue() || !result.value()) {
    LOG(ERROR) << "Failed to initialize embedding resources on the driver";
    return false;
  }
  return true;
}

void EncoderEngine::step(std::vector<EncodeBatch>& batches) {
  if (worker_clients_.empty()) {
    return;
  }
  Timer timer;
  uint64_t input_limit = std::numeric_limits<uint64_t>::max();
  for (const auto& worker : worker_clients_) {
    input_limit = std::min(input_limit, worker->forward_input_limit());
  }
  for (auto& batch : batches) {
    if (batch.empty()) {
      continue;
    }
    // Bound the vision tokens of one forward; an item over the budget runs
    // alone.
    std::vector<EncodeBatch> sub_batches =
        batch.split_by_cost(options_.max_tokens_per_batch());
    for (auto& sub_batch : sub_batches) {
      execute_within_limit(sub_batch, input_limit);
    }
  }
  COUNTER_ADD(engine_latency_seconds, timer.elapsed_seconds());
}

void EncoderEngine::execute_within_limit(EncodeBatch& batch,
                                         uint64_t input_limit) {
  const ForwardInput input = batch.prepare_forward_input();
  const uint64_t input_size = ForwardSharedMemoryManager::input_size(input);
  if (input_size <= input_limit) {
    execute(batch, input);
    return;
  }
  if (batch.size() > 1) {
    LOG(INFO) << "Splitting encoder batch before dispatch: transport capacity "
                 "exceeded";
    std::vector<EncodeBatch> single_batches = batch.split_by_request();
    for (auto& single_batch : single_batches) {
      execute_within_limit(single_batch, input_limit);
    }
    return;
  }
  const std::string message =
      "Serialized inference input exceeds transport capacity: " +
      std::to_string(input_size) + " bytes required, " +
      std::to_string(input_limit) +
      " bytes available. Reduce image resolution/count or video frames.";
  LOG(WARNING) << message;
  batch.fail(Status(StatusCode::INVALID_ARGUMENT, message));
}

void EncoderEngine::execute(EncodeBatch& batch, const ForwardInput& input) {
  std::vector<folly::SemiFuture<std::optional<RawForwardOutput>>> futures;
  futures.reserve(worker_clients_.size());
  for (auto& worker : worker_clients_) {
    futures.emplace_back(worker->step_remote_async(input));
  }
  auto completion =
      folly::collectAll(futures)
          .within(std::chrono::milliseconds(
              ExecutionConfig::get_instance().forward_execution_timeout_ms()))
          .getTry();
  if (completion.hasException()) {
    abort_execution("Failed or timed out waiting for the encoder workers");
  }
  auto results = std::move(completion).value();
  for (const auto& result : results) {
    if (result.hasException() || !result.value().has_value()) {
      abort_execution("Encoder worker execution failed");
    }
  }
  // Only the driver publishes embeddings and returns encoder results.
  batch.process_forward_output(*results.front().value());
}

[[noreturn]] void EncoderEngine::abort_execution(const std::string& reason) {
  HealthCheckManager::instance().set_unhealthy(reason);
  for (auto& worker : worker_clients_) {
    worker->cancel_execution();
  }
  LOG(FATAL) << reason
             << "; worker state is not recoverable, restart the worker group";
}

void EncoderEngine::accept_embedding_delivery_async(
    EmbeddingDeliveryPlan plan,
    std::function<void(EmbeddingDeliveryAcceptance)> done) {
  worker_clients_.front()
      ->accept_embedding_delivery_async(plan)
      .via(&folly::InlineExecutor::instance())
      .thenValue(std::move(done));
}

void EncoderEngine::shutdown_embedding_resources() {
  if (!worker_clients_.front()->shutdown_embedding_resources()) {
    LOG(ERROR) << "Could not confirm embedding send shutdown for worker rank "
                  "0; continuing shutdown";
  }
}

std::vector<int64_t> EncoderEngine::get_active_activation_memory() const {
  std::vector<folly::SemiFuture<int64_t>> futures;
  futures.reserve(worker_clients_.size());
  for (const auto& worker : worker_clients_) {
    futures.emplace_back(worker->get_active_activation_memory_async());
  }
  const auto results = folly::collectAll(futures).get();
  std::vector<int64_t> active_activation_memories;
  active_activation_memories.reserve(results.size());
  for (const auto& result : results) {
    active_activation_memories.emplace_back(result.value());
  }
  return active_activation_memories;
}

ForwardOutput EncoderEngine::step(std::vector<Batch>& /*batch*/) {
  NOT_IMPLEMENTED();
  return {};
}

void EncoderEngine::update_last_step_result(std::vector<Batch>& /*batch*/) {
  NOT_IMPLEMENTED();
}

}  // namespace xllm
