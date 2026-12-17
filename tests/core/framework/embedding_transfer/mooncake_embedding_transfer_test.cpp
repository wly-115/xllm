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

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/platform/device.h"
#include "core/platform/platform.h"
#include "core/util/registered_slab_pool.h"
#include "core/util/scope_guard.h"
#include "tests/scoped_port_range.h"

namespace xllm {
namespace {

constexpr const char* kRoleCmdFdEnv = "XLLM_EMB_TEST_CMD_FD";
constexpr const char* kRoleStatusFdEnv = "XLLM_EMB_TEST_STATUS_FD";
constexpr const char* kRoleDeviceEnv = "XLLM_EMB_TEST_DEVICE";
constexpr const char* kRolePortEnv = "XLLM_EMB_TEST_PORT";
constexpr const char* kRoleRankEnv = "XLLM_EMB_TEST_RANK";
constexpr const char* kRoleWorldEnv = "XLLM_EMB_TEST_WORLD";
constexpr const char* kRoleSeedEnv = "XLLM_EMB_TEST_SEED";

constexpr int64_t kCols = 3584;
constexpr int64_t kRowBytes = kCols * 2;  // bfloat16
constexpr int64_t kFullRows = 1024;
constexpr int64_t kOddRows = 77;
constexpr int32_t kBenchRounds = 10;

struct TensorDesc {
  uint64_t address = 0;
  uint64_t nbytes = 0;
  int64_t rows = 0;
  uint8_t seed = 0;
};

struct EncoderInfo {
  char endpoint[128]{};
  TensorDesc full_tensor;
  TensorDesc odd_tensor;
};

enum class ReaderCommand : int32_t {
  READ_FULL_AND_PROBE_UNREG = 1,
  READ_SHARD_CONCURRENT = 2,
  READ_EXPECT_FAIL = 3,
  READ_AFTER_RECONNECT = 4,
  STOP = 5,
};

struct ReaderRequest {
  ReaderCommand cmd = ReaderCommand::STOP;
  EncoderInfo encoder;
  int32_t rounds = 1;
};

struct ReaderReply {
  int32_t ok = 0;
  int32_t read_state = 0;
  int32_t unregistered_ok = 0;
  uint64_t total_bytes = 0;
  double avg_us = 0.0;
  double max_us = 0.0;
};

bool write_all(int fd, const void* data, size_t size) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t remaining = size;
  while (remaining > 0) {
    const ssize_t written = write(fd, ptr, remaining);
    if (written < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    ptr += written;
    remaining -= static_cast<size_t>(written);
  }
  return true;
}

bool read_all(int fd, void* data, size_t size) {
  auto* ptr = static_cast<uint8_t*>(data);
  size_t remaining = size;
  while (remaining > 0) {
    const ssize_t n = read(fd, ptr, remaining);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    ptr += n;
    remaining -= static_cast<size_t>(n);
  }
  return true;
}

torch::Tensor make_pattern_bytes(int64_t nbytes, uint8_t seed) {
  auto cpu = torch::empty({nbytes}, torch::dtype(torch::kUInt8));
  auto* ptr = cpu.data_ptr<uint8_t>();
  for (int64_t i = 0; i < nbytes; ++i) {
    ptr[i] = static_cast<uint8_t>((i * 131 + seed * 17 + (i >> 10)) & 0xFF);
  }
  return cpu;
}

struct ChildProcess {
  pid_t pid = -1;
  int to_child_fd = -1;
  int from_child_fd = -1;

  void cleanup(bool force_kill) {
    if (to_child_fd >= 0) {
      close(to_child_fd);
      to_child_fd = -1;
    }
    if (from_child_fd >= 0) {
      close(from_child_fd);
      from_child_fd = -1;
    }
    if (pid > 0) {
      if (force_kill) {
        kill(pid, SIGKILL);
      }
      int status = 0;
      while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
      }
      pid = -1;
    }
  }
};

ChildProcess spawn_peer(const char* gtest_filter,
                        int32_t device_index,
                        int32_t listen_port,
                        int32_t hccl_base_port,
                        int32_t hccl_npu_base_port,
                        int32_t rank,
                        int32_t world_size,
                        int32_t seed) {
  int p2c[2];
  int c2p[2];
  CHECK_EQ(pipe(p2c), 0);
  CHECK_EQ(pipe(c2p), 0);
  const pid_t pid = fork();
  CHECK_GE(pid, 0);
  if (pid == 0) {
    close(p2c[1]);
    close(c2p[0]);
    const std::string npu_range = std::to_string(hccl_npu_base_port) + "-" +
                                  std::to_string(hccl_npu_base_port + 15);
    setenv("HCCL_IF_BASE_PORT", std::to_string(hccl_base_port).c_str(), 1);
    setenv("HCCL_NPU_SOCKET_PORT_RANGE", npu_range.c_str(), 1);
    // Async ADXL executor is required on Ascend A3 so SIGKILL peer disconnects
    // time out cleanly instead of wedging TransferSync.
    setenv("ASCEND_USE_ASYNC_TRANSFER", "1", /*overwrite=*/0);
    setenv("ASCEND_TRANSFER_TIMEOUT", "3000", /*overwrite=*/0);
    setenv("ASCEND_CONNECT_TIMEOUT", "3000", /*overwrite=*/0);
    setenv(kRoleCmdFdEnv, std::to_string(p2c[0]).c_str(), 1);
    setenv(kRoleStatusFdEnv, std::to_string(c2p[1]).c_str(), 1);
    setenv(kRoleDeviceEnv, std::to_string(device_index).c_str(), 1);
    setenv(kRolePortEnv, std::to_string(listen_port).c_str(), 1);
    setenv(kRoleRankEnv, std::to_string(rank).c_str(), 1);
    setenv(kRoleWorldEnv, std::to_string(world_size).c_str(), 1);
    setenv(kRoleSeedEnv, std::to_string(seed).c_str(), 1);
    execl("/proc/self/exe",
          "mooncake_embedding_transfer_test",
          gtest_filter,
          "--gtest_also_run_disabled_tests",
          "--gtest_color=no",
          static_cast<char*>(nullptr));
    _exit(127);
  }
  close(p2c[0]);
  close(c2p[1]);
  return ChildProcess{pid, p2c[1], c2p[0]};
}

TEST(MooncakeEmbeddingTransferTest, ReadWaitsForTerminalAndRetirementStates) {
  using State = mooncake::TransferStatusEnum;
  using mooncake_embedding_internal::BatchFreeState;
  using mooncake_embedding_internal::wait_for_reads;

  // Case 1: Mixed COMPLETED/FAILED with BUSY -> FREED retirement before
  // callbacks.
  {
    SCOPED_TRACE("mixed_completed_failed_and_busy_free");
    std::array<int32_t, 2> queries{};
    int32_t free_calls = 0;
    std::vector<std::pair<size_t, EmbeddingReadState>> results;
    wait_for_reads(
        /*task_count=*/2,
        /*submitted=*/true,
        [&](size_t index) -> std::optional<State> {
          ++queries[index];
          if (index == 1) {
            return State::FAILED;
          }
          return queries[index] == 1 ? State::PENDING : State::COMPLETED;
        },
        [&](size_t index, EmbeddingReadState state) {
          EXPECT_EQ(free_calls, 2);
          results.emplace_back(index, state);
        },
        [&]() -> BatchFreeState {
          ++free_calls;
          return free_calls == 1 ? BatchFreeState::BUSY : BatchFreeState::FREED;
        },
        std::chrono::milliseconds(500));
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0],
              std::make_pair(size_t{0}, EmbeddingReadState::SUCCEEDED));
    EXPECT_EQ(results[1],
              std::make_pair(size_t{1}, EmbeddingReadState::FAILED));
  }

  // Case 2: TIMEOUT yields UNSAFE without crashing.
  {
    SCOPED_TRACE("timeout_yields_unsafe");
    std::vector<EmbeddingReadState> results;
    wait_for_reads(
        /*task_count=*/1,
        /*submitted=*/true,
        [](size_t /*unused*/) -> std::optional<State> {
          return State::TIMEOUT;
        },
        [&](size_t /*unused*/, EmbeddingReadState state) {
          results.emplace_back(state);
        },
        []() -> BatchFreeState { return BatchFreeState::FREED; },
        std::chrono::milliseconds(100));
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0], EmbeddingReadState::UNSAFE);
  }

  // Case 3: Persistent BUSY free upgrades COMPLETED to UNSAFE after timeout.
  {
    SCOPED_TRACE("persistent_busy_free_upgrades_to_unsafe");
    std::vector<EmbeddingReadState> results;
    wait_for_reads(
        /*task_count=*/1,
        /*submitted=*/true,
        [](size_t /*unused*/) -> std::optional<State> {
          return State::COMPLETED;
        },
        [&](size_t /*unused*/, EmbeddingReadState state) {
          results.emplace_back(state);
        },
        []() -> BatchFreeState { return BatchFreeState::BUSY; },
        std::chrono::milliseconds(15));
    ASSERT_EQ(results.size(), 1u);
    EXPECT_EQ(results[0], EmbeddingReadState::UNSAFE);
  }

  // Case 4: Rejected submit frees once and fails every task without crashing.
  {
    SCOPED_TRACE("rejected_submit");
    int32_t free_calls = 0;
    std::vector<EmbeddingReadState> results;
    wait_for_reads(
        /*task_count=*/2,
        /*submitted=*/false,
        [](size_t /*unused*/) -> std::optional<State> {
          ADD_FAILURE() << "query_task must not run for rejected submit";
          return std::nullopt;
        },
        [&](size_t /*unused*/, EmbeddingReadState state) {
          results.emplace_back(state);
        },
        [&]() -> BatchFreeState {
          ++free_calls;
          return BatchFreeState::FREED;
        },
        std::chrono::milliseconds(100));
    EXPECT_EQ(free_calls, 1);
    ASSERT_EQ(results.size(), 2u);
    EXPECT_EQ(results[0], EmbeddingReadState::FAILED);
    EXPECT_EQ(results[1], EmbeddingReadState::FAILED);
  }
}

TEST(MooncakeEmbeddingTransferTest, RegisteredStayPinnedWhileTransferLives) {
  if (Platform::device_count() < 1) {
    GTEST_SKIP()
        << "An accelerator is required to initialize the transfer engine.";
  }
  auto& core = MooncakeTransferEngineCore::get_instance();
  ScopeGuard shutdown([&core] { core.shutdown(); });
  const torch::Device device(Platform::type_torch(), /*device_index=*/0);
  auto transfer = MooncakeEmbeddingTransfer::open(/*listen_port=*/0, device);
  ASSERT_TRUE(transfer);
  auto slab = torch::empty({1024}, torch::dtype(torch::kUInt8).device(device));
  c10::weak_intrusive_ptr<c10::TensorImpl> storage(slab.getIntrusivePtr());
  auto registration = transfer->register_memory(slab);
  ASSERT_EQ(registration.error_code, 0);
  ASSERT_TRUE(registration.owner);

  // Peers may write into registered storage, so it outlives the slab tensor
  // until the transfer and every registration owner are gone.
  slab.reset();
  transfer.reset();
  EXPECT_FALSE(storage.expired());
  registration.owner.reset();
  EXPECT_TRUE(storage.expired());
}

TEST(MooncakeEmbeddingTransferTest, DISABLED_ReadBatchEncoderPeerProcess) {
  const int cmd_fd = std::atoi(std::getenv(kRoleCmdFdEnv));
  const int status_fd = std::atoi(std::getenv(kRoleStatusFdEnv));
  const int32_t device_index = std::atoi(std::getenv(kRoleDeviceEnv));
  const auto listen_port =
      static_cast<uint16_t>(std::atoi(std::getenv(kRolePortEnv)));
  const auto seed = static_cast<uint8_t>(std::atoi(std::getenv(kRoleSeedEnv)));

  Device dev(device_index);
  dev.set_device();
  dev.init_device_context();
  const torch::Device torch_dev = dev.unwrap();

  auto transfer = MooncakeEmbeddingTransfer::open(listen_port, torch_dev);
  CHECK(transfer != nullptr)
      << "Encoder MooncakeEmbeddingTransfer::open failed";
  auto pool = std::make_shared<RegisteredSlabPool>(
      MooncakeEmbeddingTransfer::build_slab_options(
          transfer, /*capacity_bytes=*/32 * 1024 * 1024, torch_dev));

  const int64_t full_bytes = kFullRows * kRowBytes;
  const int64_t odd_bytes = kOddRows * kRowBytes;
  auto allocs = pool->allocate({full_bytes, odd_bytes});
  CHECK(allocs.has_value() && allocs->size() == 2u);

  torch::Tensor full_dev = (*allocs)[0]->tensor(
      {full_bytes}, torch::dtype(torch::kUInt8).device(torch_dev));
  torch::Tensor odd_dev = (*allocs)[1]->tensor(
      {odd_bytes}, torch::dtype(torch::kUInt8).device(torch_dev));
  full_dev.copy_(make_pattern_bytes(full_bytes, seed), /*non_blocking=*/false);
  odd_dev.copy_(make_pattern_bytes(odd_bytes, static_cast<uint8_t>(seed + 1)),
                /*non_blocking=*/false);
  CHECK_EQ(dev.synchronize_default_stream(), 0);

  EncoderInfo info{};
  CHECK_LT(transfer->endpoint().size(), sizeof(info.endpoint));
  std::memcpy(info.endpoint,
              transfer->endpoint().c_str(),
              transfer->endpoint().size() + 1);
  info.full_tensor = TensorDesc{.address = (*allocs)[0]->address(),
                                .nbytes = static_cast<uint64_t>(full_bytes),
                                .rows = kFullRows,
                                .seed = seed};
  info.odd_tensor = TensorDesc{.address = (*allocs)[1]->address(),
                               .nbytes = static_cast<uint64_t>(odd_bytes),
                               .rows = kOddRows,
                               .seed = static_cast<uint8_t>(seed + 1)};

  CHECK(write_all(status_fd, &info, sizeof(info)));
  int32_t stop_signal = 0;
  (void)read_all(cmd_fd, &stop_signal, sizeof(stop_signal));
  MooncakeTransferEngineCore::get_instance().shutdown();
  _exit(0);
}

TEST(MooncakeEmbeddingTransferTest, DISABLED_ReadBatchReaderPeerProcess) {
  const int cmd_fd = std::atoi(std::getenv(kRoleCmdFdEnv));
  const int status_fd = std::atoi(std::getenv(kRoleStatusFdEnv));
  const int32_t device_index = std::atoi(std::getenv(kRoleDeviceEnv));
  const auto listen_port =
      static_cast<uint16_t>(std::atoi(std::getenv(kRolePortEnv)));
  const auto rank = static_cast<uint32_t>(std::atoi(std::getenv(kRoleRankEnv)));
  const auto world =
      static_cast<uint32_t>(std::atoi(std::getenv(kRoleWorldEnv)));

  Device dev(device_index);
  dev.set_device();
  dev.init_device_context();
  const torch::Device torch_dev = dev.unwrap();

  auto transfer = MooncakeEmbeddingTransfer::open(listen_port, torch_dev);
  CHECK(transfer != nullptr) << "Reader MooncakeEmbeddingTransfer::open failed";
  auto pool = std::make_shared<RegisteredSlabPool>(
      MooncakeEmbeddingTransfer::build_slab_options(
          transfer, /*capacity_bytes=*/32 * 1024 * 1024, torch_dev));

  uint8_t ready = 1;
  CHECK(write_all(status_fd, &ready, sizeof(ready)));

  while (true) {
    ReaderRequest req{};
    if (!read_all(cmd_fd, &req, sizeof(req))) {
      break;
    }
    if (req.cmd == ReaderCommand::STOP) {
      break;
    }
    ReaderReply reply{};
    const std::string endpoint(req.encoder.endpoint);

    if (req.cmd == ReaderCommand::READ_FULL_AND_PROBE_UNREG ||
        req.cmd == ReaderCommand::READ_AFTER_RECONNECT) {
      const int64_t full_bytes =
          static_cast<int64_t>(req.encoder.full_tensor.nbytes);
      const int64_t odd_bytes =
          static_cast<int64_t>(req.encoder.odd_tensor.nbytes);
      auto allocs = pool->allocate({full_bytes, odd_bytes});
      CHECK(allocs.has_value());
      torch::Tensor dst_full = (*allocs)[0]->tensor(
          {full_bytes}, torch::dtype(torch::kUInt8).device(torch_dev));
      torch::Tensor dst_odd = (*allocs)[1]->tensor(
          {odd_bytes}, torch::dtype(torch::kUInt8).device(torch_dev));

      std::vector<EmbeddingRead> batch;
      batch.reserve(2);
      batch.emplace_back(
          EmbeddingRead{.endpoint = endpoint,
                        .remote_address = req.encoder.full_tensor.address,
                        .length = req.encoder.full_tensor.nbytes,
                        .destination = dst_full,
                        .destination_offset = 0});
      batch.emplace_back(
          EmbeddingRead{.endpoint = endpoint,
                        .remote_address = req.encoder.odd_tensor.address,
                        .length = req.encoder.odd_tensor.nbytes,
                        .destination = dst_odd,
                        .destination_offset = 0});

      bool all_ok = true;
      double sum_us = 0.0;
      double max_us = 0.0;
      const int32_t total_iters = req.rounds + 1;
      for (int32_t iter = 0; iter < total_iters; ++iter) {
        dst_full.zero_();
        dst_odd.zero_();
        CHECK_EQ(dev.synchronize_default_stream(), 0);

        std::array<EmbeddingReadState, 2> states{EmbeddingReadState::FAILED,
                                                 EmbeddingReadState::FAILED};
        const auto t0 = std::chrono::steady_clock::now();
        transfer->read_batch(batch, [&](size_t idx, EmbeddingReadState state) {
          states[idx] = state;
        });
        const auto t1 = std::chrono::steady_clock::now();
        const double us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (states[0] != EmbeddingReadState::SUCCEEDED ||
            states[1] != EmbeddingReadState::SUCCEEDED) {
          all_ok = false;
          reply.read_state = static_cast<int32_t>(
              states[0] != EmbeddingReadState::SUCCEEDED ? states[0]
                                                         : states[1]);
          break;
        }
        if (iter > 0) {
          sum_us += us;
          max_us = std::max(max_us, us);
        }
      }
      if (all_ok) {
        CHECK_EQ(dev.synchronize_default_stream(), 0);
        const torch::Tensor ref_full =
            make_pattern_bytes(full_bytes, req.encoder.full_tensor.seed);
        const torch::Tensor ref_odd =
            make_pattern_bytes(odd_bytes, req.encoder.odd_tensor.seed);
        all_ok = torch::equal(dst_full.cpu(), ref_full) &&
                 torch::equal(dst_odd.cpu(), ref_odd);
        reply.read_state = static_cast<int32_t>(EmbeddingReadState::SUCCEEDED);
        reply.total_bytes =
            req.encoder.full_tensor.nbytes + req.encoder.odd_tensor.nbytes;
        reply.avg_us = sum_us / static_cast<double>(req.rounds);
        reply.max_us = max_us;
      }

      if (req.cmd == ReaderCommand::READ_FULL_AND_PROBE_UNREG && all_ok) {
        torch::Tensor unreg = torch::zeros(
            {odd_bytes}, torch::dtype(torch::kUInt8).device(torch_dev));
        CHECK_EQ(dev.synchronize_default_stream(), 0);
        EmbeddingReadState unreg_state = EmbeddingReadState::FAILED;
        const std::array<EmbeddingRead, 1> probe{
            EmbeddingRead{.endpoint = endpoint,
                          .remote_address = req.encoder.odd_tensor.address,
                          .length = req.encoder.odd_tensor.nbytes,
                          .destination = unreg,
                          .destination_offset = 0}};
        transfer->read_batch(
            probe,
            [&](size_t /*unused*/, EmbeddingReadState s) { unreg_state = s; });
        if (unreg_state == EmbeddingReadState::SUCCEEDED) {
          CHECK_EQ(dev.synchronize_default_stream(), 0);
          const torch::Tensor ref_odd =
              make_pattern_bytes(odd_bytes, req.encoder.odd_tensor.seed);
          reply.unregistered_ok = torch::equal(unreg.cpu(), ref_odd) ? 1 : 0;
        }
      }
      reply.ok = all_ok ? 1 : 0;
    } else if (req.cmd == ReaderCommand::READ_SHARD_CONCURRENT) {
      const EmbeddingShardLayout full_layout = embedding_shard_layout(
          req.encoder.full_tensor.rows, kRowBytes, rank, world);
      const EmbeddingShardLayout odd_layout = embedding_shard_layout(
          req.encoder.odd_tensor.rows, kRowBytes, rank, world);
      auto allocs = pool->allocate({std::max<int64_t>(full_layout.length, 64),
                                    std::max<int64_t>(odd_layout.length, 64)});
      CHECK(allocs.has_value());
      torch::Tensor dst_full =
          (*allocs)[0]->tensor({std::max<int64_t>(full_layout.length, 64)},
                               torch::dtype(torch::kUInt8).device(torch_dev));
      torch::Tensor dst_odd =
          (*allocs)[1]->tensor({std::max<int64_t>(odd_layout.length, 64)},
                               torch::dtype(torch::kUInt8).device(torch_dev));

      std::vector<EmbeddingRead> batch;
      batch.reserve(2);
      batch.emplace_back(EmbeddingRead{
          .endpoint = endpoint,
          .remote_address = req.encoder.full_tensor.address +
                            static_cast<uint64_t>(full_layout.source_offset),
          .length = static_cast<uint64_t>(full_layout.length),
          .destination = dst_full,
          .destination_offset = 0});
      batch.emplace_back(EmbeddingRead{
          .endpoint = endpoint,
          .remote_address = req.encoder.odd_tensor.address +
                            static_cast<uint64_t>(odd_layout.source_offset),
          .length = static_cast<uint64_t>(odd_layout.length),
          .destination = dst_odd,
          .destination_offset = 0});

      bool all_ok = true;
      double sum_us = 0.0;
      double max_us = 0.0;
      const int32_t total_iters = req.rounds + 1;
      for (int32_t iter = 0; iter < total_iters; ++iter) {
        std::array<EmbeddingReadState, 2> states{EmbeddingReadState::FAILED,
                                                 EmbeddingReadState::FAILED};
        const auto t0 = std::chrono::steady_clock::now();
        transfer->read_batch(batch, [&](size_t idx, EmbeddingReadState state) {
          states[idx] = state;
        });
        const auto t1 = std::chrono::steady_clock::now();
        const double us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        if (states[0] != EmbeddingReadState::SUCCEEDED ||
            states[1] != EmbeddingReadState::SUCCEEDED) {
          all_ok = false;
          break;
        }
        if (iter > 0) {
          sum_us += us;
          max_us = std::max(max_us, us);
        }
      }
      if (all_ok) {
        CHECK_EQ(dev.synchronize_default_stream(), 0);
        const torch::Tensor ref_full = make_pattern_bytes(
            static_cast<int64_t>(req.encoder.full_tensor.nbytes),
            req.encoder.full_tensor.seed);
        const torch::Tensor ref_odd = make_pattern_bytes(
            static_cast<int64_t>(req.encoder.odd_tensor.nbytes),
            req.encoder.odd_tensor.seed);
        const bool full_match =
            full_layout.length == 0 ||
            torch::equal(
                dst_full.cpu().slice(0, 0, full_layout.length),
                ref_full.slice(0,
                               full_layout.source_offset,
                               full_layout.source_offset + full_layout.length));
        const bool odd_match =
            odd_layout.length == 0 ||
            torch::equal(
                dst_odd.cpu().slice(0, 0, odd_layout.length),
                ref_odd.slice(0,
                              odd_layout.source_offset,
                              odd_layout.source_offset + odd_layout.length));
        all_ok = full_match && odd_match;
        reply.total_bytes =
            static_cast<uint64_t>(full_layout.length + odd_layout.length);
        reply.avg_us = sum_us / static_cast<double>(req.rounds);
        reply.max_us = max_us;
        reply.read_state = static_cast<int32_t>(EmbeddingReadState::SUCCEEDED);
      }
      reply.ok = all_ok ? 1 : 0;
    } else if (req.cmd == ReaderCommand::READ_EXPECT_FAIL) {
      const int64_t odd_bytes =
          static_cast<int64_t>(req.encoder.odd_tensor.nbytes);
      auto allocs = pool->allocate({odd_bytes});
      CHECK(allocs.has_value());
      torch::Tensor dst_odd = (*allocs)[0]->tensor(
          {odd_bytes}, torch::dtype(torch::kUInt8).device(torch_dev));
      EmbeddingReadState state = EmbeddingReadState::SUCCEEDED;
      const std::array<EmbeddingRead, 1> batch{
          EmbeddingRead{.endpoint = endpoint,
                        .remote_address = req.encoder.odd_tensor.address,
                        .length = req.encoder.odd_tensor.nbytes,
                        .destination = dst_odd,
                        .destination_offset = 0}};
      const auto t0 = std::chrono::steady_clock::now();
      transfer->read_batch(
          batch, [&](size_t /*unused*/, EmbeddingReadState s) { state = s; });
      const auto t1 = std::chrono::steady_clock::now();
      reply.avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
      reply.read_state = static_cast<int32_t>(state);
      reply.ok = (state != EmbeddingReadState::SUCCEEDED) ? 1 : 0;
    }

    CHECK(write_all(status_fd, &reply, sizeof(reply)));
  }

  MooncakeTransferEngineCore::get_instance().shutdown();
  _exit(0);
}

TEST(MooncakeEmbeddingTransferTest,
     ReadBatchSingleAndConcurrentMultiRankAndDisconnectRecovery) {
  const int32_t device_count = Platform::device_count();
  if (device_count < 2) {
    GTEST_SKIP() << "At least 2 NPU devices are required for read_batch E2E.";
  }
  const int32_t p_count = std::min<int32_t>(device_count - 1, 8);
  const int32_t total_procs = 1 + p_count;

  // Reserve disjoint listen ports and HCCL port ranges per process.
  std::vector<std::unique_ptr<xllm::tests::ScopedPortRange>> rpc_ports;
  std::vector<std::unique_ptr<xllm::tests::ScopedPortRange>> hccl_ports;
  std::vector<std::unique_ptr<xllm::tests::ScopedPortRange>> npu_ports;
  rpc_ports.reserve(total_procs);
  hccl_ports.reserve(total_procs);
  npu_ports.reserve(total_procs);
  for (int32_t i = 0; i < total_procs; ++i) {
    rpc_ports.emplace_back(std::make_unique<xllm::tests::ScopedPortRange>(1));
    hccl_ports.emplace_back(std::make_unique<xllm::tests::ScopedPortRange>(64));
    npu_ports.emplace_back(std::make_unique<xllm::tests::ScopedPortRange>(16));
  }

  const int32_t encoder_port = rpc_ports[0]->release();
  const int32_t encoder_hccl_port = hccl_ports[0]->release();
  const int32_t encoder_npu_port = npu_ports[0]->release();

  ChildProcess encoder = spawn_peer(
      "--gtest_filter=MooncakeEmbeddingTransferTest."
      "DISABLED_ReadBatchEncoderPeerProcess",
      /*device_index=*/0,
      encoder_port,
      encoder_hccl_port,
      encoder_npu_port,
      /*rank=*/0,
      /*world_size=*/1,
      /*seed=*/11);
  ScopeGuard encoder_guard([&] { encoder.cleanup(/*force_kill=*/true); });

  std::vector<ChildProcess> readers;
  readers.reserve(p_count);
  for (int32_t r = 0; r < p_count; ++r) {
    readers.emplace_back(
        spawn_peer("--gtest_filter=MooncakeEmbeddingTransferTest."
                   "DISABLED_ReadBatchReaderPeerProcess",
                   /*device_index=*/r + 1,
                   rpc_ports[r + 1]->release(),
                   hccl_ports[r + 1]->release(),
                   npu_ports[r + 1]->release(),
                   /*rank=*/r,
                   /*world_size=*/p_count,
                   /*seed=*/0));
  }
  ScopeGuard readers_guard([&] {
    for (ChildProcess& reader : readers) {
      reader.cleanup(/*force_kill=*/true);
    }
  });

  EncoderInfo enc_info{};
  ASSERT_TRUE(read_all(encoder.from_child_fd, &enc_info, sizeof(enc_info)));
  LOG(INFO) << "[Step1] Encoder ready at " << enc_info.endpoint
            << " full_bytes=" << enc_info.full_tensor.nbytes
            << " odd_bytes=" << enc_info.odd_tensor.nbytes;

  for (int32_t r = 0; r < p_count; ++r) {
    uint8_t ready = 0;
    ASSERT_TRUE(read_all(readers[r].from_child_fd, &ready, sizeof(ready)));
    ASSERT_EQ(ready, 1u);
  }

  // Phase 1: 1P full read + unregistered destination probe.
  {
    ReaderRequest req{.cmd = ReaderCommand::READ_FULL_AND_PROBE_UNREG,
                      .encoder = enc_info,
                      .rounds = kBenchRounds};
    ASSERT_TRUE(write_all(readers[0].to_child_fd, &req, sizeof(req)));
    ReaderReply reply{};
    ASSERT_TRUE(read_all(readers[0].from_child_fd, &reply, sizeof(reply)));
    ASSERT_EQ(reply.ok, 1) << "1P full read failed, state=" << reply.read_state;
    const double bw_gbps =
        (static_cast<double>(reply.total_bytes) / 1e9) / (reply.avg_us / 1e6);
    LOG(INFO) << "[Step1][1P Full] bytes=" << reply.total_bytes
              << " avg_us=" << reply.avg_us << " max_us=" << reply.max_us
              << " bw_GBps=" << bw_gbps
              << " unregistered_dst_ok=" << reply.unregistered_ok;
  }

  // Phase 2: p_count (up to 8) P ranks concurrently reading offsets from 1 E
  // die.
  {
    ReaderRequest req{.cmd = ReaderCommand::READ_SHARD_CONCURRENT,
                      .encoder = enc_info,
                      .rounds = kBenchRounds};
    const auto wall_t0 = std::chrono::steady_clock::now();
    for (int32_t r = 0; r < p_count; ++r) {
      ASSERT_TRUE(write_all(readers[r].to_child_fd, &req, sizeof(req)));
    }
    uint64_t agg_bytes = 0;
    double max_avg_us = 0.0;
    double worst_us = 0.0;
    for (int32_t r = 0; r < p_count; ++r) {
      ReaderReply reply{};
      ASSERT_TRUE(read_all(readers[r].from_child_fd, &reply, sizeof(reply)));
      ASSERT_EQ(reply.ok, 1) << "Concurrent shard read failed on rank " << r;
      agg_bytes += reply.total_bytes;
      max_avg_us = std::max(max_avg_us, reply.avg_us);
      worst_us = std::max(worst_us, reply.max_us);
    }
    const auto wall_t1 = std::chrono::steady_clock::now();
    const double wall_per_round_us =
        std::chrono::duration<double, std::micro>(wall_t1 - wall_t0).count() /
        static_cast<double>(kBenchRounds + 1);
    const double agg_bw_gbps =
        (static_cast<double>(agg_bytes) / 1e9) / (max_avg_us / 1e6);
    LOG(INFO) << "[Step1][" << p_count
              << "P Concurrent] agg_bytes=" << agg_bytes
              << " max_rank_avg_us=" << max_avg_us << " worst_us=" << worst_us
              << " wall_per_round_us=" << wall_per_round_us
              << " agg_bw_GBps=" << agg_bw_gbps;
  }

  // Phase 3: Disconnect (SIGKILL E) + restart on same listen port + recovery.
  {
    encoder.cleanup(/*force_kill=*/true);
    ReaderReply fail_reply{};
    for (int32_t attempt = 0; attempt < 6; ++attempt) {
      if (attempt > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
      }
      ReaderRequest fail_req{.cmd = ReaderCommand::READ_EXPECT_FAIL,
                             .encoder = enc_info,
                             .rounds = 1};
      ASSERT_TRUE(
          write_all(readers[0].to_child_fd, &fail_req, sizeof(fail_req)));
      ASSERT_TRUE(
          read_all(readers[0].from_child_fd, &fail_reply, sizeof(fail_reply)));
      LOG(INFO) << "[Step1][Disconnect attempt " << attempt
                << "] ok=" << fail_reply.ok
                << " state=" << fail_reply.read_state
                << " us=" << fail_reply.avg_us;
      if (fail_reply.ok == 1) {
        break;
      }
    }
    EXPECT_EQ(fail_reply.ok, 1)
        << "Read against killed encoder still succeeded, state="
        << fail_reply.read_state;
    LOG(INFO) << "[Step1][Disconnect] failed cleanly in " << fail_reply.avg_us
              << " us, state=" << fail_reply.read_state;

    // Restart Encoder on the same listen port and verify recovery with new
    // data.
    encoder = spawn_peer(
        "--gtest_filter=MooncakeEmbeddingTransferTest."
        "DISABLED_ReadBatchEncoderPeerProcess",
        /*device_index=*/0,
        encoder_port,
        encoder_hccl_port,
        encoder_npu_port,
        /*rank=*/0,
        /*world_size=*/1,
        /*seed=*/99);

    EncoderInfo new_enc_info{};
    ASSERT_TRUE(
        read_all(encoder.from_child_fd, &new_enc_info, sizeof(new_enc_info)));
    LOG(INFO) << "[Step1][Restart] old_endpoint=" << enc_info.endpoint
              << " new_endpoint=" << new_enc_info.endpoint;

    ReaderRequest recover_req{.cmd = ReaderCommand::READ_AFTER_RECONNECT,
                              .encoder = new_enc_info,
                              .rounds = 3};
    ASSERT_TRUE(
        write_all(readers[0].to_child_fd, &recover_req, sizeof(recover_req)));
    ReaderReply recover_reply{};
    ASSERT_TRUE(read_all(
        readers[0].from_child_fd, &recover_reply, sizeof(recover_reply)));
    ASSERT_EQ(recover_reply.ok, 1)
        << "Read after encoder restart failed, state="
        << recover_reply.read_state;
    LOG(INFO) << "[Step1][Recovery] succeeded avg_us=" << recover_reply.avg_us
              << " bytes=" << recover_reply.total_bytes;
  }

  // Graceful shutdown of all peers.
  ReaderRequest stop_req{.cmd = ReaderCommand::STOP};
  for (int32_t r = 0; r < p_count; ++r) {
    (void)write_all(readers[r].to_child_fd, &stop_req, sizeof(stop_req));
    readers[r].cleanup(/*force_kill=*/false);
  }
  readers_guard.dismiss();
  int32_t stop_sig = 1;
  (void)write_all(encoder.to_child_fd, &stop_sig, sizeof(stop_sig));
  encoder.cleanup(/*force_kill=*/false);
  encoder_guard.dismiss();
}

}  // namespace
}  // namespace xllm
