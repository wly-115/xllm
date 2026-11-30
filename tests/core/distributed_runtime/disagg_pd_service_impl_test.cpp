/* Copyright 2026 The xLLM Authors. All Rights Reserved.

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

#include "core/distributed_runtime/disagg_pd_service_impl.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/common/etcd_client.h"
#include "core/common/macros.h"
#include "core/distributed_runtime/disagg_pd_service.h"
#include "core/distributed_runtime/pd_ooc_service.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/xgrammar_machine.h"
#include "core/scheduler/disagg_pd_scheduler.h"
#include "core/scheduler/pd_ooc_scheduler.h"
#include "distributed_runtime/engine.h"
#include "framework/block/block_manager_pool.h"
#include "framework/model/model_args.h"
#include "framework/tokenizer/tokenizer.h"

namespace xllm {
namespace {

class FakeTokenizer final : public Tokenizer {
 public:
  // A zero vocabulary makes JsonObjectGrammar::create_from_tokenizer fail
  // deterministically ("requires a non-empty tokenizer vocabulary").
  explicit FakeTokenizer(size_t vocab_size = 14) : vocab_size_(vocab_size) {}

  bool encode(const std::string_view& /*text*/,
              std::vector<int32_t>* /*ids*/,
              bool /*add_special_tokens*/) const override {
    NOT_IMPLEMENTED();
  }

  std::string decode(const Slice<int32_t>& ids,
                     bool /*skip_special_tokens*/) const override {
    std::string text;
    for (int32_t id : ids) {
      text += std::to_string(id);
    }
    return text;
  }

  std::optional<int32_t> token_to_id(
      const std::string_view& /*token*/) const override {
    NOT_IMPLEMENTED();
  }

  size_t vocab_size() const override { return vocab_size_; }

  std::string id_to_token(int32_t id) const override {
    static const std::vector<std::string> pieces = {"{",
                                                    "}",
                                                    "A",
                                                    "B",
                                                    "stop",
                                                    "",
                                                    "yes",
                                                    "",
                                                    "x",
                                                    "<",
                                                    "/",
                                                    "think",
                                                    ">",
                                                    "\n"};
    return id >= 0 && id < static_cast<int32_t>(pieces.size()) ? pieces[id]
                                                               : "";
  }

  bool get_constraint_vocab(std::vector<std::string>* pieces) const override {
    if (vocab_size_ == 0) {
      return false;
    }
    *pieces = {"{",
               "}",
               "A",
               "B",
               "stop",
               "",
               "yes",
               "",
               "x",
               "<",
               "/",
               "think",
               ">",
               "\n"};
    return true;
  }

  std::unique_ptr<Tokenizer> clone() const override {
    return std::make_unique<FakeTokenizer>(vocab_size_);
  }

 private:
  size_t vocab_size_;
};

// Minimal engine for the decode admission path: the failure classes under
// test return before any forward or tokenizer access, so every override is
// either a small stub or unreachable.
class FakeEngine final : public Engine {
 public:
  FakeEngine(int32_t num_blocks, int32_t block_size) {
    BlockManagerPool::Options options;
    options.num_blocks(num_blocks)
        .block_size(block_size)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true);
    tokenizer_ = std::make_unique<FakeTokenizer>();
    model_args_.vocab_size(14).eos_token_id(4);
    block_manager_ = std::make_unique<BlockManagerPool>(options, /*dp_size=*/1);
  }

  // Replace the tokenizer after construction so a test can drive the
  // deterministic grammar-initialization failure path.
  void set_tokenizer(std::unique_ptr<Tokenizer> tokenizer) {
    tokenizer_ = std::move(tokenizer);
  }

  ForwardOutput step(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  void update_last_step_result(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  const Tokenizer* tokenizer() const override { return tokenizer_.get(); }

  BlockManagerPool* block_manager_pool() const override {
    return block_manager_.get();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  const TokenizerArgs& tokenizer_args() const override {
    static const TokenizerArgs args;
    return args;
  }

  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }

  bool init() override { return true; }

  bool link_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                    const std::vector<std::string>& /*addrs*/,
                    const std::vector<uint16_t>& /*ports*/,
                    int32_t /*src_dp_size*/,
                    int32_t /*src_kv_split_size*/) override {
    return true;
  }

  bool unlink_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                      const std::vector<std::string>& /*addrs*/,
                      const std::vector<uint16_t>& /*ports*/,
                      int32_t /*src_dp_size*/,
                      int32_t /*src_kv_split_size*/) override {
    return true;
  }

  bool pull_kv_blocks(
      int32_t /*src_dp_size*/,
      int32_t /*src_dp_rank*/,
      const std::vector<uint64_t>& /*src_cluster_ids*/,
      const std::vector<std::string>& /*src_addrs*/,
      int32_t /*dst_dp_rank*/,
      const std::vector<KVTransferMapping>& /*mappings*/) override {
    return true;
  }

 private:
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<BlockManagerPool> block_manager_;
  ModelArgs model_args_;
};

// Engine whose link_cluster records the executing thread and blocks until the
// test releases it, so the LinkInstance handler can be observed mid-flight on
// the offload pool. Used only by LinkInstanceRunsOnPthreadPool.
class CapturingEngine final : public Engine {
 public:
  CapturingEngine() {
    BlockManagerPool::Options options;
    options.num_blocks(8)
        .block_size(2)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true);
    tokenizer_ = std::make_unique<FakeTokenizer>();
    block_manager_ = std::make_unique<BlockManagerPool>(options, /*dp_size=*/1);
  }

  ForwardOutput step(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  void update_last_step_result(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  const Tokenizer* tokenizer() const override { return tokenizer_.get(); }

  BlockManagerPool* block_manager_pool() const override {
    return block_manager_.get();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  const TokenizerArgs& tokenizer_args() const override {
    static const TokenizerArgs args;
    return args;
  }

  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }

  bool init() override { return true; }

  bool link_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                    const std::vector<std::string>& /*addrs*/,
                    const std::vector<uint16_t>& /*ports*/,
                    int32_t /*src_dp_size*/,
                    int32_t /*src_kv_split_size*/) override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      link_thread_ = std::this_thread::get_id();
    }
    entered_.set_value();
    // Wait for the test to finish its assertions before returning, so the
    // pool worker stays on the handler stack across the thread-id checks.
    // The wait is bounded: if the scheduling test ever degrades to the inline
    // fallback path, the calling thread must not block forever inside
    // LinkInstance itself. Record whether the release actually fired so a
    // timeout (release() never set) surfaces as a test failure instead of a
    // silently-passing 30s stall that would mask a scheduling/deadlock
    // regression.
    const bool released =
        release_.get_future().wait_for(std::chrono::seconds(30)) ==
        std::future_status::ready;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      release_waited_ = !released;
    }
    return true;
  }

  bool unlink_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                      const std::vector<std::string>& /*addrs*/,
                      const std::vector<uint16_t>& /*ports*/,
                      int32_t /*src_dp_size*/,
                      int32_t /*src_kv_split_size*/) override {
    return true;
  }

  bool pull_kv_blocks(
      int32_t /*src_dp_size*/,
      int32_t /*src_dp_rank*/,
      const std::vector<uint64_t>& /*src_cluster_ids*/,
      const std::vector<std::string>& /*src_addrs*/,
      int32_t /*dst_dp_rank*/,
      const std::vector<KVTransferMapping>& /*mappings*/) override {
    return true;
  }

  std::thread::id link_thread() {
    std::lock_guard<std::mutex> lock(mutex_);
    return link_thread_;
  }

  // True when the bounded release wait hit the 30s deadline instead of being
  // woken by release().set_value() -- i.e. the test never released the
  // handler. Asserted false at the end of the scheduling test so a missing
  // release surfaces as a failure rather than a silent stall.
  bool release_waited() {
    std::lock_guard<std::mutex> lock(mutex_);
    return release_waited_;
  }

  std::promise<void>& entered() { return entered_; }
  std::promise<void>& release() { return release_; }

 private:
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<BlockManagerPool> block_manager_;
  ModelArgs model_args_;
  std::mutex mutex_;
  std::thread::id link_thread_;
  bool release_waited_ = false;
  std::promise<void> entered_;
  std::promise<void> release_;
};

// google::protobuf::Closure that unblocks a waiting test thread when the RPC
// handler Run()s it. DisaggPDService owns `done` via ClosureGuard and must
// Run() it exactly once. Also records the thread id on which Run() was
// invoked, so a test can assert that a follower's done was Run() on the
// leader's pool thread (async mirror) rather than on the caller thread
// (which would mean the follower blocked inline and self-completed).
class LatchingClosure final : public ::google::protobuf::Closure {
 public:
  void Run() override {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      run_thread_ = std::this_thread::get_id();
    }
    done_.set_value();
  }

  std::promise<void>& done() { return done_; }

  std::thread::id run_thread() {
    std::lock_guard<std::mutex> lock(mutex_);
    return run_thread_;
  }

 private:
  std::promise<void> done_;
  std::mutex mutex_;
  std::thread::id run_thread_{};
};

// Engine whose link_cluster records the executing thread of every call and
// returns immediately (no blocking handshake), so one service can drive many
// back-to-back LinkInstance RPCs across distinct pool worker slots. Used by
// LinkInstanceOffloadsAcrossPoolSlots to prove the offload does not regress
// when ThreadPool::schedule returns a non-zero queue index (the historical
// ==0 misjudgment that silently fell back to running on the brpc worker).
class RecordingEngine final : public Engine {
 public:
  RecordingEngine() {
    BlockManagerPool::Options options;
    options.num_blocks(8)
        .block_size(2)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true);
    tokenizer_ = std::make_unique<FakeTokenizer>();
    block_manager_ = std::make_unique<BlockManagerPool>(options, /*dp_size=*/1);
  }

  ForwardOutput step(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  void update_last_step_result(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  const Tokenizer* tokenizer() const override { return tokenizer_.get(); }

  BlockManagerPool* block_manager_pool() const override {
    return block_manager_.get();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  const TokenizerArgs& tokenizer_args() const override {
    static const TokenizerArgs args;
    return args;
  }

  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }

  bool init() override { return true; }

  bool link_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                    const std::vector<std::string>& /*addrs*/,
                    const std::vector<uint16_t>& /*ports*/,
                    int32_t /*src_dp_size*/,
                    int32_t /*src_kv_split_size*/) override {
    std::lock_guard<std::mutex> lock(mutex_);
    link_threads_.push_back(std::this_thread::get_id());
    return true;
  }

  bool unlink_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                      const std::vector<std::string>& /*addrs*/,
                      const std::vector<uint16_t>& /*ports*/,
                      int32_t /*src_dp_size*/,
                      int32_t /*src_kv_split_size*/) override {
    return true;
  }

  bool pull_kv_blocks(
      int32_t /*src_dp_size*/,
      int32_t /*src_dp_rank*/,
      const std::vector<uint64_t>& /*src_cluster_ids*/,
      const std::vector<std::string>& /*src_addrs*/,
      int32_t /*dst_dp_rank*/,
      const std::vector<KVTransferMapping>& /*mappings*/) override {
    return true;
  }

  std::vector<std::thread::id> link_threads() {
    std::lock_guard<std::mutex> lock(mutex_);
    return link_threads_;
  }

 private:
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<BlockManagerPool> block_manager_;
  ModelArgs model_args_;
  std::mutex mutex_;
  std::vector<std::thread::id> link_threads_;
};

// The service impl's constructor requires an initialized XServiceClient;
// expose the protected no-services constructor without starting the
// dispatch thread or the RPC server.
class TestDisaggPDScheduler final : public DisaggPDScheduler {
 public:
  TestDisaggPDScheduler(Engine* engine, const Options& options)
      : DisaggPDScheduler(engine, options, /*start_services=*/false) {}
};

class TestPDOOCScheduler final : public PDOOCScheduler {
 public:
  TestPDOOCScheduler(Engine* engine, const Options& options)
      : PDOOCScheduler(engine, options, /*start_services=*/false) {}

  // Supply the admitted reservation without starting background dispatch.
  void reserve(std::shared_ptr<Request> request) {
    const std::string request_id = request->request_id();
    std::lock_guard<std::mutex> lock(received_request_map_mutex_);
    received_request_map_.emplace(request_id, std::move(request));
  }
};

class TestDisaggPDServiceImpl final : public DisaggPDServiceImpl {
 public:
  TestDisaggPDServiceImpl(DisaggPDScheduler* scheduler, Engine* engine)
      : DisaggPDServiceImpl(scheduler, engine) {}
  using DisaggPDServiceImpl::generate_request;
};
// Restores a process-global config field on scope exit, so one test's
// toggles cannot leak into the next case.
template <typename T>
class ScopedConfigValue final {
 public:
  ScopedConfigValue(T& field, T value) : field_(field), previous_(field) {
    field_ = std::move(value);
  }
  ~ScopedConfigValue() { field_ = std::move(previous_); }
  ScopedConfigValue(const ScopedConfigValue&) = delete;
  ScopedConfigValue& operator=(const ScopedConfigValue&) = delete;

 private:
  T& field_;
  T previous_;
};

// Restores a process-global environment variable on scope exit, so one test's
// XLLM_LINK_INSTANCE_POOL_THREADS override cannot leak into the next case.
class ScopedEnv final {
 public:
  ScopedEnv(const std::string& key, const std::string& value) : key_(key) {
    const char* previous = std::getenv(key.c_str());
    previous_set_ = previous != nullptr;
    previous_value_ =
        previous != nullptr ? std::string(previous) : std::string();
    ::setenv(key_.c_str(), value.c_str(), /*overwrite=*/1);
  }
  ~ScopedEnv() {
    if (previous_set_) {
      ::setenv(key_.c_str(), previous_value_.c_str(), /*overwrite=*/1);
    } else {
      ::unsetenv(key_.c_str());
    }
  }
  ScopedEnv(const ScopedEnv&) = delete;
  ScopedEnv& operator=(const ScopedEnv&) = delete;

 private:
  std::string key_;
  bool previous_set_;
  std::string previous_value_;
};

}  // namespace

// Replace only registry I/O in this isolated executable, the same boundary
// pattern as xservice_client_test.cpp: DisaggPDServiceImpl's constructor
// requires an initialized XServiceClient, whose init() otherwise blocks on a
// reachable etcd master entry. These definitions satisfy EtcdClient's public
// boundary without pulling its production object, and no watch, registration
// or lookup performs any I/O.
EtcdClient::EtcdClient(const std::string& address, const std::string& space)
    : client_(address), etcd_addr_(address), etcd_namespace_prefix_(space) {}
EtcdClient::EtcdClient(const std::string& address,
                       const std::string&,
                       const std::string&,
                       const std::string& space)
    : EtcdClient(address, space) {}
EtcdClient::~EtcdClient() = default;
void EtcdClient::add_watch(const std::string&, Callback, bool) {}
void EtcdClient::remove_watch(const std::string&) {}
void EtcdClient::stop_watch() {}
bool EtcdClient::get_master_service(const std::string&, std::string* address) {
  *address = "127.0.0.1:9";
  return true;
}
bool EtcdClient::get_all_xservices(const std::string&,
                                   std::vector<std::string>*) {
  return false;
}
bool EtcdClient::register_instance(const std::string&,
                                   const std::string&,
                                   const int) {
  return true;
}
RegistrationLookupState EtcdClient::lookup_registration(const std::string&) {
  return RegistrationLookupState::kPresent;
}
bool EtcdClient::withdraw_registration(const std::string&) { return true; }

namespace {

class DisaggPDServiceImplTest : public ::testing::Test {
 protected:
  void SetUp() override {
    // Initialize the process-global client once: the constructor of the
    // service under test LOG(FATAL)s without it. The stubbed EtcdClient
    // boundary above makes init() succeed without a real registry, and the
    // admission failures under test never exercise the client further.
    static const bool xservice_initialized =
        XServiceClient::get_instance()->init("http://127.0.0.1:9",
                                             "disagg-pd-admission-test");
    ASSERT_TRUE(xservice_initialized);
  }
};

TEST_F(DisaggPDServiceImplTest, AutoReceivesBuiltinAndXGrammarConstraints) {
  ScopedConfigValue<std::string> backend_guard(
      ServiceConfig::get_instance().structured_output_backend(), "auto");
  ScopedConfigValue<std::string> capability_guard(
      ServiceConfig::get_instance().xgrammar_unavailable_reason(), "");
  ScopedConfigValue<bool> json_output_guard(
      ServiceConfig::get_instance().enable_json_object_output(),
      /*value=*/true);
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_pd_ooc(true)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest builtin;
  builtin.set_req_id("auto-builtin");
  builtin.set_prompt("prompt");
  builtin.add_prompt_tokens(1);
  builtin.set_n(1);
  builtin.set_best_of(1);
  builtin.set_max_tokens(16);
  builtin.set_max_context_len(64);
  builtin.set_seq_capacity(64);
  builtin.set_eos_token_id(4);
  builtin.set_offline(true);
  builtin.set_json_object(true);
  auto builtin_request = impl.generate_request(builtin);
  ASSERT_NE(builtin_request, nullptr);
  EXPECT_NE(dynamic_cast<const BuiltinJsonConstraintMachine*>(
                builtin_request->state().constraint_machine.get()),
            nullptr);

#if defined(USE_XGRAMMAR)
  std::string error;
  auto compiler = XGrammarCompiler::create(*engine.tokenizer(),
                                           engine.model_args(),
                                           /*cache_max_memory_bytes=*/0,
                                           error);
  ASSERT_NE(compiler, nullptr) << error;
  const GrammarSpec response_spec = {GrammarSpec::Type::REGEX, "AB", false};
  GrammarSpec effective_spec;
  ASSERT_NE(compiler->compile_thinking_response(
                response_spec, "</think>", effective_spec, error),
            nullptr)
      << error;

  proto::DisaggRequest xgrammar = builtin;
  xgrammar.set_req_id("auto-xgrammar");
  xgrammar.set_json_object(false);
  xgrammar.set_grammar_type(static_cast<int32_t>(effective_spec.type));
  xgrammar.set_grammar_source(effective_spec.source);
  auto xgrammar_request = impl.generate_request(xgrammar);
  ASSERT_NE(xgrammar_request, nullptr);
  auto machine = std::dynamic_pointer_cast<XGrammarConstraintMachine>(
      xgrammar_request->state().constraint_machine);
  ASSERT_NE(machine, nullptr);
  EXPECT_EQ(xgrammar_request->state().xgrammar_spec.type,
            GrammarSpec::Type::EBNF);
  EXPECT_EQ(xgrammar_request->state().xgrammar_spec.source,
            effective_spec.source);

  const std::vector<int32_t> history = {
      8, 9, 10, 11, 12, 13, 2};  // thinking + marker + separator + "A"
  ConstraintState state = machine->replay(history, /*reasoning_phase=*/false);
  ASSERT_TRUE(machine->is_valid(state));
  EXPECT_FALSE(machine->is_complete(state));
  EXPECT_TRUE(machine->can_accept(state, /*token_id=*/3));   // "B"
  EXPECT_FALSE(machine->can_accept(state, /*token_id=*/0));  // "{"
  ASSERT_TRUE(machine->advance(state, /*token_id=*/3, HaltPolicy::RESPECT));
  EXPECT_TRUE(machine->is_complete(state));
#endif
}

TEST_F(DisaggPDServiceImplTest, AutoRejectsXGrammarWhenCapabilityUnavailable) {
  ScopedConfigValue<std::string> backend_guard(
      ServiceConfig::get_instance().structured_output_backend(), "auto");
  ScopedConfigValue<std::string> capability_guard(
      ServiceConfig::get_instance().xgrammar_unavailable_reason(),
      "unsupported native topology");
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_pd_ooc(true)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest request;
  request.set_req_id("auto-unavailable");
  request.set_prompt("prompt");
  request.add_prompt_tokens(1);
  request.set_n(1);
  request.set_best_of(1);
  request.set_max_tokens(16);
  request.set_max_context_len(64);
  request.set_seq_capacity(64);
  request.set_eos_token_id(4);
  request.set_offline(true);
  request.set_grammar_type(static_cast<int32_t>(GrammarSpec::Type::REGEX));
  request.set_grammar_source("A");
  bool constraint_rejected = false;
  EXPECT_EQ(impl.generate_request(request, &constraint_rejected), nullptr);
  EXPECT_TRUE(constraint_rejected);
}

TEST_F(DisaggPDServiceImplTest,
       BuiltinJsonFlagMismatchIsPermanentButOriginalDisabledIsUnconstrained) {
  ScopedConfigValue<std::string> backend_guard(
      ServiceConfig::get_instance().structured_output_backend(), "auto");
  ScopedConfigValue<bool> json_output_guard(
      ServiceConfig::get_instance().enable_json_object_output(),
      /*value=*/false);
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_pd_ooc(true)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  TestDisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest migrated;
  migrated.set_req_id("prefill-enabled-decode-disabled");
  migrated.set_prompt("prompt");
  migrated.add_prompt_tokens(1);
  migrated.set_n(1);
  migrated.set_best_of(1);
  migrated.set_max_tokens(16);
  migrated.set_max_context_len(64);
  migrated.set_seq_capacity(64);
  migrated.set_eos_token_id(4);
  migrated.set_offline(true);
  // A true transported flag proves prefill admitted a constrained request.
  migrated.set_json_object(true);
  proto::DisaggRequests requests;
  *requests.add_reqs() = migrated;
  proto::DisaggResponses responses;
  impl.decode_recv_new_requests(&requests, &responses);
  ASSERT_EQ(responses.resps_size(), 1);
  EXPECT_EQ(responses.resps(0).status_code(),
            kDecodeConstraintRejectedStatusCode)
      << "dropping a migrated builtin constraint must be permanently rejected";

  proto::DisaggRequest originally_disabled = migrated;
  originally_disabled.set_req_id("originally-disabled");
  originally_disabled.set_json_object(false);
  bool constraint_rejected = false;
  auto accepted =
      impl.generate_request(originally_disabled, &constraint_rejected);
  ASSERT_NE(accepted, nullptr);
  EXPECT_FALSE(constraint_rejected);
  EXPECT_EQ(accepted->state().constraint_machine, nullptr);
  EXPECT_FALSE(accepted->state().sampling_param.json_object);
}

TEST_F(DisaggPDServiceImplTest, AdmissionFailureStatusMatchesFailureClass) {
  // 422 (kDecodeConstraintRejectedStatusCode) makes the prefill scheduler
  // release the request's KV blocks as unreconcilable; before the fix every
  // nullptr from generate_request with a grammar_source present was reported
  // as 422, so unrelated failures (best_of without prefix cache, invalid VLM
  // metadata) were misdiagnosed as permanent constraint rejections. The
  // status must now follow the actual failure class.
  struct Case final {
    std::string name;
    bool best_of_without_prefix_cache;
    bool with_grammar_source;
    bool xgrammar_backend;
    int32_t expected_status;
  };
  const std::vector<Case> cases = {
      {"best_of>1 without prefix cache and a grammar stays a generic error",
       /*best_of_without_prefix_cache=*/true,
       /*with_grammar_source=*/true,
       /*xgrammar_backend=*/false,
       /*expected_status=*/500},
      {"constraint rebuild failure stays permanent",
       /*best_of_without_prefix_cache=*/false,
       /*with_grammar_source=*/true,
       /*xgrammar_backend=*/false,
       /*expected_status=*/kDecodeConstraintRejectedStatusCode},
      {"best_of>1 without prefix cache and no grammar stays a generic error",
       /*best_of_without_prefix_cache=*/true,
       /*with_grammar_source=*/false,
       /*xgrammar_backend=*/false,
       /*expected_status=*/500},
  };

  for (const Case& c : cases) {
    SCOPED_TRACE(c.name);
    FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
    DisaggPDScheduler::Options options;
    options.enable_pd_ooc(true)
        .enable_disagg_pd(true)
        .enable_schedule_overlap(false)
        .instance_role(InstanceRole::PREFILL)
        .max_tokens_per_batch(32)
        .max_seqs_per_batch(4)
        .max_tokens_per_chunk_for_prefill(32)
        .dp_size(1);
    TestDisaggPDScheduler scheduler(&engine, options);
    DisaggPDServiceImpl impl(&scheduler, &engine);

    // The best_of path requires the decode-side prefix cache to be off; the
    // constraint path requires the xgrammar backend to reject the spec (a
    // disabled backend in USE_XGRAMMAR builds, the #else branch otherwise).
    ScopedConfigValue<bool> prefix_cache_guard(
        KVCacheConfig::get_instance().enable_prefix_cache(),
        !c.best_of_without_prefix_cache);
    ScopedConfigValue<std::string> backend_guard(
        ServiceConfig::get_instance().structured_output_backend(),
        c.xgrammar_backend ? "xgrammar" : "builtin");

    proto::DisaggRequests requests;
    proto::DisaggRequest* req = requests.add_reqs();
    req->set_req_id("disagg-pd-admission-failure");
    req->set_prompt("prompt");
    req->set_n(1);
    req->set_best_of(c.best_of_without_prefix_cache ? 2 : 1);
    req->set_max_tokens(16);
    req->set_max_context_len(64);
    req->set_seq_capacity(64);
    req->set_offline(true);
    if (c.with_grammar_source) {
      req->set_grammar_type(
          static_cast<int32_t>(GrammarSpec::Type::JSON_SCHEMA));
      req->set_grammar_source(R"({"type":"object"})");
      req->set_grammar_strict(true);
    }

    proto::DisaggResponses responses;
    impl.decode_recv_new_requests(&requests, &responses);
    ASSERT_EQ(responses.resps_size(), 1);
    EXPECT_EQ(responses.resps(0).req_id(), req->req_id());
    EXPECT_EQ(responses.resps(0).status_code(), c.expected_status);
  }
}

// Regression for the qwen-long D crash-loop: fix2 offloaded LinkInstance to a
// bthread (fcontext coroutine), where the blocking SemiFuture::get() inside
// LLMEngine::link_cluster lets folly MemoryIdler introspect the stack via
// pthread_getattr_np(pthread_self()). pthread_self() returns the host worker
// pthread while the live SP is on the fcontext stack, so munmap of "idle" pages
// corrupted the coroutine stack and SIGSEGV'd. The fix routes the handler
// through a real-pthread pool instead, so the blocking get() lands on a real
// pthread stack where MemoryIdler is correct. This case proves the offload:
// Engine::link_cluster runs on a thread other than the one that called
// LinkInstance (the pool worker), and the RPC still completes (done->Run()
// fires and response->ok() is true).
TEST_F(DisaggPDServiceImplTest, LinkInstanceRunsOnPthreadPool) {
  CapturingEngine engine;
  DisaggPDScheduler::Options options;
  options.enable_pd_ooc(true)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  DisaggPDService service(&scheduler, &engine);

  proto::InstanceClusterInfo request;
  request.set_instance_name("peer:8010");
  request.add_cluster_ids(1);
  request.add_addrs("127.0.0.1");
  request.add_ports(8010);
  request.set_dp_size(1);
  request.set_kv_split_size(1);

  LatchingClosure* done = new LatchingClosure();
  std::future<void> done_future = done->done().get_future();
  proto::Status response;
  const std::thread::id caller_thread = std::this_thread::get_id();

  service.LinkInstance(/*controller=*/nullptr, &request, &response, done);

  // The handler is now running on the pool. Wait until Engine::link_cluster has
  // sampled its own thread, then verify it is NOT the caller (i.e. the work was
  // offloaded off the brpc worker that received the RPC).
  ASSERT_EQ(done_future.wait_for(std::chrono::seconds(10)),
            std::future_status::timeout)
      << "LinkInstance completed before link_cluster entered; offload did not "
         "block as expected";
  ASSERT_EQ(engine.entered().get_future().wait_for(std::chrono::seconds(10)),
            std::future_status::ready)
      << "link_cluster never executed within 10s";
  EXPECT_NE(engine.link_thread(), caller_thread)
      << "link_cluster ran on the caller thread; the handler was not "
         "offloaded to the real-pthread pool";

  // Let the pool worker finish link_cluster and Run() the closure; the RPC
  // must still complete with ok=true.
  engine.release().set_value();
  ASSERT_EQ(done_future.wait_for(std::chrono::seconds(10)),
            std::future_status::ready)
      << "closure never Run(); handler leaked without completing the RPC";
  EXPECT_TRUE(response.ok());

  // The handler must have been released by the test above, not by the 30s
  // deadline inside link_cluster. A timeout here means release() was never
  // set -- which used to silently pass after a 30s stall, masking any
  // scheduling or deadlock regression in the offload path.
  EXPECT_FALSE(engine.release_waited())
      << "link_cluster hit its 30s release deadline; release() was never set "
         "-- "
         "possible scheduling/deadlock regression masked by the bounded wait";
}

// Regression for the silent inline-fallback bug: ThreadPool::schedule returns
// the worker queue index (0..N-1) on success and -1 only on failure, so the
// offload predicate must be ">= 0". An earlier fix tested "== 0", which held
// only when round-robin handed back slot 0; on every other slot the handler was
// misjudged as failed and ran inline on the brpc worker (the original
// MemoryIdler crash condition). This case drives N+1 back-to-back
// LinkInstance RPCs through one 2-worker pool so round-robin must hand back
// slot 1 — the ==0 regression — and asserts every call still lands off the
// caller thread.
TEST_F(DisaggPDServiceImplTest, LinkInstanceOffloadsAcrossPoolSlots) {
  // 2 workers: round-robin slot sequence is 0,1,0,1,... Slot 1 is the case the
  // historical ==0 misjudgment silently fell back to inline on.
  ScopedEnv pool_threads("XLLM_LINK_INSTANCE_POOL_THREADS", "2");

  RecordingEngine engine;
  DisaggPDScheduler::Options options;
  options.enable_pd_ooc(true)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  DisaggPDService service(&scheduler, &engine);

  proto::InstanceClusterInfo request;
  request.set_instance_name("peer:8010");
  request.add_cluster_ids(1);
  request.add_addrs("127.0.0.1");
  request.add_ports(8010);
  request.set_dp_size(1);
  request.set_kv_split_size(1);

  const std::thread::id caller_thread = std::this_thread::get_id();
  constexpr int kRounds = 3;  // slot sequence 0,1,0 — exercises non-zero index.
  for (int i = 0; i < kRounds; ++i) {
    SCOPED_TRACE("round " + std::to_string(i));
    LatchingClosure* done = new LatchingClosure();
    std::future<void> done_future = done->done().get_future();
    proto::Status response;

    service.LinkInstance(/*controller=*/nullptr, &request, &response, done);

    ASSERT_EQ(done_future.wait_for(std::chrono::seconds(10)),
              std::future_status::ready)
        << "closure never Run(); handler leaked without completing the RPC";
    EXPECT_TRUE(response.ok());
  }

  // Every link_cluster must have run off the caller thread. Under the ==0
  // regression, the round handed slot 1 would have executed inline on the
  // caller and leaked caller_thread into link_threads().
  const std::vector<std::thread::id> threads = engine.link_threads();
  ASSERT_EQ(threads.size(), kRounds);
  for (size_t i = 0; i < threads.size(); ++i) {
    SCOPED_TRACE("link_threads[" + std::to_string(i) + "]");
    EXPECT_NE(threads[i], caller_thread)
        << "link_cluster ran on the caller thread; the handler was not "
           "offloaded to the real-pthread pool on a non-zero queue index";
  }
}

// Engine whose link_cluster branches on addrs[0]: the "slow" address blocks on
// a release promise (and counts entries) so the leader stays mid-handshake on
// the pool, while any other address returns immediately. Used by the
// singleflight regression cases to hold the slow-peer leader pinned in the
// pool while duplicate followers and a healthy-peer RPC arrive.
class SelectiveBlockingEngine final : public Engine {
 public:
  SelectiveBlockingEngine() {
    BlockManagerPool::Options options;
    options.num_blocks(8)
        .block_size(2)
        .enable_prefix_cache(true)
        .enable_disagg_pd(true);
    tokenizer_ = std::make_unique<FakeTokenizer>();
    block_manager_ = std::make_unique<BlockManagerPool>(options, /*dp_size=*/1);
  }

  ForwardOutput step(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  void update_last_step_result(std::vector<Batch>& /*batch*/) override {
    NOT_IMPLEMENTED();
  }

  const Tokenizer* tokenizer() const override { return tokenizer_.get(); }

  BlockManagerPool* block_manager_pool() const override {
    return block_manager_.get();
  }

  const ModelArgs& model_args() const override { return model_args_; }

  const TokenizerArgs& tokenizer_args() const override {
    static const TokenizerArgs args;
    return args;
  }

  std::vector<int64_t> get_active_activation_memory() const override {
    return {0};
  }

  bool init() override { return true; }

  bool link_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                    const std::vector<std::string>& addrs,
                    const std::vector<uint16_t>& /*ports*/,
                    int32_t /*src_dp_size*/,
                    int32_t /*src_kv_split_size*/) override {
    const bool slow = !addrs.empty() && addrs[0] == "slow";
    if (!slow) {
      return true;
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      ++slow_link_count_;
      slow_link_thread_ = std::this_thread::get_id();
    }
    slow_entered_.set_value();
    // Mirror CapturingEngine: stay on the handler stack until released so the
    // leader occupies a pool worker for the whole observation window.
    const bool released =
        slow_release_.get_future().wait_for(std::chrono::seconds(30)) ==
        std::future_status::ready;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      slow_release_waited_ = !released;
    }
    return true;
  }

  bool unlink_cluster(const std::vector<uint64_t>& /*cluster_ids*/,
                      const std::vector<std::string>& /*addrs*/,
                      const std::vector<uint16_t>& /*ports*/,
                      int32_t /*src_dp_size*/,
                      int32_t /*src_kv_split_size*/) override {
    return true;
  }

  bool pull_kv_blocks(
      int32_t /*src_dp_size*/,
      int32_t /*src_dp_rank*/,
      const std::vector<uint64_t>& /*src_cluster_ids*/,
      const std::vector<std::string>& /*src_addrs*/,
      int32_t /*dst_dp_rank*/,
      const std::vector<KVTransferMapping>& /*mappings*/) override {
    return true;
  }

  size_t slow_link_count() {
    std::lock_guard<std::mutex> lock(mutex_);
    return slow_link_count_;
  }

  std::thread::id slow_link_thread() {
    std::lock_guard<std::mutex> lock(mutex_);
    return slow_link_thread_;
  }

  bool slow_release_waited() {
    std::lock_guard<std::mutex> lock(mutex_);
    return slow_release_waited_;
  }

  std::promise<void>& slow_entered() { return slow_entered_; }
  std::promise<void>& slow_release() { return slow_release_; }

 private:
  std::unique_ptr<Tokenizer> tokenizer_;
  std::unique_ptr<BlockManagerPool> block_manager_;
  ModelArgs model_args_;
  std::mutex mutex_;
  size_t slow_link_count_ = 0;
  std::thread::id slow_link_thread_{};
  bool slow_release_waited_ = false;
  std::promise<void> slow_entered_;
  std::promise<void> slow_release_;
};

// Regression for review comment 2 (resource): a slow peer fanned out across
// many Router retries used to occupy one pool thread per duplicate
// LinkInstance (all blocking on the same instance handshake), starving
// healthy peers. Singleflight coalesces duplicates onto the leader: only one
// pool worker enters link_cluster, followers wait on the brpc worker thread
// (NOT a pool slot) and reuse the leader's result. This case holds the
// slow-peer leader mid-handshake, fires 3 duplicate LinkInstance RPCs, and
// asserts (a) link_cluster ran exactly once, (b) every duplicate RPC
// completes ok=true with the leader's result.
TEST_F(DisaggPDServiceImplTest,
       LinkInstanceSingleflightCoalescesDuplicateRequests) {
  SelectiveBlockingEngine engine;
  DisaggPDScheduler::Options options;
  options.enable_pd_ooc(true)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  DisaggPDService service(&scheduler, &engine);

  proto::InstanceClusterInfo request;
  request.set_instance_name("slowpeer:8010");
  request.add_cluster_ids(1);
  request.add_addrs("slow");
  request.add_ports(8010);
  request.set_dp_size(1);
  request.set_kv_split_size(1);

  constexpr int kDuplicates = 3;
  std::vector<std::thread> callers;
  callers.reserve(kDuplicates);
  std::vector<std::future<void>> done_futures;
  std::vector<proto::Status> responses(kDuplicates);
  for (int i = 0; i < kDuplicates; ++i) {
    LatchingClosure* done = new LatchingClosure();
    done_futures.push_back(done->done().get_future());
    callers.emplace_back([&, i, done]() {
      service.LinkInstance(nullptr, &request, &responses[i], done);
    });
  }

  // Wait for the leader to enter link_cluster on the pool. Only the leader
  // reaches link_cluster; followers never do.
  ASSERT_EQ(
      engine.slow_entered().get_future().wait_for(std::chrono::seconds(10)),
      std::future_status::ready)
      << "slow-peer leader never entered link_cluster within 10s";

  // While the leader is pinned, no RPC should have completed yet: the leader
  // is blocked, and followers are blocked on the leader's SharedPromise.
  for (int i = 0; i < kDuplicates; ++i) {
    SCOPED_TRACE("pre-release done[" + std::to_string(i) + "]");
    EXPECT_EQ(done_futures[i].wait_for(std::chrono::milliseconds(100)),
              std::future_status::timeout)
        << "a duplicate RPC completed while the leader was still blocked; "
           "followers should wait on the leader, not fast-path";
  }

  // Release the leader. All duplicates -- leader + followers -- must complete
  // with the leader's ok=true result.
  engine.slow_release().set_value();
  for (int i = 0; i < kDuplicates; ++i) {
    SCOPED_TRACE("done[" + std::to_string(i) + "]");
    ASSERT_EQ(done_futures[i].wait_for(std::chrono::seconds(10)),
              std::future_status::ready)
        << "duplicate RPC never completed after leader release";
    EXPECT_TRUE(responses[i].ok())
        << "follower did not reuse the leader's ok=true result";
  }
  for (auto& t : callers) {
    t.join();
  }

  // The core singleflight invariant: one pool worker entered link_cluster,
  // not one per duplicate. Under the pre-singleflight design, 2 more pool
  // threads would also have blocked on addrs=="slow".
  EXPECT_EQ(engine.slow_link_count(), 1u)
      << "link_cluster ran more than once; duplicates were not coalesced "
         "onto the leader's handshake";
  EXPECT_FALSE(engine.slow_release_waited())
      << "slow leader hit its 30s release deadline; release() was never set "
         "-- possible deadlock regression masked by the bounded wait";
}

// Regression for the .128.86 crash-loop root cause (see memory
// oxygen35b-maas-12886-engine-crashloop-singleflight-follower-2026-11-30): the
// singleflight follower path used to call
// flight->result.getFuture().get() (= folly SemiFuture::get()) on the brpc
// worker bthread, which triggers folly MemoryIdler stack introspection
// (pthread_getattr_np(pthread_self())) on the fcontext coroutine stack and
// corrupts it (SIGSEGV, pc=0). The fix makes the follower register a
// LinkFollower and return without blocking; the leader's pool task mirrors
// its outcome into the follower's response and Run()s its done on the
// pool thread. This case pins the slow-peer leader mid-handshake, fires a
// duplicate LinkInstance (the follower), and asserts the follower's done
// is Run() on the SAME thread that executed the leader's link_cluster
// (i.e. a real pool pthread) -- NOT on the caller thread that issued the
// follower RPC. The old buggy path (follower blocks on .get() then Run()s
// done inline on the caller thread) would fail this thread-id check.
TEST_F(DisaggPDServiceImplTest,
       LinkInstanceSingleflightFollowerDoneRunOnPoolThread) {
  SelectiveBlockingEngine engine;
  DisaggPDScheduler::Options options;
  options.enable_pd_ooc(true)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  DisaggPDService service(&scheduler, &engine);

  proto::InstanceClusterInfo request;
  request.set_instance_name("slowpeer:8010");
  request.add_cluster_ids(1);
  request.add_addrs("slow");
  request.add_ports(8010);
  request.set_dp_size(1);
  request.set_kv_split_size(1);

  // The first LinkInstance becomes the leader and blocks in link_cluster on
  // a pool worker; it never reaches this thread's stack for the done Run.
  proto::Status leader_resp;
  LatchingClosure* leader_done = new LatchingClosure();
  std::future<void> leader_future = leader_done->done().get_future();
  std::thread leader_thread([&]() {
    service.LinkInstance(nullptr, &request, &leader_resp, leader_done);
  });

  // Wait until the leader has entered link_cluster on a pool worker. Only the
  // leader reaches link_cluster; followers never do. This also captures the
  // pool worker's thread id via slow_link_thread().
  ASSERT_EQ(
      engine.slow_entered().get_future().wait_for(std::chrono::seconds(10)),
      std::future_status::ready)
      << "slow-peer leader never entered link_cluster within 10s";
  const std::thread::id pool_thread = engine.slow_link_thread();

  // Fire a duplicate LinkInstance from a distinct caller thread. Under the
  // singleflight admission this becomes a follower: it registers a
  // LinkFollower and returns from its caller thread WITHOUT blocking.
  proto::Status follower_resp;
  LatchingClosure* follower_done = new LatchingClosure();
  std::future<void> follower_future = follower_done->done().get_future();
  std::promise<void> follower_started;
  std::future<void> follower_started_future = follower_started.get_future();
  std::thread::id follower_caller_thread_id{};
  std::thread follower_thread([&]() {
    follower_caller_thread_id = std::this_thread::get_id();
    follower_started.set_value();
    service.LinkInstance(nullptr, &request, &follower_resp, follower_done);
  });

  // Wait until the follower thread has at least captured its caller thread
  // id. The follower does NOT block on the leader (it registers and
  // returns), so this resolves well before the leader is released.
  ASSERT_EQ(follower_started_future.wait_for(std::chrono::seconds(10)),
            std::future_status::ready)
      << "follower caller thread never started";
  ASSERT_NE(follower_caller_thread_id, std::thread::id{})
      << "follower caller thread id was never captured";

  // Release the leader. Its pool task finishes link_cluster, then
  // finalize_leader_flight() drains the registered follower, mirrors the
  // leader's ok=true into the follower's response, and Run()s the follower's
  // done ON THE POOL THREAD (the thread running the leader task).
  engine.slow_release().set_value();

  ASSERT_EQ(follower_future.wait_for(std::chrono::seconds(10)),
            std::future_status::ready)
      << "follower's done was never Run() after leader release -- the "
         "follower's done leaked (async mirror did not drain it)";
  EXPECT_TRUE(follower_resp.ok())
      << "follower did not inherit the leader's ok=true handshake result";

  // The core assertion: the follower's done was Run() on the leader's pool
  // thread, not on the follower's caller thread. Under the old buggy path
  // the follower blocked on flight->result.getFuture().get() in its own
  // caller thread and then Run() the done inline on that same caller
  // thread -- run_thread() would equal the caller thread, not the pool
  // thread, and this check would fail.
  const std::thread::id follower_run_thread = follower_done->run_thread();
  EXPECT_EQ(follower_run_thread, pool_thread)
      << "follower's done was Run() on a thread other than the leader's "
         "pool worker; it was not asynchronously mirrored by the leader's "
         "pool task";
  EXPECT_NE(follower_run_thread, follower_caller_thread_id)
      << "follower's done was Run() on its own caller thread -- the follower "
         "blocked inline and self-completed instead of registering for "
         "async mirror (the .get()-on-bthread crash-loop regression)";

  // The leader's own done is Run() by the same pool task (via its
  // ClosureGuard destructor) on the pool thread too.
  ASSERT_EQ(leader_future.wait_for(std::chrono::seconds(10)),
            std::future_status::ready)
      << "leader's done was never Run() after release";
  EXPECT_EQ(leader_done->run_thread(), pool_thread)
      << "leader's done was not Run() on the pool worker";

  leader_thread.join();
  follower_thread.join();

  EXPECT_EQ(engine.slow_link_count(), 1u)
      << "link_cluster ran more than once; the duplicate was not coalesced";
}

// Regression for review comment 2 (bounded admission + healthy peer): with
// XLLM_LINK_INSTANCE_MAX_WAITERS saturated, excess duplicate LinkInstances
// fast-fail with a "saturated" status instead of growing an unbounded wait
// queue, AND a concurrent healthy-peer LinkInstance still completes in time
// because it has its own singleflight key and a free pool worker.
TEST_F(DisaggPDServiceImplTest, LinkInstanceSingleflightSaturatedRejects) {
  // 2 pool workers: one held by the slow-peer leader, one free for the
  // healthy peer. At most 2 followers coalesce; the 3rd duplicate saturates.
  ScopedEnv pool_threads("XLLM_LINK_INSTANCE_POOL_THREADS", "2");
  ScopedEnv max_waiters("XLLM_LINK_INSTANCE_MAX_WAITERS", "2");

  SelectiveBlockingEngine engine;
  DisaggPDScheduler::Options options;
  options.enable_pd_ooc(true)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  DisaggPDService service(&scheduler, &engine);

  proto::InstanceClusterInfo slow_request;
  slow_request.set_instance_name("slowpeer:8010");
  slow_request.add_cluster_ids(1);
  slow_request.add_addrs("slow");
  slow_request.add_ports(8010);
  slow_request.set_dp_size(1);
  slow_request.set_kv_split_size(1);

  proto::InstanceClusterInfo healthy_request;
  healthy_request.set_instance_name("healthypeer:8020");
  healthy_request.add_cluster_ids(2);
  healthy_request.add_addrs("healthy");
  healthy_request.add_ports(8020);
  healthy_request.set_dp_size(1);
  healthy_request.set_kv_split_size(1);

  // Fire the slow-peer leader first and wait for it to occupy a pool worker.
  LatchingClosure* leader_done = new LatchingClosure();
  std::future<void> leader_future = leader_done->done().get_future();
  proto::Status leader_response;
  std::thread leader_thread([&]() {
    service.LinkInstance(nullptr, &slow_request, &leader_response, leader_done);
  });
  ASSERT_EQ(
      engine.slow_entered().get_future().wait_for(std::chrono::seconds(10)),
      std::future_status::ready)
      << "slow-peer leader never entered link_cluster within 10s";

  // Fire 3 duplicate slow-peer followers concurrently. With max_waiters=2,
  // two coalesce and one must saturate fast. Coalesced followers are
  // captured by a thread pool so they remain mid-flight until released.
  constexpr int kFollowers = 3;
  std::vector<std::thread> follower_threads;
  follower_threads.reserve(kFollowers);
  std::vector<std::future<void>> follower_futures;
  std::vector<proto::Status> follower_responses(kFollowers);
  for (int i = 0; i < kFollowers; ++i) {
    LatchingClosure* done = new LatchingClosure();
    follower_futures.push_back(done->done().get_future());
    follower_threads.emplace_back([&, i, done]() {
      service.LinkInstance(
          nullptr, &slow_request, &follower_responses[i], done);
    });
  }

  // Concurrent healthy-peer LinkInstance: distinct key, distinct slow
  // branch (addrs!="slow" returns immediately), free pool worker. It must
  // complete promptly despite the slow-peer leader being pinned.
  LatchingClosure* healthy_done = new LatchingClosure();
  std::future<void> healthy_future = healthy_done->done().get_future();
  proto::Status healthy_response;
  std::thread healthy_thread([&]() {
    service.LinkInstance(
        nullptr, &healthy_request, &healthy_response, healthy_done);
  });
  ASSERT_EQ(healthy_future.wait_for(std::chrono::seconds(5)),
            std::future_status::ready)
      << "healthy-peer LinkInstance did not complete in time; a slow peer "
         "blocked a healthy peer from getting a pool worker";
  EXPECT_TRUE(healthy_response.ok())
      << "healthy-peer handshake should succeed immediately";

  // At least one duplicate follower must have saturated. The saturated
  // follower fast-fails (its `done` fires immediately), while coalesced
  // followers stay blocked until the leader is released. Poll up to 2s for
  // the first fast-failed follower so the check is not sensitive to
  // thread-scheduling jitter.
  bool saturated = false;
  for (int spin = 0; spin < 40 && !saturated; ++spin) {
    for (int i = 0; i < kFollowers; ++i) {
      if (follower_futures[i].wait_for(std::chrono::milliseconds(50)) ==
          std::future_status::ready) {
        SCOPED_TRACE("follower[" + std::to_string(i) + "] pre-release");
        EXPECT_FALSE(follower_responses[i].ok())
            << "a fast-completing duplicate should be a saturated rejection, "
               "not a success";
        if (follower_responses[i].status_msg().find("saturated") !=
            std::string::npos) {
          saturated = true;
        }
      }
    }
  }
  EXPECT_TRUE(saturated)
      << "no duplicate was rejected as saturated; bounded admission did not "
         "fast-fail excess followers";

  // Only the leader runs link_cluster; followers and the healthy peer's
  // fast branch do not increment the slow counter.
  EXPECT_EQ(engine.slow_link_count(), 1u)
      << "link_cluster ran on more than the slow-peer leader";

  // Release the leader. All non-saturated duplicates (leader + coalesced
  // followers) complete with ok=true.
  engine.slow_release().set_value();
  ASSERT_EQ(leader_future.wait_for(std::chrono::seconds(10)),
            std::future_status::ready)
      << "slow-peer leader RPC never completed after release";
  EXPECT_TRUE(leader_response.ok());

  int coalesced_ok = 0;
  int rejected = 0;
  for (int i = 0; i < kFollowers; ++i) {
    SCOPED_TRACE("follower[" + std::to_string(i) + "] post-release");
    ASSERT_EQ(follower_futures[i].wait_for(std::chrono::seconds(10)),
              std::future_status::ready)
        << "duplicate follower RPC never completed";
    if (follower_responses[i].ok()) {
      ++coalesced_ok;
    } else {
      ++rejected;
      EXPECT_NE(follower_responses[i].status_msg().find("saturated"),
                std::string::npos)
          << "rejected follower must carry a saturated status_msg";
    }
  }
  // max_waiters=2: at most 2 followers coalesce (ok=true), the rest saturate.
  EXPECT_LE(coalesced_ok, 2)
      << "more followers coalesced than the XLLM_LINK_INSTANCE_MAX_WAITERS=2 "
         "budget";
  EXPECT_GE(rejected, 1) << "at least one follower should have been rejected";

  leader_thread.join();
  healthy_thread.join();
  for (auto& t : follower_threads) {
    t.join();
  }
  EXPECT_FALSE(engine.slow_release_waited())
      << "slow leader hit its 30s release deadline; release() was never set";
}

}  // namespace
TEST_F(DisaggPDServiceImplTest,
       DeterministicGrammarInitFailureIsPermanentlyRejected) {
  // A migrated json_object request whose builtin grammar fails to build for
  // the local tokenizer is a deterministic failure: the prefill scheduler
  // must see the permanent-rejection status instead of requeueing the
  // request against the same decode instance forever.
  ScopedConfigValue<std::string> backend_guard(
      ServiceConfig::get_instance().structured_output_backend(), "auto");
  ScopedConfigValue<bool> json_output_guard(
      ServiceConfig::get_instance().enable_json_object_output(),
      /*value=*/true);

  // A zero-vocabulary FakeTokenizer makes JsonObjectGrammar::
  // create_from_tokenizer fail deterministically
  // ("requires a non-empty tokenizer vocabulary").
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  engine.set_tokenizer(std::make_unique<FakeTokenizer>(/*vocab_size=*/0));
  DisaggPDScheduler::Options options;
  options.enable_pd_ooc(true)
      .enable_disagg_pd(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::PREFILL)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestDisaggPDScheduler scheduler(&engine, options);
  DisaggPDServiceImpl impl(&scheduler, &engine);

  proto::DisaggRequest migrated;
  migrated.set_req_id("deterministic-init-failure");
  migrated.set_prompt("prompt");
  migrated.add_prompt_tokens(1);
  migrated.set_n(1);
  migrated.set_best_of(1);
  migrated.set_max_tokens(16);
  migrated.set_max_context_len(64);
  migrated.set_seq_capacity(64);
  migrated.set_eos_token_id(4);
  migrated.set_offline(true);
  migrated.set_json_object(true);
  proto::DisaggRequests requests;
  *requests.add_reqs() = migrated;
  proto::DisaggResponses responses;
  impl.decode_recv_new_requests(&requests, &responses);
  ASSERT_EQ(responses.resps_size(), 1);
  EXPECT_EQ(responses.resps(0).status_code(),
            kDecodeConstraintRejectedStatusCode)
      << "a deterministic grammar init failure must be a permanent "
         "rejection, not a retryable error";
}

}  // namespace xllm
