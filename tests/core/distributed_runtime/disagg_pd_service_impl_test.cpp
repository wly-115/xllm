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

#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/common/etcd_client.h"
#include "core/common/macros.h"
#include "core/common/metrics.h"
#include "core/distributed_runtime/pd_ooc_service.h"
#include "core/framework/config/kv_cache_config.h"
#include "core/framework/config/service_config.h"
#include "core/framework/constraint/builtin_json_machine.h"
#include "core/framework/constraint/xgrammar_machine.h"
#include "core/scheduler/disagg_pd_scheduler.h"
#include "core/scheduler/pd_ooc_scheduler.h"
#include "core/scheduler/perf_model.h"
#include "core/util/scope_guard.h"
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
    // PDOOC computes FLOPs and saturation estimates during construction.
    model_args_.n_layers(1)
        .vocab_size(128)
        .hidden_size(8)
        .intermediate_size(16)
        .n_heads(2)
        .n_kv_heads(1);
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

TEST_F(DisaggPDServiceImplTest,
       PDOOCMultiGenerationConfirmsFirstTokenBeforeTerminalLength) {
  auto previous_perf_model = perf_model::get_perf_model();
  ScopeGuard restore_perf_model(
      [&] { perf_model::set_perf_model(previous_perf_model); });
  FakeEngine engine(/*num_blocks=*/8, /*block_size=*/2);
  DisaggPDScheduler::Options options;
  options.enable_disagg_pd(true)
      .enable_pd_ooc(true)
      .enable_schedule_overlap(false)
      .instance_role(InstanceRole::DECODE)
      .max_tokens_per_batch(32)
      .max_seqs_per_batch(4)
      .max_tokens_per_chunk_for_prefill(32)
      .dp_size(1);
  TestPDOOCScheduler scheduler(&engine, options);
  PDOOCService service(&scheduler, &engine);

  RequestState state;
  state.prompt = "prompt";
  state.prompt_tokens = {1};
  state.seq_capacity = 8;
  state.stream = true;
  state.n = state.best_of = 1;
  state.stopping_checker.set_max_generated_tokens(2);
  auto request = std::make_shared<Request>(
      "pd-ooc-confirmed-first-token", "", "", std::move(state));
  request->enable_forwarded_token_output();
  // PUSH hands off a reservation whose prompt KV is already prepared.
  request->sequences().front()->kv_state().set_kv_cache_tokens_num(
      request->sequences().front()->num_prompt_tokens());
  scheduler.reserve(request);

  proto::DisaggGenerationsRequests sent;
  proto::DisaggGenerationsRequest* generation = sent.add_multi_gens();
  generation->set_req_id(request->request_id());
  generation->set_kv_cache_transfer_mode("PUSH");
  generation->add_tokens()->set_token_id(65);
  generation->set_confirmed_upstream_output_tokens(1);
  proto::DisaggGenerationsRequests received;
  ASSERT_TRUE(received.ParseFromString(sent.SerializeAsString()));
  brpc::Controller controller;
  proto::Status response;
  service.MultiGenerations(&controller, &received, &response, nullptr);
  ASSERT_TRUE(response.ok());
  ASSERT_EQ(request->confirmed_output_tokens(), 1u);

  request->sequences().front()->append_token(Token(66));
  ASSERT_EQ(request->claim_terminal_outcome(std::nullopt),
            RequestTerminalOutcome::SUCCESS);
  RequestOutput output;
  output.finished = true;
  output.usage.emplace();
  output.usage->num_generated_tokens = 2;
  output.outputs.resize(1);
  output.outputs.front().generated_token_count = 2;
  const int64_t samples = HISTOGRAM_num_generated_tokens_per_request.count();
  const double tokens = COUNTER_VALUE(request_output_tokens_total);
  request->record_token_output(output, /*submitted=*/true);
  request->record_token_output(output, /*submitted=*/true);
  EXPECT_EQ(request->confirmed_output_tokens(), 2u);
  EXPECT_EQ(COUNTER_VALUE(request_output_tokens_total), tokens + 1);
  EXPECT_EQ(HISTOGRAM_num_generated_tokens_per_request.count(), samples + 1);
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
