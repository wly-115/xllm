/* Copyright 2025-2026 The xLLM Authors.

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

#include <folly/futures/SharedPromise.h>

#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/macros.h"
#include "disagg_pd.pb.h"
#include "disagg_pd_service_impl.h"
#include "util/threadpool.h"

namespace xllm {

// One follower's pending completion. A follower registers itself into the
// leader's LinkInFlight and returns from the brpc worker WITHOUT blocking;
// the leader's pool task mirrors its handshake outcome into `response` and
// Run()s `done` on the pool thread once the handshake finishes. `response`
// and `done` stay valid until done->Run() returns (brpc keeps them alive
// across the async boundary).
struct LinkFollower {
  proto::Status* response;
  ::google::protobuf::Closure* done;
  bool unlink;
};

// Singleflight state for a link/unlink handshake that is currently in
// flight. The leader request runs the handshake on the real-pthread link
// pool; duplicate requests (followers) register a LinkFollower here and
// return immediately from the brpc worker -- they do NOT block on
// result.getFuture().get() (that blocking, run on a bthread, triggers folly
// MemoryIdler stack introspection via pthread_getattr_np(pthread_self())
// on the fcontext coroutine stack and corrupts it: the qwen-long
// crash-loop root cause, SIGSEGV with pc=0). When the leader's pool task
// finishes, finalize_leader_flight() mirrors its outcome into every
// registered follower and Run()s each follower's done on the pool thread.
// `waiters` counts followers still waiting, for the bounded-admission
// budget. This is plain data: the leader/follower logic lives in the .cpp.
struct LinkInFlight {
  folly::SharedPromise<bool> result;  // leader writes; followers no longer read
  std::vector<LinkFollower> followers;
  size_t waiters = 0;
};

class DisaggPDService : public proto::DisaggPDService {
 public:
  explicit DisaggPDService(DisaggPDScheduler* scheduler, Engine* engine);
  explicit DisaggPDService() {}
  virtual ~DisaggPDService() = default;

  // for decode recv prefill request
  void AddNewRequests(::google::protobuf::RpcController* controller,
                      const proto::DisaggRequests* request,
                      proto::DisaggResponses* response,
                      ::google::protobuf::Closure* done) override;

  // for decode recv first token from prefill
  void FirstGeneration(::google::protobuf::RpcController* controller,
                       const proto::DisaggGenerationsRequests* request,
                       proto::Status* response,
                       ::google::protobuf::Closure* done) override;

  // for decode recv multiple tokens from prefill
  void MultiGenerations(::google::protobuf::RpcController* controller,
                        const proto::DisaggGenerationsRequests* request,
                        proto::Status* response,
                        ::google::protobuf::Closure* done) override;

  void SendPullSignal(::google::protobuf::RpcController* controller,
                      const proto::PullSignal* request,
                      proto::Status* response,
                      ::google::protobuf::Closure* done) override;

  void LinkInstance(::google::protobuf::RpcController* controller,
                    const proto::InstanceClusterInfo* request,
                    proto::Status* response,
                    ::google::protobuf::Closure* done) override;

  void UnlinkInstance(::google::protobuf::RpcController* controller,
                      const proto::InstanceClusterInfo* request,
                      proto::Status* response,
                      ::google::protobuf::Closure* done) override;

  void ReleaseReservation(::google::protobuf::RpcController* controller,
                          const proto::ReleaseReservationRequest* request,
                          proto::ReleaseReservationResponse* response,
                          ::google::protobuf::Closure* done) override;

  void CancelRequest(::google::protobuf::RpcController* controller,
                     const proto::CancelRequestRequest* request,
                     proto::CancelRequestResponse* response,
                     ::google::protobuf::Closure* done) override;

 protected:
  std::unique_ptr<DisaggPDServiceImpl> disagg_pd_service_impl_;

 private:
  // Singleflight admission for link/unlink. A slow peer fanned out across many
  // Router calls used to occupy one pool thread per request (all blocking on
  // the same instance handshake), starving healthy peers. Now the first
  // request for a given (instance, link|unlink) key is the leader and runs
  // the handshake on the pool; duplicate requests become followers that
  // register a LinkFollower and return immediately from the brpc worker
  // (they do NOT block on result.getFuture().get() on the bthread -- that
  // re-introduces the MemoryIdler stack-corruption crash-loop). The
  // leader's pool task mirrors its outcome into every registered follower
  // and Run()s each follower's done (see finalize_leader_flight). Bounded
  // admission: at most XLLM_LINK_INSTANCE_MAX_WAITERS (default 16) followers
  // per key; excess requests fast-fail so a slow peer cannot grow an
  // unbounded queue.
  std::mutex link_singleflight_mutex_;
  std::unordered_map<std::string, std::shared_ptr<LinkInFlight>>
      link_in_flight_;
  // Per-key follower budget, from XLLM_LINK_INSTANCE_MAX_WAITERS (default 16).
  size_t link_max_waiters_ = 16;

  // Real-pthread pool that runs link_instance/unlink_instance off the brpc
  // worker. Each handler blocks inside LLMEngine::link_cluster's
  // SemiFuture::get(); folly's MemoryIdler then does stack introspection via
  // pthread_getattr_np(pthread_self()) to munmap idle stack pages. That is
  // only correct on a real pthread stack: bthread's fcontext stack and the
  // host pthread stack pthread_self() reports are different memory, so
  // munmap can corrupt the live coroutine stack (the qwen-long crash-loop:
  // SIGSEGV in __isoc23_sscanf under fetchStackLimits). Pool size is
  // configurable via XLLM_LINK_INSTANCE_POOL_THREADS (default 8).
  //
  // DECLARED AFTER the singleflight members so that, under the default
  // destructor's reverse member-declaration order, the pool destructs
  // FIRST, before link_singleflight_mutex_ and link_in_flight_. A leader task
  // submitted via submit_leader_flight captures `this` and, on the pool
  // thread, runs finalize_leader_flight(), which locks
  // link_singleflight_mutex_, touches link_in_flight_, and drains+mirrors
  // every registered follower's done. ~ThreadPool() pushes a nullptr
  // sentinel then joins its threads, draining every already-queued
  // runnable (it does NOT drop them), so by the time the pool is destroyed
  // every in-flight leader task has fully run its finalize path (including
  // mirroring follower dones). Dying first keeps the mutex and map alive
  // for exactly that drain; dying later would let a straggler finalize
  // touch an already-destroyed mutex/map (use-after-free). The brpc
  // Server::Join() in the shutdown path waits for in-progress RPC
  // handlers, and a follower that has registered and returned is one
  // such handler -- the pool drain Run()s every follower's done before
  // this object finishes destructing, so those handlers resolve rather
  // than hanging shutdown.
  std::unique_ptr<ThreadPool> link_instance_pool_;

  // Singleflight admission for one link/unlink RPC.
  // `unlink` selects unlink semantics (separate key namespace from link).
  // Saturated admission (more than XLLM_LINK_INSTANCE_MAX_WAITERS followers)
  // fast-fails the RPC with ok=false and a "saturated" status_msg; `done` is
  // still completed exactly once by the caller path.
  void submit_link_instance_singleflight(
      const proto::InstanceClusterInfo* request,
      proto::Status* response,
      ::google::protobuf::Closure* done,
      bool unlink);

  // Submits the leader handshake to the pool and returns immediately. The
  // pool task runs the handshake, publishes its outcome on `flight`, then
  // finalize_leader_flight() drains the flight's followers, mirrors the
  // outcome into each, and erases the in-flight entry under the
  // singleflight mutex. `key` is the singleflight key (instance:link|unlink).
  void submit_leader_flight(const std::string& key,
                            std::shared_ptr<LinkInFlight> flight,
                            const proto::InstanceClusterInfo* request,
                            proto::Status* response,
                            ::google::protobuf::Closure* done,
                            bool unlink);

  // Runs on the leader's pool thread after the handshake completes (or on
  // the brpc worker when the pool was unavailable). Under
  // link_singleflight_mutex_, erases `key` from link_in_flight_ iff it still
  // points at `flight`, and swaps out the follower list. Then, OUTSIDE the
  // lock, mirrors `ok` into every drained follower's response and Run()s
  // each follower's done exactly once. Erasing and draining under the
  // same lock is what prevents a late duplicate from registering onto a
  // flight whose leader has already finished (which would leak the
  // follower's done): once erased, a late duplicate finds no in-flight key
  // and becomes a fresh leader instead.
  void finalize_leader_flight(const std::string& key,
                              std::shared_ptr<LinkInFlight> flight,
                              bool ok);

  DISALLOW_COPY_AND_ASSIGN(DisaggPDService);
};

}  // namespace xllm
