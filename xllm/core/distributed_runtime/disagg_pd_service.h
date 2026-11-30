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

#include "common/macros.h"
#include "disagg_pd.pb.h"
#include "disagg_pd_service_impl.h"
#include "util/threadpool.h"

namespace xllm {

// Singleflight state for a link/unlink handshake that is currently in flight.
// The leader request runs the handshake on the real-pthread link pool and
// publishes the boolean result on `result`; duplicate requests (followers)
// share the same SharedPromise and wait on the brpc worker thread, so they do
// NOT consume a pool slot. `waiters` counts followers still waiting, used for
// the bounded-admission budget. This is plain data: the leader/follower logic
// lives in the .cpp.
struct LinkInFlight {
  folly::SharedPromise<bool> result;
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
  // wait on the brpc worker thread (NOT a pool slot) and reuse the leader's
  // result. Bounded admission: at most XLLM_LINK_INSTANCE_MAX_WAITERS
  // (default 16) followers per key; excess requests fast-fail so a slow
  // peer cannot grow an unbounded queue.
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
  // submitted via submit_leader_flight captures `this` and, on the pool thread,
  // runs finalize_leader_flight(), which locks link_singleflight_mutex_ and
  // touches link_in_flight_. ~ThreadPool() pushes a nullptr sentinel then
  // joins its threads, draining every already-queued runnable (it does NOT
  // drop them), so by the time the pool is destroyed every in-flight
  // leader task has fully run its finalize path. Dying first keeps the
  // mutex and map alive for exactly that drain; dying later would let a
  // straggler finalize touch an already-destroyed mutex/map
  // (use-after-free). The brpc Server::Join() in the shutdown path waits
  // for in-progress RPC handlers, and a follower blocked on
  // flight->result.getFuture().get() is one such handler -- the pool drain
  // sets every flight's result before this object finishes destructing,
  // so those waits resolve rather than hanging shutdown.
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
  // finalize_leader_flight() erases the in-flight entry under the
  // singleflight mutex. `key` is the singleflight key (instance:link|unlink).
  void submit_leader_flight(const std::string& key,
                            std::shared_ptr<LinkInFlight> flight,
                            const proto::InstanceClusterInfo* request,
                            proto::Status* response,
                            ::google::protobuf::Closure* done,
                            bool unlink);

  // Erases `key` from link_in_flight_ iff it still points at `flight`, after
  // the leader has published its result. Follower holds a shared_ptr copy
  // of `flight`, so erasing the map entry never dangles an in-flight wait.
  // Erasure runs AFTER result.setValue(...) so followers' getFuture().get()
  // always resolves.
  void finalize_leader_flight(const std::string& key,
                              std::shared_ptr<LinkInFlight> flight);

  DISALLOW_COPY_AND_ASSIGN(DisaggPDService);
};

}  // namespace xllm
