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

#include "core/distributed_runtime/disagg_pd_service.h"

#include <brpc/closure_guard.h>
#include <glog/logging.h>

#include <algorithm>
#include <memory>
#include <utility>
#include <vector>

#include "util/env_var.h"
#include "util/threadpool.h"

namespace xllm {

namespace {

// Bundles the state a backgrounded LinkInstance/UnlinkInstance handler needs
// after it returns control to the brpc worker thread. `done` ownership moves
// into the pool task, which must Run() it exactly once; brpc keeps
// `request`/`response` alive until done->Run() returns.
struct LinkInstanceTask {
  DisaggPDServiceImpl* impl;
  const proto::InstanceClusterInfo* request;
  proto::Status* response;
  ::google::protobuf::Closure* done;
  bool unlink;
};

// Invokes link_instance/unlink_instance on a task, owning `done` via
// ClosureGuard so the RPC completes exactly once regardless of how the
// task exits. Publishes the boolean outcome on `flight->result` (a legacy
// write-only broadcast kept for compatibility) and returns it so the
// caller (finalize_leader_flight) can mirror it into registered
// followers without re-reading the SharedPromise. `flight` must not be
// nullptr.
bool run_link_instance_task(LinkInstanceTask* raw,
                            std::shared_ptr<LinkInFlight> flight) {
  std::unique_ptr<LinkInstanceTask> task(raw);
  bool ok = false;
  // done_guard lives OUTSIDE the try block: if the handler throws, the catch
  // block runs while done_guard is still alive (done has NOT been Run() yet),
  // so task->response is still valid for the error-status writes below.
  // Only when this function returns does done_guard destruct and call
  // done->Run() -- by which point all response writes are complete. were the
  // guard declared inside the try, the handler throw would unwind and destroy
  // the guard first (running done), and brpc could then free request/response
  // before the catch block's set_ok/set_status_msg execute: a use-after-free.
  brpc::ClosureGuard done_guard(task->done);
  try {
    if (task->unlink) {
      task->impl->unlink_instance(task->request, task->response);
    } else {
      task->impl->link_instance(task->request, task->response);
    }
    ok = task->response->ok();
  } catch (...) {
    ok = false;
    // done_guard is still alive here, so done has not been Run() and
    // task->response is still valid. Populate the error status BEFORE the
    // function returns and done_guard destructs (which calls done->Run()).
    // Followers only see ok=false via flight->result; the status_msg is
    // meaningful only for the leader's own response.
    task->response->set_ok(false);
    task->response->set_status_msg(task->unlink ? "unlink handler threw"
                                                : "link handler threw");
  }
  flight->result.setValue(ok);
  return ok;
}

}  // namespace

DisaggPDService::DisaggPDService(DisaggPDScheduler* scheduler, Engine* engine) {
  disagg_pd_service_impl_ =
      std::make_unique<DisaggPDServiceImpl>(scheduler, engine);
  // See link_instance_pool_ comment in the header: the link/unlink handshake
  // must run on a real pthread, not a bthread, so folly MemoryIdler's stack
  // introspection does not corrupt the fcontext coroutine stack.
  const int64_t pool_threads =
      util::get_int_env("XLLM_LINK_INSTANCE_POOL_THREADS", /*defaultValue=*/8);
  link_instance_pool_ = std::make_unique<ThreadPool>(
      /*num_threads=*/static_cast<size_t>(std::max<int64_t>(pool_threads, 1)),
      /*cpu_binding=*/false,
      /*pool_name=*/"DisaggPDService.link");
  // Bounded singleflight admission: each in-flight (instance, link|unlink) key
  // coalesces duplicate requests onto the leader's result so a slow peer
  // cannot occupy one pool thread per duplicate. Followers beyond this
  // budget fast-fail instead of growing an unbounded wait queue.
  const int64_t max_waiters =
      util::get_int_env("XLLM_LINK_INSTANCE_MAX_WAITERS", /*defaultValue=*/16);
  link_max_waiters_ = static_cast<size_t>(std::max<int64_t>(max_waiters, 0));
}

void DisaggPDService::ReleaseReservation(
    ::google::protobuf::RpcController* /*controller*/,
    const proto::ReleaseReservationRequest* request,
    proto::ReleaseReservationResponse* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  disagg_pd_service_impl_->release_reservation(request, response);
}

void DisaggPDService::CancelRequest(
    ::google::protobuf::RpcController* /*controller*/,
    const proto::CancelRequestRequest* request,
    proto::CancelRequestResponse* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  disagg_pd_service_impl_->cancel_request(request, response);
}

void DisaggPDService::AddNewRequests(
    ::google::protobuf::RpcController* controller,
    const proto::DisaggRequests* request,
    proto::DisaggResponses* response,
    ::google::protobuf::Closure* done) {
  brpc::ClosureGuard done_guard(done);
  // try to allocate blocks for new requests
  disagg_pd_service_impl_->decode_recv_new_requests(request, response);
}

// TODO: support embedding later, now we only support tokens
void DisaggPDService::FirstGeneration(
    ::google::protobuf::RpcController* controller,
    const proto::DisaggGenerationsRequests* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  // Receive first token from Prefill, schedule the request to running queue
  brpc::ClosureGuard done_guard(done);
  disagg_pd_service_impl_->decode_recv_first_generation(request, response);
}

void DisaggPDService::MultiGenerations(
    ::google::protobuf::RpcController* controller,
    const proto::DisaggGenerationsRequests* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  LOG(FATAL) << "MultiGenerations is not supported in DisaggPDService";
}

void DisaggPDService::SendPullSignal(
    ::google::protobuf::RpcController* controller,
    const proto::PullSignal* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  LOG(FATAL) << "SendPullSignal is not supported in DisaggPDService";
}

void DisaggPDService::LinkInstance(
    ::google::protobuf::RpcController* controller,
    const proto::InstanceClusterInfo* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  // Offload to the real-pthread link pool: link_instance fans out to every
  // worker and blocks on a network handshake. Running it here would pin the
  // brpc worker for up to XLLM_LINK_CLUSTER_TIMEOUT_SECONDS per RPC and,
  // under many concurrent links, exhaust the finite brpc worker pool. The
  // pool is a real pthread pool (not bthread) so folly MemoryIdler's stack
  // introspection during the blocking SemiFuture::get() cannot corrupt a
  // fcontext coroutine stack. Duplicate requests for the same instance are
  // coalesced onto the leader's handshake (see
  // submit_link_instance_singleflight).
  submit_link_instance_singleflight(request, response, done, /*unlink=*/false);
}

void DisaggPDService::UnlinkInstance(
    ::google::protobuf::RpcController* controller,
    const proto::InstanceClusterInfo* request,
    proto::Status* response,
    ::google::protobuf::Closure* done) {
  // Symmetric to LinkInstance: unlink_cluster also waits for workers, so
  // background it to release the brpc worker immediately. Duplicate unlinks
  // for the same instance are coalesced (separate key namespace from link).
  submit_link_instance_singleflight(request, response, done, /*unlink=*/true);
}

void DisaggPDService::submit_link_instance_singleflight(
    const proto::InstanceClusterInfo* request,
    proto::Status* response,
    ::google::protobuf::Closure* done,
    bool unlink) {
  const std::string key =
      request->instance_name() + (unlink ? ":unlink" : ":link");
  std::shared_ptr<LinkInFlight> flight;
  bool leader = false;
  {
    std::lock_guard<std::mutex> lock(link_singleflight_mutex_);
    auto it = link_in_flight_.find(key);
    if (it == link_in_flight_.end()) {
      // First request for this key: become leader, run the handshake on the
      // pool. Followers that arrive later register a LinkFollower on
      // `flight` and return immediately for the leader to mirror the result.
      flight = std::make_shared<LinkInFlight>();
      link_in_flight_[key] = flight;
      leader = true;
    } else {
      flight = it->second;
      if (flight->waiters >= link_max_waiters_) {
        // Bounded admission: too many followers already waiting on a slow
        // peer. Reject this duplicate fast so it does not add an unbounded
        // queue entry; the caller can retry on the next link cycle.
        brpc::ClosureGuard done_guard(done);
        response->set_ok(false);
        response->set_status_msg(unlink ? "unlink singleflight saturated"
                                        : "link singleflight saturated");
        return;
      }
      // Follower: register a pending completion and return from the brpc
      // worker WITHOUT blocking. We must NOT call
      // flight->result.getFuture().get() here: that is SemiFuture::get(),
      // which triggers folly MemoryIdler stack introspection
      // (pthread_getattr_np(pthread_self())) on the bthread's fcontext stack
      // and corrupts the live coroutine stack -- the qwen-long crash-loop
      // root cause (SIGSEGV, pc=0). Instead hand (response, done, unlink)
      // to the leader's flight; the leader's pool task mirrors its outcome
      // into our response and Run()s our done on the pool thread (see
      // finalize_leader_flight). `done` ownership transfers to the flight:
      // do NOT wrap it in a ClosureGuard here, or the guard's destructor
      // would Run() it (double-Run). brpc keeps request/response alive
      // until the leader Run()s done.
      flight->followers.push_back(LinkFollower{response, done, unlink});
      ++flight->waiters;
    }
  }

  if (leader) {
    submit_leader_flight(key, flight, request, response, done, unlink);
    return;
  }

  // Follower registered and handed `done` to the flight; return without
  // touching `done`. The leader's pool task completes us asynchronously.
}

void DisaggPDService::submit_leader_flight(
    const std::string& key,
    std::shared_ptr<LinkInFlight> flight,
    const proto::InstanceClusterInfo* request,
    proto::Status* response,
    ::google::protobuf::Closure* done,
    bool unlink) {
  LinkInstanceTask* task = new LinkInstanceTask{disagg_pd_service_impl_.get(),
                                                request,
                                                response,
                                                done,
                                                /*unlink=*/unlink};
  // Submit to the real-pthread link pool. On success the pool task runs the
  // handshake, publishes the result, then finalizes the singleflight entry.
  // We must NOT run the task inline on the brpc worker: that would re-enter
  // folly MemoryIdler stack introspection on a bthread stack (the
  // crash-loop this pool prevents). schedule() returns >=0 on success,
  // -1 on rejection only (see util/threadpool.h).
  if (link_instance_pool_ != nullptr &&
      link_instance_pool_->schedule([this, key, flight, task]() {
        const bool ok = run_link_instance_task(task, flight);
        finalize_leader_flight(key, flight, ok);
      }) >= 0) {
    return;
  }
  // Pool unavailable (nullptr) or schedule() rejected the task (-1).
  // Publish a false result, then finalize with ok=false so any followers
  // already registered on this flight are mirrored the failure and their
  // dones are Run() rather than leaked. Fail this leader's RPC fast on the
  // brpc worker without entering the blocking handshake. std::unique_ptr
  // frees the task; ClosureGuard runs done exactly once.
  LOG(ERROR) << "link_instance_pool schedule failed for "
             << (unlink ? "UnlinkInstance" : "LinkInstance")
             << "; failing the RPC fast instead of running inline on the "
                "brpc worker (which would re-introduce the bthread stack "
                "corruption this pool prevents).";
  std::unique_ptr<LinkInstanceTask> owned(task);
  brpc::ClosureGuard done_guard(task->done);
  task->response->set_ok(false);
  task->response->set_status_msg(unlink ? "unlink pool unavailable"
                                        : "link pool unavailable");
  flight->result.setValue(false);
  finalize_leader_flight(key, flight, /*ok=*/false);
}

void DisaggPDService::finalize_leader_flight(
    const std::string& key,
    std::shared_ptr<LinkInFlight> flight,
    bool ok) {
  // Runs on the leader's pool thread (real pthread), or on the brpc worker
  // when the pool was unavailable. Atomically drain the follower list AND
  // erase the map entry under the same lock, so a late duplicate arriving
  // in the gap between drain and erase cannot register onto a flight whose
  // leader has already finished (which would leak: that follower's done
  // would never Run, since followers no longer block on
  // result.getFuture().get() to self-resolve). With the entry erased, a late
  // duplicate instead finds no in-flight key and becomes a fresh leader.
  // Run() the drained followers OUTSIDE the lock so we do not hold the
  // mutex across done->Run() (which takes brpc's internal locks / wakes
  // waiters). `pending` is a private copy swapped out under the lock, so the
  // lock-free iteration is safe even if a new leader reuses the same key.
  std::vector<LinkFollower> pending;
  {
    std::lock_guard<std::mutex> lock(link_singleflight_mutex_);
    auto it = link_in_flight_.find(key);
    if (it != link_in_flight_.end() && it->second == flight) {
      link_in_flight_.erase(it);
    }
    pending.swap(flight->followers);
    // Release the admission budget occupied by the drained followers.
    // Guard against underflow: a saturated-reject follower never reaches
    // the vector, but defensive min() keeps the count correct under any
    // future reordering.
    flight->waiters -= std::min(flight->waiters, pending.size());
  }
  for (const auto& f : pending) {
    f.response->set_ok(ok);
    if (!ok) {
      f.response->set_status_msg(f.unlink
                                     ? "unlink handshake failed (coalesced)"
                                     : "link handshake failed (coalesced)");
    }
    // Each follower registered without a ClosureGuard; Run it exactly
    // once here on the pool thread. brpc keeps each follower's
    // request/response alive until this Run() returns.
    f.done->Run();
  }
}

}  // namespace xllm
