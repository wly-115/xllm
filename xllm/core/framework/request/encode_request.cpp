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

#include "core/framework/request/encode_request.h"

#include <glog/logging.h>

#include <utility>

#include "api_service/call.h"
#include "core/common/rate_limiter.h"

namespace xllm {

EncodeRequest::EncodeRequest(MMData item,
                             int64_t cost,
                             Call* call,
                             Callback callback,
                             RateLimiter* rate_limiter)
    : item_(std::move(item)),
      cost_(cost),
      call_(call),
      callback_(std::move(callback)),
      rate_limiter_(rate_limiter) {
  CHECK(callback_);
  CHECK_GE(cost_, 0);
  CHECK(item_.hold<MMItemVec>());
  CHECK_EQ(item_.items<MMItemVec>().size(), 1u);
  const EmbeddingTransferRole& transfer_role = item_.embedding_transfer_role();
  CHECK(transfer_role.kind == EmbeddingTransferRole::Kind::ENCODE &&
        !transfer_role.request_id.empty())
      << "EncodeRequest requires one item with an ENCODE transfer role";
}

EncodeRequest::~EncodeRequest() {
  if (rate_limiter_ != nullptr) {
    rate_limiter_->decrease_one_request();
  }
}

void EncodeRequest::update_connection_status() {
  if (call_ != nullptr && call_->is_disconnected()) {
    set_cancel();
  }
}

void EncodeRequest::set_result(EncoderResult result) {
  result_ = std::move(result);
}

void EncodeRequest::finish() { respond(result_); }

void EncodeRequest::fail(Status status) {
  respond(EncoderResult{.status = std::move(status)});
}

void EncodeRequest::respond(const EncoderResult& result) {
  if (responded_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  callback_(result);
}

}  // namespace xllm
