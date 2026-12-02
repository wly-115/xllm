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

#include "api_service/encoder_service_impl.h"

#include <glog/logging.h>

#include <optional>
#include <utility>

#include "api_service/request_admission.h"
#include "core/distributed_runtime/vlm_master.h"
#include "core/framework/config/model_config.h"
#include "core/framework/encoder_result.h"
#include "core/framework/request/encode_request.h"
#include "core/runtime/xservice_client.h"
#include "core/util/hash_util.h"
#include "core/util/scope_guard.h"

namespace xllm {
namespace {

bool finish_encoder_error(EncoderCall& call, const Status& status) {
  auto& response = call.response();
  response.set_code(encoder_status_to_proto(status));
  response.set_message(status.message());
  return call.finish_proto(status);
}

bool expected_engine_matches(const proto::EncoderRequest& request) {
  if (!request.has_expected_engine()) {
    return true;
  }
  const auto registered =
      XServiceClient::get_instance()->registered_provider_snapshot();
  const auto& expected = request.expected_engine();
  return registered && registered->role == proto::ENGINE_ROLE_ENCODER &&
         registered->engine.provider_id() == expected.provider_id() &&
         registered->engine.engine_uid() == expected.engine_uid() &&
         registered->engine.profile_digest() == expected.profile_digest() &&
         registered->engine.incarnation_id() == expected.incarnation_id();
}

}  // namespace

EncoderServiceImpl::EncoderServiceImpl(VLMMaster* master) : master_(master) {
  CHECK(master_ != nullptr);
  const ModelConfig& config = ModelConfig::get_instance();
  model_revision_ =
      config.model_id().empty() ? config.model() : config.model_id();
}

void EncoderServiceImpl::process_async(std::shared_ptr<EncoderCall> call) {
  if (!call->request_payload_status().ok()) {
    finish_encoder_error(*call, call->request_payload_status());
    return;
  }
  const auto& request = call->request();
  if (request.request_uid().empty() || request.image_url().empty() ||
      request.model_revision() != model_revision_) {
    finish_encoder_error(*call,
                         {StatusCode::INVALID_ARGUMENT,
                          "Invalid encoder request media identity or model"});
    return;
  }
  if (!expected_engine_matches(request)) {
    finish_encoder_error(
        *call, {StatusCode::UNAVAILABLE, "Encoder target identity changed"});
    return;
  }
  if (master_->get_rate_limiter()->is_limited()) {
    finish_encoder_error(*call,
                         api_service_internal::rate_limiter_rejection_status(
                             *master_->get_rate_limiter()));
    return;
  }
  ScopeGuard rate_limit_guard(
      [this] { master_->get_rate_limiter()->decrease_one_request(); });

  EncodeInput input{.image_url = request.image_url(),
                    .request_uid = request.request_uid(),
                    .mm_item_index = request.mm_item_index()};
  if (!request.mm_hash().empty()) {
    if (request.mm_hash().size() != XXH3_128BITS_HASH_VALUE_LEN) {
      finish_encoder_error(
          *call,
          {StatusCode::INVALID_ARGUMENT, "Invalid encoder media hash length"});
      return;
    }
    input.media_key.emplace(
        reinterpret_cast<const uint8_t*>(request.mm_hash().data()));
  }
  master_->handle_encode_request(
      std::move(input), call.get(), [call](const EncoderResult& result) {
        if (call->is_disconnected()) {
          return finish_encoder_error(
              *call, {StatusCode::CANCELLED, "Encoder request was cancelled"});
        }
        encoder_result_to_proto(result, &call->response());
        return call->finish_proto(result.status);
      });
  // VLMMaster owns the slot after the request is handed over.
  rate_limit_guard.dismiss();
}

}  // namespace xllm
