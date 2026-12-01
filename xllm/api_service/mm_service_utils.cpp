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

#include "api_service/mm_service_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>

#include "chat.pb.h"
#include "completion.pb.h"
#include "core/common/constants.h"
#include "core/framework/encoder_result.h"
#include "core/framework/multimodal/mm_batch_data.h"
#include "core/framework/multimodal/mm_codec.h"
#include "core/framework/multimodal/mm_data.h"
#include "provider.pb.h"

namespace xllm::mm_service_utils {
namespace {

bool has_embedding_sources(const proto::MultimodalPrompt& prompt) {
  return std::any_of(
      prompt.sources().begin(), prompt.sources().end(), [](const auto& source) {
        return source.has_mm_item_index() || !source.endpoint().empty();
      });
}

template <typename Request>
Status validate_embedding_prompt(const Request& request) {
  const proto::MultimodalPrompt& prompt = request.multimodal_prompt();
  constexpr size_t kMaxEmbeddingPromptBytes = 256 * kBytesPerMiB;
  if (prompt.ByteSizeLong() > kMaxEmbeddingPromptBytes) {
    return {StatusCode::INVALID_ARGUMENT,
            "Multimodal prompt with embedding sources exceeds " +
                std::to_string(kMaxEmbeddingPromptBytes) + " bytes"};
  }
  if (!request.token_ids().empty() && !std::equal(request.token_ids().begin(),
                                                  request.token_ids().end(),
                                                  prompt.token_ids().begin(),
                                                  prompt.token_ids().end())) {
    return {StatusCode::INVALID_ARGUMENT,
            "Top-level tokens differ from the multimodal prompt tokens"};
  }
  if constexpr (requires { request.input_tensors_size(); }) {
    if (request.input_tensors_size() != 0) {
      return {StatusCode::INVALID_ARGUMENT,
              "Embedding sources cannot be combined with legacy input tensors"};
    }
  }
  return {};
}

template <typename Request>
Status decode_multimodal_prompt_impl(
    const Request& request,
    int32_t image_limit,
    const std::string& local_instance_name,
    const std::optional<std::string>& registered_model_revision,
    int64_t expected_columns,
    torch::ScalarType expected_dtype,
    PreparedMultimodalInput& input,
    std::vector<EmbeddingReceiveSource>& embedding_sources) {
  embedding_sources.clear();
  if (!request.has_multimodal_prompt()) {
    return {StatusCode::INVALID_ARGUMENT, "Missing multimodal prompt"};
  }
  const proto::MultimodalPrompt& prompt = request.multimodal_prompt();
  if (!has_embedding_sources(prompt)) {
    return decode_prepared_multimodal_input(prompt, input);
  }

  if (request.routing().prefill_name() != local_instance_name) {
    return {StatusCode::INVALID_ARGUMENT,
            "Embedding sources must target the local instance"};
  }
  if (!registered_model_revision) {
    return {StatusCode::INVALID_ARGUMENT,
            "Embedding sources require the local instance to be registered"};
  }
  if (prompt.model_revision() != *registered_model_revision) {
    return {
        StatusCode::INVALID_ARGUMENT,
        "Embedding source model revision must match the registered provider"};
  }

  Status status = validate_embedding_prompt(request);
  if (!status.ok()) {
    return status;
  }
  const int32_t max_images = std::max(image_limit, 0);
  if (prompt.sources_size() > max_images) {
    return {StatusCode::INVALID_ARGUMENT,
            "Embedding source count exceeds the limit of " +
                std::to_string(max_images)};
  }
  auto data = proto_to_mmdata_entry(prompt.mm_data());
  if (!data) {
    return {StatusCode::INVALID_ARGUMENT,
            "Invalid multimodal metadata for embedding sources"};
  }
  // Also rejects non-item metadata and items without mm_item_index.
  std::vector<EmbeddingSpan> spans;
  status = data->collect_embedding_spans(
      static_cast<size_t>(prompt.token_ids_size()), spans);
  if (!status.ok()) {
    return status;
  }
  std::vector<EmbeddingReceiveSource> sources;
  std::unordered_map<uint32_t, int32_t> token_nums_by_item;
  token_nums_by_item.reserve(data->size());
  for (const auto& item : data->items<MMItemVec>()) {
    const auto& state = item.state();
    if (!token_nums_by_item
             .emplace(*state.mm_item_index(), state.mm_token_num())
             .second) {
      return {StatusCode::INVALID_ARGUMENT, "Duplicate mm_item_index"};
    }
  }
  sources.reserve(prompt.sources_size());
  for (const auto& source : prompt.sources()) {
    const auto item_tokens = token_nums_by_item.find(source.mm_item_index());
    if (source.has_media() || source.has_preprocessing_engine() ||
        source.endpoint().empty() || !source.has_mm_item_index() ||
        item_tokens == token_nums_by_item.end()) {
      return {StatusCode::INVALID_ARGUMENT,
              "Invalid embedding source or mm_item_index"};
    }

    EmbeddingReceiveSource decoded;
    // The item metadata owns the row count and the model owns the row layout,
    // so the source itself carries neither.
    const int64_t rows = item_tokens->second;
    if (rows <= 0 || expected_columns <= 0 ||
        expected_dtype == torch::ScalarType::Undefined) {
      return {StatusCode::INVALID_ARGUMENT,
              "Embedding receive requires a known row layout"};
    }
    decoded.item.tensor = {{rows, expected_columns}, expected_dtype};
    decoded.endpoint = source.endpoint();
    decoded.item.mm_item_index = source.mm_item_index();
    sources.emplace_back(std::move(decoded));
    token_nums_by_item.erase(item_tokens);
  }
  if (!token_nums_by_item.empty()) {
    return {StatusCode::INVALID_ARGUMENT,
            "Multimodal item has no embedding source"};
  }

  input = PreparedMultimodalInput{
      .token_ids = {prompt.token_ids().begin(), prompt.token_ids().end()},
      .metadata = std::move(*data),
      .embedding_spans = std::move(spans)};
  embedding_sources = std::move(sources);
  return {};
}

}  // namespace

Status decode_multimodal_prompt(
    const proto::ChatRequest& request,
    int32_t image_limit,
    const std::string& local_instance_name,
    const std::optional<std::string>& registered_model_revision,
    int64_t expected_columns,
    torch::ScalarType expected_dtype,
    PreparedMultimodalInput& input,
    std::vector<EmbeddingReceiveSource>& embedding_sources) {
  return decode_multimodal_prompt_impl(request,
                                       image_limit,
                                       local_instance_name,
                                       registered_model_revision,
                                       expected_columns,
                                       expected_dtype,
                                       input,
                                       embedding_sources);
}

Status decode_multimodal_prompt(
    const proto::CompletionRequest& request,
    int32_t image_limit,
    const std::string& local_instance_name,
    const std::optional<std::string>& registered_model_revision,
    int64_t expected_columns,
    torch::ScalarType expected_dtype,
    PreparedMultimodalInput& input,
    std::vector<EmbeddingReceiveSource>& embedding_sources) {
  return decode_multimodal_prompt_impl(request,
                                       image_limit,
                                       local_instance_name,
                                       registered_model_revision,
                                       expected_columns,
                                       expected_dtype,
                                       input,
                                       embedding_sources);
}

}  // namespace xllm::mm_service_utils
