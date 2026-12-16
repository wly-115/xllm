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

#include "core/framework/request/dit_admission_validator.h"

#include <torch/torch.h>

#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "core/framework/request/dit_input_sources.h"

namespace xllm {
namespace {

constexpr int64_t kMiniMaxH3HiddenSize = 5120;
constexpr int64_t kQwenImage21HiddenSize = 4096;

bool fail_invalid(Status& status, std::string message) {
  status = Status(StatusCode::INVALID_ARGUMENT, std::move(message));
  return false;
}

bool is_remote_tensor_ref(const NamedTensor& named_tensor) {
  const bool* is_remote =
      get_tensor_parameter<bool>(named_tensor.parameters, "is_remote_ref");
  return is_remote != nullptr && *is_remote;
}

// Returns {seq_len, hidden_size} for either an inline 2D tensor or a parsed
// remote_tensor_ref placeholder (already syntax-validated by
// dit_request_parser).
bool validate_external_embed_shape(const NamedTensor& named_tensor,
                                   int64_t expected_hidden_size,
                                   int64_t& seq_len_out,
                                   Status& status) {
  int64_t hidden_size = 0;
  if (is_remote_tensor_ref(named_tensor)) {
    const std::vector<int64_t>* remote_shape =
        get_tensor_parameter<std::vector<int64_t>>(named_tensor.parameters,
                                                   "remote_shape");
    if (remote_shape == nullptr || remote_shape->size() != 2 ||
        (*remote_shape)[0] <= 0 || (*remote_shape)[1] <= 0) {
      return fail_invalid(
          status,
          named_tensor.name + " remote_tensor_ref requires positive 2D shape");
    }
    seq_len_out = (*remote_shape)[0];
    hidden_size = (*remote_shape)[1];
  } else {
    const torch::Tensor& tensor = named_tensor.tensor;
    if (!tensor.defined() || tensor.dim() != 2 || tensor.size(0) <= 0 ||
        tensor.size(1) <= 0 || !tensor.is_floating_point()) {
      return fail_invalid(
          status,
          named_tensor.name +
              " must be a non-empty 2D [T, D] floating-point tensor");
    }
    seq_len_out = tensor.size(0);
    hidden_size = tensor.size(1);
  }
  if (expected_hidden_size > 0 && hidden_size != expected_hidden_size) {
    return fail_invalid(status,
                        named_tensor.name + " hidden_size mismatch: expected " +
                            std::to_string(expected_hidden_size) + ", got " +
                            std::to_string(hidden_size));
  }
  return true;
}

bool validate_int64_param_len(const TensorParameters& parameters,
                              std::string_view param_name,
                              int64_t expected_len,
                              bool required,
                              Status& status) {
  const std::vector<int64_t>* values =
      get_tensor_parameter<std::vector<int64_t>>(parameters, param_name);
  if (values == nullptr) {
    return required ? fail_invalid(status,
                                   "Missing required tensor parameter: " +
                                       std::string(param_name))
                    : true;
  }
  if (static_cast<int64_t>(values->size()) != expected_len) {
    return fail_invalid(status,
                        std::string(param_name) + " length (" +
                            std::to_string(values->size()) +
                            ") must match sequence length (" +
                            std::to_string(expected_len) + ")");
  }
  return true;
}

bool check_prompt_embed_presence(
    const DiTRequestParams& params,
    bool enable_text_encoder,
    std::string_view model_label,
    std::optional<NamedTensorConstRef>& prompt_embed_out,
    Status& status) {
  prompt_embed_out =
      params.input_params.tensor_sources.get_named_tensor("prompt_embed");
  if (!prompt_embed_out.has_value() && !enable_text_encoder) {
    return fail_invalid(status,
                        std::string(model_label) +
                            " requires prompt_embed when "
                            "--dit_enable_text_encoder=false");
  }
  return true;
}

bool validate_qwen_image_21_branch(const NamedTensor& branch,
                                   size_t media_count,
                                   Status& status) {
  int64_t seq_len = 0;
  if (!validate_external_embed_shape(
          branch, kQwenImage21HiddenSize, seq_len, status)) {
    return false;
  }
  if (!validate_int64_param_len(branch.parameters,
                                "prompt_embeds_mask",
                                seq_len,
                                /*required=*/false,
                                status) ||
      !validate_int64_param_len(branch.parameters,
                                "image_pad_mask",
                                seq_len,
                                /*required=*/media_count > 0,
                                status)) {
    return false;
  }
  if (media_count > 0 &&
      !validate_int64_param_len(branch.parameters,
                                "input_image_sizes",
                                static_cast<int64_t>(media_count * 2),
                                /*required=*/true,
                                status)) {
    return false;
  }
  return true;
}

}  // namespace

uint64_t estimate_minimax_h3_raw_video_output_bytes(
    const DiTGenerationParams& gen) {
  const int64_t raw_w = gen.width > 0 ? gen.width : 1280;
  const int64_t raw_h = gen.height > 0 ? gen.height : 720;
  const int64_t aligned_w = ((raw_w + 15) / 16) * 16;
  const int64_t aligned_h = ((raw_h + 15) / 16) * 16;
  const double fps = gen.video_fps > 0.0 ? gen.video_fps : 24.0;
  const int64_t raw_frames =
      gen.num_frames > 0
          ? static_cast<int64_t>(gen.num_frames)
          : static_cast<int64_t>(std::llround(gen.seconds * fps));
  const int64_t aligned_frames =
      raw_frames > 1 ? ((raw_frames - 1) / 4) * 4 + 1 : 1;
  const uint64_t rgb_bytes = static_cast<uint64_t>(aligned_w) *
                             static_cast<uint64_t>(aligned_h) * 3ULL *
                             static_cast<uint64_t>(aligned_frames);
  const int64_t sample_rate =
      gen.audio_sampling_rate > 0 ? gen.audio_sampling_rate : 32000;
  const int64_t seconds = gen.seconds > 0 ? gen.seconds : 5;
  const uint64_t audio_bytes = static_cast<uint64_t>(seconds) *
                               static_cast<uint64_t>(sample_rate) *
                               sizeof(float);
  const uint64_t count =
      gen.num_videos_per_prompt > 0 ? gen.num_videos_per_prompt : 1ULL;
  return (rgb_bytes + audio_bytes) * count;
}

bool validate_dit_model_admission(std::string_view model_type,
                                  const DiTRequestParams& params,
                                  bool enable_text_encoder,
                                  Status& status,
                                  uint64_t max_raw_video_output_bytes,
                                  bool enable_stage_tensor_transfer) {
  if (!enable_stage_tensor_transfer) {
    for (const NamedTensor& named_tensor :
         params.input_params.tensor_sources.entries()) {
      if (is_remote_tensor_ref(named_tensor)) {
        return fail_invalid(status,
                            named_tensor.name +
                                " remote_tensor_ref requires "
                                "--enable_stage_tensor_transfer=true on DiT");
      }
    }
  }

  if (model_type == "MiniMaxH3Pipeline" ||
      model_type == "MiniMaxH3ModularPipeline") {
    if (max_raw_video_output_bytes > 0) {
      const uint64_t estimated_bytes =
          estimate_minimax_h3_raw_video_output_bytes(params.generation_params);
      if (estimated_bytes > max_raw_video_output_bytes) {
        status =
            Status(StatusCode::RESOURCE_EXHAUSTED,
                   "MiniMax-H3 estimated uncompressed video+audio output (" +
                       std::to_string(estimated_bytes) +
                       " bytes) exceeds worker->master limit (" +
                       std::to_string(max_raw_video_output_bytes) +
                       " bytes); enable --dit_enable_worker_video_encode=true");
        return false;
      }
    }
  }

  if (model_type == "MiniMaxH3ImagePipeline" &&
      params.generation_params.vae_preencode_only) {
    if (params.generation_params.vae_cache_key.empty()) {
      return fail_invalid(
          status,
          "MiniMax-H3-Image vae_preencode_only requires non-empty "
          "vae_cache_key");
    }
    if (params.input_params.media_sources.empty()) {
      return fail_invalid(
          status,
          "MiniMax-H3-Image vae_preencode_only requires at least one "
          "reference image");
    }
    return true;
  }

  if (model_type == "MiniMaxH3ImagePipeline" ||
      model_type == "MiniMaxH3Pipeline" ||
      model_type == "MiniMaxH3ModularPipeline") {
    std::optional<NamedTensorConstRef> prompt_embed;
    if (!check_prompt_embed_presence(
            params, enable_text_encoder, model_type, prompt_embed, status) ||
        !prompt_embed.has_value()) {
      return !prompt_embed.has_value() && enable_text_encoder;
    }
    int64_t seq_len = 0;
    return validate_external_embed_shape(
               prompt_embed->get(), kMiniMaxH3HiddenSize, seq_len, status) &&
           validate_int64_param_len(prompt_embed->get().parameters,
                                    "prompt_token_tags",
                                    seq_len,
                                    /*required=*/true,
                                    status);
  }

  if (model_type == "QwenImage21Pipeline") {
    std::optional<NamedTensorConstRef> prompt_embed;
    if (!check_prompt_embed_presence(params,
                                     enable_text_encoder,
                                     "Qwen-Image-2.1",
                                     prompt_embed,
                                     status) ||
        !prompt_embed.has_value()) {
      return !prompt_embed.has_value() && enable_text_encoder;
    }
    const size_t media_count = params.input_params.media_sources.size();
    if (!validate_qwen_image_21_branch(
            prompt_embed->get(), media_count, status)) {
      return false;
    }
    std::optional<NamedTensorConstRef> neg_embed =
        params.input_params.tensor_sources.get_named_tensor(
            "negative_prompt_embed");
    return !neg_embed.has_value() ||
           validate_qwen_image_21_branch(neg_embed->get(), media_count, status);
  }

  if (model_type == "QwenImageEditPlusPipeline") {
    std::optional<NamedTensorConstRef> prompt_embed;
    if (!check_prompt_embed_presence(params,
                                     enable_text_encoder,
                                     "Qwen-Image-Edit-Plus",
                                     prompt_embed,
                                     status) ||
        !prompt_embed.has_value()) {
      return !prompt_embed.has_value() && enable_text_encoder;
    }
    int64_t seq_len = 0;
    if (!validate_external_embed_shape(
            prompt_embed->get(), /*expected_hidden_size=*/0, seq_len, status)) {
      return false;
    }
    std::optional<NamedTensorConstRef> neg_embed =
        params.input_params.tensor_sources.get_named_tensor(
            "negative_prompt_embed");
    if (neg_embed.has_value() &&
        !validate_external_embed_shape(
            neg_embed->get(), /*expected_hidden_size=*/0, seq_len, status)) {
      return false;
    }
    if (!enable_text_encoder &&
        params.generation_params.true_cfg_scale > 1.0f &&
        !params.input_params.negative_prompt.empty() &&
        !neg_embed.has_value()) {
      return fail_invalid(
          status,
          "Qwen-Image-Edit-Plus requires negative_prompt_embed when "
          "--dit_enable_text_encoder=false and CFG is enabled");
    }
  }
  return true;
}

}  // namespace xllm
