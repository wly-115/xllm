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

#include "processors/qwen2_vl_prompt_processor.h"

#include <glog/logging.h>

#include <algorithm>
#include <cassert>
#include <cstdint>

namespace xllm {

Qwen2VLPromptProcessor::Qwen2VLPromptProcessor(const ModelArgs& args) {
  merge_size_ = args.mm_image_merge_size();
  vision_start_token_id_ = args.vision_start_token_id();
  vision_end_token_id_ = args.vision_end_token_id();
  image_token_id_ = args.image_token_id();
  video_token_id_ = args.video_token_id();
}

bool Qwen2VLPromptProcessor::process(std::string& prompt,
                                     const MMData& mm_data) {
  torch::Tensor image_grid_thw;
  if (auto res = mm_data.get<torch::Tensor>("image_grid_thw")) {
    image_grid_thw = res.value();
  }

  torch::Tensor video_grid_thw;
  if (auto res = mm_data.get<torch::Tensor>("video_grid_thw")) {
    video_grid_thw = res.value();
  }

  if (!image_grid_thw.defined() && !video_grid_thw.defined()) {
    return true;
  }

  const int32_t merge_length = merge_size_ * merge_size_;
  int32_t total_image_token = 0;
  if (image_grid_thw.defined()) {
    const int64_t count = image_grid_thw.sizes()[0];
    for (int64_t idx = 0; idx < count; ++idx) {
      total_image_token +=
          image_grid_thw[idx].prod().item<int32_t>() / merge_length;
    }
  }

  int32_t total_video_token = 0;
  if (video_grid_thw.defined()) {
    const int64_t count = video_grid_thw.sizes()[0];
    for (int64_t idx = 0; idx < count; ++idx) {
      total_video_token +=
          video_grid_thw[idx].prod().item<int32_t>() / merge_length;
    }
  }

  size_t total_token_len = total_image_token * image_token_.size() +
                           total_video_token * video_token_.size();
  std::string data;
  data.reserve(prompt.size() + total_token_len);

  const int64_t expected_image_count =
      image_grid_thw.defined() ? image_grid_thw.sizes()[0] : 0;
  const int64_t expected_video_count =
      video_grid_thw.defined() ? video_grid_thw.sizes()[0] : 0;

  int32_t image_index = 0;
  int32_t video_index = 0;
  const torch::Tensor* grid_thw = nullptr;
  const std::string* token = nullptr;
  int32_t* index = nullptr;

  size_t begin = 0;
  auto pair = find_vision_token(prompt, begin);
  while (pair.second != std::string::npos) {
    data.append(prompt, begin, pair.second - begin);
    if (pair.first == TokenType::IMAGE) {
      grid_thw = &image_grid_thw;
      token = &image_token_;
      index = &image_index;
    } else if (pair.first == TokenType::VIDEO) {
      grid_thw = &video_grid_thw;
      token = &video_token_;
      index = &video_index;
    } else {
      LOG(ERROR) << "Unexpected vision token type encountered in prompt.";
      return false;
    }

    if (!grid_thw->defined() || *index >= grid_thw->sizes()[0]) {
      LOG(ERROR) << "Vision placeholder count exceeds provided media count: "
                 << "index=" << *index << ", available="
                 << (grid_thw->defined() ? grid_thw->sizes()[0] : 0);
      return false;
    }

    int32_t token_num =
        (*grid_thw)[(*index)].prod().item<int32_t>() / merge_length;
    while (token_num--) {
      data.append(*token);
    }

    ++(*index);
    begin = pair.second + token->size();
    pair = find_vision_token(prompt, begin);
  }

  if (static_cast<int64_t>(image_index) != expected_image_count ||
      static_cast<int64_t>(video_index) != expected_video_count) {
    LOG(ERROR) << "Vision placeholder count mismatch: prompt has images="
               << image_index << ", videos=" << video_index
               << ", expected images=" << expected_image_count
               << ", videos=" << expected_video_count;
    return false;
  }

  if (begin < prompt.size()) {
    data.append(prompt, begin, std::string::npos);
  }
  prompt = std::move(data);
  return true;
}

bool Qwen2VLPromptProcessor::find_mm_spans(
    const std::vector<int32_t>& token_ids,
    MMData& mm_data) {
  auto start = token_ids.begin();
  int32_t global_mm_index = 0;
  int32_t offset = 0;
  int32_t length = 0;
  auto& mm_items = mm_data.items<MMItemVec>();
  while (true) {
    auto vision_start_it =
        std::find(start, token_ids.end(), vision_start_token_id_);
    if (vision_start_it == token_ids.end()) {
      break;
    }
    auto vision_end_it =
        std::find(vision_start_it + 1, token_ids.end(), vision_end_token_id_);
    if (vision_end_it == token_ids.end() ||
        vision_end_it <= vision_start_it + 1) {
      LOG(ERROR) << "Malformed vision token span in tokenized prompt.";
      return false;
    }
    if (static_cast<size_t>(global_mm_index) >= mm_items.size()) {
      LOG(ERROR) << "Tokenized vision spans exceed mm_items size: "
                 << global_mm_index << " >= " << mm_items.size();
      return false;
    }
    offset =
        static_cast<int32_t>(std::distance(token_ids.begin(), vision_start_it));
    length =
        static_cast<int32_t>(std::distance(vision_start_it + 1, vision_end_it));

    auto& item = mm_items[global_mm_index];
    int32_t next_token_id = *(vision_start_it + 1);
    if (next_token_id == image_token_id_ || next_token_id == video_token_id_) {
      item.mutable_state().mutable_token_pos() = {offset + 1, length};
      auto mask = torch::ones(
          {length},
          torch::TensorOptions().dtype(torch::kBool).device(torch::kCPU));
      item.mutable_state().mutable_mm_token_mask() = mask;
      item.mutable_state().mutable_mm_token_num() = length;
    }
    ++global_mm_index;
    start = std::next(vision_end_it);
  }
  return true;
}

std::pair<Qwen2VLPromptProcessor::TokenType, size_t>
Qwen2VLPromptProcessor::find_vision_token(const std::string& prompt,
                                          size_t begin) {
  auto img_pos = prompt.find(image_token_, begin);
  auto vid_pos = prompt.find(video_token_, begin);

  if (img_pos == std::string::npos && vid_pos == std::string::npos) {
    return {TokenType::INVALID, std::string::npos};
  } else if (vid_pos == std::string::npos) {
    return {TokenType::IMAGE, img_pos};
  } else if (img_pos == std::string::npos) {
    return {TokenType::VIDEO, vid_pos};
  } else {
    return img_pos < vid_pos ? std::make_pair(TokenType::IMAGE, img_pos)
                             : std::make_pair(TokenType::VIDEO, vid_pos);
  }
}

}  // namespace xllm
