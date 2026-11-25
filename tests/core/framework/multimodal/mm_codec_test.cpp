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

#include "core/framework/multimodal/mm_codec.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

namespace xllm {
namespace {

std::string encode_h264_video(int64_t frame_count,
                              int64_t height,
                              int64_t width) {
  const auto video = torch::arange(frame_count * 3 * height * width,
                                   torch::TensorOptions().dtype(torch::kInt32))
                         .remainder(256)
                         .to(torch::kUInt8)
                         .reshape({frame_count, 3, height, width});
  FFmpegVideoEncoder encoder;
  std::string raw_data;
  EXPECT_TRUE(encoder.encode(video, /*fps=*/25.0, "h264", raw_data));
  EXPECT_FALSE(raw_data.empty());
  return raw_data;
}

TEST(FFmpegVideoDecoderTest, DecodeConstantResolutionUnchanged) {
  const std::string video = encode_h264_video(
      /*frame_count=*/5, /*height=*/48, /*width=*/64);
  FFmpegVideoDecoder decoder;
  torch::Tensor frames;
  VideoMetadata metadata;

  ASSERT_TRUE(decoder.decode(video, frames, metadata));
  EXPECT_EQ(frames.sizes(), (std::vector<int64_t>{5, 3, 48, 64}));
  EXPECT_EQ(frames.scalar_type(), torch::kUInt8);
  EXPECT_EQ(metadata.total_num_frames, 5);
}

TEST(FFmpegVideoDecoderTest, DecodeResolutionChangeScalesToFirstFrame) {
  const std::string video =
      encode_h264_video(/*frame_count=*/5, /*height=*/48, /*width=*/64) +
      encode_h264_video(/*frame_count=*/3, /*height=*/16, /*width=*/32) +
      encode_h264_video(/*frame_count=*/2, /*height=*/48, /*width=*/64);
  FFmpegVideoDecoder decoder;
  torch::Tensor frames;
  VideoMetadata metadata;

  ASSERT_TRUE(decoder.decode(video, frames, metadata));
  EXPECT_EQ(frames.sizes(), (std::vector<int64_t>{10, 3, 48, 64}));
  EXPECT_EQ(metadata.total_num_frames, 10);
}

}  // namespace
}  // namespace xllm
