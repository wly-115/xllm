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

#include "api_service/mm_service_utils.h"

#include <google/protobuf/util/json_util.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "api_service/completion_json_parser.h"
#include "common.pb.h"
#include "completion.pb.h"
#include "core/framework/encoder_result.h"
#include "core/framework/multimodal/mm_data.h"
#include "multimodal.pb.h"

namespace xllm::mm_service_utils {
namespace {

TEST(MMServiceUtilsTest, AppendsPayloadAndTracksOffsets) {
  std::string payload;
  proto::BinaryRef first;
  proto::BinaryRef second;

  append_binary_payload("audio", first, payload);
  append_binary_payload("video", second, payload);

  EXPECT_EQ(first.offset(), 0u);
  EXPECT_EQ(first.length(), 5u);
  EXPECT_EQ(second.offset(), 5u);
  EXPECT_EQ(second.length(), 5u);
  EXPECT_EQ(payload, "audiovideo");
}

TEST(MMServiceUtilsTest, SupportsEmptyPayloadEntry) {
  std::string payload = "prefix";
  proto::BinaryRef binary_ref;

  append_binary_payload("", binary_ref, payload);

  EXPECT_EQ(binary_ref.offset(), 6u);
  EXPECT_EQ(binary_ref.length(), 0u);
  EXPECT_EQ(payload, "prefix");
}

TEST(MMServiceUtilsTest, FillsBase64MediaSource) {
  proto::MediaSource source;
  source.mutable_binary()->set_length(1);
  std::string payload;

  fill_media_source("media", "audio", false, source, payload);

  EXPECT_EQ(source.type(), "base64");
  EXPECT_EQ(source.name(), "audio");
  EXPECT_EQ(source.base64(), "bWVkaWE=");
  EXPECT_FALSE(source.has_binary());
  EXPECT_TRUE(payload.empty());
}

TEST(MMServiceUtilsTest, FillsBinaryMediaSource) {
  proto::MediaSource source;
  source.set_base64("stale");
  std::string payload = "prefix";

  fill_media_source("media", "video", true, source, payload);

  EXPECT_EQ(source.type(), "binary");
  EXPECT_EQ(source.name(), "video");
  ASSERT_TRUE(source.has_binary());
  EXPECT_EQ(source.binary().offset(), 6u);
  EXPECT_EQ(source.binary().length(), 5u);
  EXPECT_TRUE(source.base64().empty());
  EXPECT_EQ(payload, "prefixmedia");
}

TEST(MMServiceUtilsTest, RejectsInvalidMessageContentType) {
  proto::MMChatRequest request;
  proto::MMInputData* content = request.add_messages()->add_content();
  content->set_type("invalid");
  std::vector<Message> messages;

  const Status status =
      build_messages(request.messages(), messages, /*image_limit=*/1);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(status.message(), "message content type is invalid.");
}

TEST(MMServiceUtilsTest, RejectsMessageExceedingImageLimit) {
  proto::MMChatRequest request;
  proto::MMChatMessage* message = request.add_messages();
  for (const std::string& url : {"first", "second"}) {
    proto::MMInputData* content = message->add_content();
    content->set_type("image_url");
    content->mutable_image_url()->set_url(url);
  }
  std::vector<Message> messages;

  const Status status =
      build_messages(request.messages(), messages, /*image_limit=*/1);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(status.message(),
            "Number of images in a single message exceeds the allowed image "
            "limit.");
}

TEST(MMServiceUtilsTest, PreservesRequestStrings) {
  proto::MMChatRequest request;
  proto::MMChatMessage* message = request.add_messages();
  message->set_role("user");
  const std::string payload(4096, 'x');
  proto::MMInputData* text = message->add_content();
  text->set_type("text");
  text->set_text(payload);
  proto::MMInputData* image = message->add_content();
  image->set_type("image_url");
  image->mutable_image_url()->set_url(payload);
  (*image->mutable_image_url()->mutable_headers())["key"] = "image";
  proto::MMInputData* video = message->add_content();
  video->set_type("video_url");
  video->mutable_video_url()->set_url(payload);
  (*video->mutable_video_url()->mutable_headers())["key"] = "video";
  proto::MMInputData* audio = message->add_content();
  audio->set_type("audio_url");
  audio->mutable_audio_url()->set_url(payload);
  (*audio->mutable_audio_url()->mutable_headers())["key"] = "audio";
  std::vector<Message> messages;

  const Status status =
      build_messages(request.messages(), messages, /*image_limit=*/1);
  ASSERT_TRUE(status.ok());
  ASSERT_TRUE(text->has_text());
  EXPECT_EQ(text->text(), payload);
  EXPECT_EQ(image->image_url().url(), payload);
  EXPECT_EQ(video->video_url().url(), payload);
  EXPECT_EQ(audio->audio_url().url(), payload);
  ASSERT_EQ(messages.size(), 1u);
  EXPECT_EQ(messages.front().role, "user");
  const auto& contents = std::get<MMContentVec>(messages.front().content);
  ASSERT_EQ(contents.size(), 4u);
  EXPECT_EQ(contents[0].text, payload);
  EXPECT_EQ(contents[1].image_url.url, payload);
  EXPECT_EQ(contents[2].video_url.url, payload);
  EXPECT_EQ(contents[3].audio_url.url, payload);
  EXPECT_EQ(contents[1].image_url.headers.at("key"), "image");
  EXPECT_EQ(contents[2].video_url.headers.at("key"), "video");
  EXPECT_EQ(contents[3].audio_url.headers.at("key"), "audio");
}

TEST(MMServiceUtilsTest, PreservesTextOnValidationFailure) {
  proto::MMChatRequest request;
  proto::MMChatMessage* message = request.add_messages();
  proto::MMInputData* text = message->add_content();
  text->set_type("text");
  const std::string payload(4096, 'x');
  text->set_text(payload);
  message->add_content()->set_type("invalid");
  std::vector<Message> messages;

  const Status status =
      build_messages(request.messages(), messages, /*image_limit=*/1);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_TRUE(text->has_text());
  EXPECT_EQ(text->text(), payload);
}

TEST(MMServiceUtilsTest, DecodesEmbeddingSourcesFromPreparedCompletion) {
  proto::CompletionRequest request;
  request.mutable_routing()->set_prefill_name("prefill");
  auto* prompt = request.mutable_multimodal_prompt();
  prompt->set_model_revision("revision");
  prompt->add_token_ids(42);
  auto* metadata = prompt->mutable_mm_data();
  metadata->set_is_item_vec(true);
  metadata->set_type(MMType::IMAGE);
  auto* item = metadata->add_items();
  item->set_type(MMType::IMAGE);
  item->set_mm_item_index(7);
  item->mutable_state()->set_mm_token_num(1);
  item->mutable_state()->set_token_pos_length(1);
  auto* source = prompt->add_sources();
  source->set_mm_item_index(7);
  source->set_endpoint("encoder:1234");

  std::string json;
  ASSERT_TRUE(google::protobuf::util::MessageToJsonString(request, &json).ok());
  auto [status, prepared] = preprocess_completion_prompt(json);
  ASSERT_TRUE(status.ok()) << status.message();
  proto::CompletionRequest decoded;
  ASSERT_TRUE(
      google::protobuf::util::JsonStringToMessage(prepared, &decoded).ok());
  PreparedMultimodalInput input;
  std::vector<EmbeddingReceiveSource> sources;
  const auto decode = [&](int64_t expected_columns) {
    return decode_multimodal_prompt(decoded,
                                    /*image_limit=*/1,
                                    "prefill",
                                    std::string("revision"),
                                    expected_columns,
                                    /*expected_dtype=*/torch::kFloat32,
                                    input,
                                    sources);
  };
  // Rows come from the item's mm_token_num and the row layout from the model.
  ASSERT_TRUE(decode(/*expected_columns=*/8).ok());
  EXPECT_EQ(input.token_ids, std::vector<int32_t>{42});
  EXPECT_TRUE(input.media.empty());
  ASSERT_EQ(sources.size(), 1u);
  EXPECT_EQ(sources.front().endpoint, "encoder:1234");
  EXPECT_EQ(sources.front().item,
            (EmbeddingItemDescriptor{{{1, 8}, torch::kFloat32}, 7}));

  const auto unknown_layout = decode(/*expected_columns=*/0);
  EXPECT_EQ(unknown_layout.code(), StatusCode::INVALID_ARGUMENT);
  EXPECT_EQ(unknown_layout.message(),
            "Embedding receive requires a known row layout");
}

}  // namespace
}  // namespace xllm::mm_service_utils
