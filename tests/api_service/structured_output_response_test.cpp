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

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "api_service/stream_output_parser.h"
#include "api_service/utils.h"
#include "core/framework/config/service_config.h"
#include "core/framework/request/request_params.h"
#include "function_call/function_call_parser.h"

namespace xllm {
namespace {

TEST(StructuredOutputResponseTest, XGrammarPreservesResponseInBothPaths) {
  const std::string previous_backend =
      ServiceConfig::get_instance().structured_output_backend();
  ServiceConfig::get_instance().structured_output_backend("xgrammar");

  RequestParams params;
  params.response_format = ResponseFormatType::REGEX;
  params.response_format_regex = "yes";
  const std::vector<JsonTool> tools = {JsonTool(
      "function", JsonFunction("weather", "", nlohmann::json::object()))};
  const std::string tool_format = "qwen25";
  const std::string reasoning_format = "qwen3";
  const auto formats = api_service::resolve_chat_response_parser_formats(
      params, tool_format, reasoning_format);
  EXPECT_FALSE(
      api_service::should_run_tool_call_parser(tools, formats.tool_call));

  const std::string text =
      "<think>plan</think>answer<tool_call>\n"
      "{\"name\":\"weather\",\"arguments\":{\"city\":\"Beijing\"}}\n"
      "</tool_call>";

  StreamOutputParser parser(
      tools, formats.tool_call, formats.reasoning, formats.force_reasoning);
  EXPECT_FALSE(parser.is_tool_call());
  EXPECT_FALSE(parser.is_reasoning());

  std::string streamed_content;
  std::string streamed_reasoning;
  for (const char chunk : text) {
    std::string current(1, chunk);
    if (parser.is_reasoning()) {
      auto result = parser.get_reasoning_parser(0)->parse_stream_chunk(current);
      current = result.normal_text.value_or("");
      streamed_reasoning += result.reasoning_text.value_or("");
    }
    if (!current.empty() && parser.is_tool_call()) {
      auto result =
          parser.get_tool_call_parser(0)->parse_streaming_increment(current);
      streamed_content += result.normal_text;
    } else {
      streamed_content += current;
    }
  }
  EXPECT_EQ(streamed_content, text);
  EXPECT_EQ(streamed_reasoning, "");

  std::string nonstream_content = text;
  if (!formats.reasoning.empty()) {
    ReasoningParser reasoning_parser(
        formats.reasoning, false, formats.force_reasoning);
    auto result = reasoning_parser.parse_non_stream(nonstream_content);
    nonstream_content = result.normal_text.value_or("");
  }
  if (api_service::should_run_tool_call_parser(tools, formats.tool_call) &&
      !nonstream_content.empty()) {
    auto result = api_service::process_tool_calls(
        nonstream_content, tools, formats.tool_call, "stop");
    nonstream_content = result.text;
  }
  EXPECT_EQ(nonstream_content, text);

  ServiceConfig::get_instance().structured_output_backend(previous_backend);
}

}  // namespace
}  // namespace xllm
