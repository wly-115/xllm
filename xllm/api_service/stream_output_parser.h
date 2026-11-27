/* Copyright 2025-2026 The xLLM Authors.
Copyright 2024 The ScaleLLM Authors. All Rights Reserved.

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

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "function_call/function_call.h"
#include "parser/reasoning_parser.h"

namespace xllm {

struct SequenceParser {
  std::unique_ptr<function_call::FunctionCallParser> tool_call_parser;
  bool has_tool_call = false;
  std::unique_ptr<ReasoningParser> reasoning_parser_;
};

class StreamOutputParser {
 public:
  StreamOutputParser(const std::vector<function_call::JsonTool>& tools,
                     const std::string& tool_call_parser_format,
                     const std::string& reasoning_parser_format,
                     bool force_reasoning = false);

  ~StreamOutputParser() = default;

  bool is_tool_call();

  bool is_reasoning();

  void check_resize_for_index(size_t index);

  function_call::FunctionCallParser* get_tool_call_parser(size_t index);

  ReasoningParser* get_reasoning_parser(size_t index);

  bool get_has_tool_call(size_t index) {
    check_resize_for_index(index);
    return sequence_parsers_[index].has_tool_call;
  }

  void set_has_tool_call(size_t index, bool has_tool_call) {
    check_resize_for_index(index);
    sequence_parsers_[index].has_tool_call = has_tool_call;
  }

 private:
  // candidate tools of requests
  std::vector<function_call::JsonTool> tools_;
  // list of parsers for each sequence
  std::vector<SequenceParser> sequence_parsers_;
  std::string tool_call_parser_format_;
  std::string reasoning_parser_format_;
  bool force_reasoning_;
  bool tool_call_parser_enabled_ = false;
};

namespace api_service {

inline bool should_run_tool_call_parser(
    const std::vector<xllm::JsonTool>& tools,
    const function_call::FunctionCallParser& parser) {
  return !tools.empty() || parser.parses_response_envelope();
}

inline bool should_run_tool_call_parser(
    const std::vector<xllm::JsonTool>& tools,
    const std::string& parser_format) {
  if (parser_format.empty()) {
    return false;
  }
  if (!tools.empty()) {
    return true;
  }
  return should_run_tool_call_parser(
      tools, function_call::FunctionCallParser(tools, parser_format));
}

// Check for unstreamed tool arguments and send them using the provided sender.
// This lives with the parser so callers do not need request/runtime headers.
using SendFunc = std::function<bool(const std::string&, int)>;

inline bool check_for_unstreamed_tool_args(
    std::shared_ptr<StreamOutputParser> stream_parser,
    size_t index,
    SendFunc send_func) {
  auto* parser = stream_parser->get_tool_call_parser(index);
  if (!parser) {
    return true;
  }

  auto* detector = parser->get_detector();
  if (!detector) {
    return true;
  }

  if (!detector->prev_tool_call_arr_.empty() &&
      !detector->streamed_args_for_tool_.empty()) {
    size_t tool_index = detector->prev_tool_call_arr_.size() - 1;
    if (tool_index < detector->streamed_args_for_tool_.size()) {
      const auto& expected_args = detector->prev_tool_call_arr_[tool_index];
      const std::string& actual_args =
          detector->streamed_args_for_tool_[tool_index];

      if (expected_args.find("arguments") != expected_args.end()) {
        const std::string& expected_call = expected_args.at("arguments");

        if (expected_call.length() > actual_args.length()) {
          std::string remaining_call =
              expected_call.substr(actual_args.length());

          if (!remaining_call.empty()) {
            return send_func(remaining_call, static_cast<int>(tool_index));
          }
        }
      }
    }
  }

  return true;
}

}  // namespace api_service

}  // namespace xllm
