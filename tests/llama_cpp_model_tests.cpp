#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "agents_sdk/llama_cpp_model.hpp"
#include "../src/llama_output_stream.hpp"

namespace {

using namespace agents_sdk;

const char *local_model_path() {
  const char *path = std::getenv("AGENTS_SDK_TEST_GGUF");
  REQUIRE(path != nullptr);
  return path;
}

GenerationRequest request_for(const std::vector<Message> &messages) {
  return {
      .messages = messages,
      .config = {.max_tokens = 4, .temperature = 0.0F},
      .reasoning_effort = ReasoningEffort::None,
  };
}

} // namespace

TEST_CASE("Llama extracts a leading tool-call envelope followed by prose", "[llama-stream]") {
  const std::string envelope =
      R"({"tool_calls":[{"id":"save","name":"write_memory_file","arguments":{"path":"preferences.md","content":"- Home city: Myrtle Beach, SC\n"}}]})";
  const auto response = detail::parse_llama_response(" \n" + envelope + " I saved that.");
  REQUIRE(response);
  REQUIRE(response.value().tool_calls.size() == 1);
  CHECK(response.value().tool_calls.front().name == "write_memory_file");
  CHECK(response.value().tool_calls.front().arguments_json.find("Myrtle Beach, SC") !=
        std::string::npos);
  CHECK(response.value().content.find("I saved that.") == std::string::npos);

  const std::string text = R"({"city":"Myrtle Beach"} is a JSON example.)";
  const auto ordinary = detail::parse_llama_response(text);
  REQUIRE(ordinary);
  CHECK(ordinary.value().tool_calls.empty());
  CHECK(ordinary.value().content == text);
}

TEST_CASE("Llama reasoning stays separate from visible tool calls", "[llama-stream]") {
  const std::vector<std::string> closings{"</think>"};
  const std::string tool_json = R"({"tool_calls":[{"name":"example","arguments":{}}]})";
  for (bool with_callback : {false, true}) {
    for (bool prefilled : {false, true}) {
      std::string reasoning;
      std::string text;
      EventCallback callback;
      if (with_callback) {
        callback = [&](const AgentEvent &event) {
          (event.type == EventType::ReasoningDelta ? reasoning : text) += event.text;
        };
      }
      for (bool truncated : {false, true}) {
        reasoning.clear();
        text.clear();
        detail::LlamaOutputStream stream("<think>", closings, prefilled, callback);
        std::string output = (prefilled ? "" : " \n<think>") + tool_json;
        if (!truncated)
          output += "</think>" + tool_json;
        for (char byte : output)
          stream.append(std::string_view(&byte, 1));
        stream.finish();
        CHECK(stream.visible() == (truncated ? "" : tool_json));
        CHECK(reasoning == (with_callback ? tool_json : ""));
        CHECK(text.empty());
      }
    }
  }
}

TEST_CASE("Llama streams plain text and preserves incomplete opening delimiters", "[llama-stream]") {
  const std::vector<std::string> closings{"[/THINK]"};
  for (std::string input : {"  ordinary answer", "  [TH", "ordinary [THINK] prose"}) {
    std::string text;
    const EventCallback callback = [&](const AgentEvent &event) {
      REQUIRE(event.type == EventType::TextDelta);
      text += event.text;
    };
    detail::LlamaOutputStream stream("[THINK]", closings, false, callback);
    for (char byte : input)
      stream.append(std::string_view(&byte, 1));
    stream.finish();
    stream.flush_text();
    CHECK(text == input);
    CHECK(stream.visible() == input);
  }
}

TEST_CASE("Direct llama generation rejects a wrapping token budget", "[.gguf][llama-budget]") {
  const auto model = LlamaCppModel::create({.model_path = local_model_path()});
  const std::vector<Message> messages{{Role::User, "Hello"}};
  auto request = request_for(messages);
  request.config.max_tokens = std::numeric_limits<std::size_t>::max();
  const auto response = model->generate(request, {}, {});
  REQUIRE_FALSE(response);
  CHECK(response.error().code == ErrorCode::ContextLimitExceeded);
}

TEST_CASE("A plain llama template streams visible text at default reasoning effort",
          "[.gguf][llama-plain-stream]") {
  const auto model = LlamaCppModel::create({
      .model_path = local_model_path(),
      .chat_template_override =
          "{% for m in messages %}{{ m.role + ': ' + m.content + '\\n' }}{% endfor %}"
          "{% if add_generation_prompt %}Assistant: {% endif %}",
  });
  const std::vector<Message> messages{{Role::User, "Count from one to ten."}};
  GenerationRequest request{.messages = messages, .config = {.max_tokens = 4, .temperature = 0}};
  std::string visible;
  const auto response = model->generate(request,
                                        [&](const AgentEvent &event) {
                                          CHECK(event.type != EventType::ReasoningDelta);
                                          if (event.type == EventType::TextDelta)
                                            visible += event.text;
                                        },
                                        {});
  REQUIRE(response);
  CHECK_FALSE(visible.empty());
  CHECK(visible == response.value().content);
}

TEST_CASE("Llama callbacks can synchronously use the model", "[.gguf][llama-reentrant]") {
  const auto model = LlamaCppModel::create({
      .model_path = local_model_path(),
      .prompt_cache_retention = PromptCacheRetention::MostRecentPrompt,
  });
  const std::vector<Message> outer_messages{{Role::User, "Say goodbye in one word."}};
  const std::vector<Message> nested_messages{{Role::User, "Say hello in one word."}};
  const auto nested_request = request_for(nested_messages);
  std::optional<Expected<PromptMetrics>> measured;
  std::optional<Expected<GenerationResponse>> nested;

  const auto response = model->generate(request_for(outer_messages),
                                        [&](const AgentEvent &event) {
                                          if (event.type != EventType::Prompt || measured)
                                            return;
                                          measured = model->measure(nested_request);
                                          nested = model->generate(nested_request, {}, {});
                                        },
                                        {});
  REQUIRE(response);
  REQUIRE(measured.has_value());
  REQUIRE(measured->has_value());
  REQUIRE(nested.has_value());
  REQUIRE(nested->has_value());

  // The nested call is the most recent successful generation. Its retained
  // context must not be replaced when the outer callback resumes and returns.
  const auto repeated = model->generate(nested_request, {}, {});
  REQUIRE(repeated);
  const auto reference = model->generate(nested_request, {}, {});
  REQUIRE(reference);
  CHECK(repeated.value().reused_prompt_tokens.value_or(0) > 0);
  CHECK(repeated.value().reused_prompt_tokens == reference.value().reused_prompt_tokens);
}

TEST_CASE("Retained llama prompts match fresh generations after divergence and cancellation",
          "[.gguf][llama-cache]") {
  LlamaCppOptions options{.model_path = local_model_path()};
  const auto fresh = LlamaCppModel::create(options);
  options.prompt_cache_retention = PromptCacheRetention::MostRecentPrompt;
  const auto cached = LlamaCppModel::create(options);

  const std::vector<Message> parent{
      {Role::System, "Answer with a single city name."},
      {Role::User, "Which city is the capital of France?"},
  };
  auto follow_up = parent;
  follow_up.push_back({Role::Assistant, "Paris"});
  follow_up.push_back({Role::User, "Which city is the capital of Italy?"});
  const std::vector<Message> other{
      {Role::System, "Complete the following arithmetic problem with one number."},
      {Role::User, "What is two plus three?"},
  };

  const auto compare = [&](const std::vector<Message> &messages) {
    const auto request = request_for(messages);
    const auto expected = fresh->generate(request, {}, {});
    const auto actual = cached->generate(request, {}, {});
    REQUIRE(expected.has_value());
    REQUIRE(actual.has_value());
    REQUIRE_FALSE(expected.value().content.empty());
    CHECK(actual.value().content == expected.value().content);
    CHECK(actual.value().tool_calls.empty());
  };
  compare(parent);
  compare(parent); // Full match must still produce fresh logits.
  compare(follow_up);
  compare(parent); // Shortened model-facing history, as after compaction.
  compare(other);
  compare(parent);

  std::stop_source stop;
  const auto cancel_after_text = [&](const AgentEvent &event) {
    if (event.type == EventType::TextDelta)
      stop.request_stop();
  };
  const auto cancelled =
      cached->generate(request_for(follow_up), cancel_after_text, stop.get_token());
  REQUIRE_FALSE(cancelled.has_value());
  CHECK(cancelled.error().code == ErrorCode::Cancelled);
  compare(other);

  const auto throw_after_text = [](const AgentEvent &event) {
    if (event.type == EventType::TextDelta)
      throw std::runtime_error("interrupted stream");
  };
  REQUIRE_THROWS_AS(cached->generate(request_for(parent), throw_after_text, {}),
                    std::runtime_error);
  compare(follow_up);
}

TEST_CASE("Hybrid llama cache restores state for matching prompts", "[.gguf][llama-hybrid-cache]") {
  const auto model = LlamaCppModel::create({
      .model_path = local_model_path(),
      .prompt_cache_retention = PromptCacheRetention::MostRecentPrompt,
  });
  const std::vector<Message> messages{
      {Role::System, "Give a short answer about the weather. Use the supplied forecast details."},
      {Role::User, "In Columbus, the forecast calls for clear skies with a high of 43 degrees. "
                   "Will I need an umbrella today?"},
  };
  const auto first = model->generate(request_for(messages), {}, {});
  REQUIRE(first);
  CHECK(first.value().reused_prompt_tokens == 0);
  const auto repeated = model->generate(request_for(messages), {}, {});
  REQUIRE(repeated);
  CHECK(repeated.value().reused_prompt_tokens.value_or(0) > 0);
  CHECK(repeated.value().content == first.value().content);

  auto follow_up = messages;
  follow_up.push_back({Role::Assistant, "No, the forecast calls for clear skies."});
  follow_up.push_back({Role::User, "What about tomorrow?"});
  const auto continued = model->generate(request_for(follow_up), {}, {});
  REQUIRE(continued);
  CHECK(continued.value().reused_prompt_tokens.value_or(0) > 0);

  const std::vector<Message> other{{Role::User, "Say hello."}};
  const auto switched = model->generate(request_for(other), {}, {});
  REQUIRE(switched);
  CHECK(switched.value().reused_prompt_tokens == 0);
  const auto cold_follow_up = model->generate(request_for(follow_up), {}, {});
  REQUIRE(cold_follow_up);
  CHECK(cold_follow_up.value().reused_prompt_tokens == 0);
  CHECK(cold_follow_up.value().content == continued.value().content);
  const auto after_switch = model->generate(request_for(messages), {}, {});
  REQUIRE(after_switch);
  CHECK(after_switch.value().content == first.value().content);
}

TEST_CASE("Measure llama prompt cache time to first streamed token", "[.gguf][llama-cache-bench]") {
  const char *retention_env = std::getenv("AGENTS_SDK_BENCH_RETENTION");
  const char *workload_env = std::getenv("AGENTS_SDK_BENCH_WORKLOAD");
  const std::string_view retention = retention_env ? retention_env : "";
  const std::string_view workload = workload_env ? workload_env : "";
  REQUIRE((retention == "disabled" || retention == "recent"));
  REQUIRE((workload == "repeated" || workload == "alternating"));
  const auto model = LlamaCppModel::create({
      .model_path = local_model_path(),
      .prompt_cache_retention = retention == "recent" ? PromptCacheRetention::MostRecentPrompt
                                                      : PromptCacheRetention::Disabled,
  });

  // Synthetic weather tool round trips keep network and tool latency out of the measurement.
  std::vector<Message> histories[] = {
      {{Role::System, "Start with the city name. Summarize the Seattle forecast in a few words."}},
      {{Role::System, "Report the Miami weather in a few words, starting with the city name."}},
  };
  for (auto &history : histories) {
    history.push_back({Role::User, "What is the weather outlook this week?"});
    history.push_back({Role::Assistant, "I will check the local forecast."});
    std::string forecast;
    for (int hour = 0; hour < 36; ++hour) {
      forecast +=
          "Hour " + std::to_string(hour) + ": cloudy, 14 degrees Celsius, light southwest winds. ";
    }
    history.push_back({Role::Tool, std::move(forecast), {}, "forecast-1", "weather_forecast"});
  }

  using Clock = std::chrono::steady_clock;
  std::vector<double> follow_up_times;
  for (int turn = 0; turn <= 8; ++turn) {
    auto &history = histories[workload == "alternating" ? turn % 2 : 0];
    history.push_back(
        {Role::User, "Summarize the forecast starting at hour " + std::to_string(turn) + "."});
    const auto request = request_for(history);
    const auto metrics = model->measure(request);
    REQUIRE(metrics.has_value());
    const auto start = Clock::now();
    std::optional<double> first_token_ms;
    const auto response = model->generate(
        request,
        [&](const AgentEvent &event) {
          if (event.type == EventType::TextDelta && !first_token_ms) {
            first_token_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - start).count();
          }
        },
        {});
    REQUIRE(response.has_value());
    REQUIRE(first_token_ms.has_value());
    std::cout << "pass " << turn + 1 << ", prompt tokens " << metrics.value().input_tokens
              << ", first streamed text " << *first_token_ms << " ms\n";
    if (turn > 0)
      follow_up_times.push_back(*first_token_ms);
    history.push_back({Role::Assistant, "Cloudy, with light southwest winds."});
  }
  std::sort(follow_up_times.begin(), follow_up_times.end());
  const auto middle = follow_up_times.size() / 2;
  std::cout << "Follow-up median: " << (follow_up_times[middle - 1] + follow_up_times[middle]) / 2
            << " ms\n";
}
