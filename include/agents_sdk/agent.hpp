/**
 * @file agent.hpp
 * @brief Defines the Agent and Conversation classes for managing conversations
 * with a model.
 */

#pragma once

#include <functional>
#include <memory>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "agents_sdk/memory.hpp"
#include "agents_sdk/model.hpp"

namespace agents_sdk {

using JsonObject = nlohmann::json;

using ToolHandler = std::function<Expected<std::string>(std::string_view arguments_json)>;

/** The result returned by a readable JSON-based tool handler. */
struct ToolResult {
  bool success{true};
  std::string content;
  JsonObject data{JsonObject::object()};
};

using JsonToolHandler = std::function<ToolResult(const JsonObject &params)>;

/** A parameter shown to the model when a tool is registered. */
struct ToolParameter {
  std::string name;
  std::string description;
  std::string type;
  bool required{false};
};

struct ToolOptions {
  std::string name;
  std::string description;
  /** JSON arguments exposed to the model when it calls this tool. */
  std::vector<ToolParameter> parameters;
  JsonToolHandler handler;
};

/** A user-authored document that guides agent behavior. */
struct SteeringDocument {
  std::string name;
  std::string content;
};

/** Steering documents loaded into the initial system context. */
struct SteeringOptions {
  std::vector<SteeringDocument> documents;
  /** UTF-8 text files loaded in order after inline documents. */
  std::vector<std::string> files;
  std::size_t max_bytes{32 * 1024};
};

/** Validated, immutable steering shared by agents and conversations. */
class Steering final {
public:
  /** Creates and validates reusable steering documents. */
  [[nodiscard]] static std::shared_ptr<const Steering> create(SteeringOptions options);

  [[nodiscard]] const std::vector<SteeringDocument> &documents() const;
  [[nodiscard]] const std::string &system_context() const;

private:
  explicit Steering(SteeringOptions options);

  SteeringOptions options_;
  std::string system_context_;
};

/** A tool definition and the handler that executes it. */
struct Tool {
  ToolDefinition definition;
  ToolHandler handler;
  JsonToolHandler json_handler;

  /** Creates and validates a tool definition. */
  static Tool create(ToolOptions options);
};

/** Controls how a conversation writes durable memory. */
enum class MemoryWriteMode { ToolDriven, DedicatedPass };

/** Immutable behavior shared by every conversation created from an Agent. */
struct AgentOptions {
  std::shared_ptr<Model> model;
  std::string system_prompt;
  std::shared_ptr<const Steering> steering;
  GenerationConfig generation;
  ReasoningEffort reasoning_effort{ReasoningEffort::Medium};
  std::size_t max_inference_turns{8};
  CompactionOptions compaction;
  std::vector<Tool> tools;
  std::shared_ptr<MemoryManager> memory;
  MemoryWriteMode memory_write_mode{MemoryWriteMode::ToolDriven};
};

/** One independent conversation with an Agent. */
class Conversation {
public:
  // Generates a response to the given user message, invoking the callback for
  // events.
  [[nodiscard]] Expected<RunResult>
  run(std::string_view user_message, EventCallback callback = {}, std::stop_token stop_token = {});

  /** Compacts the model-facing context while retaining the full transcript. */
  [[nodiscard]] Expected<CompactionResult> compact(
      CompactionOptions options = {},
      EventCallback callback = {},
      std::stop_token stop_token = {}
  );

  // Returns the history of messages in this conversation.
  [[nodiscard]] const std::vector<Message> &history() const;
  [[nodiscard]] ConversationSnapshot snapshot() const;
  /** Returns rendered model-facing context usage, including startup memory. */
  [[nodiscard]] Expected<ContextUsage> context_usage() const;
  void clear();

private:
  friend class Agent;
  Conversation(
      std::shared_ptr<Model> model,
      std::shared_ptr<const AgentOptions> options,
      std::shared_ptr<MemoryManager> memory
  );
  struct MemoryUpdate {
    std::string fact;
    bool covers_message{false};
  };
  Expected<MemoryUpdate> run_memory_pass(const EventCallback &callback, std::stop_token stop_token);

  std::shared_ptr<Model> model_;
  std::shared_ptr<const AgentOptions> options_;
  std::shared_ptr<MemoryManager> memory_;
  std::vector<Message> history_;
  std::vector<Message> context_;
};

/** Reusable model and immutable behavior used to create conversations. */
class Agent {
public:
  /** Creates and validates a reusable agent. */
  static Agent create(AgentOptions options);

  Agent(Agent &&) = default;
  Agent &operator=(Agent &&) = default;
  Agent(const Agent &) = default;
  Agent &operator=(const Agent &) = default;

  [[nodiscard]] Conversation start_conversation() const;
  /** Restores a transcript and compacted context using this agent's current configuration. */
  [[nodiscard]] Expected<Conversation> restore_conversation(ConversationSnapshot snapshot) const;
  /** Returns the definitions of tools available to new conversations. */
  [[nodiscard]] std::vector<ToolDefinition> tool_definitions() const;
  /** Adds a tool for conversations created after this call. */
  void add_tool(Tool tool);
  void set_memory(std::shared_ptr<MemoryManager> memory);

private:
  Agent(AgentOptions options);
  std::shared_ptr<Model> model_;
  AgentOptions options_;
  std::shared_ptr<MemoryManager> memory_;
};

} // namespace agents_sdk
