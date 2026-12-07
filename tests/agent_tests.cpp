#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <stop_token>
#include <sstream>

#include "agents_sdk/fake_model.hpp"
#include "agents_sdk/agents_sdk.hpp"

namespace {
agents_sdk::Agent
make_agent(std::shared_ptr<agents_sdk::Model> model, agents_sdk::AgentOptions options = {}) {
  options.model = std::move(model);
  return agents_sdk::Agent::create(std::move(options));
}

class UserRequiredModel final : public agents_sdk::Model {
public:
  std::size_t context_size() const override {
    return 1024;
  }

  agents_sdk::Expected<agents_sdk::PromptMetrics>
  measure(const agents_sdk::GenerationRequest &request) override {
    const bool has_user_message = std::any_of(
        request.messages.begin(), request.messages.end(), [](const agents_sdk::Message &message) {
          return message.role == agents_sdk::Role::User;
        }
    );
    if (!has_user_message) {
      return agents_sdk::Error{
          agents_sdk::ErrorCode::GenerationFailed, "template requires a user message"
      };
    }
    return agents_sdk::PromptMetrics{42, true};
  }

  agents_sdk::Expected<agents_sdk::GenerationResponse> generate(
      const agents_sdk::GenerationRequest &,
      const agents_sdk::EventCallback &,
      std::stop_token
  ) override {
    return agents_sdk::GenerationResponse{"done", {}};
  }
};
} // namespace

TEST_CASE("Options factories validate SDK configuration") {
  REQUIRE_THROWS_AS(agents_sdk::Agent::create({}), agents_sdk::ConfigurationError);

  REQUIRE_THROWS_AS(
      agents_sdk::Tool::create({
          .name = "broken",
          .description = "A broken tool",
      }),
      agents_sdk::ConfigurationError
  );

  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{});
  REQUIRE_THROWS_AS(
      agents_sdk::Agent::create({
          .model = model,
          .compaction = {.max_context_percent = 101.0F},
      }),
      agents_sdk::ConfigurationError
  );
}

TEST_CASE("Options factories preserve conversation snapshots") {
  auto model = std::make_shared<agents_sdk::FakeModel>(
      std::vector<agents_sdk::FakeStep>{agents_sdk::FakeStep::final("done")}
  );
  auto agent = agents_sdk::Agent::create({
      .model = model,
      .system_prompt = "initial",
  });
  auto conversation = agent.start_conversation();
  REQUIRE_THROWS_AS(agent.add_tool({}), agents_sdk::ConfigurationError);
  CHECK(conversation.history().front().content == "initial");
}

TEST_CASE("Agents expose registered tool definitions") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{});
  auto agent = make_agent(
      model,
      {.tools = {{{"echo", "Echo input", R"({"type":"object"})"},
                 [](std::string_view) -> agents_sdk::Expected<std::string> {
                   return std::string{"{}"};
                 }}}}
  );

  const auto definitions = agent.tool_definitions();
  REQUIRE(definitions.size() == 1);
  CHECK(definitions.front().name == "echo");
  CHECK(definitions.front().description == "Echo input");
  CHECK(definitions.front().parameters_json == R"({"type":"object"})");
}

TEST_CASE("Memory exposes file tools without legacy memory tools by default") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{});
  const std::string policy = "Save standing preferences to preferences.md.";
  auto store = agents_sdk::FileMemoryStore::create({
      .name = "memory",
      .path = (std::filesystem::temp_directory_path() / "agents-sdk-memory-tools-test").string(),
      .description = policy,
  });
  auto agent = make_agent(model, {.memory = agents_sdk::MemoryManager::create({.stores = {store}})});

  const auto conversation = agent.start_conversation();
  REQUIRE_FALSE(conversation.history().empty());
  const auto &initial_context = conversation.history().front().content;
  const auto policy_start = initial_context.find(policy);
  REQUIRE(policy_start != std::string::npos);
  CHECK(initial_context.find(policy, policy_start + policy.size()) == std::string::npos);

  const auto definitions = agent.tool_definitions();
  std::vector<std::string> names;
  names.reserve(definitions.size());
  for (const auto &definition : definitions) {
    names.push_back(definition.name);
    CHECK(definition.parameters_json.find(policy) == std::string::npos);
    CHECK(definition.parameters_json.find("Available stores:\\n- memory") != std::string::npos);
  }

  CHECK(std::find(names.begin(), names.end(), "read_memory_file") != names.end());
  CHECK(std::find(names.begin(), names.end(), "write_memory_file") != names.end());
  CHECK(std::find(names.begin(), names.end(), "rename_memory_file") != names.end());
  CHECK(std::find(names.begin(), names.end(), "delete_memory_file") != names.end());
}

TEST_CASE("Memory write tool persists a user fact") {
  const auto directory = std::filesystem::temp_directory_path() / "agents-sdk-memory-write-tool-test";
  std::filesystem::remove_all(directory);
  auto store = agents_sdk::FileMemoryStore::create({.name = "memory", .path = directory.string()});
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::calls(
          {{"memory-call", "write_memory_file",
            R"({"path":"MEMORY.md","content":"# User facts\n- Prefers Fahrenheit.\n"})"}}
      ),
      agents_sdk::FakeStep::final("I’ll remember that.")
  });
  auto agent = make_agent(
      model,
      {.max_inference_turns = 3,
       .memory = agents_sdk::MemoryManager::create({.stores = {store}})}
  );

  auto result = agent.start_conversation().run("I prefer Fahrenheit.");

  REQUIRE(result);
  auto content = store->read_file("MEMORY.md");
  REQUIRE(content);
  CHECK(content.value() == "# User facts\n- Prefers Fahrenheit.\n");
  std::filesystem::remove_all(directory);
}

TEST_CASE("A dedicated pass saves a model-selected fact before the normal agent loop") {
  const auto directory = std::filesystem::temp_directory_path() / "agents-sdk-dedicated-memory-test";
  std::filesystem::remove_all(directory);
  auto store = agents_sdk::FileMemoryStore::create({
      .name = "user", .path = directory.string(), .description = "Keep home cities in preferences.md."
  });
  REQUIRE(store->write_file("preferences.md", "- Temperature unit: Fahrenheit\n- Home city: Seattle\n"));
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::final("{}"),
      agents_sdk::FakeStep::final("Here is the weather in Myrtle Beach."),
      agents_sdk::FakeStep::final(
          R"({"store":"user","path":"preferences.md","label":"Home city","value":"Myrtle Beach, SC","evidence":"I live there."})"),
      agents_sdk::FakeStep::final("Saved."),
  });
  auto agent = make_agent(model, {
      .system_prompt = "Answer the user.",
      .memory = agents_sdk::MemoryManager::create({.stores = {store}}),
      .memory_write_mode = agents_sdk::MemoryWriteMode::DedicatedPass,
  });
  const auto tools = agent.tool_definitions();
  REQUIRE(tools.size() == 1);
  CHECK(tools.front().name == "read_memory_file");

  auto conversation = agent.start_conversation();
  REQUIRE(conversation.run("What's the weather in Myrtle Beach, SC?"));
  bool saved = false;
  auto reply = conversation.run("I live there. What's the forecast for tomorrow?", [&](const agents_sdk::AgentEvent &event) {
    if (event.type == agents_sdk::EventType::MemorySaved)
      saved = event.text == "Home city: Myrtle Beach, SC";
  });
  REQUIRE(reply);
  CHECK(reply.value().inference_turns == 2);
  CHECK(saved);
  REQUIRE(model->requests().size() == 4);
  CHECK(model->requests()[2].back().content.find("What's the weather in Myrtle Beach, SC?") !=
        std::string::npos);
  CHECK(model->requests()[2].front().content.find("Keep home cities in preferences.md.") !=
        std::string::npos);
  const auto &main_context = model->requests()[3].front().content;
  CHECK(main_context.find("- Home city: Myrtle Beach, SC") != std::string::npos);
  CHECK(main_context.find("Seattle") == std::string::npos);
  CHECK(main_context.find("the harness saved this fact") != std::string::npos);
  const auto contents = store->read_file("preferences.md");
  REQUIRE(contents);
  CHECK(contents.value() == "- Temperature unit: Fahrenheit\n- Home city: Myrtle Beach, SC\n");
  std::filesystem::remove_all(directory);
}

TEST_CASE("A dedicated memory pass does not save a proposal supported only by a question") {
  const auto directory = std::filesystem::temp_directory_path() / "agents-sdk-memory-question-test";
  std::filesystem::remove_all(directory);
  auto store = agents_sdk::FileMemoryStore::create("user", directory.string());
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::final(
          R"({"store":"user","path":"preferences.md","label":"Home city","value":"Toronto","evidence":"Toronto"})"),
      agents_sdk::FakeStep::final("Here's the forecast."),
  });
  auto agent = make_agent(model, {
      .memory = agents_sdk::MemoryManager::create({.stores = {store}}),
      .memory_write_mode = agents_sdk::MemoryWriteMode::DedicatedPass,
  });
  auto reply = agent.start_conversation().run("What's the weather in Toronto?");
  REQUIRE(reply);
  CHECK(reply.value().inference_turns == 2);
  CHECK_FALSE(std::filesystem::exists(directory / "preferences.md"));
  std::filesystem::remove_all(directory);
}

TEST_CASE("A dedicated memory pass acknowledges a standalone saved fact directly") {
  const auto directory = std::filesystem::temp_directory_path() / "agents-sdk-memory-receipt-test";
  std::filesystem::remove_all(directory);
  auto store = agents_sdk::FileMemoryStore::create("user", directory.string());
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::final(
          R"({"store":"user","path":"preferences.md","label":"Home city","value":"Toronto","evidence":"I live in Toronto"})"),
  });
  auto agent = make_agent(model, {
      .memory = agents_sdk::MemoryManager::create({.stores = {store}}),
      .memory_write_mode = agents_sdk::MemoryWriteMode::DedicatedPass,
  });
  auto reply = agent.start_conversation().run("I live in Toronto.");
  REQUIRE(reply);
  CHECK(reply.value().inference_turns == 1);
  CHECK(reply.value().final_text == "Saved Home city: Toronto.");
  const auto contents = store->read_file("preferences.md");
  REQUIRE(contents);
  CHECK(contents.value() == "- Home city: Toronto\n");
  std::filesystem::remove_all(directory);
}

TEST_CASE("An invalid dedicated memory proposal leaves preferences intact and allows a reply") {
  const auto directory = std::filesystem::temp_directory_path() / "agents-sdk-invalid-memory-test";
  std::filesystem::remove_all(directory);
  auto store = agents_sdk::FileMemoryStore::create("user", directory.string());
  REQUIRE(store->write_file("preferences.md", "- Temperature unit: Fahrenheit\n"));
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::final(
          R"({"store":"user","path":"../preferences.md","label":"Home city","value":"Seattle","evidence":"I live in Seattle."})"),
      agents_sdk::FakeStep::final("I couldn't save that."),
  });
  auto agent = make_agent(model, {
      .memory = agents_sdk::MemoryManager::create({.stores = {store}}),
      .memory_write_mode = agents_sdk::MemoryWriteMode::DedicatedPass,
  });
  bool rejected = false;
  auto reply = agent.start_conversation().run("I live in Seattle.", [&](const agents_sdk::AgentEvent &event) {
    rejected = rejected || event.type == agents_sdk::EventType::MemorySaveFailed;
  });
  REQUIRE(reply);
  CHECK(rejected);
  CHECK(reply.value().final_text == "I couldn't save that.");
  const auto contents = store->read_file("preferences.md");
  REQUIRE(contents);
  CHECK(contents.value() == "- Temperature unit: Fahrenheit\n");
  std::filesystem::remove_all(directory);
}

TEST_CASE("Startup context loads multiple file stores without registering memory tools") {
  const auto directory = std::filesystem::temp_directory_path() / "agents-sdk-startup-memory-test";
  std::filesystem::remove_all(directory);
  auto user = agents_sdk::FileMemoryStore::create("user", (directory / "user").string());
  auto project = agents_sdk::FileMemoryStore::create("project", (directory / "project").string());
  REQUIRE(user->write_file("01-large.md", std::string(512, 'x')));
  REQUIRE(user->write_file("preferences.md", "- Home city: Myrtle Beach, SC\n"));
  REQUIRE(project->write_file("project.md", "- Use Catch2\n"));
  auto model = std::make_shared<agents_sdk::FakeModel>(
      std::vector<agents_sdk::FakeStep>{agents_sdk::FakeStep::final("done")}
  );
  auto agent = make_agent(model, {.memory = agents_sdk::MemoryManager::create({
                                     .stores = {user, project},
                                     .file_tools_enabled = false,
                                     .startup_context_max_bytes = 256,
                                 })});
  CHECK(agent.tool_definitions().empty());
  REQUIRE(agent.start_conversation().run("What's the weather where I live?"));
  REQUIRE(model->requests().size() == 1);
  const auto &messages = model->requests().front();
  REQUIRE(messages.size() == 2);
  CHECK(messages.front().role == agents_sdk::Role::System);
  CHECK(messages.front().content.find("preferences.md (store: user)\n- Home city: Myrtle Beach, SC") !=
        std::string::npos);
  CHECK(messages.front().content.find("project.md (store: project)\n- Use Catch2") !=
        std::string::npos);
  CHECK(messages.front().content.find("01-large.md") == std::string::npos);
  std::filesystem::remove_all(directory);
}

TEST_CASE("Clear and resume load current file memory from disk") {
  const auto directory = std::filesystem::temp_directory_path() / "agents-sdk-reload-memory-test";
  std::filesystem::remove_all(directory);
  auto store = agents_sdk::FileMemoryStore::create({.name = "user", .path = directory.string()});
  REQUIRE(store->write_file("preferences.md", "- Temperature unit: Celsius\n"));
  auto model = std::make_shared<agents_sdk::FakeModel>(
      std::vector<agents_sdk::FakeStep>{agents_sdk::FakeStep::final("done")}
  );
  auto agent = make_agent(model, {.memory = agents_sdk::MemoryManager::create({.stores = {store}})});
  auto conversation = agent.start_conversation();
  REQUIRE(conversation.run("Hello"));
  const auto snapshot = conversation.snapshot();
  REQUIRE(snapshot.context.size() == 2);
  CHECK(snapshot.context.front().role == agents_sdk::Role::User);

  REQUIRE(store->write_file("preferences.md", "- Temperature unit: Fahrenheit\n"));
  auto restored = agent.restore_conversation(snapshot);
  REQUIRE(restored);
  CHECK(restored.value().history().front().content.find("Fahrenheit") != std::string::npos);
  CHECK(restored.value().history().front().content.find("Celsius") == std::string::npos);
  conversation.clear();
  REQUIRE(conversation.history().size() == 1);
  CHECK(conversation.history().front().content.find("Fahrenheit") != std::string::npos);
  std::filesystem::remove_all(directory);
}

TEST_CASE("Steering documents are composed once and shared by agents") {
  auto model = std::make_shared<agents_sdk::FakeModel>(
      std::vector<agents_sdk::FakeStep>{agents_sdk::FakeStep::final("done")}
  );
  auto steering = agents_sdk::Steering::create({
      .documents = {
          {.name = "first.md", .content = "first rules"},
          {.name = "second.md", .content = "second rules"},
      },
  });
  auto agent = agents_sdk::Agent::create({
      .model = model,
      .system_prompt = "base",
      .steering = steering,
  });

  const auto conversation = agent.start_conversation();
  REQUIRE(conversation.history().size() == 1);
  CHECK(
      conversation.history().front().content
      == "base\n\nSteering document: first.md\nfirst rules\n\nSteering document: second.md\nsecond "
         "rules"
  );

  auto second_agent = agents_sdk::Agent::create({
      .model = model,
      .system_prompt = "second base",
      .steering = steering,
  });
  const auto second_conversation = second_agent.start_conversation();
  CHECK(
      second_conversation.history().front().content
      == "second base\n\nSteering document: first.md\nfirst rules\n\nSteering document: second.md\n"
         "second rules"
  );
}

TEST_CASE("Steering configuration validates names and total size") {
  CHECK_THROWS_AS(
      agents_sdk::Steering::create({.documents = {{.name = "", .content = "rules"}}}),
      agents_sdk::ConfigurationError
  );
  CHECK_THROWS_AS(
      agents_sdk::Steering::create({
          .documents = {{.name = "rules.md", .content = "too large"}},
          .max_bytes = 3,
      }),
      agents_sdk::ConfigurationError
  );
}

TEST_CASE("Steering loads ordered documents from files") {
  const auto path = std::filesystem::temp_directory_path() / "agents-sdk-steering-test.md";
  {
    std::ofstream output(path);
    REQUIRE(output);
    output << "file rules";
  }

  auto steering = agents_sdk::Steering::create({
      .documents = {{.name = "inline.md", .content = "inline rules"}},
      .files = {path.string()},
  });

  REQUIRE(steering->documents().size() == 2);
  CHECK(steering->documents()[0].name == "inline.md");
  CHECK(steering->documents()[1].name == path.string());
  CHECK(steering->documents()[1].content == "file rules");
  std::filesystem::remove(path);
}

TEST_CASE("Steering rejects unreadable files") {
  CHECK_THROWS_AS(
      agents_sdk::Steering::create({.files = {"missing-steering-file.md"}}),
      agents_sdk::ConfigurationError
  );
}

TEST_CASE("Markdown memory file operations stay inside the memory directory") {
  const auto directory = std::filesystem::temp_directory_path() / "agents-sdk-markdown-file-test";
  std::filesystem::remove_all(directory);
  auto store = agents_sdk::FileMemoryStore::create({.name = "memory", .path = directory.string()});

  REQUIRE(store->write_file("project_context.md", "# Project\n"));
  REQUIRE(store->write_file("MEMORY.md", "# Memory\n"));
  auto content = store->read_file("project_context.md");
  REQUIRE(content);
  CHECK(content.value() == "# Project\n");
  CHECK_FALSE(store->write_file("outside.txt", "nope"));
  CHECK_FALSE(store->read_file("../outside.md"));
  REQUIRE(store->delete_file("MEMORY.md"));
  REQUIRE(store->rename_file("project_context.md", "context.md"));
  REQUIRE(store->delete_file("context.md"));
  std::filesystem::remove_all(directory);
}

TEST_CASE("A fake model returns a final response") {
  auto model = std::make_shared<agents_sdk::FakeModel>(
      std::vector<agents_sdk::FakeStep>{agents_sdk::FakeStep::final("hello")}
  );
  auto agent = make_agent(model);
  auto conversation = agent.start_conversation();

  auto result = conversation.run("hi");

  REQUIRE(result);
  CHECK(result.value().final_text == "hello");
  CHECK(result.value().inference_turns == 1);
  CHECK(conversation.history().size() == 2);
  REQUIRE(model->reasoning_effort_requests().size() == 1);
  CHECK(model->reasoning_effort_requests()[0] == agents_sdk::ReasoningEffort::Medium);
}

TEST_CASE("Manual compaction preserves the full transcript and reduces model context") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::final("one"),
      agents_sdk::FakeStep::final("two"),
      agents_sdk::FakeStep::final("three"),
      agents_sdk::FakeStep::final("summary"),
      agents_sdk::FakeStep::final("four")
  });
  auto agent = make_agent(model, {.system_prompt = "rules"});
  auto conversation = agent.start_conversation();

  REQUIRE(conversation.run(std::string(120, 'a')));
  REQUIRE(conversation.run(std::string(120, 'b')));
  REQUIRE(conversation.run(std::string(120, 'c')));
  const auto history_before = conversation.history().size();

  std::vector<agents_sdk::EventType> events;
  auto result =
      conversation.compact({.preserve_recent_turns = 1}, [&](const agents_sdk::AgentEvent &event) {
        events.push_back(event.type);
      });

  REQUIRE(result);
  CHECK(result.value().compacted);
  CHECK(conversation.history().size() == history_before);
  CHECK(model->requests().size() == 4);
  CHECK(
      events
      == std::vector<agents_sdk::EventType>{
          agents_sdk::EventType::CompactionStarted, agents_sdk::EventType::CompactionCompleted
      }
  );

  REQUIRE(conversation.run("fourth"));
  REQUIRE(model->requests().size() == 5);
  CHECK(model->requests().back().size() < history_before + 2);
  CHECK(
      model->requests().back().front().content.find("Earlier conversation was compacted")
      != std::string::npos
  );
}

TEST_CASE("Context usage exposes rendered prompt usage and capacity") {
  auto model = std::make_shared<agents_sdk::FakeModel>(
      std::vector<agents_sdk::FakeStep>{agents_sdk::FakeStep::final("done")}
  );
  auto agent = make_agent(model, {.system_prompt = "rules"});
  auto conversation = agent.start_conversation();

  const auto initial = conversation.context_usage();
  REQUIRE(initial);
  CHECK(initial.value().compaction_threshold == 3072);
  CHECK(initial.value().output_reservation == 512);
  CHECK(initial.value().context_capacity == 4096);
  CHECK(initial.value().message_count == 1);
  CHECK(initial.value().input_tokens > 0);
  CHECK(initial.value().exact);

  REQUIRE(conversation.run("hello"));
  const auto after = conversation.context_usage();
  REQUIRE(after);
  CHECK(after.value().message_count == 3);
}

TEST_CASE("Initial context usage supports templates that require a user message") {
  auto model = std::make_shared<UserRequiredModel>();
  auto conversation = make_agent(model, {.system_prompt = "rules"}).start_conversation();

  const auto usage = conversation.context_usage();

  REQUIRE(usage);
  CHECK(usage.value().input_tokens == 42);
  REQUIRE(conversation.history().size() == 1);
  CHECK(conversation.history().front().role == agents_sdk::Role::System);
}

TEST_CASE("Compaction is a no-op when there are no older turns to summarize") {
  auto model = std::make_shared<agents_sdk::FakeModel>(
      std::vector<agents_sdk::FakeStep>{agents_sdk::FakeStep::final("done")}
  );
  auto agent = make_agent(model, {.system_prompt = "rules"});
  auto conversation = agent.start_conversation();
  REQUIRE(conversation.run("hello"));

  const auto before = conversation.context_usage();
  REQUIRE(before);
  auto result = conversation.compact({.preserve_recent_turns = 4});

  REQUIRE(result);
  CHECK_FALSE(result.value().compacted);
  const auto after = conversation.context_usage();
  REQUIRE(after);
  CHECK(after.value().input_tokens == before.value().input_tokens);
  CHECK(model->requests().size() == 1);
}

TEST_CASE("Compaction leaves context unchanged when the summary is not smaller") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::final("one"),
      agents_sdk::FakeStep::final("two"),
      agents_sdk::FakeStep::final(std::string(800, 'x')),
  });
  auto agent = make_agent(model, {.system_prompt = "rules"});
  auto conversation = agent.start_conversation();

  REQUIRE(conversation.run("first"));
  REQUIRE(conversation.run("second"));
  const auto before = conversation.context_usage();
  REQUIRE(before);
  const auto history_before = conversation.history().size();

  auto result = conversation.compact({.preserve_recent_turns = 1});

  REQUIRE(result);
  CHECK_FALSE(result.value().compacted);
  CHECK(result.value().messages_before == before.value().message_count);
  CHECK(result.value().messages_after == before.value().message_count);
  CHECK(result.value().input_tokens_before == before.value().input_tokens);
  CHECK(result.value().input_tokens_after == before.value().input_tokens);
  const auto after = conversation.context_usage();
  REQUIRE(after);
  CHECK(after.value().input_tokens == before.value().input_tokens);
  CHECK(conversation.history().size() == history_before);
}

TEST_CASE("Automatic compaction runs before an oversized model request") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::final("one"),
      agents_sdk::FakeStep::final("summary"),
      agents_sdk::FakeStep::final("two")
  });
  auto agent =
      make_agent(model, {.compaction = {.max_context_tokens = 8, .preserve_recent_turns = 1}});
  auto conversation = agent.start_conversation();
  REQUIRE(conversation.run("a very long first message that exceeds the small budget"));

  std::vector<agents_sdk::EventType> events;
  REQUIRE(conversation.run("second", [&](const agents_sdk::AgentEvent &event) {
    events.push_back(event.type);
  }));
  CHECK(
      std::find(events.begin(), events.end(), agents_sdk::EventType::CompactionStarted)
      != events.end()
  );
  CHECK(model->requests().size() == 3);
}

TEST_CASE("Automatic compaction uses complete prompt measurement") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::final("one"),
      agents_sdk::FakeStep::final("summary"),
      agents_sdk::FakeStep::final("two")
  });
  model->set_prompt_overhead_tokens(97);
  auto agent = make_agent(
      model,
      {.generation = {.max_tokens = 16},
       .compaction = {.max_context_tokens = 100, .preserve_recent_turns = 1}}
  );
  auto conversation = agent.start_conversation();

  REQUIRE(conversation.run("first"));
  std::vector<agents_sdk::EventType> events;
  REQUIRE(conversation.run("second", [&](const agents_sdk::AgentEvent &event) {
    events.push_back(event.type);
  }));

  CHECK(
      std::find(events.begin(), events.end(), agents_sdk::EventType::CompactionStarted)
      != events.end()
  );
  CHECK(model->requests().size() == 3);
}

TEST_CASE("Context capacity is checked after compaction measurement") {
  auto model = std::make_shared<agents_sdk::FakeModel>(
      std::vector<agents_sdk::FakeStep>{agents_sdk::FakeStep::final("unused")}
  );
  model->set_context_size(100);
  model->set_prompt_overhead_tokens(85);
  auto agent = make_agent(
      model,
      {.generation = {.max_tokens = 20},
       .compaction = {.max_context_tokens = 80, .preserve_recent_turns = 1}}
  );

  auto result = agent.start_conversation().run("hello");

  REQUIRE_FALSE(result);
  CHECK(result.error().code == agents_sdk::ErrorCode::ContextLimitExceeded);
  CHECK(result.error().message.find("input tokens + 20 output tokens") != std::string::npos);
  CHECK(model->remaining_steps() == 1);
}

TEST_CASE("AgentOptions propagates reasoning effort to every inference turn") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::calls({{"call-1", "echo", "{}"}}),
      agents_sdk::FakeStep::final("done"),
  });
  auto agent = make_agent(
      model,
      {.reasoning_effort = agents_sdk::ReasoningEffort::Low,
       .tools = {
           {{"echo", "Echo input", "{}"},
            [](std::string_view) -> agents_sdk::Expected<std::string> { return std::string{"{}"}; }}
       }}
  );

  auto result = agent.start_conversation().run("test");

  REQUIRE(result);
  REQUIRE(model->reasoning_effort_requests().size() == 2);
  CHECK(model->reasoning_effort_requests()[0] == agents_sdk::ReasoningEffort::Low);
  CHECK(model->reasoning_effort_requests()[1] == agents_sdk::ReasoningEffort::Low);
}

TEST_CASE("The agent executes a tool and continues") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::calls({{"call-1", "echo", R"({"text":"hello"})"}}),
      agents_sdk::FakeStep::final("done"),
  });
  auto agent = make_agent(
      model,
      {.tools = {
           {{"echo", "Echo input", R"({"type":"object"})"},
            [](std::string_view arguments) -> agents_sdk::Expected<std::string> {
              return std::string(arguments);
            }}
       }}
  );
  auto conversation = agent.start_conversation();
  auto result = conversation.run("test");

  REQUIRE(result);
  CHECK(result.value().final_text == "done");
  REQUIRE(conversation.history().size() == 4);
  CHECK(conversation.history()[2].role == agents_sdk::Role::Tool);
  CHECK(conversation.history()[2].content == R"({"text":"hello"})");
}

TEST_CASE("A tool returns its own JSON result") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::calls({{"call-1", "get_labels", "{}"}}),
      agents_sdk::FakeStep::final("done"),
  });
  auto agent = make_agent(
      model,
      {.tools = {
           {{"get_labels", "Return the available track labels.", "{}"},
            [](std::string_view) -> agents_sdk::Expected<std::string> {
              return R"(["drums","bass","guitars","rhythm guitars","lead guitars","vocals"])";
            }}
       }}
  );

  auto result = agent.start_conversation().run("What labels are available?");

  REQUIRE(result);
  CHECK(result.value().messages[2].role == agents_sdk::Role::Tool);
  CHECK(
      result.value().messages[2].content
      == R"(["drums","bass","guitars","rhythm guitars","lead guitars","vocals"])"
  );
}

TEST_CASE("Tool results preserve their JSON text") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::calls({{"call-1", "labels", "{}"}}),
      agents_sdk::FakeStep::final("done"),
  });
  auto agent = make_agent(
      model,
      {.tools = {
           {{"labels", "Return labels.", "{}"},
            [](std::string_view) -> agents_sdk::Expected<std::string> {
              return R"(["quoted \"label\"","line\nbreak","back\\slash"])";
            }}
       }}
  );

  auto result = agent.start_conversation().run("Get labels");

  REQUIRE(result);
  CHECK(
      result.value().messages[2].content == R"(["quoted \"label\"","line\nbreak","back\\slash"])"
  );
}

TEST_CASE("Unknown tools become tool-result messages") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::calls({{"call-1", "missing", "{}"}}),
      agents_sdk::FakeStep::final("recovered"),
  });
  auto agent = make_agent(model);
  auto conversation = agent.start_conversation();
  auto result = conversation.run("test");

  REQUIRE(result);
  CHECK(conversation.history()[2].content.find("unknown tool") != std::string::npos);
}

TEST_CASE("Tool handlers own argument validation") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::calls({{"call-1", "echo", "not-json"}}),
      agents_sdk::FakeStep::final("recovered"),
  });
  bool invoked = false;
  auto agent = make_agent(
      model,
      {.tools = {
           {{"echo", "Echo input", "{}"},
            [&](std::string_view) -> agents_sdk::Expected<std::string> {
              invoked = true;
              return std::string{"{}"};
            }}
       }}
  );
  auto conversation = agent.start_conversation();
  auto result = conversation.run("test");

  REQUIRE(result);
  CHECK(invoked);
  CHECK(conversation.history()[2].content == "{}");
}

TEST_CASE("Iteration limits and callback ordering are observable") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::calls({{"call-1", "echo", "{}"}}),
      agents_sdk::FakeStep::final("unreachable"),
  });
  auto agent = make_agent(
      model,
      {.max_inference_turns = 1,
       .tools = {{{"echo", "Echo", "{}"}, [](std::string_view) -> agents_sdk::Expected<std::string> {
                    return std::string{"{}"};
                  }}}}
  );
  std::vector<agents_sdk::EventType> events;
  auto result = agent.start_conversation().run("test", [&](const agents_sdk::AgentEvent &event) {
    events.push_back(event.type);
  });

  REQUIRE_FALSE(result);
  CHECK(result.error().code == agents_sdk::ErrorCode::IterationLimitExceeded);
  REQUIRE(events.size() >= 3);
  CHECK(events[0] == agents_sdk::EventType::ToolStarted);
  CHECK(events[1] == agents_sdk::EventType::ToolCompleted);
  CHECK(events.back() == agents_sdk::EventType::Error);
}

TEST_CASE("Separate conversations retain separate histories") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::final("first"), agents_sdk::FakeStep::final("second")
  });
  auto agent = make_agent(model, {.system_prompt = "system"});
  auto one = agent.start_conversation();
  auto two = agent.start_conversation();
  REQUIRE(one.run("one"));
  REQUIRE(two.run("two"));
  CHECK(one.history()[1].content == "one");
  CHECK(two.history()[1].content == "two");
}

TEST_CASE("Thrown tool handlers become recoverable tool results") {
  auto model = std::make_shared<agents_sdk::FakeModel>(std::vector<agents_sdk::FakeStep>{
      agents_sdk::FakeStep::calls({{"call-1", "explode", "{}"}}),
      agents_sdk::FakeStep::final("recovered"),
  });
  auto agent = make_agent(
      model,
      {.tools = {
           {{"explode", "Always fails", "{}"},
            [](std::string_view) -> agents_sdk::Expected<std::string> {
              throw std::runtime_error("expected failure");
            }}
       }}
  );

  auto result = agent.start_conversation().run("test");

  REQUIRE(result);
  CHECK(
      result.value().messages[2].content.find("tool threw: expected failure") != std::string::npos
  );
}

TEST_CASE("A stopped run returns cancellation before mutating conversation history") {
  auto model = std::make_shared<agents_sdk::FakeModel>(
      std::vector<agents_sdk::FakeStep>{agents_sdk::FakeStep::final("unreachable")}
  );
  auto agent = make_agent(model);
  auto conversation = agent.start_conversation();
  std::stop_source stop_source;
  stop_source.request_stop();

  auto result = conversation.run("test", {}, stop_source.get_token());

  REQUIRE_FALSE(result);
  CHECK(result.error().code == agents_sdk::ErrorCode::Cancelled);
  CHECK(conversation.history().empty());
}
