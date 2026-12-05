/**
 * @file llama_cpp_model.cpp
 * @brief Implements the LlamaCppModel class for inference using llama.cpp.
 *
 * This file contains the implementation of the LlamaCppModel class, which
 * provides an interface for performing inference using the llama.cpp library.
 * It handles model loading, prompt generation, tokenization, and response
 * parsing.
 *
 */

#include "agents_sdk/llama_cpp_model.hpp"

#include <cstdint>
#include <fstream>
#include <mutex>
#include <string_view>
#include <utility>

#if AGENTS_SDK_HAS_LLAMA_CPP
#include "llama_output_stream.hpp"
#include <algorithm>
#include <chat.h>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <llama.h>
#include <log.h>
#include <nlohmann/json.hpp>

// The llama.cpp library is used for inference with GGUF models. It provides
// functions for model loading, tokenization, and generation.
namespace agents_sdk {

// Implementation of the LlamaCppModel class, which manages inference sessions
// using llama.cpp.
namespace {

void write_backend_log(ggml_log_level level, const char *text, void *user_data) {
  if (auto *file = static_cast<std::FILE *>(user_data)) {
    std::fputs(text, file);
    std::fflush(file);
    return;
  }

  // Continuation fragments inherit the preceding log level on this thread.
  thread_local bool show_message = false;
  if (level != GGML_LOG_LEVEL_CONT) {
    show_message = level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR;
    if (level == GGML_LOG_LEVEL_WARN) {
      const std::string_view message(text);
      // llama.cpp corrects this token classification as it loads the vocabulary.
      if (message.starts_with("load: control-looking token:")
          && message.ends_with("its type will be overridden\n"))
        show_message = false;
    }
  }
  if (show_message)
    std::fputs(text, stderr);
}

std::FILE *open_backend_log() {
  const char *path = std::getenv("AGENTS_SDK_LLAMA_LOG_PATH");
  if (!path || !*path)
    return nullptr;
  auto *file = std::fopen(path, "a");
  if (!file)
    std::fprintf(stderr, "Agents SDK: could not open llama.cpp log file '%s'\n", path);
  return file;
}

void initialize_backend() {
  static std::once_flag initialized;
  std::call_once(initialized, [] {
    // llama.cpp's logger is process-wide. Keep its file alive for all models.
    static const std::unique_ptr<std::FILE, decltype(&std::fclose)> log(
        open_backend_log(), &std::fclose
    );
    llama_log_set(write_backend_log, log.get());
    common_log_set_verbosity_thold(LOG_LEVEL_WARN);
    llama_backend_init();
  });
}

void append_prompt_log(const std::string &path, const std::string &prompt) {
  if (path.empty())
    return;
  std::ofstream output(path, std::ios::app);
  if (output)
    output << "\n===== Agents SDK prompt =====\n" << prompt << "\n===== End Agents SDK prompt =====\n";
}

// Returns the string representation of a Role enum value.
const char *role_name(const Role role) {
  switch (role) {
  case Role::System:
    return "system";
  case Role::User:
    return "user";
  case Role::Assistant:
    return "assistant";
  case Role::Tool:
    return "tool";
  }
  return "user";
}

// Returns the string representation of a ReasoningEffort enum value.
const char *reasoning_effort_name(const ReasoningEffort effort) {
  switch (effort) {
  case ReasoningEffort::Low:
    return "low";
  case ReasoningEffort::Medium:
    return "medium";
  case ReasoningEffort::High:
    return "high";
  case ReasoningEffort::None:
    break;
  }
  return "none";
}

/** Returns the model-facing tool and memory instructions. */
std::string tool_protocol(const std::span<const ToolDefinition> tools) {
  if (tools.empty())
    return {};
  nlohmann::json definitions = nlohmann::json::array();
  bool has_memory_tool = false;
  for (const ToolDefinition &tool : tools) {
    nlohmann::json parameters = nlohmann::json::object();
    try {
      parameters = nlohmann::json::parse(tool.parameters_json);
    } catch (...) {
    }
    has_memory_tool = has_memory_tool || tool.name.find("memory") != std::string::npos
                      || tool.description.find("memory") != std::string::npos;
    definitions.push_back(
        {{"name", tool.name}, {"description", tool.description}, {"parameters", parameters}}
    );
  }

  std::string protocol =
      "\n\n<tools>\nAvailable tools (JSON): " + definitions.dump() + "\n</tools>\n";
  if (has_memory_tool) {
    protocol += R"(<memory_policy>
Use durable memory selectively. Automatically save stable facts the user volunteers about
themselves, including their preferences, identity, recurring context, and standing instructions,
when those facts are likely to improve a future conversation. Also save information when the
user explicitly asks you to remember it. Do not save one-off requests, temporary forecasts,
current conditions, or facts that are only useful for the current task. When in doubt, do not
save. Before updating an existing memory file, read it first and write back the complete merged
Markdown document so existing memories are preserved. Prefer MEMORY.md unless a more specific
Markdown file is clearly appropriate.
</memory_policy>
)";
  }
  protocol += R"(<response_protocol>
When a tool is needed, respond with only JSON in this shape:
{"tool_calls":[{"id":"unique-id","name":"tool-name","arguments":{}}]}
After a tool result, either call another tool if necessary or answer the user directly.
Do not emit empty or visible <think> blocks.
</response_protocol>
)";
  return protocol;
}

struct PreparedPrompt {
  std::string text;
  std::vector<llama_token> tokens;
  bool reasoning_prefilled{false};
  std::string thinking_start_tag;
  std::vector<std::string> thinking_end_tags;
};

using ContextPtr = std::unique_ptr<llama_context, decltype(&llama_free)>;

struct RetainedPrompt {
  ContextPtr context{nullptr, llama_free};
  std::vector<llama_token> tokens;
  std::size_t checkpoint_tokens{0};
  std::vector<uint8_t> recurrent_state;
};

std::size_t retain_matching_prefix(
    const RetainedPrompt &retained,
    const std::vector<llama_token> &next
) {
  auto *context = retained.context.get();
  const auto memory = llama_get_memory(context);
  // Always decode the final prompt token to produce logits for the new request.
  const auto match = std::mismatch(
      next.begin(), next.end() - 1, retained.tokens.begin(), retained.tokens.end()
  );
  auto prefix = static_cast<llama_pos>(match.first - next.begin());
  if (!retained.recurrent_state.empty()) {
    // Restore the recurrent state at a verified matching prefix. The
    // attention KV remains in the live context and can be trimmed in place.
    if (retained.checkpoint_tokens <= static_cast<std::size_t>(prefix)
        && llama_state_seq_set_data_ext(
               context, retained.recurrent_state.data(), retained.recurrent_state.size(), 0,
               LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY
           ) == retained.recurrent_state.size()) {
      prefix = static_cast<llama_pos>(retained.checkpoint_tokens);
    } else {
      prefix = 0;
    }
  } else if (llama_memory_seq_pos_min(memory, 0) != 0) {
    // Sliding-window caches may have evicted early positions.
    prefix = 0;
  }
  if (prefix > 0
      && llama_memory_seq_rm(memory, 0, prefix, -1)
      && llama_memory_seq_pos_max(memory, 0) == prefix - 1) {
    return static_cast<std::size_t>(prefix);
  }
  llama_memory_clear(memory, false);
  return 0;
}

void checkpoint_recurrent_state(RetainedPrompt &retained, std::size_t offset) {
  auto *context = retained.context.get();
  constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
  retained.checkpoint_tokens = offset;
  retained.recurrent_state.resize(llama_state_seq_get_size_ext(context, 0, flags));
  if (!retained.recurrent_state.empty()
      && llama_state_seq_get_data_ext(
             context, retained.recurrent_state.data(), retained.recurrent_state.size(), 0, flags
         ) != retained.recurrent_state.size()) {
    retained.recurrent_state.clear();
  }
}

Expected<PreparedPrompt> prepare_prompt(
    common_chat_templates *chat_templates,
    llama_model *model,
    const GenerationRequest &request
) {
  std::vector<common_chat_msg> chat;
  chat.reserve(request.messages.size() + 1);
  for (const Message &message : request.messages) {
    std::string text = message.content;
    if (message.role == Role::System)
      text += tool_protocol(request.tools);
    const Role rendered_role = message.role == Role::Tool ? Role::User : message.role;
    if (message.role == Role::Tool)
      text = "Tool result for " + message.tool_name + " (" + message.tool_call_id + "): " + text;
    common_chat_msg chat_message;
    chat_message.role = role_name(rendered_role);
    chat_message.content = std::move(text);
    chat.push_back(std::move(chat_message));
  }
  if (chat.empty() && !request.tools.empty()) {
    common_chat_msg chat_message;
    chat_message.role = "system";
    chat_message.content = tool_protocol(request.tools);
    chat.push_back(std::move(chat_message));
  }

  std::string prompt;
  common_chat_params chat_params;
  try {
    common_chat_templates_inputs template_inputs;
    template_inputs.messages = std::move(chat);
    template_inputs.add_generation_prompt = true;
    template_inputs.use_jinja = true;
    template_inputs.enable_thinking = request.reasoning_effort != ReasoningEffort::None;
    if (template_inputs.enable_thinking) {
      template_inputs.chat_template_kwargs["reasoning_effort"] =
          nlohmann::json(reasoning_effort_name(request.reasoning_effort)).dump();
    }
    chat_params = common_chat_templates_apply(chat_templates, template_inputs);
    prompt = std::move(chat_params.prompt);
  } catch (const std::exception &exception) {
    return make_unexpected(
        Error{
            ErrorCode::GenerationFailed,
            std::string("llama.cpp could not apply the chat template: ") + exception.what()
        }
    );
  }
  if (prompt.empty()) {
    return make_unexpected(
        Error{ErrorCode::GenerationFailed, "llama.cpp produced an empty chat prompt"}
    );
  }

  const llama_vocab *vocab = llama_model_get_vocab(model);
  std::vector<llama_token> tokens(prompt.size() + 32);
  int token_count = llama_tokenize(
      vocab,
      prompt.c_str(),
      static_cast<int32_t>(prompt.size()),
      tokens.data(),
      static_cast<int32_t>(tokens.size()),
      true,
      true
  );
  if (token_count < 0) {
    tokens.resize(static_cast<std::size_t>(-token_count));
    token_count = llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        true,
        true
    );
  }
  if (token_count <= 0) {
    return make_unexpected(
        Error{ErrorCode::GenerationFailed, "llama.cpp could not tokenize the prompt"}
    );
  }
  tokens.resize(static_cast<std::size_t>(token_count));
  // Some templates emit the opening tag in the generation prompt, while
  // others leave it to the model. Older templates may omit tag metadata.
  if (chat_params.thinking_end_tags.empty()) {
    chat_params.thinking_start_tag = "<think>";
    chat_params.thinking_end_tags = {"</think>"};
  }
  std::string_view suffix(prompt);
  suffix = suffix.substr(0, suffix.find_last_not_of(" \t\r\n") + 1);
  const bool prefilled = chat_params.thinking_start_tag.empty()
      ? request.reasoning_effort != ReasoningEffort::None && chat_params.supports_thinking
      : suffix.ends_with(chat_params.thinking_start_tag);
  return PreparedPrompt{
      std::move(prompt), std::move(tokens), prefilled,
      std::move(chat_params.thinking_start_tag), std::move(chat_params.thinking_end_tags),
  };
}

/** Parses the model's output text to extract tool calls and content. */
Expected<GenerationResponse> parse_response(const std::string &text) {
  try {
    nlohmann::json parsed;
    std::string tool_call_text;

    // Accept a complete JSON response or a tool-call object after visible prose.
    try {
      parsed = nlohmann::json::parse(text);
      tool_call_text = text;
    } catch (const nlohmann::json::parse_error &) {
      for (std::size_t offset = text.find('{'); offset != std::string::npos;
           offset = text.find('{', offset + 1)) {
        try {
          auto candidate = nlohmann::json::parse(text.substr(offset));
          if (candidate.contains("tool_calls") && candidate.at("tool_calls").is_array()) {
            parsed = std::move(candidate);
            tool_call_text = text.substr(offset);
            break;
          }
        } catch (const nlohmann::json::parse_error &) {
          // Keep looking; an earlier brace may belong to the surrounding text.
        }
      }
      if (tool_call_text.empty())
        return GenerationResponse{text, {}};
    }

    if (!parsed.contains("tool_calls") || !parsed.at("tool_calls").is_array())
      return GenerationResponse{text, {}};
    // Keep only the assistant's tool-call JSON in the transcript. Reasoning is
    // already represented by the model's thinking prompt prefix and should
    // not be fed back inside a newly generated <think> block.
    GenerationResponse response;
    response.content = tool_call_text;
    for (const auto &item : parsed.at("tool_calls")) {
      if (!item.contains("name") || !item.at("name").is_string()) {
        return make_unexpected(
            Error{ErrorCode::InvalidModelOutput, "tool call did not include a string name"}
        );
      }
      ToolCall call;
      call.id = item.value("id", "call-" + std::to_string(response.tool_calls.size() + 1));
      call.name = item.at("name").get<std::string>();
      call.arguments_json = item.value("arguments", nlohmann::json::object()).dump();
      response.tool_calls.push_back(std::move(call));
    }
    return response;
  } catch (const nlohmann::json::parse_error &) {
    return GenerationResponse{text, {}};
  } catch (const std::exception &exception) {
    return make_unexpected(Error{ErrorCode::InvalidModelOutput, exception.what()});
  }
}

} // namespace

// Internal implementation details for LlamaCppModel.
struct LlamaCppModel::Impl {
  explicit Impl(LlamaCppOptions value) : config(std::move(value)) {}
  ~Impl() {
    retained_prompt.context.reset();
    chat_templates.reset();
    if (model)
      llama_model_free(model);
  }

  LlamaCppOptions config;
  llama_model *model{nullptr};
  common_chat_templates_ptr chat_templates;
  // Chat-template rendering is shared by measure() and generate(). Keep the
  // library call serialized, but do not hold this lock while invoking user
  // callbacks or running inference.
  std::mutex prompt_mutex;
  // A retained context can only be owned by one generation at a time. The
  // generation itself remains unlocked so callbacks can synchronously call
  // back into this model.
  std::mutex cache_mutex;
  RetainedPrompt retained_prompt;
  std::uint64_t next_generation{0};
  std::uint64_t last_successful_generation{0};
};

LlamaCppModel::LlamaCppModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LlamaCppModel::~LlamaCppModel() = default;

std::size_t LlamaCppModel::context_size() const {
  return impl_->config.context_size;
}

Expected<PromptMetrics> LlamaCppModel::measure(const GenerationRequest &request) {
  std::scoped_lock lock(impl_->prompt_mutex);
  auto prepared_prompt = prepare_prompt(impl_->chat_templates.get(), impl_->model, request);
  if (!prepared_prompt)
    return make_unexpected(prepared_prompt.error());
  return PromptMetrics{prepared_prompt.value().tokens.size(), true};
}

std::shared_ptr<LlamaCppModel> LlamaCppModel::create(LlamaCppOptions config) {
  if (config.model_path.empty())
    throw ConfigurationError(
        Error{ErrorCode::InvalidConfiguration, "a GGUF model path is required"}
    );
  if (!std::filesystem::exists(config.model_path))
    throw ModelError(Error{ErrorCode::ModelLoadFailed, "GGUF model file does not exist"});
  initialize_backend();
  auto impl = std::make_unique<Impl>(std::move(config));
  auto params = llama_model_default_params();
  impl->model = llama_model_load_from_file(impl->config.model_path.c_str(), params);
  if (!impl->model)
    throw ModelError(Error{ErrorCode::ModelLoadFailed, "llama.cpp could not load the GGUF model"});
  try {
    impl->chat_templates =
        common_chat_templates_init(impl->model, impl->config.chat_template_override);
  } catch (const std::exception &exception) {
    throw ConfigurationError(
        Error{
            ErrorCode::InvalidConfiguration,
            std::string("llama.cpp could not initialize the chat template: ") + exception.what()
        }
    );
  }
  return std::shared_ptr<LlamaCppModel>(new LlamaCppModel(std::move(impl)));
}

/**
 * Render the chat prompt, decode it into a llama.cpp context, and sample a
 * response. When prompt retention is enabled, a later request on this model
 * instance can reuse inference state for an identical leading token sequence.
 *
 * @param request The generation request containing messages and configuration.
 * @param callback A callback function to receive streaming events during
 * generation.
 * @param stop_token A stop token to allow cancellation of the generation
 * process.
 * @return An Expected object containing either a GenerationResponse or an
 * Error.
 */
Expected<GenerationResponse> LlamaCppModel::generate(
    const GenerationRequest &request,
    const EventCallback &callback,
    std::stop_token stop_token
) {
  if (stop_token.stop_requested())
    return make_unexpected(Error{ErrorCode::Cancelled, "generation was cancelled"});

  const bool retain_prompt =
      impl_->config.prompt_cache_retention == PromptCacheRetention::MostRecentPrompt;
  std::uint64_t generation = 0;

  // Render and tokenize through the same path used by preflight measurement.
  Expected<PreparedPrompt> prepared_prompt = [&] {
    std::scoped_lock lock(impl_->prompt_mutex);
    if (retain_prompt)
      generation = ++impl_->next_generation;
    auto prepared = prepare_prompt(impl_->chat_templates.get(), impl_->model, request);
    if (prepared)
      append_prompt_log(impl_->config.prompt_log_path, prepared.value().text);
    return prepared;
  }();
  if (!prepared_prompt)
    return make_unexpected(prepared_prompt.error());

  // Preserve the prompt event's position in the generation lifecycle while
  // ensuring no SDK lock is held across user code.
  if (callback)
    callback(AgentEvent{EventType::Prompt, prepared_prompt.value().text, {}});
  if (stop_token.stop_requested())
    return make_unexpected(Error{ErrorCode::Cancelled, "generation was cancelled"});

  auto &tokens = prepared_prompt.value().tokens;
  const llama_vocab *vocab = llama_model_get_vocab(impl_->model);

  // The full prompt occupies context space even when some tokens are reused.
  if (request.config.max_tokens > impl_->config.context_size ||
      tokens.size() > impl_->config.context_size - request.config.max_tokens) {
    return make_unexpected(
        Error{
            ErrorCode::ContextLimitExceeded,
            "prompt and generation budget exceed the configured context"
        }
    );
  }

  RetainedPrompt retained;
  if (retain_prompt) {
    std::scoped_lock lock(impl_->cache_mutex);

    // A nested call may have published a newer prompt during the callback.
    if (impl_->last_successful_generation <= generation)
      retained = std::exchange(impl_->retained_prompt, {});
  }

  // Trim the old context to the reusable prefix, including removal of any
  // previously generated tokens. Start decoding at the first uncached token.
  std::size_t offset = 0;
  if (retained.context)
    offset = retain_matching_prefix(retained, tokens);
  if (offset == 0)
    retained.recurrent_state.clear();
  const auto reused_prompt_tokens = offset;

  auto context_params = llama_context_default_params();
  context_params.n_ctx = static_cast<uint32_t>(impl_->config.context_size);

  // Limit the number of prompt tokens decoded in a single batch.
  context_params.n_batch = static_cast<uint32_t>(
      std::min(std::max<std::size_t>(1, impl_->config.batch_size), impl_->config.context_size)
  );
  if (impl_->config.threads != 0) {
    context_params.n_threads = static_cast<int32_t>(impl_->config.threads);
    context_params.n_threads_batch = static_cast<int32_t>(impl_->config.threads);
  }
  if (!retained.context)
    retained.context.reset(llama_init_from_model(impl_->model, context_params));
  llama_context *context = retained.context.get();
  if (!context)
    return make_unexpected(
        Error{ErrorCode::GenerationFailed, "llama.cpp could not create an inference context"}
    );

  const bool checkpoint_recurrent =
      retain_prompt && llama_get_memory(context) && llama_model_n_swa(impl_->model) == 0
      && (llama_model_is_recurrent(impl_->model) || llama_model_is_hybrid(impl_->model));

  // Recurrent state needs a checkpoint to resume at an earlier token. Save it
  // before the prompt tail, where the chat template may change when a reply or
  // tool result is appended.
  const auto suffix_size = std::clamp<std::size_t>(tokens.size() / 4, 1, 32);
  const auto checkpoint_at = std::max(offset, tokens.size() - suffix_size);

  // Decode the uncached prompt in batches, stopping at the checkpoint
  // boundary when needed. The final prompt token produces the first logits.
  for (; offset < tokens.size();) {
    if (stop_token.stop_requested())
      return make_unexpected(Error{ErrorCode::Cancelled, "generation was cancelled"});
    if (checkpoint_recurrent && checkpoint_at > 0 && offset == checkpoint_at
        && (offset != reused_prompt_tokens || retained.recurrent_state.empty())) {
      checkpoint_recurrent_state(retained, offset);
    }
    const auto batch_end = checkpoint_recurrent && offset < checkpoint_at ? checkpoint_at : tokens.size();
    const auto chunk_size = std::min<std::size_t>(context_params.n_batch, batch_end - offset);
    const int decode_result = llama_decode(
      context, llama_batch_get_one(tokens.data() + offset, static_cast<int32_t>(chunk_size)));
    if (decode_result != 0)
      return make_unexpected(
          Error{ErrorCode::GenerationFailed, "llama.cpp failed to decode the prompt"}
      );
    offset += chunk_size;
  }

  // Create a fresh sampler using this request's top-p, temperature, and seed.
  auto sampler_params = llama_sampler_chain_default_params();
  llama_sampler *sampler = llama_sampler_chain_init(sampler_params);
  llama_sampler_chain_add(sampler, llama_sampler_init_top_p(request.config.top_p, 1));
  llama_sampler_chain_add(sampler, llama_sampler_init_temp(request.config.temperature));
  llama_sampler_chain_add(sampler, llama_sampler_init_dist(request.config.seed));
  struct SamplerGuard {
    llama_sampler *value;
    ~SamplerGuard() {
      llama_sampler_free(value);
    }
  } sampler_guard{sampler};

  const auto &prompt = prepared_prompt.value();
  detail::LlamaOutputStream stream(prompt.thinking_start_tag, prompt.thinking_end_tags, prompt.reasoning_prefilled, callback);

  // Sample from the current logits, stream the token's text, then decode the
  // sampled token to produce logits for the next iteration.
  std::vector<char> piece(32);
  for (std::size_t i = 0; i < request.config.max_tokens; ++i) {
    if (stop_token.stop_requested())
      return make_unexpected(Error{ErrorCode::Cancelled, "generation was cancelled"});
    const llama_token token = llama_sampler_sample(sampler, context, -1);
    if (llama_vocab_is_eog(vocab, token))
      break;
    int32_t piece_size = llama_token_to_piece(
        vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, true
    );
    if (piece_size < 0) {
      piece.resize(static_cast<std::size_t>(-piece_size));
      piece_size = llama_token_to_piece(
          vocab, token, piece.data(), static_cast<int32_t>(piece.size()), 0, true
      );
    }
    if (piece_size > 0) {
      const std::string_view delta(piece.data(), static_cast<std::size_t>(piece_size));
      stream.append(delta);
    }
    if (stop_token.stop_requested())
      return make_unexpected(Error{ErrorCode::Cancelled, "generation was cancelled"});
    // The final sampled token has no successor logits to consume.
    if (i + 1 == request.config.max_tokens)
      break;
    llama_token decoded_token = token;
    if (llama_decode(context, llama_batch_get_one(&decoded_token, 1)) != 0) {
      return make_unexpected(
          Error{ErrorCode::GenerationFailed, "llama.cpp failed during token generation"}
      );
    }
  }

  stream.finish();
  auto response = parse_response(stream.visible());
  if (!response)
    return response;
  if (response.value().tool_calls.empty())
    stream.flush_text();
  if (stop_token.stop_requested())
    return make_unexpected(Error{ErrorCode::Cancelled, "generation was cancelled"});
  response.value().reused_prompt_tokens = reused_prompt_tokens;
  // Publish the context only after success. Save the input token IDs so the
  // next request can verify which part of the cached state it can reuse.
  if (retain_prompt && llama_get_memory(context)) {
    retained.tokens = std::move(tokens);
    std::scoped_lock lock(impl_->cache_mutex);
    if (generation >= impl_->last_successful_generation) {
      impl_->retained_prompt = std::move(retained);
      impl_->last_successful_generation = generation;
    }
  }
  return response;
}

} // namespace agents_sdk

#else

namespace agents_sdk {
struct LlamaCppModel::Impl {};
LlamaCppModel::LlamaCppModel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
LlamaCppModel::~LlamaCppModel() = default;
std::size_t LlamaCppModel::context_size() const {
  return 0;
}
Expected<PromptMetrics> LlamaCppModel::measure(const GenerationRequest &) {
  return make_unexpected(
      Error{ErrorCode::ModelUnavailable, "llama.cpp support was not compiled into this build"}
  );
}
std::shared_ptr<LlamaCppModel> LlamaCppModel::create(LlamaCppOptions) {
  throw ModelError(
      Error{
          ErrorCode::ModelUnavailable,
          "rebuild with AGENTS_SDK_ENABLE_LLAMA_CPP=ON to use llama.cpp"
      }
  );
}
Expected<GenerationResponse>
LlamaCppModel::generate(const GenerationRequest &, const EventCallback &, std::stop_token) {
  return make_unexpected(
      Error{ErrorCode::ModelUnavailable, "llama.cpp support was not compiled into this build"}
  );
}
} // namespace agents_sdk

#endif
