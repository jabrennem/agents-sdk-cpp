#pragma once

#include "agents_sdk/model.hpp"

#include <algorithm>
#include <span>
#include <string_view>

namespace agents_sdk::detail {

Expected<GenerationResponse> parse_llama_response(const std::string &text);

// Split the optional leading reasoning block across arbitrary token-piece boundaries.
// The template metadata and callback must outlive the stream.
class LlamaOutputStream {
public:
  LlamaOutputStream(std::string_view opening, std::span<const std::string> closings,
                    bool prefilled, const EventCallback &callback)
      : opening_(opening), closings_(closings), callback_(callback),
        phase_(prefilled ? Phase::Reasoning : Phase::Opening) {}

  void append(std::string_view piece) {
    if (phase_ == Phase::Visible) {
      append_visible(piece);
      return;
    }
    pending_.append(piece);
    if (phase_ == Phase::Opening) {
      auto first = pending_.find_first_not_of(" \t\r\n", leading_space_);
      if (first == std::string::npos) {
        leading_space_ = pending_.size();
        return;
      }
      leading_space_ = first;
      const auto candidate = std::string_view(pending_).substr(first);
      if (candidate.size() < opening_.size() && opening_.starts_with(candidate))
        return;
      if (!opening_.empty() && candidate.starts_with(opening_)) {
        pending_.erase(0, first + opening_.size());
        phase_ = Phase::Reasoning;
      } else {
        phase_ = Phase::Visible;
      }
    }
    if (phase_ == Phase::Reasoning) {
      std::size_t close = std::string::npos;
      std::size_t close_size = 0;
      std::size_t keep = 0;
      const std::string_view pending(pending_);
      for (const std::string_view tag : closings_) {
        if (tag.empty())
          continue;
        const auto pos = pending.find(tag);
        if (pos < close) {
          close = pos;
          close_size = tag.size();
        }
        for (auto n = std::min(pending.size(), tag.size() - 1); n > keep; --n) {
          if (pending.ends_with(tag.substr(0, n))) {
            keep = n;
            break;
          }
        }
      }
      if (close == std::string::npos) {
        const auto consumed = pending_.size() - keep;
        emit_reasoning(consumed);
        pending_.erase(0, consumed);
        return;
      }
      emit_reasoning(close);
      pending_.erase(0, close + close_size);
      phase_ = Phase::Visible;
    }
    append_visible(pending_);
    pending_.clear();
  }

  // Flush any partial delimiter before the caller parses the visible text.
  void finish() {
    if (phase_ == Phase::Reasoning)
      emit_reasoning(pending_.size());
    else
      append_visible(pending_);
    pending_.clear();
  }

  const std::string &visible() const { return visible_; }

  void flush_text() {
    if (callback_ && sent_ < visible_.size()) {
      callback_(AgentEvent{EventType::TextDelta, visible_.substr(sent_), {}});
      sent_ = visible_.size();
    }
  }

private:
  enum class Phase { Opening, Reasoning, Visible };

  void emit_reasoning(std::size_t size) const {
    if (callback_ && size)
      callback_(AgentEvent{EventType::ReasoningDelta, pending_.substr(0, size), {}});
  }

  void append_visible(std::string_view piece) {
    visible_.append(piece);
    if (!callback_ || holding_json_)
      return;
    const auto first = piece.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos)
      return;
    // A tool-call candidate stays buffered until parse_response has classified it.
    holding_json_ = piece[first] == '{';
    if (!holding_json_)
      flush_text();
  }

  std::string_view opening_;
  std::span<const std::string> closings_;
  const EventCallback &callback_;
  Phase phase_;
  std::string pending_;
  std::string visible_;
  std::size_t leading_space_{0};
  std::size_t sent_{0};
  bool holding_json_{false};
};

} // namespace agents_sdk::detail
