#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "agents_sdk/expected.hpp"

namespace agents_sdk {

struct FileMemoryStoreOptions {
  std::string name;
  std::string path;
  std::string description;
};

/** Durable Markdown memory in a local directory. */
class FileMemoryStore final {
public:
  static std::shared_ptr<FileMemoryStore> create(FileMemoryStoreOptions options);
  static std::shared_ptr<FileMemoryStore> create(const std::string &name, const std::string &path);
  static std::shared_ptr<FileMemoryStore> create(const std::string &path);

  const std::string &name() const;
  const std::string &description() const;
  /** Reads a Markdown file from this store's restricted directory. */
  Expected<std::string> read_file(std::string_view path) const;
  /** Creates or replaces a Markdown file in this store's restricted directory. */
  Expected<void> write_file(std::string_view path, std::string_view content);
  /** Renames a Markdown file within this store's restricted directory. */
  Expected<void> rename_file(std::string_view from, std::string_view to);
  /** Deletes a Markdown file from this store's restricted directory. */
  Expected<void> delete_file(std::string_view path);
  /** Lists Markdown files in this store's restricted directory. */
  Expected<std::vector<std::string>> list_files() const;

private:
  friend class MemoryManager;
  explicit FileMemoryStore(FileMemoryStoreOptions options);
  Expected<std::filesystem::path> safe_path(std::string_view filename) const;
  Expected<std::string> read_file(std::string_view filename, std::optional<std::size_t> max_bytes) const;
  Expected<void> upsert_entry(std::string_view filename, std::string_view label, std::string_view value);

  std::string name_;
  std::string description_;
  std::filesystem::path directory_;
};

struct MemoryManagerOptions {
  std::vector<std::shared_ptr<FileMemoryStore>> stores;
  bool file_tools_enabled{true};
  /** Startup context budget shared among stores. Zero disables automatic loading. */
  std::size_t startup_context_max_bytes{8 * 1024};
};

// MemoryManager orchestrates memory operations across multiple memory stores.
class MemoryManager {
public:
  static std::shared_ptr<MemoryManager> create(MemoryManagerOptions options = {});

  explicit MemoryManager(MemoryManagerOptions options = {});

  MemoryManager &add_store(std::shared_ptr<FileMemoryStore> store);
  bool file_tools_enabled() const;
  const std::vector<std::shared_ptr<FileMemoryStore>> &stores() const;
  /** Loads complete files that fit in the startup context budget. */
  [[nodiscard]] std::string startup_context() const;

  Expected<std::string> read_file(std::string_view path, const std::string &store = {}) const;
  Expected<void> write_file(std::string_view path, std::string_view content,
                            const std::string &store = {});
  Expected<void> rename_file(std::string_view from, std::string_view to,
                             const std::string &store = {});
  Expected<void> delete_file(std::string_view path, const std::string &store = {});

private:
  friend class Conversation;
  Expected<void> upsert_entry(std::string_view path, std::string_view label, std::string_view value,
                              const std::string &store);
  MemoryManagerOptions options_;
};

} // namespace agents_sdk
