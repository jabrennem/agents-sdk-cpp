#include "agents_sdk/memory.hpp"
#include "staging_directory.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <utility>

namespace agents_sdk {
namespace {

std::mutex memory_writes;

Expected<void> write_memory_contents(const std::filesystem::path &path, std::string_view content) {
  try {
    std::filesystem::create_directories(path.parent_path());
    const detail::StagingDirectory staging(path.parent_path());
    std::ofstream output(staging.file(), std::ios::binary);
    output << content;
    output.close();
    if (!output)
      return Error{ErrorCode::ToolExecutionFailed, "could not write memory file: " + path.string()};
    std::filesystem::rename(staging.file(), path);
    return {};
  } catch (const std::exception &error) {
    return Error{ErrorCode::ToolExecutionFailed,
                 std::string{"could not write memory file: "} + error.what()};
  }
}

std::string_view trim_inline(std::string_view text) {
  const auto first = text.find_first_not_of(" \t");
  return first == text.npos ? std::string_view{}
                           : text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

std::filesystem::path expand_user(const std::string &path) {
  if (path.rfind("~/", 0) != 0)
    return path;
  const char *home = std::getenv("HOME");
  return home ? std::filesystem::path(home) / path.substr(2) : std::filesystem::path(path);
}

template <typename Operation>
auto one_store(const MemoryManagerOptions &options, const std::string &name, Operation operation)
    -> decltype(operation(std::declval<FileMemoryStore &>())) {
  for (const auto &store : options.stores)
    if (name.empty() || store->name() == name)
      return operation(*store);
  using Result = decltype(operation(std::declval<FileMemoryStore &>()));
  return Result{Error{ErrorCode::ToolExecutionFailed, "memory store not found: " + name}};
}

} // namespace

FileMemoryStore::FileMemoryStore(FileMemoryStoreOptions options)
    : name_(std::move(options.name)), description_(std::move(options.description)),
      directory_(expand_user(options.path)) {}

const std::string &FileMemoryStore::name() const { return name_; }
const std::string &FileMemoryStore::description() const { return description_; }

Expected<std::string> FileMemoryStore::read_file(std::string_view relative) const {
  return read_file(relative, std::nullopt);
}

Expected<std::string> FileMemoryStore::read_file(
    std::string_view relative, std::optional<std::size_t> max_bytes
) const {
  auto path = safe_path(relative);
  if (!path)
    return path.error();
  std::ifstream input(path.value(), std::ios::binary);
  if (!input)
    return Error{ErrorCode::ToolExecutionFailed,
                 "could not read memory file: " + std::string(relative)};
  std::string content;
  std::array<char, 4096> buffer;
  auto remaining = max_bytes.value_or(std::string::npos);
  while (remaining > 0 && input) {
    input.read(buffer.data(), static_cast<std::streamsize>(std::min(remaining, buffer.size())));
    const auto count = static_cast<std::size_t>(input.gcount());
    content.append(buffer.data(), count);
    remaining -= count;
  }
  if (remaining == 0 && input.peek() != std::char_traits<char>::eof())
    return Error{ErrorCode::ToolExecutionFailed,
                 "memory file exceeds the startup context budget: " + std::string(relative)};
  if (input.bad())
    return Error{ErrorCode::ToolExecutionFailed,
                 "could not read memory file: " + std::string(relative)};
  return content;
}

Expected<void> FileMemoryStore::write_file(std::string_view relative, std::string_view content) {
  const std::scoped_lock lock(memory_writes);
  auto path = safe_path(relative);
  if (!path)
    return path.error();
  return write_memory_contents(path.value(), content);
}

Expected<void> FileMemoryStore::rename_file(std::string_view from, std::string_view to) {
  const std::scoped_lock lock(memory_writes);
  auto source = safe_path(from);
  auto destination = safe_path(to);
  if (!source)
    return source.error();
  if (!destination)
    return destination.error();
  try {
    std::filesystem::rename(source.value(), destination.value());
  } catch (const std::exception &error) {
    return Error{ErrorCode::ToolExecutionFailed,
                 std::string{"could not rename memory file: "} + error.what()};
  }
  return {};
}

Expected<void> FileMemoryStore::delete_file(std::string_view relative) {
  const std::scoped_lock lock(memory_writes);
  auto path = safe_path(relative);
  if (!path)
    return path.error();
  try {
    if (!std::filesystem::remove(path.value()))
      return Error{ErrorCode::ToolExecutionFailed,
                   "memory file does not exist: " + std::string(relative)};
  } catch (const std::exception &error) {
    return Error{ErrorCode::ToolExecutionFailed,
                 std::string{"could not delete memory file: "} + error.what()};
  }
  return {};
}

Expected<std::vector<std::string>> FileMemoryStore::list_files() const {
  std::vector<std::string> result;
  try {
    if (!std::filesystem::exists(directory_))
      return result;
    for (const auto &entry : std::filesystem::directory_iterator(directory_))
      if (entry.path().extension() == ".md" && std::filesystem::is_regular_file(entry.symlink_status()))
        result.push_back(entry.path().filename().string());
    std::sort(result.begin(), result.end());
  } catch (const std::exception &error) {
    return Error{ErrorCode::ToolExecutionFailed,
                 std::string{"could not list memory files: "} + error.what()};
  }
  return result;
}

Expected<std::filesystem::path> FileMemoryStore::safe_path(std::string_view relative) const {
  const std::filesystem::path requested(relative);
  if (relative.empty() || requested.is_absolute() || requested.filename() != requested
      || requested.extension() != ".md" || requested.filename() == ".")
    return Error{ErrorCode::ToolExecutionFailed,
                 "memory file path must be a single .md filename"};
  auto path = directory_ / requested;
  std::error_code error;
  const auto status = std::filesystem::symlink_status(path, error);
  if ((error && error != std::errc::no_such_file_or_directory) ||
      (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status)))
    return Error{ErrorCode::ToolExecutionFailed,
                 "memory file must be a regular .md file: " + std::string(relative)};
  return path;
}

Expected<void> FileMemoryStore::upsert_entry(
    std::string_view filename, std::string_view label, std::string_view value
) {
  label = trim_inline(label);
  value = trim_inline(value);
  if (label.empty() || value.empty() || label.find_first_of(":\r\n") != label.npos ||
      value.find_first_of("\r\n") != value.npos || label.find('\0') != label.npos ||
      value.find('\0') != value.npos)
    return Error{ErrorCode::InvalidModelOutput, "memory updates require a single label and value"};

  const std::scoped_lock lock(memory_writes);
  const auto path = safe_path(filename);
  if (!path)
    return path.error();
  std::error_code error;
  const bool exists = std::filesystem::exists(path.value(), error);
  if (error)
    return Error{ErrorCode::ToolExecutionFailed, "could not check memory file: " + std::string(filename)};
  auto read = exists ? read_file(filename) : Expected<std::string>{std::string{}};
  if (!read)
    return read.error();

  auto content = std::move(read.value());
  std::optional<std::size_t> entry_begin;
  std::size_t entry_end = 0;
  const std::string_view current(content);
  for (std::size_t start = 0; start < current.size();) {
    const auto end = std::min(current.find('\n', start), current.size());
    const auto line = current.substr(start, end - start);
    const auto colon = line.find(':');
    if ((line.starts_with("- ") || line.starts_with("* ")) && colon != line.npos &&
        colon >= 2 && trim_inline(line.substr(2, colon - 2)) == label) {
      if (entry_begin)
        return Error{ErrorCode::ToolExecutionFailed, "memory file contains duplicate labels"};
      entry_begin = start;
      entry_end = line.ends_with('\r') ? end - 1 : end;
    }
    start = end + 1;
  }
  const auto entry = "- " + std::string(label) + ": " + std::string(value);
  if (entry_begin) {
    if (current.substr(*entry_begin, entry_end - *entry_begin) == entry)
      return {};
    content.replace(*entry_begin, entry_end - *entry_begin, entry);
  } else {
    if (!content.empty() && !content.ends_with('\n'))
      content += '\n';
    content += entry + '\n';
  }
  return write_memory_contents(path.value(), content);
}

MemoryManager::MemoryManager(MemoryManagerOptions options) : options_(std::move(options)) {
  std::erase(options_.stores, nullptr);
}

MemoryManager &MemoryManager::add_store(std::shared_ptr<FileMemoryStore> store) {
  if (store)
    options_.stores.push_back(std::move(store));
  return *this;
}

bool MemoryManager::file_tools_enabled() const {
  return options_.file_tools_enabled;
}

const std::vector<std::shared_ptr<FileMemoryStore>> &MemoryManager::stores() const {
  return options_.stores;
}

std::string MemoryManager::startup_context() const {
  if (options_.stores.empty())
    return {};
  const auto store_budget = options_.startup_context_max_bytes / options_.stores.size();
  if (store_budget == 0)
    return {};

  std::string context;
  for (const auto &store : options_.stores) {
    const auto files = store->list_files();
    if (!files)
      continue;
    auto remaining = store_budget;
    for (const auto &filename : files.value()) {
      const auto heading = "\n\nMemory file: " + filename + " (store: " + store->name() + ")\n";
      if (heading.size() >= remaining)
        continue;
      const auto file = store->read_file(filename, remaining - heading.size());
      if (!file || file.value().empty())
        continue;
      context += heading;
      context += file.value();
      remaining -= heading.size() + file.value().size();
    }
  }
  return context;
}

Expected<std::string> MemoryManager::read_file(std::string_view path,
                                                const std::string &store) const {
  return one_store(options_, store, [path](FileMemoryStore &memory) { return memory.read_file(path); });
}

Expected<void> MemoryManager::write_file(std::string_view path, std::string_view content,
                                         const std::string &store) {
  return one_store(options_, store, [path, content](FileMemoryStore &memory) {
    return memory.write_file(path, content);
  });
}

Expected<void> MemoryManager::upsert_entry(std::string_view path, std::string_view label,
                                          std::string_view value, const std::string &store) {
  return one_store(options_, store, [&](FileMemoryStore &memory) {
    return memory.upsert_entry(path, label, value);
  });
}

Expected<void> MemoryManager::rename_file(std::string_view from, std::string_view to,
                                          const std::string &store) {
  return one_store(options_, store, [from, to](FileMemoryStore &memory) {
    return memory.rename_file(from, to);
  });
}

Expected<void> MemoryManager::delete_file(std::string_view path, const std::string &store) {
  return one_store(options_, store, [path](FileMemoryStore &memory) { return memory.delete_file(path); });
}

std::shared_ptr<MemoryManager> MemoryManager::create(MemoryManagerOptions options) {
  return std::make_shared<MemoryManager>(std::move(options));
}

std::shared_ptr<FileMemoryStore> FileMemoryStore::create(const std::string &name,
                                                 const std::string &path) {
  return create(FileMemoryStoreOptions{.name = name, .path = path});
}

std::shared_ptr<FileMemoryStore> FileMemoryStore::create(FileMemoryStoreOptions options) {
  if (options.description.empty())
    options.description = "Markdown files in a restricted memory directory.";
  return std::shared_ptr<FileMemoryStore>(new FileMemoryStore(std::move(options)));
}

std::shared_ptr<FileMemoryStore> FileMemoryStore::create(const std::string &path) {
  const auto filename = std::filesystem::path(path).filename().string();
  const auto name = std::filesystem::path(filename).stem().string();
  return create(name.empty() ? "memory" : name, path);
}

} // namespace agents_sdk
