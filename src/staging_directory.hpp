#pragma once

#include <filesystem>
#include <random>
#include <string>
#include <string_view>

namespace agents_sdk::detail {
namespace fs = std::filesystem;

inline std::string random_storage_id() {
  constexpr std::string_view kHex = "0123456789abcdef";
  std::random_device random;
  std::uniform_int_distribution<std::size_t> digit(0, kHex.size() - 1);
  std::string id(32, '0');
  for (char &character : id)
    character = kHex[digit(random)];
  return id;
}

class StagingDirectory {
public:
  explicit StagingDirectory(const fs::path &parent) {
    do {
      path_ = parent / (".saving-" + random_storage_id());
    } while (!fs::create_directory(path_));
  }

  ~StagingDirectory() {
    std::error_code ignored;
    fs::remove_all(path_, ignored);
  }

  [[nodiscard]] fs::path file() const { return path_ / "checkpoint"; }

private:
  fs::path path_;
};

} // namespace agents_sdk::detail
