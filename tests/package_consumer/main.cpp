#include <memory>
#include <stop_token>

#include "agents_sdk/agents_sdk.hpp"

namespace {

class PackageConsumerModel final : public agents_sdk::Model {
public:
  agents_sdk::Expected<agents_sdk::GenerationResponse> generate(const agents_sdk::GenerationRequest &,
                                                              const agents_sdk::EventCallback &,
                                                              std::stop_token) override {
    return agents_sdk::GenerationResponse{"Hello from the installed SDK."};
  }
};

} // namespace

int main() {
  auto model = std::make_shared<PackageConsumerModel>();
  auto agent = agents_sdk::Agent::create({.model = model});
  auto harness = agents_sdk::TerminalHarness::create({.agent = agent});
  const auto result = harness.invoke("Say hello.");
  return result && result.value().final_text == "Hello from the installed SDK." ? 0 : 1;
}
