# C++ Agents SDK

[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C)](#requirements)
[![CMake 3.20+](https://img.shields.io/badge/CMake-3.20%2B-064F8C)](#requirements)

The C++ Agents SDK is a C++20 library for giving a native app a tool-using agent. Expose a C++ function as a tool, and the SDK handles the conversation, calls your function when the model requests it, and feeds the result back to the model. The bundled llama.cpp backend runs inference in your app’s process.

## Requirements

- Building on macOS or Linux requires a C++20 compiler, Make, CMake 3.20+, and Git.
- The Weather Agent also needs libcurl development files to build, a local GGUF model to run, and internet access for live forecasts.

## Run the Weather Agent

The Weather Agent pairs a local model with a C++ tool that fetches live forecasts from Open-Meteo.

```sh
git clone https://github.com/jabrennem/juno-agent-sdk.git agents-sdk-cpp
cd agents-sdk-cpp
```

If you use Conda, create and activate the environment to install CMake, Git, and libcurl from [environment.yaml](environment.yaml).

```sh
conda env create -f environment.yaml
conda activate agents-sdk-cpp-dev
```

Build the Weather Agent.

```sh
./build.sh --examples
```

Download [Qwen2.5 3B Instruct Q4_K_M (2.1 GB)](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/blob/main/qwen2.5-3b-instruct-q4_k_m.gguf) to your Downloads folder, or substitute the path to a compatible GGUF model. Launch from the repository root so the agent can find its instructions.

```sh
./build/weather_agent "$HOME/Downloads/qwen2.5-3b-instruct-q4_k_m.gguf"
```

At the prompt, try **“What’s the weather in Seattle for five days?”** Then type `/activity` to see which tools ran and how long they took. Use `/quit` to exit.

[Weather Agent source](examples/weather_agent/weather_agent.cpp) · [Commands and saved sessions](examples/weather_agent/README.md)

## Embed the SDK in your app

With the SDK checked out under `vendor/agents-sdk-cpp`, link it to an existing CMake target:

```cmake
add_subdirectory(vendor/agents-sdk-cpp)
target_link_libraries(my_app PRIVATE AgentsSDK::AgentsSDK)
```

Configure an `Agent` with your model and tools, then start a `Conversation` for each independent transcript. For a terminal app, `TerminalHarness` provides an interactive loop. For a custom UI, `Conversation::run()` delivers text and tool events synchronously.

[Agent, Conversation, and Tool](include/agents_sdk/agent.hpp) · [TerminalHarness](include/agents_sdk/terminal_harness.hpp) · [Model interface](include/agents_sdk/model.hpp)

## Build options

`./build.sh` builds the SDK in Release mode. Use `./build.sh --test` to build and run the tests. For a faster test build without llama.cpp, use a separate directory.

```sh
AGENTS_SDK_BUILD_DIR=build-test ./build.sh --test -DAGENTS_SDK_ENABLE_LLAMA_CPP=OFF
```

[CMake options](CMakeLists.txt) · [Installed-package example](tests/package_consumer/CMakeLists.txt)

## Prompt cache retention

The Weather Agent enables `PromptCacheRetention::MostRecentPrompt` so llama.cpp can reuse prompt tokens across model calls. Retention keeps one inference context allocated per model. The SDK disables it by default.

On an Apple M1 Pro with Metal and Qwen2.5 3B Instruct Q4_K_M, median time to first streamed text across eight follow-ups was:

| Workload | Cache disabled | Most recent prompt retained |
| --- | ---: | ---: |
| Same conversation | 1,517 ms | 86 ms |
| Alternating conversations with different prompts | 1,427 ms | 1,432 ms |

The benchmark used a 4,096-token context and excluded model loading and prompt measurement. [Benchmark source](tests/llama_cpp_model_tests.cpp) · [Model options](include/agents_sdk/llama_cpp_model.hpp)
