# Weather Agent

Ask for a forecast in plain English. A local GGUF model chooses a C++ tool to look up the city and fetch its forecast from Open-Meteo.

Build and launch the example from the repository root. The [Weather Agent quickstart](../../README.md#run-the-weather-agent) includes the build commands, optional Conda setup, and a compatible model.

## Try it

A single steering file gives your personal morning weather briefing a consistent format. Ask **“What’s the forecast for Seattle today?”** The first sentence gives the location and current temperature. The second gives today's forecast high and low.

At the Weather Agent prompt, ask for a forecast, then inspect the tool call.

```text
What's the weather in Seattle for five days?
/activity
```

The activity report shows the arguments passed to `weather_forecast`, whether it succeeded, and how long the tool and model took.

## Conversations and memory

Type `/sessions` to list saved conversations, then `/resume ID` to pick one up after a restart. Use `/new` for a fresh conversation. Sessions are stored in `~/.weather-agent/sessions/`.

The `user_memory` store keeps weather preferences and recurring locations as Markdown in `~/.weather-agent/memory/`. To try recall, save a home city and temperature unit in `preferences.md`, for example `- Home city: Myrtle Beach, SC` and `- Temperature unit: Fahrenheit` on separate lines. Type `/new` or restart the agent, then ask **“What's the weather where I live?”** The SDK loads the saved preferences into context before the first model call. Use `/prompt` after the forecast to inspect what the model received.

The example enables `MemoryWriteMode::DedicatedPass`. Try **“I live in Myrtle Beach, SC.”** The terminal reports a successful save with `Memory saved`. You can also state the fact alongside a forecast request. To compare with model-directed file tools, set `.memory_write_mode` to `MemoryWriteMode::ToolDriven` and rebuild.

In dedicated mode, `read_memory_file` lets the model inspect a memory file on demand, for example when you ask what is saved or when a file did not fit in startup context. The usual hometown forecast can use the preferences already loaded at startup.

Use `/activity` to inspect saves and tool calls from the last turn. Use `/prompt` to see the latest rendered model prompt in the current conversation, including the dedicated memory prompt when it was the only model pass. The harness keeps it in memory until another model pass or a session switch.

Use `/tools` to see available tools, `/context` to inspect token usage, and `/help` for the full command list. Type `/quit` to exit.

## Evaluate recall after restart

Run the live evaluation from the repository root after building the example. It needs Python 3, a local GGUF model, and network access to Open-Meteo.

```sh
python3 tests/eval/weather_agent_eval.py /path/to/model.gguf
```

The evaluation saves a home city, exits, and launches a fresh Weather Agent process. It checks the saved file and the city argument of the successful forecast call. Each run uses a temporary memory directory. Use `--binary` for a custom build location.

## Adapt the example

Edit [morning-weather-briefing-steering.md](morning-weather-briefing-steering.md) to change the briefing format or how the agent chooses a temperature unit. Quit with `/quit`, then rerun the same launch command from the repository root. The example reads the file at startup, so subsequent edits to the briefing take effect without rebuilding.

The `system_prompt` in [weather_agent.cpp](weather_agent.cpp) defines the agent's standing role. The file memory store description tells the model which facts to keep in `preferences.md`. The `weather_forecast` tool schema defines its parameters, including what `fahrenheit` means. To add a tool, use the forecast registration and handler as a guide.
