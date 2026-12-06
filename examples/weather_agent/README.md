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

Memory is disabled in the example as configured. To try it across conversations, uncomment `.memory = weather_memory` in [weather_agent.cpp](weather_agent.cpp) and rebuild. Say **“Remember that I prefer forecasts in Fahrenheit.”** Start a new conversation and ask for a forecast. The agent can save preferences as Markdown in `~/.weather-agent/memory/`.

Use `/prompt` to inspect the latest rendered model prompt in the current conversation. The harness keeps it in memory until another model pass or a session switch.

Use `/tools` to see available tools, `/context` to inspect token usage, and `/help` for the full command list. Type `/quit` to exit.

## Adapt the example

Edit [morning-weather-briefing-steering.md](morning-weather-briefing-steering.md) to change the briefing format or how the agent chooses a temperature unit. Quit with `/quit`, then rerun the same launch command from the repository root. The example reads the file at startup, so subsequent edits to the briefing take effect without rebuilding.

The `system_prompt` in [weather_agent.cpp](weather_agent.cpp) defines the agent's standing role. The memory store description controls how it reads and writes `preferences.md`. The `weather_forecast` tool schema defines its parameters, including what `fahrenheit` means. To add a tool, use the forecast registration and handler as a guide.
