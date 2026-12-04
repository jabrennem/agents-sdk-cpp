# Weather Agent

Ask for a forecast in plain English. A local GGUF model chooses a C++ tool to look up the city and fetch its forecast from Open-Meteo. A second tool handles standalone temperature conversions.

Build and launch the example from the repository root. The [Weather Agent quickstart](../../README.md#run-the-weather-agent) includes the build commands, optional Conda setup, and a compatible model.

## Try it

At the Weather Agent prompt, ask for a forecast, then inspect the tool call.

```text
What's the weather in Seattle for five days?
/activity
```

The activity report shows the arguments passed to `weather_forecast`, whether it succeeded, and how long the tool and model took. To try the conversion tool, ask **“Convert 18°C to Fahrenheit.”**

## Conversations and memory

Type `/sessions` to list saved conversations, then `/resume ID` to pick one up after a restart. Use `/new` for a fresh conversation. Sessions are stored in `~/.weather-agent/sessions/`.

To try memory across conversations, say **“Remember that I prefer forecasts in Fahrenheit.”** Start a new conversation and ask for a forecast. The agent can save preferences as Markdown in `~/.weather-agent/memory/`.

If a new directory is absent, the example continues using the corresponding existing store under `~/.juno/sessions/weather/` or `~/.juno/memory/weather/`.

Use `/tools` to see available tools, `/context` to inspect token usage, and `/help` for the full command list. Type `/quit` to exit.

## Adapt the example

To add a tool, follow the forecast handler in [weather_agent.cpp](weather_agent.cpp). The tool registration declares the parameters. Its handler validates the arguments and returns the forecast. To change how the agent reports weather or remembers preferences, edit [weather-steering.md](weather-steering.md).
