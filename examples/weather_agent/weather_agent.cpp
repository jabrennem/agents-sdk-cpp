#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

#include <curl/curl.h>

#include "agents_sdk/agents_sdk.hpp"

namespace {

constexpr std::size_t kContextSize = 4096;
constexpr std::size_t kGenerationTokens = 512;

// Define structures to hold location and weather forecast data

struct Location {
  std::string city;
  double latitude;
  double longitude;
  std::string timezone;
};

struct WeatherForecast {
  Location location;
  double current_temperature;
  double high_temperature;
  double low_temperature;
  int weather_code;
};

// Helper function to write the response data from libcurl into a string
size_t write_response(char *data, size_t size, size_t count, void *user_data) {
  auto *response = static_cast<std::string *>(user_data);
  response->append(data, size * count);
  return size * count;
}

// Fetch JSON data from a given URL using libcurl
agents_sdk::Expected<agents_sdk::JsonObject> get_json(const std::string &url) {
  CURL *curl = curl_easy_init();
  if (!curl)
    return agents_sdk::Error{
        agents_sdk::ErrorCode::ToolExecutionFailed, "could not initialize HTTP client"
    };

  std::string response;
  curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
  curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_response);
  curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response);
  curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(curl, CURLOPT_TIMEOUT, 15L);

  const CURLcode result = curl_easy_perform(curl);
  long status = 0;
  curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
  curl_easy_cleanup(curl);

  if (result != CURLE_OK)
    return agents_sdk::Error{
        agents_sdk::ErrorCode::ToolExecutionFailed,
        std::string{"weather request failed: "} + curl_easy_strerror(result)
    };
  if (status < 200 || status >= 300)
    return agents_sdk::Error{
        agents_sdk::ErrorCode::ToolExecutionFailed,
        "weather service returned HTTP " + std::to_string(status)
    };

  try {
    return agents_sdk::JsonObject::parse(response);
  } catch (const agents_sdk::JsonObject::exception &error) {
    return agents_sdk::Error{
        agents_sdk::ErrorCode::ToolExecutionFailed,
        std::string{"weather service returned invalid JSON: "} + error.what()
    };
  }
}

// Geocode a city name to get its latitude, longitude, and timezone
agents_sdk::Expected<Location> geocode_city(const std::string &city) {
  CURL *curl = curl_easy_init();
  if (!curl)
    return agents_sdk::Error{
        agents_sdk::ErrorCode::ToolExecutionFailed, "could not initialize HTTP client"
    };

  char *encoded = curl_easy_escape(curl, city.c_str(), 0);
  if (!encoded) {
    curl_easy_cleanup(curl);
    return agents_sdk::Error{
        agents_sdk::ErrorCode::ToolExecutionFailed, "could not encode city name"
    };
  }
  const std::string url = "https://geocoding-api.open-meteo.com/v1/search?name="
                          + std::string(encoded) + "&count=1&language=en&format=json";
  curl_free(encoded);
  curl_easy_cleanup(curl);

  auto result = get_json(url);
  if (!result)
    return result.error();
  if (!result.value().contains("results") || result.value()["results"].empty())
    return agents_sdk::Error{agents_sdk::ErrorCode::ToolExecutionFailed, "could not find that city"};

  const auto &match = result.value()["results"].front();
  return Location{
      .city = match.value("name", city),
      .latitude = match.value("latitude", 0.0),
      .longitude = match.value("longitude", 0.0),
      .timezone = match.value("timezone", "auto")
  };
}

// Fetch the weather forecast for a given location and number of days
agents_sdk::Expected<WeatherForecast> fetch_forecast(const Location &location, int days) {
  std::ostringstream url;
  url << "https://api.open-meteo.com/v1/forecast?latitude=" << location.latitude
      << "&longitude=" << location.longitude << "&current=temperature_2m,weather_code"
      << "&daily=temperature_2m_max,temperature_2m_min"
      << "&forecast_days=" << days << "&timezone=auto&temperature_unit=celsius";

  auto result = get_json(url.str());
  if (!result)
    return result.error();
  try {
    const auto &current = result.value().at("current");
    const auto &daily = result.value().at("daily");
    return WeatherForecast{
        .location = location,
        .current_temperature = current.at("temperature_2m"),
        .high_temperature = daily.at("temperature_2m_max").at(0),
        .low_temperature = daily.at("temperature_2m_min").at(0),
        .weather_code = current.at("weather_code")
    };
  } catch (const agents_sdk::JsonObject::exception &error) {
    return agents_sdk::Error{
        agents_sdk::ErrorCode::ToolExecutionFailed,
        std::string{"weather response was missing expected data: "} + error.what()
    };
  }
}

std::string format_forecast(const WeatherForecast &forecast, bool fahrenheit) {
  const auto display_temperature = [fahrenheit](double celsius) {
    return fahrenheit ? celsius * (9.0 / 5.0) + 32.0 : celsius;
  };
  const char *label = fahrenheit ? "Fahrenheit" : "Celsius";
  std::ostringstream output;
  output << "Weather in " << forecast.location.city << " (" << forecast.location.timezone
         << "): currently " << display_temperature(forecast.current_temperature) << ' ' << label
         << ", with a high of "
         << display_temperature(forecast.high_temperature) << ' ' << label << " and a low of "
         << display_temperature(forecast.low_temperature) << ' ' << label << " today. Weather code "
         << forecast.weather_code << ". Data from Open-Meteo.";
  return output.str();
}

// Callback function for the weather_forecast tool
agents_sdk::ToolResult weather_forecast_tool_handler(const agents_sdk::JsonObject &params) {
  // Determine the city to fetch the forecast for
  std::string city;
  if (params.contains("city") && params["city"].is_string())
    city = params["city"].get<std::string>();
  else if (params.contains("city"))
    return {false, "weather_forecast requires city to be a string"};

  if (city.empty())
    return {false, "Please provide a city."};

  // Determine the number of days for the forecast
  std::uint64_t days = 1;
  if (const auto count = params.find("days"); count != params.end()) {
    if (count->is_number_integer()) {
      days = count->get<std::uint64_t>();
    } else if (count->is_string()) {
      const auto &text = count->get_ref<const std::string &>();
      const auto *end = text.data() + text.size();
      const auto parsed = std::from_chars(text.data(), end, days);
      if (parsed.ec != std::errc{} || parsed.ptr != end)
        return {false, "weather_forecast days must be an integer. Omit days for today's forecast."};
    } else {
      return {false, "weather_forecast days must be an integer. Omit days for today's forecast."};
    }
  }
  if (days < 1 || days > 16)
    return {false, "weather_forecast supports between 1 and 16 days"};

  const auto fahrenheit = params.find("fahrenheit");
  if (fahrenheit != params.end() && !fahrenheit->is_boolean())
    return {false, "weather_forecast fahrenheit must be a boolean (true or false)."};
  const bool use_fahrenheit = fahrenheit != params.end() && fahrenheit->get<bool>();

  // Geocode the city to get its location
  auto geocoded = geocode_city(city);
  if (!geocoded)
    return {false, geocoded.error().message};
  const auto location = geocoded.value();

  // Fetch the weather forecast for the location
  auto forecast = fetch_forecast(location, static_cast<int>(days));
  if (!forecast)
    return {false, forecast.error().message};

  // Return the formatted forecast
  return {true, format_forecast(forecast.value(), use_fahrenheit)};
}

} // namespace

int main(int argc, char **argv) {

  // Initialize libcurl for HTTP requests
  curl_global_init(CURL_GLOBAL_DEFAULT);
  const auto curl_cleanup = [] { curl_global_cleanup(); };

  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " /path/to/model.gguf\n";
    curl_cleanup();
    return 2;
  }

  // Load the LLaMA.cpp model
  auto model = agents_sdk::LlamaCppModel::create({
      .model_path = argv[1],
      .context_size = kContextSize,
      .prompt_cache_retention = agents_sdk::PromptCacheRetention::MostRecentPrompt,
  });

  // Keep durable weather preferences and recurring locations in an inspectable Markdown store.
  auto user_memory = agents_sdk::FileMemoryStore::create({
      .name = "user_memory",
      .path = "~/.weather-agent/memory",
      .description = R"(Save volunteered home cities, recurring locations, and standing weather
preferences to preferences.md in user_memory. Resolve references using the conversation.
Use labels such as Home city, Work location, and Temperature unit. Cities or units requested
for a single forecast apply just to that forecast.)",
  });

    auto weather_memory = agents_sdk::MemoryManager::create({
        .stores = {user_memory},
    });

  // Create a tool for fetching the weather forecast
  auto forecast_tool = agents_sdk::Tool::create(
      {.name = "weather_forecast",
       .description = "Get a city's forecast with current, high, and low temperatures in the "
                      "requested temperature unit.",
       .parameters =
           {{.name = "city",
             .description = "The city to forecast",
             .type = "string",
             .required = true},
            {.name = "days",
             .description = "Number of days for the forecast",
             .type = "integer",
             .required = false},
            {.name = "fahrenheit",
             .description = "True returns Fahrenheit. False or omission returns Celsius.",
             .type = "boolean",
             .required = false}},
       .handler = weather_forecast_tool_handler}
  );

  // Load steering files
  auto steering = agents_sdk::Steering::create({
      .files = {"examples/weather_agent/morning-weather-briefing-steering.md"},
  });

  // Create an agent that uses the model and the weather forecast tool
  auto weather_agent = agents_sdk::Agent::create({
      .model = model,
      .system_prompt =
          "You are WeatherAgent. Give a forecast only when the user requests one and the "
          "weather_forecast tool has returned data for that request. For a personal fact "
          "without a forecast request, briefly acknowledge the actual memory result. For "
          "'where I live', use the saved home city or ask for the city if it is missing.",
      .steering = steering,
      .generation = {.max_tokens = kGenerationTokens},
      .reasoning_effort = agents_sdk::ReasoningEffort::Low,
      .max_inference_turns = 6,
      .compaction = {.max_context_percent = 75.0F, .preserve_recent_turns = 1},
      .tools = {forecast_tool},
      .memory = weather_memory,
      .memory_write_mode = agents_sdk::MemoryWriteMode::DedicatedPass,
  });

  // Enable saved sessions when a home directory is available.
  std::optional<agents_sdk::SessionStore> sessions;
  if (const char *home = std::getenv("HOME"); home && *home) {
    auto store = agents_sdk::SessionStore::create({
        .directory = std::filesystem::path(home) / ".weather-agent/sessions",
    });
    if (store)
      sessions = std::move(store.value());
    else
      std::cerr << "Could not enable saved weather sessions: " << store.error().message << '\n';
  }

  // Create a harness to run the interactive Weather Agent example
  auto harness = agents_sdk::TerminalHarness::create({
      .agent = std::move(weather_agent),
      .show_tools = true,
      .prompt = "> ",
      .banner = "Weather Agent",
      .help = "Ask for a weather forecast for any city.\n"
              "Example: What's the weather in Seattle for five days?",
      .compaction = agents_sdk::CompactionOptions{
          .preserve_recent_turns = 1,
          .focus = "Preserve user preferences and recent weather context.",
      },
      .empty_response = "Please provide a city so I can check the weather.",
      .session_store = std::move(sessions),
  });

  // Run the interactive Weather Agent example
  auto result = harness.run_interactive();
  curl_cleanup();
  if (!result) {
    std::cerr << result.error().message << '\n';
    return 1;
  }
}
