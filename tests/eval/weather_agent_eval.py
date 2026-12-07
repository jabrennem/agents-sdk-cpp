"""Run the Weather Agent's restart-and-recall evaluation with a local GGUF model."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parents[2]
STEERING = Path("examples/weather_agent/morning-weather-briefing-steering.md")
HOME_CITY = "Myrtle Beach, SC"


def run_agent(binary, model, workspace, prompts):
    environment = os.environ.copy()
    # Without a home directory, the example keeps its files under the temporary cwd.
    environment.pop("HOME", None)
    result = subprocess.run(
        [str(binary), str(model)],
        cwd=workspace,
        env=environment,
        input="\n".join([*prompts, "/quit", ""]),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"Weather Agent exited with {result.returncode}\n{result.stdout}{result.stderr}")
    return result.stdout


def check(condition, message, transcript):
    if not condition:
        raise RuntimeError(f"{message}\n\n{transcript}")


def completed_forecast(transcript):
    for line in transcript.splitlines():
        match = re.match(r"^Completed\s+weather_forecast\(", line)
        if match:
            arguments, _ = json.JSONDecoder().raw_decode(line[match.end():])
            return arguments
    return None


def evaluate(binary, model):
    with tempfile.TemporaryDirectory(prefix="weather-agent-eval-") as directory:
        workspace = Path(directory)
        (workspace / STEERING.parent).mkdir(parents=True)
        shutil.copyfile(ROOT / STEERING, workspace / STEERING)

        save = run_agent(binary, model, workspace, [
            f"I live in {HOME_CITY}",
            "/activity",
        ])
        preferences = workspace / "~" / ".weather-agent" / "memory" / "preferences.md"
        check(preferences.is_file(), "The first process did not create preferences.md.", save)
        contents = preferences.read_text(encoding="utf-8")
        check(
            f"- Home city: {HOME_CITY}".casefold() in contents.casefold(),
            f"Expected the home city on disk before restarting. Found {contents!r}.",
            save,
        )
        check("Memory save failed:" not in save, "A preference save failed.", save)
        print("PASS: First process saved the home city.", flush=True)

        recall = run_agent(binary, model, workspace, [
            "What's the weather where I live?",
            "/activity",
            "/prompt",
        ])
        check(
            f"Memory file: preferences.md (store: user_memory)\n- Home city: {HOME_CITY}".casefold()
            in recall.casefold(),
            "The fresh process did not load the saved home city into the prompt.",
            recall,
        )
        check(preferences.read_text(encoding="utf-8") == contents, "Recall changed preferences.", recall)
        print("PASS: Fresh process loaded the home city without changing memory.", flush=True)

        arguments = completed_forecast(recall)
        check(
            arguments is not None and "myrtle beach" in arguments.get("city", "").casefold(),
            "The model did not complete a forecast for the loaded home city.",
            recall,
        )
        print("PASS: Model fetched the forecast for the saved home city.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="path to a local GGUF model")
    parser.add_argument("--binary", type=Path, default=ROOT / "build" / "weather_agent",
                        help="path to the built Weather Agent")
    args = parser.parse_args()
    binary, model = args.binary.expanduser().resolve(), args.model.expanduser().resolve()
    for path in (binary, model):
        if not path.is_file():
            parser.error(f"file not found: {path}")
    try:
        evaluate(binary, model)
    except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"FAIL: {error}\n")


if __name__ == "__main__":
    main()
