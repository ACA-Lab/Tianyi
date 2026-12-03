"""Score a continuation with Qwen3-8B."""

from pathlib import Path

from tianyi.models.harness_likelihood import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))
