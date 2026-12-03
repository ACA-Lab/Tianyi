"""Score a continuation with LLM-jp 3 1.8B."""

from pathlib import Path

from tianyi.models.harness_likelihood import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))
