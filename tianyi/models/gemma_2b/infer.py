"""Score a continuation with Gemma 2B."""

from pathlib import Path

from tianyi.models.harness_likelihood import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))
