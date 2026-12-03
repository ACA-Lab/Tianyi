"""Score a continuation with T5Gemma 2B-2B UL2 IT."""

from pathlib import Path

from tianyi.models.harness_likelihood import main

if __name__ == "__main__":
    main(Path(__file__).with_name("config.json"))
