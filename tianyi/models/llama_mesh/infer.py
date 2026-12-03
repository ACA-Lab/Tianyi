"""Score a text continuation with LLaMA-Mesh."""

from pathlib import Path

from transformers import AutoModelForCausalLM

from tianyi.models.continuation_likelihood import load_checkpoint, main


def load():
    return load_checkpoint(
        Path(__file__).with_name("config.json"), AutoModelForCausalLM
    )


if __name__ == "__main__":
    main(load)
