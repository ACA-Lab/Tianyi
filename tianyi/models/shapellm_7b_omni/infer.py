"""Score a text continuation with ShapeLLM 7B Omni."""

from pathlib import Path

from transformers import Qwen2_5_VLForConditionalGeneration

from tianyi.models.continuation_likelihood import load_checkpoint, main


def load():
    return load_checkpoint(
        Path(__file__).with_name("config.json"), Qwen2_5_VLForConditionalGeneration
    )


if __name__ == "__main__":
    main(load)
