"""Describe an image with Qwen2.5-VL 7B Instruct."""

from functools import partial
from pathlib import Path

from transformers import Qwen2_5_VLForConditionalGeneration

from tianyi.models.captioning import run_cli
from tianyi.models.qwen_caption import load_captioner

if __name__ == "__main__":
    run_cli(
        partial(load_captioner, Qwen2_5_VLForConditionalGeneration),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
