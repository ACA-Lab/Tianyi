"""Describe an image with Qwen3-VL 4B Instruct on MetaX C500."""

from functools import partial
from pathlib import Path

from transformers import Qwen3VLForConditionalGeneration

from tianyi.models.captioning import run_cli
from tianyi.models.qwen3_vl_4b_instruct import infer
from tianyi.models.qwen_caption import load_captioner

if __name__ == "__main__":
    run_cli(
        partial(load_captioner, Qwen3VLForConditionalGeneration),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
