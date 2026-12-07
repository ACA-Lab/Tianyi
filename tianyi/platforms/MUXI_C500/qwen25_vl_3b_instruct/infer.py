"""Describe an image with Qwen2.5-VL 3B Instruct on MetaX C500."""

from functools import partial
from pathlib import Path

from transformers import Qwen2_5_VLForConditionalGeneration

from tianyi.models.captioning import run_cli
from tianyi.models.qwen25_vl_3b_instruct import infer
from tianyi.models.qwen_caption import load_captioner

if __name__ == "__main__":
    run_cli(
        partial(load_captioner, Qwen2_5_VLForConditionalGeneration),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
