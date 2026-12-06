"""Reconstruct a masked byte span with ByT5 Small on MLU590."""

from pathlib import Path

import torch_mlu  # noqa: F401
from transformers import AutoModelForSeq2SeqLM

from tianyi.models.byt5_small import infer
from tianyi.models.t5_denoising import load_checkpoint, main


def load():
    config = Path(infer.__file__).with_name("config.json")
    return load_checkpoint(config, AutoModelForSeq2SeqLM, "mlu:0")


if __name__ == "__main__":
    main(load, max_new_tokens=28)
