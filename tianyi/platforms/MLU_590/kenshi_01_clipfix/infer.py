"""Generate images with Kenshi 01 on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.kenshi_01_clipfix.infer import load_pipeline
from tianyi.models.text_to_image import run_cli

if __name__ == "__main__":
    model = Path(__file__).resolve().parents[3] / "models" / "kenshi_01_clipfix"
    run_cli(partial(load_pipeline, device="mlu:0"), model / "config.json", __doc__)
