"""Run Diffree on MLU590."""

from functools import partial
from pathlib import Path

import torch
import torch_mlu  # noqa: F401

from tianyi.models.diffree import infer
from tianyi.models.image_to_image import run_cli

if __name__ == "__main__":
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        partial(infer.edit, device_type="mlu", autocast_dtype=torch.float16),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
