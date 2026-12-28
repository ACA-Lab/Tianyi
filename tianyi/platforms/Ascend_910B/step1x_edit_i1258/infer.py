"""Edit an image with the native Step1X-Edit i1258 generator."""

from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from tianyi.models.image_to_image import run_cli
from tianyi.models.step1x_edit_i1258 import infer

if __name__ == "__main__":
    torch.npu.set_device(0)
    run_cli(
        partial(infer.load_pipeline, device="npu:0"),
        infer.edit,
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
