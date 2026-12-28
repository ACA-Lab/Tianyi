"""Edit an image with Step1X-Edit v1.2 on Ascend 910B."""

from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from tianyi.models.image_to_image import run_cli
from tianyi.models.step1x_edit_v1p2 import infer

if __name__ == "__main__":
    torch.npu.set_device(0)
    run_cli(
        partial(infer.load_pipeline, device="npu"),
        torch.inference_mode()(infer.edit),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
