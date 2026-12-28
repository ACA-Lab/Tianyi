"""Run both Step1X-Edit v1.2 releases with CPU offload to one NPU."""

from functools import partial
from pathlib import Path

import torch
import torch_npu  # noqa: F401

from tianyi.models.image_to_image import run_cli


def main(infer):
    torch.npu.set_device(0)
    run_cli(
        partial(infer.load_pipeline, device="npu"),
        torch.inference_mode()(infer.edit),
        Path(infer.__file__).with_name("config.json"),
        infer.__doc__,
    )
