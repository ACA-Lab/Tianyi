"""Generate images from shuffled RGB conditions on MLU590."""

from functools import partial
from pathlib import Path

import torch_mlu  # noqa: F401

from tianyi.models.controlnet_sd15_shuffle_coco25 import infer
from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.coco import generate, load_pipeline

if __name__ == "__main__":
    run_cli(
        partial(load_pipeline, device="mlu:0"),
        partial(generate, generator_device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
