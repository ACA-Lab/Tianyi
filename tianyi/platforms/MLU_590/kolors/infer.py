"""Generate images with Kolors on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime

if __name__ == "__main__":
    prepare_runtime()
    torch.set_num_threads(4)
    from tianyi.models.kolors import infer

    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
    )
