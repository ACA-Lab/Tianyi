"""Generate a text-conditioned image with Bernini on MLU590."""

from functools import partial
from pathlib import Path

import torch

from tianyi.models.bernini_diffusers import infer
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MLU_590.precision import set_precision

if __name__ == "__main__":
    torch.set_num_threads(4)
    set_precision()
    run_cli(
        partial(infer.load_pipeline, device="mlu:0"),
        Path(infer.__file__).with_name("config.json"),
        __doc__,
        generate=infer.generate_image,
    )
