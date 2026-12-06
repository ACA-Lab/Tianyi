"""Edit an image with FireRed Image Edit 1.0 on MetaX C500."""

from pathlib import Path
from unittest.mock import patch

from torch.nn.functional import interpolate
from transformers.models.qwen2_vl import image_processing_qwen2_vl_fast

from tianyi.models.firered_image_edit_1.infer import edit_rgb, load_pipeline
from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).parents[3] / "models/firered_image_edit_1/config.json"


def resize_uint8(image, size, interpolation):
    # Match the A100 processor's CPU uint8 resize.
    return interpolate(
        image, size=size, mode=interpolation.value, align_corners=False, antialias=True
    )


def edit(pipe, request, sampling):
    with patch.object(image_processing_qwen2_vl_fast.F, "resize", resize_uint8):
        edit_rgb(pipe, request, sampling)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, CONFIG, __doc__)
