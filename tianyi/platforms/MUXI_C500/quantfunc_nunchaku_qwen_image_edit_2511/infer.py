"""Run QuantFunc Qwen-Image-Edit-2511 INT4 on MetaX C500."""

from pathlib import Path

import torch
from diffusers import QwenImageEditPlusPipeline
from torch.nn.functional import interpolate
from torchvision.transforms import InterpolationMode

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MUXI_C500.nunchaku_qwen_image_edit.infer import (
    edit,
    load_pipeline,
)

CONFIG = (
    Path(__file__).resolve().parents[3]
    / "models/quantfunc_nunchaku_qwen_image_edit_2511/config.json"
)


def load_quantfunc(config):
    pipe = load_pipeline(
        config, pipeline_class=QwenImageEditPlusPipeline, shared_timestep=True
    )
    processor = pipe.processor.image_processor
    resize = processor.resize

    def resize_image(image, size, interpolation=None, antialias=True, **kwargs):
        # Keep bicubic antialiasing on the CPU with MACA's torchvision 0.15.
        if (
            image.device.type == "cpu"
            and image.dtype == torch.uint8
            and interpolation == InterpolationMode.BICUBIC
            and antialias
            and not kwargs
        ):
            return interpolate(
                image,
                size=(size.height, size.width),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
        return resize(
            image=image,
            size=size,
            interpolation=interpolation,
            antialias=antialias,
            **kwargs,
        )

    processor.resize = resize_image
    return pipe


if __name__ == "__main__":
    run_cli(load_quantfunc, edit, CONFIG, __doc__)
