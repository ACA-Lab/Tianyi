"""Edit the fixture with ControlNet 1.1 Inpaint on SD 1.5."""

from functools import partial
from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionControlNetInpaintPipeline
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.sd15_controlnet.model import edit, load_pipeline


def full_frame_inputs(image):
    width, height = image.size
    return {
        "mask_image": Image.new("L", image.size, 255),
        "control_image": torch.full((1, 3, height, width), -1.0, dtype=torch.float32),
    }


if __name__ == "__main__":
    load = partial(
        load_pipeline,
        pipeline_class=StableDiffusionControlNetInpaintPipeline,
        scheduler_class=DDIMScheduler,
    )
    run_cli(
        load,
        partial(edit, extra_inputs=full_frame_inputs),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
