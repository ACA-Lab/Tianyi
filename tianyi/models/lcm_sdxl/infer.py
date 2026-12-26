"""Edit a source image with LCM SDXL."""

from functools import partial
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel

from tianyi.models.image_to_image import run_cli
from tianyi.models.lcm_img2img import edit, load_sdxl


def load_pipeline(config, device="cuda:0"):
    checkpoint = config["unet"]
    unet = UNet2DConditionModel.from_pretrained(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        variant="fp16",
        torch_dtype=torch.float16,
    )
    base = config["base"]
    return load_sdxl(base["repo_id"], revision=base["revision"], unet=unet).to(device)


def main(device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        partial(edit, size=1024, generator_device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
