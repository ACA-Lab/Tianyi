"""Edit a source image with LCM SSD-1B."""

from functools import partial
from pathlib import Path

import torch
from diffusers import UNet2DConditionModel

from tianyi.models.image_to_image import run_cli
from tianyi.models.lcm_img2img import edit, load_sdxl
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, device="cuda:0"):
    checkpoint = config["unet"]
    unet = UNet2DConditionModel.from_pretrained(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        variant="fp16",
        torch_dtype=torch.float16,
    )
    return load_sdxl(download_files(**config["base"]), unet=unet).to(device)


def main(device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        partial(edit, size=1024, generator_device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
