"""Generate images with the SSD-1B Anime v2 UNet."""

from pathlib import Path

import torch
from diffusers import DDIMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    root = snapshot_download(**config["base"], allow_patterns=config["base_files"])
    checkpoint = hf_hub_download(**config["unet"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    unet = UNet2DConditionModel.from_single_file(
        checkpoint, config=str(Path(root) / "unet"), **options
    )
    pipe = StableDiffusionXLPipeline.from_pretrained(
        root, unet=unet, variant="fp16", **options
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
