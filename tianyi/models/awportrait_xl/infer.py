"""Generate an image with AWPortrait XL v1.1."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.stable_diffusion_xl import BASE_CONFIG
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.set_num_threads(4)
    checkpoint = hf_hub_download(**config["checkpoint"])
    base = snapshot_download(**BASE_CONFIG)
    pipe = StableDiffusionXLPipeline.from_single_file(
        checkpoint, config=base, torch_dtype=torch.float16, local_files_only=True
    )
    pipe.scheduler = PNDMScheduler.from_config(pipe.scheduler.config)
    pipe.vae.register_to_config(force_upcast=True)
    return pipe.to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
