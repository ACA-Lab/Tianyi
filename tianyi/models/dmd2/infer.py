"""Generate images with the four-step DMD2 LoRA for SDXL."""

from pathlib import Path

import torch
from diffusers import LCMScheduler, StableDiffusionXLPipeline

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    base = download_files(**config["base"])
    pipe = StableDiffusionXLPipeline.from_pretrained(
        base, torch_dtype=torch.float16, local_files_only=True
    )
    lora = config["lora"]
    pipe.load_lora_weights(
        lora["repo_id"], revision=lora["revision"], weight_name=lora["weight_name"]
    )
    pipe.fuse_lora(lora_scale=1.0)
    pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
    return pipe.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
