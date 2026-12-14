"""Generate images with TCD-SDXL LoRA on MetaX C500."""

from pathlib import Path

import torch
from diffusers import TCDScheduler
from huggingface_hub import hf_hub_download

from tianyi.models.stable_diffusion_xl import load_pipeline as load_sdxl
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    pipe = load_sdxl(config)
    pipe.scheduler = TCDScheduler.from_config(pipe.scheduler.config)
    adapter = Path(hf_hub_download(**config["lora"]))
    pipe.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipe.fuse_lora()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
