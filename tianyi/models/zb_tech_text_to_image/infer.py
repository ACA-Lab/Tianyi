"""Generate images with the ZB-Tech text-to-image adapter on SDXL."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    base = download_files(**config["base"])
    pipeline = StableDiffusionXLPipeline.from_pretrained(
        base,
        variant="fp16",
        torch_dtype=torch.float16,
        local_files_only=True,
        scheduler=PNDMScheduler.from_config(config["scheduler"]),
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipeline.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    return pipeline.to(device)


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
