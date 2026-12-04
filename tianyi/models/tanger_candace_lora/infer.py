"""Generate images with Tanger's Candace v5 LoRA."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    base = download_files(**config["base"])
    vae = Float32Decoder.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float16, local_files_only=True
    )
    pipe = StableDiffusionPipeline.from_pretrained(
        base,
        vae=vae,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None,
        local_files_only=True,
    )
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipe.load_lora_weights(adapter.parent, weight_name=adapter.name)
    pipe.scheduler = PNDMScheduler.from_config(config["scheduler"])
    pipe.vae.float()
    return pipe.to("cuda:0")


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
