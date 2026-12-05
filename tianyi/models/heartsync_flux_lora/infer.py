"""Generate images with the Heartsync FLUX.1-dev LoRA."""

import json
from pathlib import Path

import torch
from diffusers import FluxPipeline

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.kontext_dev.model import apply_lora
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    bases = json.loads((Path(__file__).parents[1] / "lora_bases.json").read_text())
    checkpoint = download_files(**bases[config["base"]]["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    vae = Float32Decoder.from_pretrained(checkpoint, subfolder="vae", **options)
    pipe = FluxPipeline.from_pretrained(checkpoint, vae=vae, **options)
    apply_lora(pipe, config["lora"])
    pipe.vae.float()
    pipe.enable_model_cpu_offload()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
