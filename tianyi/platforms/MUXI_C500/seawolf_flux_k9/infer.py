"""Generate images with Seawolf's K9 FLUX.1 LoRA on MetaX C500."""

import json
from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from huggingface_hub import hf_hub_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    bases = json.loads(
        Path(__file__)
        .resolve()
        .parents[3]
        .joinpath("models/lora_bases.json")
        .read_text()
    )
    base = download_files(**bases[config["base"]]["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    vae = Float32Decoder.from_pretrained(base, subfolder="vae", **options)
    pipeline = FluxPipeline.from_pretrained(base, vae=vae, **options)
    adapter = Path(hf_hub_download(**config["adapter"]))
    pipeline.load_lora_weights(str(adapter.parent), weight_name=adapter.name)
    pipeline.scheduler = FlowMatchEulerDiscreteScheduler.from_config(
        config["scheduler"]
    )
    pipeline.to("cuda:0")
    pipeline.vae.float()
    return pipeline


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
