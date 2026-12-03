"""Generate an image with the all-in-one FLUX Fusion DS checkpoint."""

import json
from pathlib import Path

import torch
from diffusers import (
    FlowMatchEulerDiscreteScheduler,
    FluxPipeline,
    FluxTransformer2DModel,
)
from huggingface_hub import hf_hub_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.modelscope_files import download_files
from tianyi.models.text_to_image import run_cli


def load_pipeline(config):
    bases = json.loads(
        Path(__file__).parents[1].joinpath("lora_bases.json").read_text()
    )
    base = bases["flux_1_dev"]["checkpoint"]
    files = {
        name: digest
        for name, digest in base["files"].items()
        if not name.endswith((".safetensors", ".index.json"))
    }
    source = download_files(base["repo_id"], base["revision"], files)
    checkpoint = hf_hub_download(**config["checkpoint"])
    options = {
        "config": str(source),
        "torch_dtype": torch.float16,
        "local_files_only": True,
    }
    transformer = FluxTransformer2DModel.from_single_file(
        checkpoint, subfolder="transformer", guidance_embeds=False, **options
    )
    vae = Float32Decoder.from_single_file(checkpoint, subfolder="vae", **options)
    pipe = FluxPipeline.from_single_file(
        checkpoint, transformer=transformer, vae=vae, **options
    )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    pipe.to("cuda")
    pipe.vae.float()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
