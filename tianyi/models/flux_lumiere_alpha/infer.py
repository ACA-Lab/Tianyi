"""Generate images with the Lumière Alpha transformer and FLUX.1-dev components."""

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
    base = download_files(**config["base"])
    checkpoint = hf_hub_download(**config["transformer"])
    transformer = FluxTransformer2DModel.from_single_file(
        checkpoint,
        config=str(base),
        subfolder="transformer",
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    vae = Float32Decoder.from_pretrained(
        base, subfolder="vae", torch_dtype=torch.float16, local_files_only=True
    )
    pipe = FluxPipeline.from_pretrained(
        base,
        transformer=transformer,
        vae=vae,
        torch_dtype=torch.float16,
        local_files_only=True,
    )
    pipe.scheduler = FlowMatchEulerDiscreteScheduler.from_config(config["scheduler"])
    pipe.to("cuda:0")
    pipe.vae.float()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
