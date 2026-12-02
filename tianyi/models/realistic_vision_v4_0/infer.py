"""Run Realistic Vision v4.0 on a CUDA GPU."""

from pathlib import Path

import torch

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.stable_diffusion import load_pipeline as load_sd_pipeline
from tianyi.models.text_to_image import download_component, run_cli


def load_pipeline(config):
    directory = download_component(
        config["checkpoint"],
        "vae",
        ["config.json", "diffusion_pytorch_model.safetensors"],
    )
    vae = Float32Decoder.from_pretrained(
        directory, torch_dtype=torch.float16, local_files_only=True
    )
    pipe = load_sd_pipeline(config, vae=vae)
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
