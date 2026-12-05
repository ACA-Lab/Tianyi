"""Generate images with LCM Dreamshaper v7."""

from pathlib import Path

import torch
from diffusers import LatentConsistencyModelPipeline
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    vae = Float32Decoder.from_pretrained(
        snapshot, subfolder="vae", torch_dtype=torch.float16, local_files_only=True
    )
    pipe = LatentConsistencyModelPipeline.from_pretrained(
        snapshot,
        vae=vae,
        torch_dtype=torch.float16,
        local_files_only=True,
        **config["load_options"],
    ).to(device)
    pipe.vae.float()
    pipe.vae.register_to_config(force_upcast=False)
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
