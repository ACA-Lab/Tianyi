"""Generate images with Shakker AWPortrait-FL."""

from pathlib import Path

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, FluxPipeline
from huggingface_hub import snapshot_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    source = snapshot_download(**config["checkpoint"])
    options = {"torch_dtype": torch.float16, "local_files_only": True}
    vae = Float32Decoder.from_pretrained(source, subfolder="vae", **options)
    pipe = FluxPipeline.from_pretrained(source, vae=vae, **options)
    pipe.scheduler = FlowMatchEulerDiscreteScheduler(**config["scheduler"])
    pipe.to(device)
    pipe.vae.float()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
