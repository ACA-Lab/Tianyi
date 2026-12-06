"""Generate images with the Kenshi 01 checkpoint used for GenEval."""

from pathlib import Path

import torch
from diffusers import PNDMScheduler, StableDiffusionPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.autoencoder import Float32Decoder
from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    checkpoint = hf_hub_download(**config["checkpoint"])
    base = Path(snapshot_download(**config["base"]))
    options = {
        "config": str(base),
        "torch_dtype": torch.float16,
        "local_files_only": True,
    }
    vae = Float32Decoder.from_single_file(checkpoint, subfolder="vae", **options)
    scheduler = PNDMScheduler.from_config(config["scheduler"])
    pipe = StableDiffusionPipeline.from_single_file(
        checkpoint,
        original_config=str(base / "v1-inference.yaml"),
        vae=vae,
        scheduler=scheduler,
        safety_checker=None,
        feature_extractor=None,
        requires_safety_checker=False,
        **options,
    ).to(device)
    pipe.vae.float()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)
