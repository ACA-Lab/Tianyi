"""Run the Heartsync SDXL checkpoint with its archived VAE weights."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline
from huggingface_hub import hf_hub_download, snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, device="cuda:0"):
    checkpoint = Path(
        snapshot_download(
            **config["checkpoint"], allow_patterns=config["component_files"]
        )
    )
    weights = Path(hf_hub_download(**config["vae_weights"]))
    options = {
        "torch_dtype": torch.float16,
        "use_safetensors": True,
        "local_files_only": True,
    }
    with TemporaryDirectory() as folder:
        vae_dir = Path(folder)
        (vae_dir / "config.json").symlink_to(checkpoint / "vae" / "config.json")
        (vae_dir / weights.name).symlink_to(weights)
        vae = AutoencoderKL.from_pretrained(vae_dir, **options)
    pipe = StableDiffusionXLPipeline.from_pretrained(checkpoint, vae=vae, **options)
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, **config["scheduler"]["settings"]
    )
    return pipe.to(device)


def main():
    run_cli(load_pipeline, Path(__file__).with_name("config.json"), __doc__)


if __name__ == "__main__":
    main()
