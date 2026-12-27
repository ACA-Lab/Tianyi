"""Generate grayscale mammography-style images with the latent DDPM."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DModel
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.modelscope_files import download_files


@torch.inference_mode()
def generate(unet, scheduler, vae, seed):
    generator = torch.Generator("cuda").manual_seed(seed)
    size = unet.config.sample_size
    latent = (
        torch.randn(
            (1, unet.config.in_channels, size, size), generator=generator, device="cuda"
        )
        * scheduler.init_noise_sigma
    )
    for step in scheduler.timesteps:
        predicted_noise = unet(scheduler.scale_model_input(latent, step), step).sample
        latent = scheduler.step(
            predicted_noise, step, latent, generator=generator
        ).prev_sample
    return decode(vae, latent)


def decode(vae, latent):
    decoded = vae.decode(latent / vae.config.scaling_factor).sample
    first_channel = decoded[0, 0].cpu().numpy()
    low, high = float(first_channel.min()), float(first_channel.max())
    pixels = np.rint((first_channel - low) / max(high - low, 1e-8) * 255).astype(
        np.uint8
    )
    return Image.fromarray(pixels)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_models(device):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = snapshot_download(**config["checkpoint"])
    vae_files = download_files(**config["vae"]) / "vae"
    torch.set_num_threads(8)
    unet = UNet2DModel.from_pretrained(source, local_files_only=True).to(device).eval()
    scheduler = DDPMScheduler.from_pretrained(source, local_files_only=True)
    vae = (
        AutoencoderKL.from_pretrained(vae_files, local_files_only=True)
        .to(device)
        .eval()
    )
    return unet, scheduler, vae


def main():
    args = parse_args()
    unet, scheduler, vae = load_models("cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.count):
        preview = generate(unet, scheduler, vae, args.seed + position)
        preview.save(args.output_dir / f"{position:04d}.png")


if __name__ == "__main__":
    main()
