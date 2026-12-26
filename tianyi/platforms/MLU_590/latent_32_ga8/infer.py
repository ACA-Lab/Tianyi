"""Generate grayscale mammography-style images with the latent DDPM on MLU590."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch_mlu  # noqa: F401
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DModel
from huggingface_hub import snapshot_download
from PIL import Image

from tianyi.models.modelscope_files import download_files


@torch.inference_mode()
def generate(unet, scheduler, vae, seed, device):
    generator = torch.Generator(device=device).manual_seed(seed)
    size = unet.config.sample_size
    latent = (
        torch.randn(
            (1, unet.config.in_channels, size, size), generator=generator, device=device
        )
        * scheduler.init_noise_sigma
    )
    for step in scheduler.timesteps:
        noise = unet(scheduler.scale_model_input(latent, step), step).sample
        latent = scheduler.step(noise, step, latent, generator=generator).prev_sample
    decoded = vae.decode(latent / vae.config.scaling_factor).sample
    channel = decoded[0, 0].cpu().numpy()
    low, high = float(channel.min()), float(channel.max())
    pixels = np.rint((channel - low) / max(high - low, 1e-8) * 255).astype(np.uint8)
    return Image.fromarray(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    source = snapshot_download(**config["checkpoint"])
    vae_files = download_files(**config["vae"]) / "vae"

    device = torch.device("mlu:0")
    torch.set_num_threads(8)
    torch.set_float32_matmul_precision("highest")
    torch.backends.mlu.matmul.allow_tf32 = False
    torch.backends.mlu.custom.allow_tf32 = False
    unet = UNet2DModel.from_pretrained(source, local_files_only=True).to(device).eval()
    vae = (
        AutoencoderKL.from_pretrained(vae_files, local_files_only=True)
        .to(device)
        .eval()
    )
    scheduler = DDPMScheduler.from_pretrained(source, local_files_only=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for position in range(args.count):
        preview = generate(unet, scheduler, vae, args.seed + position, device)
        preview.save(args.output_dir / f"{position:04d}.png")


if __name__ == "__main__":
    main()
