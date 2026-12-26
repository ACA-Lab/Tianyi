"""Generate RGB images with R3GAN's EMA generator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image


def load_generator(stream):
    import legacy

    return legacy.load_network_pkl(stream)["G_ema"]


def main(
    config_file,
    *,
    device="cuda",
    loader=load_generator,
    latent_dtype=np.float64,
    output_device=None,
):
    config = json.loads(config_file.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-index", type=int, default=config.get("class_index", 0))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with open(hf_hub_download(**config["checkpoint"]), "rb") as stream:
        generator = loader(stream).eval().to(device)
    label = torch.zeros(1, generator.c_dim)
    if generator.c_dim:
        label[:, args.class_index] = 1
    label = label.to(device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for position in range(args.count):
            random = np.random.RandomState(args.seed + position)
            noise = random.randn(1, generator.z_dim).astype(latent_dtype, copy=False)
            latent = torch.from_numpy(noise).to(device)
            image = (
                generator(latent, label).to(output_device or device).permute(0, 2, 3, 1)
            )
            pixels = (
                (image * 127.5 + 128).clamp(0, 255).to(torch.uint8)[0].cpu().numpy()
            )
            Image.fromarray(pixels).save(args.output_dir / f"{position:04d}.png")
