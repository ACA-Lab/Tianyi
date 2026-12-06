"""Reconstruct an RGB image through the posterior mode of a diffusion autoencoder."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image


def load(config, device="cuda"):
    source = json.loads(config.read_text())["model"]
    return (
        AutoencoderKL.from_pretrained(
            **source, torch_dtype=torch.float32, use_safetensors=True
        )
        .to(device)
        .eval()
    )


@torch.inference_mode()
def reconstruct(model, image, device="cuda"):
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device) * 2 - 1
    latent = model.encode(tensor).latent_dist.mode()
    decoded = model.decode(latent).sample
    pixels = decoded.clamp(-1, 1).add(1).mul(127.5).round().clamp(0, 255).byte()[0]
    return Image.fromarray(pixels.permute(1, 2, 0).cpu().numpy())


def main(load_model, reconstruct_image=reconstruct):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        result = reconstruct_image(load_model(), image)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)
