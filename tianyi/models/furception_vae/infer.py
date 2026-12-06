"""Reconstruct an RGB image with the Furception VAE."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from tianyi.models.vae_reconstruction import load, main


def load_model(device="cuda"):
    return load(Path(__file__).with_name("config.json"), device=device)


@torch.inference_mode()
def reconstruct(model, image, device="cuda"):
    pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(pixels).permute(2, 0, 1).unsqueeze(0).to(device)
    latent = model.encode(tensor).latent_dist.mode()
    decoded = model.decode(latent).sample
    rgb = decoded[0].clamp(-1, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(np.rint((rgb + 1) * 127.5).astype(np.uint8))


if __name__ == "__main__":
    main(load_model, reconstruct)
