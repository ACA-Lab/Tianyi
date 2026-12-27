"""Reconstruct an RGB image with the FLUX.2 full encoder and small decoder."""

import json
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKLFlux2
from PIL import Image

from tianyi.models.sr_cli import main


def load_model(device="cuda"):
    source = json.loads(Path(__file__).with_name("config.json").read_text())[
        "autoencoder"
    ]
    return (
        AutoencoderKLFlux2.from_pretrained(**source, torch_dtype=torch.float32)
        .to(device)
        .eval()
    )


@torch.inference_mode()
def reconstruct(model, image):
    rgb = np.asarray(image.convert("RGB"))
    pixels = (
        torch.from_numpy(rgb.copy())
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .to(model.device)
        / 127.5
        - 1
    )
    latent = model.encode(pixels).latent_dist.mode()
    output = model.decode(latent).sample[0].float().clamp(-1, 1)
    rgb = ((output + 1) * 127.5).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(rgb.astype(np.uint8))


if __name__ == "__main__":
    main(load_model, reconstruct, __doc__)
