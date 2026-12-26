"""Generate RGB images with R3GAN's EMA generator."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import legacy
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image


def main(config_file, device="cuda:0"):
    config = json.loads(config_file.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-index", type=int, default=config.get("class_index", 0))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(device)
    with open(hf_hub_download(**config["checkpoint"]), "rb") as stream:
        expected_digest = config.get("checkpoint_sha256")
        if expected_digest:
            digest = sha256()
            for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != expected_digest:
                raise ValueError(
                    "R3GAN checkpoint SHA-256 differs from the pinned file"
                )
            stream.seek(0)
        generator = legacy.load_network_pkl(stream)["G_ema"].eval().to(device)
    latent_dtype = None
    if device.type == "mlu":
        # The source model casts its input at the first generator stage.
        network = getattr(generator, "Model", generator)
        latent_dtype = network.MainLayers[0].DataType
    label = torch.zeros(1, generator.c_dim, device=device)
    if generator.c_dim:
        label[:, args.class_index] = 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for position in range(args.count):
            random = np.random.RandomState(args.seed + position)
            latent = torch.from_numpy(random.randn(1, generator.z_dim))
            if latent_dtype is not None:
                latent = latent.to(latent_dtype)
            latent = latent.to(device)
            image = generator(latent, label).permute(0, 2, 3, 1)
            pixels = (
                (image * 127.5 + 128).clamp(0, 255).to(torch.uint8)[0].cpu().numpy()
            )
            Image.fromarray(pixels).save(args.output_dir / f"{position:04d}.png")
