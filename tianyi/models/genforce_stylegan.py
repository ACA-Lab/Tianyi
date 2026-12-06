"""Generate unconditional images with the GenForce StyleGAN generator."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from models.stylegan_generator import StyleGANGenerator
from PIL import Image


@torch.inference_mode()
def main(config_path, device="cuda", seed_device=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    config = json.loads(config_path.read_text())
    path = hf_hub_download(
        config["repo_id"], "pytorch_model.bin", revision=config["revision"]
    )
    model = StyleGANGenerator(resolution=config["resolution"])
    model.load_state_dict(
        torch.load(path, map_location="cpu", weights_only=True), strict=True
    )
    model = model.to(device).eval()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        torch.manual_seed(args.seed + i)
        if seed_device is not None:
            seed_device(args.seed + i)
        latent = torch.randn(1, 512, device=device)
        image = model(
            latent,
            trunc_psi=config["trunc_psi"],
            trunc_layers=config["trunc_layers"],
            randomize_noise=config["randomize_noise"],
        )["image"][0]
        pixels = (
            ((image.clamp(-1, 1) + 1) * 127.5).byte().permute(1, 2, 0).cpu().numpy()
        )
        Image.fromarray(pixels).save(args.output_dir / f"{i:04d}.png")
