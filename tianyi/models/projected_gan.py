"""Generate artwork with the authors' unconditional Projected GAN generator."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from pg_modules.networks_fastgan import Generator
from PIL import Image


@torch.inference_mode()
def run_cli(config_path, *, device="cuda", draw=None, freeze_weights=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(config_path.read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    model = Generator(
        z_dim=256, c_dim=0, w_dim=0, img_resolution=256, img_channels=3, ngf=128, cond=0
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    if freeze_weights:
        # In evaluation mode the spectral norm uses fixed singular vectors.
        for layer in model.modules():
            if hasattr(layer, "weight_orig"):
                torch.nn.utils.remove_spectral_norm(layer)
    model.to(device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        torch.manual_seed(args.seed + index)
        latent = (
            draw(args.seed + index, 256) if draw else torch.randn(1, 256, device=device)
        )
        image = model(latent, c=None)
        pixels = image[0].permute(1, 2, 0) * 127.5 + 128
        rgb = pixels.clamp(0, 255).to(torch.uint8).cpu().numpy()
        Image.fromarray(rgb).save(args.output_dir / f"{index:04d}.png")
