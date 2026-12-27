"""Generate 256 × 256 artworks from the OmniArt StyleGAN2 checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image


@torch.inference_mode()
def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    with open(checkpoint, "rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
        if digest.hexdigest() != config["checkpoint_sha256"]:
            raise ValueError(
                "OmniArt checkpoint does not match the published generator"
            )
        source.seek(0)
        model = (
            torch.load(source, map_location="cpu", weights_only=False).eval().to(device)
        )

    torch.set_num_threads(4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        generator = torch.Generator(device="cpu").manual_seed(args.seed + index)
        latent = torch.randn((1, model.z_dim), generator=generator).to(device)
        image = model(latent, None, noise_mode="const")[0]
        pixels = (image.clamp(-1, 1).permute(1, 2, 0) + 1) * 127.5
        Image.fromarray(pixels.to(torch.uint8).cpu().numpy()).save(
            args.output_dir / f"{index:03d}.png"
        )


if __name__ == "__main__":
    main()
