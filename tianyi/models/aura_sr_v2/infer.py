"""Upscale an RGB image with AuraSR v2 overlapping tiles."""

import argparse
import json
from pathlib import Path

import torch
from aura_sr import AuraSR
from huggingface_hub import snapshot_download
from PIL import Image


def load_model(device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = Path(snapshot_download(**config["snapshot"])) / "model.safetensors"
    return AuraSR.from_pretrained(str(weights), device=device)


@torch.inference_mode()
def upscale(model, image, seed):
    torch.manual_seed(seed)
    return model.upscale_4x_overlapped(image.convert("RGB")).convert("RGB")


def main(loader=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model = loader()
    with Image.open(args.image) as image:
        result = upscale(model, image, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
