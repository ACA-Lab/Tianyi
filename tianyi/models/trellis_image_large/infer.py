"""Reconstruct a mesh from a foreground RGBA image with TRELLIS Image Large."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline

from tianyi.models.trellis_text import generate

CONFIG = Path(__file__).with_name("config.json")


def reconstruct(images, output, seed=42, steps=8, *, config=CONFIG, device="cuda"):
    with Image.open(images["front"]) as source:
        image = source.convert("RGBA")
    if image.getchannel("A").getextrema() == (255, 255):
        raise ValueError("The input image needs a foreground alpha mask")

    checkpoint = json.loads(config.read_text())["checkpoint"]
    torch.set_num_threads(4)
    model = snapshot_download(**checkpoint, allow_patterns=["pipeline.json", "ckpts/*"])
    pipe = TrellisImageTo3DPipeline.from_pretrained(model)
    pipe.to(torch.device(device))
    generate(pipe, image, seed, output, steps)


def main(
    config=CONFIG, description=__doc__, *, default_steps=8, reconstruct_fn=reconstruct
):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=default_steps)
    args = parser.parse_args()
    reconstruct_fn(
        {"front": args.image}, args.output, args.seed, args.steps, config=config
    )


if __name__ == "__main__":
    main()
