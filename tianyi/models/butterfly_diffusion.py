"""Generate unconditional samples with the checkpoint's DDPM U-Net and scheduler."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import DDPMPipeline

from tianyi.models.unconditional_ddpm import load_flat_pipeline


def run_cli(config_path):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")
    config = json.loads(config_path.read_text())
    repo = config["repo_id"]
    revision = config["revision"]
    if config["component_layout"] == "subfolders":
        pipe = DDPMPipeline.from_pretrained(
            repo, revision=revision, use_safetensors=True, torch_dtype=torch.float32
        ).to("cuda")
    else:
        pipe = load_flat_pipeline(repo, revision)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    batch_size = config["batch_size"]
    for start in range(0, args.count, batch_size):
        positions = range(start, min(start + batch_size, args.count))
        generators = [
            torch.Generator("cuda").manual_seed(args.seed + i) for i in positions
        ]
        images = pipe(
            batch_size=len(positions),
            generator=generators[0] if batch_size == 1 else generators,
            num_inference_steps=config["num_inference_steps"],
        ).images
        for i, image in zip(positions, images):
            image.convert("RGB").save(args.output_dir / f"{i:04d}.png")
