"""Sample digits from the unconditional MNIST diffusion model."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import DDPMPipeline, DDPMScheduler, UNet2DModel

from tianyi.models.text_to_image import download_component


def load_pipeline(repo_id, revision):
    folder = download_component(
        {"repo_id": repo_id, "revision": revision},
        "",
        ["config.json", "scheduler_config.json", "diffusion_pytorch_model.safetensors"],
    )
    unet = UNet2DModel.from_pretrained(folder, torch_dtype=torch.float32)
    scheduler = DDPMScheduler.from_pretrained(folder)
    return DDPMPipeline(unet=unet, scheduler=scheduler).to("cuda")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count must be positive")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    pipe = load_pipeline(config["repo_id"], config["revision"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for seed in range(args.seed, args.seed + args.count):
        image = pipe(
            generator=torch.Generator("cuda").manual_seed(seed),
            num_inference_steps=config["num_inference_steps"],
        ).images[0]
        image.convert("RGB").save(args.output_dir / f"seed-{seed}.png")


if __name__ == "__main__":
    main()
