"""Generate 64 × 64 RGBA skins with the published Mineskin DDIM sampler."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import DDIMScheduler, UNet2DModel
from PIL import Image


@torch.inference_mode()
def main(*, device="cuda", initial_noise=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    repo_id, revision = config["repo_id"], config["revision"]
    unet = (
        UNet2DModel.from_pretrained(
            repo_id, revision=revision, subfolder="unet", use_safetensors=True
        )
        .to(device)
        .eval()
    )
    scheduler = DDIMScheduler.from_pretrained(
        repo_id, revision=revision, subfolder="scheduler"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    size = unet.config.sample_size
    for index in range(args.count):
        seed = args.seed + index
        torch.manual_seed(seed)
        shape = (1, unet.config.in_channels, size, size)
        if initial_noise is None:
            torch.cuda.manual_seed_all(seed)
            output = torch.randn(*shape, device=device)
        else:
            output = initial_noise(seed, shape, device)
        scheduler.set_timesteps(config["num_inference_steps"])
        for timestep in scheduler.timesteps:
            prediction = unet(output, timestep).sample
            output = scheduler.step(prediction, timestep, output).prev_sample
        rgba = np.clip(output[0].permute(1, 2, 0).cpu().numpy(), 0, 1)
        Image.fromarray((rgba * 255).astype(np.uint8)).save(
            args.output_dir / f"sample_{index:03d}_seed_{seed}.png"
        )


if __name__ == "__main__":
    main()
