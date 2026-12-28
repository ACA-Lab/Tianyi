"""Generate RGB and 16-bit depth from a caption with Intel LDM3D."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from diffusers import StableDiffusionLDM3DPipeline


def load_pipeline(config, device="cuda"):
    source = json.loads(config.read_text())["checkpoint"]
    return StableDiffusionLDM3DPipeline.from_pretrained(
        source["repo_id"],
        revision=source["revision"],
        use_safetensors=True,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)


def unpack_depth(channels):
    # The six-channel VAE stores its 16-bit depth in the green and blue bytes.
    values = channels.astype(np.uint16)
    return values[:, :, 1] * np.uint16(256) + values[:, :, 2]


def load_model(device="cuda"):
    pipe = load_pipeline(Path(__file__).with_name("config.json"), device)
    pipe.image_processor.rgblike_to_depthmap = unpack_depth
    return pipe


@torch.inference_mode()
def sample(pipe, prompt, seed, output_type, *, latents=None):
    return pipe(
        prompt,
        generator=torch.Generator(
            device=pipe.device if latents is None else "cpu"
        ).manual_seed(seed),
        latents=latents,
        num_inference_steps=50,
        guidance_scale=7.5,
        output_type=output_type,
    )


def generate(pipe, prompt, seed):
    result = sample(pipe, prompt, seed, "pil")
    return result.rgb[0], result.depth[0]


def run_cli(description, load, render):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    rgb, depth = render(load(), args.prompt, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rgb.save(args.output_dir / "rgb.png")
    depth.save(args.output_dir / "depth.png")


if __name__ == "__main__":
    run_cli(__doc__, load_model, generate)
