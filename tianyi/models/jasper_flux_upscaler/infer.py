"""Upscale an RGB image 4× with FLUX.1-dev and the Jasper AI ControlNet."""

import argparse
import json
from pathlib import Path

import torch
from diffusers import FluxControlNetModel, FluxControlNetPipeline
from PIL import Image


def load_model(*, offload_device=None):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    control = FluxControlNetModel.from_pretrained(
        **config["controlnet"], torch_dtype=torch.bfloat16
    )
    pipe = FluxControlNetPipeline.from_pretrained(
        **config["base"], controlnet=control, torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload(device=offload_device)
    return pipe


@torch.inference_mode()
def upscale(pipe, low, *, seed, prompt="", device="cuda"):
    width, height = low.width * 4, low.height * 4
    condition = low.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
    return (
        pipe(
            prompt=prompt,
            control_image=condition,
            controlnet_conditioning_scale=0.6,
            width=width,
            height=height,
            num_inference_steps=20,
            guidance_scale=3.5,
            generator=torch.Generator(device=device).manual_seed(seed),
        )
        .images[0]
        .convert("RGB")
    )


def main(*, offload_device=None, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with Image.open(args.image) as low:
        result = upscale(
            load_model(offload_device=offload_device),
            low,
            seed=args.seed,
            prompt=args.prompt,
            device=device,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.save(args.output)


if __name__ == "__main__":
    main()
