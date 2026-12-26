"""Upscale an RGB image and its uint16 depth map with Intel LDM3D-SR."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pipeline_stable_diffusion_upscale_ldm3d import StableDiffusionUpscaleLDM3DPipeline


def decode_depth(images):
    # The VAE's fourth output channel encodes depth in the uint16 range.
    if images.ndim == 3:
        images = images[None]
    return [
        Image.fromarray((sample[..., 3] * 65535).astype(np.uint16)) for sample in images
    ]


def load_model(*, device="cuda"):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    checkpoint = config["checkpoint"]
    pipe = StableDiffusionUpscaleLDM3DPipeline.from_pretrained(
        checkpoint["repo_id"],
        revision=checkpoint["revision"],
        torch_dtype=torch.float16,
        use_safetensors=True,
    ).to(device)
    pipe.upcast_vae = lambda: pipe.vae.to(dtype=torch.float32)
    pipe.image_processor.numpy_to_depth = decode_depth
    return pipe, config["generation"]


@torch.inference_mode()
def upscale(model_context, rgb, depth, prompt, seed):
    pipe, options = model_context
    result = pipe(
        rgb=rgb,
        depth=depth,
        prompt=prompt,
        generator=torch.Generator("cpu").manual_seed(seed),
        **options,
    )
    return result.rgb[0].convert("RGB"), result.depth[0]


def main(load=load_model):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    with Image.open(args.rgb) as rgb, Image.open(args.depth) as depth:
        out_rgb, out_depth = upscale(
            load(), rgb.convert("RGB"), depth, args.prompt, args.seed
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_rgb.save(args.output_dir / "rgb.png")
    out_depth.save(args.output_dir / "depth.png")


if __name__ == "__main__":
    main()
